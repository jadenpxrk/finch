#!/usr/bin/env python3
"""Replays the model answers of a cached run by case, phase, and call ordinal, with no model call.

Subcommands:
  index <source-run> <index.json>          Builds the index from the cached run.
  answer <index.json>                      Answers the request on stdin. The bench names the call
                                           in FINCH_BENCH_CASE_ID, FINCH_BENCH_PHASE, and
                                           FINCH_BENCH_CALL_ORDINAL.
  prepare-args <source-run> <command>      Prints the prepare flags of the source run, with
                                           <command> as every model command.
  compare <source-run> <new-run>           Compares packed contexts and writes
                                           <new-run>/reports/replay_comparison.json.

A cached run records no call ordinals, so the index derives them. Each extractor batch belongs to
the case that ingest/extractions.jsonl gives for its cache key. Batches of one case are ordered by
their first event. A follow-up call (identity, binder, correction, repair) belongs to the batch
whose events and response it was built from. A state selector call belongs to the case in
packing/packed_contexts.jsonl with the same question. A reader call belongs to its row in
answers/reader_outputs.jsonl.

An answer requires a single cached response and an unchanged question part of the request. A
missing, ambiguous, or changed call exits non-zero.
"""
import collections
import glob
import json
import os
import shlex
import sys

EXTRACTOR = "extractor"
SELECTOR = "state_selector"
READER = "reader"
BINDERS = ("slot-binder", "lifecycle-repair-slot-binder")
UNSUPPORTED_COMMANDS = (
    "rerank_command",
    "query_expander_command",
    "retrieval_gap_command",
    "hypothetical_answer_command",
    "source_rerank_command",
)


class ReplayError(Exception):
    pass


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_cache(run_dir):
    docs = []
    for path in sorted(glob.glob(os.path.join(run_dir, "caches", "llm", "*.json"))):
        try:
            with open(path) as handle:
                doc = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict) or doc.get("error") or "response" not in doc:
            continue
        doc["_path"] = os.path.abspath(path)
        docs.append(doc)
    return docs


def call_key(case_id, phase, ordinal):
    return f"{case_id}\t{phase}\t{ordinal}"


def claim_endpoints(response):
    return [
        {
            "claim_id": claim.get("id"),
            "subject": claim.get("subject"),
            "predicate": claim.get("predicate"),
            "source_event_ids": claim.get("source_event_ids"),
        }
        for claim in response.get("claims") or []
    ]


def binding_candidates(response):
    """The (candidate_id, subject, predicate) list that the bench sends to the slot binder."""
    endpoints = []
    for index, claim in enumerate(response.get("claims") or []):
        endpoints.append((f"claim:{index}", claim.get("subject"), claim.get("predicate")))
    for index, rule in enumerate(response.get("rules") or []):
        endpoints.append((f"rule:{index}:trigger", rule.get("trigger_subject"), rule.get("trigger_predicate")))
        endpoints.append((f"rule:{index}:target", rule.get("target_subject"), rule.get("target_predicate")))
    for index, correction in enumerate(response.get("corrections") or []):
        endpoints.append(
            (f"correction:{index}:target", correction.get("target_subject"), correction.get("target_predicate"))
        )
    return [
        (candidate_id, subject, predicate)
        for candidate_id, subject, predicate in endpoints
        if isinstance(subject, str) and isinstance(predicate, str) and subject.strip() and predicate.strip()
    ]


def request_events(value, found=None):
    """Every (event_id, text) pair of an event object anywhere in the request."""
    found = set() if found is None else found
    if isinstance(value, dict):
        if isinstance(value.get("event_id"), str) and isinstance(value.get("text"), str):
            found.add((value["event_id"], value["text"]))
        for item in value.values():
            request_events(item, found)
    elif isinstance(value, list):
        for item in value:
            request_events(item, found)
    return found


def linked_batches(doc, by_event, by_candidates):
    """The (case, position) batches whose extractor call the follow-up call `doc` can come from."""
    request = doc.get("request") or {}
    if doc.get("purpose") in BINDERS and "events" not in request:
        candidates = [
            (c.get("candidate_id"), c.get("subject"), c.get("predicate"))
            for c in request.get("candidates") or []
            if isinstance(c, dict)
        ]
        return set(by_candidates.get(canon(candidates), ())) if candidates else set()
    events = request_events(request)
    if not events:
        return set()
    return set.intersection(*(by_event.get(event, set()) for event in events))


def fits_response(doc, batch):
    """Narrows several follow-up calls of one batch to those that match its response."""
    request = doc.get("request") or {}
    response = batch["response"]
    if doc.get("purpose") == "identity-extractor":
        return request.get("claim_endpoints") == claim_endpoints(response)
    if doc.get("purpose") == "correction-target-resolver":
        corrections = response.get("corrections") or []
        for candidate in request.get("candidates") or []:
            index = str(candidate.get("candidate_id", "")).partition(":")[2]
            if not index.isdigit() or int(index) >= len(corrections):
                return False
            source = corrections[int(index)]
            if any(source.get(k) != v for k, v in (candidate.get("correction") or {}).items()):
                return False
        return True
    return False


def distinct(docs):
    seen = {}
    for doc in sorted(docs, key=lambda d: d["_path"]):
        seen.setdefault(canon(doc["response"]), doc["_path"])
    return sorted(seen.values())


def batch_order(doc):
    events = doc["request"].get("events") or [{}]
    first = events[0] if isinstance(events[0], dict) else {}
    return (first.get("event_time_ms") or 0, first.get("event_id") or "", doc.get("created_at_ms") or 0, doc["_path"])


def build_index(run_dir):
    docs = load_cache(run_dir)
    by_key = {doc.get("cache_key"): doc for doc in docs}
    calls = {}

    cases_by_key = collections.defaultdict(set)
    for row in read_jsonl(os.path.join(run_dir, "ingest", "extractions.jsonl")):
        if row.get("cache_key") and row.get("case_id"):
            cases_by_key[row["cache_key"]].add(row["case_id"])
    batches = collections.defaultdict(list)
    for key, cases in sorted(cases_by_key.items()):
        doc = by_key.get(key)
        if doc is None or doc.get("purpose") != EXTRACTOR:
            continue
        for case_id in cases:
            batches[case_id].append(doc)
    for case_id, case_batches in batches.items():
        case_batches.sort(key=batch_order)
        for ordinal, doc in enumerate(case_batches):
            calls[call_key(case_id, EXTRACTOR, ordinal)] = [doc["_path"]]

    by_event = collections.defaultdict(set)
    by_candidates = collections.defaultdict(set)
    for case_id, case_batches in batches.items():
        for position, batch in enumerate(case_batches):
            for event in request_events(batch["request"].get("events")):
                by_event[event].add((case_id, position))
            by_candidates[canon(binding_candidates(batch["response"]))].add((case_id, position))
    linked = collections.defaultdict(list)
    for doc in docs:
        if doc.get("purpose") in (EXTRACTOR, SELECTOR, READER, "judge"):
            continue
        for case_id, position in linked_batches(doc, by_event, by_candidates):
            linked[(case_id, doc["purpose"], position)].append(doc)
    by_phase = collections.defaultdict(list)
    for (case_id, phase, position), candidates in sorted(linked.items()):
        batch = batches[case_id][position]
        fitting = [doc for doc in candidates if fits_response(doc, batch)]
        by_phase[(case_id, phase)].append(distinct(fitting or candidates))
    for (case_id, phase), entries in by_phase.items():
        for ordinal, paths in enumerate(entries):
            calls[call_key(case_id, phase, ordinal)] = paths

    index_selector_calls(run_dir, docs, calls)

    ordinals = collections.Counter()
    for row in read_jsonl(os.path.join(run_dir, "answers", "reader_outputs.jsonl")):
        doc = by_key.get(row.get("cache_key"))
        ordinal = ordinals[row["case_id"]]
        ordinals[row["case_id"]] += 1
        if doc is not None:
            calls[call_key(row["case_id"], READER, ordinal)] = [doc["_path"]]
    return {"source_run": os.path.abspath(run_dir), "calls": dict(sorted(calls.items()))}


def index_selector_calls(run_dir, docs, calls):
    questions, ranked, support, fast_path = {}, collections.defaultdict(set), collections.defaultdict(set), set()
    for row in read_jsonl(os.path.join(run_dir, "packing", "packed_contexts.jsonl")):
        case_id = row["case_id"]
        questions[case_id] = (row.get("question"), row.get("question_time_ms"))
        rankings = row.get("slot_rankings") or {}
        if rankings.get("fast_path"):
            fast_path.add(case_id)
        ranked[case_id].update(rankings.get("fused_top") or [])
        for slot in ((row.get("support") or {}).get("slots")) or []:
            support[case_id].add(slot.get("slot_id"))
    by_question = collections.defaultdict(list)
    for doc in docs:
        if doc.get("purpose") == SELECTOR:
            request = doc.get("request") or {}
            by_question[(request.get("question"), request.get("question_time_ms"))].append(doc)
    for case_id, question in sorted(questions.items()):
        candidates = by_question.get(question) or []
        if case_id in fast_path or not candidates:
            continue
        in_catalog = [
            d
            for d in candidates
            if ranked[case_id] <= {s.get("slot_id") for s in d["request"].get("slots") or []}
        ]
        candidates = in_catalog or candidates
        if len(distinct(candidates)) > 1:
            selected = [
                d
                for d in candidates
                if {s.get("slot_id") for s in d["response"].get("selections") or []} <= support[case_id]
                and d["response"].get("selections")
            ]
            candidates = selected or candidates
        calls[call_key(case_id, SELECTOR, 0)] = distinct(candidates)


def question_part(phase, request):
    """The part of a request that only the dataset and the replayed answers set."""
    if phase == EXTRACTOR:
        return {"events": request.get("events")}
    if phase == "identity-extractor":
        return {"events": request.get("events"), "claim_endpoints": request.get("claim_endpoints")}
    if phase in BINDERS:
        return {"candidates": request.get("candidates"), "events": request.get("events")}
    if phase == "correction-target-resolver":
        return {
            "candidates": [
                {k: v for k, v in c.items() if k != "slot_candidates"} if isinstance(c, dict) else c
                for c in request.get("candidates") or []
            ]
        }
    if phase == SELECTOR:
        return {"question": request.get("question"), "question_time_ms": request.get("question_time_ms")}
    if phase == READER:
        return request
    return {"events": request.get("events")}


def closest_by_slots(paths, request):
    """The one cached request whose slot ids overlap `request`'s most, when it alone leads."""
    wanted = {slot.get("slot_id") for slot in request.get("slots") or []}
    if not wanted:
        return paths
    scored = []
    for path in paths:
        with open(path) as handle:
            slots = json.load(handle)["request"].get("slots") or []
        scored.append((len(wanted & {slot.get("slot_id") for slot in slots}), path))
    scored.sort(reverse=True)
    if scored[0][0] > scored[1][0]:
        return [scored[0][1]]
    return paths


def resolve(index, request, environ):
    names = ("FINCH_BENCH_CASE_ID", "FINCH_BENCH_PHASE", "FINCH_BENCH_CALL_ORDINAL")
    missing = [name for name in names if not environ.get(name)]
    if missing:
        raise ReplayError(f"the bench did not name this call: {', '.join(missing)} not set")
    case_id, phase, ordinal = (environ[name] for name in names)
    paths = index["calls"].get(call_key(case_id, phase, ordinal))
    if not paths:
        raise ReplayError(f"no cached {phase} call {ordinal} for case {case_id}")
    if len(paths) > 1:
        exact = []
        for path in paths:
            with open(path) as handle:
                if canon(json.load(handle)["request"]) == canon(request):
                    exact.append(path)
        if len(exact) == 1:
            paths = exact
        else:
            paths = closest_by_slots(paths, request)
    if len(paths) > 1:
        raise ReplayError(
            f"{len(paths)} different cached responses for {phase} call {ordinal} of case {case_id}: "
            + ", ".join(os.path.basename(p) for p in paths)
        )
    with open(paths[0]) as handle:
        doc = json.load(handle)
    if canon(question_part(phase, doc["request"])) != canon(question_part(phase, request)):
        raise ReplayError(
            f"{phase} call {ordinal} of case {case_id} asks something different from "
            f"{os.path.basename(paths[0])}"
        )
    return doc["response"]


def prepare_args(run_dir, command):
    with open(os.path.join(run_dir, "config.json")) as handle:
        config = json.load(handle)
    unsupported = [name for name in UNSUPPORTED_COMMANDS if config.get(name)]
    if unsupported:
        raise ReplayError(f"replay does not support source runs with {', '.join(unsupported)}")
    args = [
        "--benchmark", config["benchmark"],
        "--input", config["input_path"],
        "--embedding-dim", str(config["embedding_dim"]),
        "--budgets", ",".join(str(budget) for budget in config["budgets"]),
        "--k", str(config["k"]),
        "--scan-limit", str(config["scan_limit"]),
    ]
    for key, flag in (
        ("embedding_cache_path", "--embedding-cache"),
        ("embedding_overlay_cache_path", "--embedding-overlay-cache"),
        ("write_policy", "--write-policy"),
        ("limit", "--limit"),
    ):
        if config.get(key) is not None:
            args += [flag, str(config[key])]
    if config.get("lifecycle_repair"):
        args.append("--lifecycle-repair")
    for key, flag in (
        ("extractor_command", "--extractor-command"),
        ("state_selector_command", "--state-selector-command"),
        ("lifecycle_repair_command", "--lifecycle-repair-command"),
    ):
        if config.get(key):
            args += [flag, command]
    return args


def compare(source_dir, new_dir):
    def contexts(run_dir):
        rows = read_jsonl(os.path.join(run_dir, "packing", "packed_contexts.jsonl"))
        return {(r["case_id"], r.get("mode"), r.get("budget_tokens")): canon(r.get("context")) for r in rows}

    task_types = {}
    for run_dir in (new_dir, source_dir):
        for row in read_jsonl(os.path.join(run_dir, "retrieval", "retrieval_rows.jsonl")):
            task_types[row["case_id"]] = row.get("task_type") or "unknown"
    source, new = contexts(source_dir), contexts(new_dir)
    report = collections.defaultdict(lambda: {"identical": 0, "changed": 0, "missing": 0, "changed_case_ids": set()})
    for key, context in sorted(source.items(), key=lambda item: canon(item[0])):
        entry = report[task_types.get(key[0], "unknown")]
        if key not in new:
            entry["missing"] += 1
        elif new[key] == context:
            entry["identical"] += 1
        else:
            entry["changed"] += 1
            entry["changed_case_ids"].add(key[0])
    by_task = {
        task: {**entry, "changed_case_ids": sorted(entry["changed_case_ids"])}
        for task, entry in sorted(report.items())
    }
    totals = {name: sum(entry[name] for entry in by_task.values()) for name in ("identical", "changed", "missing")}
    return {"source_run": os.path.abspath(source_dir), "new_run": os.path.abspath(new_dir), "total": totals, "by_task_type": by_task}


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    command, args = argv[1], argv[2:]
    try:
        if command == "index" and len(args) == 2:
            index = build_index(args[0])
            with open(args[1], "w") as handle:
                json.dump(index, handle)
            ambiguous = sum(1 for paths in index["calls"].values() if len(paths) > 1)
            print(f"replay index: {len(index['calls'])} calls, {ambiguous} ambiguous", file=sys.stderr)
        elif command == "answer" and len(args) == 1:
            with open(args[0]) as handle:
                index = json.load(handle)
            json.dump(resolve(index, json.load(sys.stdin), os.environ), sys.stdout, ensure_ascii=False)
        elif command == "prepare-args" and len(args) == 2:
            print(" ".join(shlex.quote(arg) for arg in prepare_args(args[0], args[1])))
        elif command == "compare" and len(args) == 2:
            report = compare(args[0], args[1])
            os.makedirs(os.path.join(args[1], "reports"), exist_ok=True)
            with open(os.path.join(args[1], "reports", "replay_comparison.json"), "w") as handle:
                json.dump(report, handle, indent=1)
            print(json.dumps(report, indent=1))
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except ReplayError as error:
        print(f"case replay: {error}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
