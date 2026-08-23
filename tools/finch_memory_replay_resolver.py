#!/usr/bin/env python3
"""Offline replay resolver for finch-memory-bench external commands.

Reads the request JSON on stdin, finds a prior cached response for the same
purpose in one or more baseline cache dirs, and prints that response. Never
calls any API; exits non-zero (fail closed) when no faithful replay exists.

Matching keys (store-catalog fields are ignored so a store-side behavior change
still replays the same model decisions):
  extractor        : full request (events)
  identity-extractor: full request
  slot-binder      : candidates only (known_slots ignored)
  state-selector   : question + question_time_ms (slots ignored)
"""
import glob
import json
import os
import sys
import zlib


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def replay_key(phase, request):
    """Catalog-independent identity of a request: evidence fields only, never store state."""
    schema = request.get("response_schema")
    if phase in ("extract_records", "extract_identity_records"):
        return canon(request)
    if phase == "bind_slots":
        return canon({"p": phase, "s": schema, "c": request.get("candidates")})
    if phase == "select_state":
        return canon({"q": request.get("question"), "t": request.get("question_time_ms")})
    if phase == "repair_dependency_rules":
        return canon({"p": phase, "s": schema, "e": request.get("events"), "c": request.get("extracted_claims")})
    if phase == "repair_lifecycle_state":
        return canon({"p": phase, "s": schema, "e": request.get("events")})
    if "candidates" in request:
        return canon({"p": phase, "s": schema, "c": request.get("candidates")})
    return None


def cached_phase(req):
    if req.get("phase") is None and "question" in req and "slots" in req:
        return "select_state"
    return req.get("phase")


def main():
    if len(sys.argv) < 2:
        print("usage: replay_resolver.py <cache_dir>[:<cache_dir>...]", file=sys.stderr)
        return 2
    cache_dirs = sys.argv[1].split(":")
    request = json.load(sys.stdin)
    phase = request.get("phase")
    if phase is None and "question" in request and "slots" in request:
        phase = "select_state"
    if phase is None:
        print("replay_resolver: request has no phase", file=sys.stderr)
        return 3
    purpose = phase
    key = replay_key(phase, request)
    if key is None:
        print(f"replay_resolver: unsupported request phase {phase!r}", file=sys.stderr)
        return 3
    # Cached rows are scanned by phase, so one index serves every purpose sharing that phase.
    prefix = ""

    digest = "%08x" % (zlib.crc32(sys.argv[1].encode()) & 0xFFFFFFFF)
    index_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"finch-replay-index-{digest}-{phase}.json")
    index = None
    if os.path.exists(index_path):
        try:
            index = json.load(open(index_path))
        except Exception:
            index = None
    if index is None:
        index = {}
        for cache_dir in cache_dirs:
            for path in sorted(glob.glob(os.path.join(cache_dir, "*.json"))):
                base = os.path.basename(path)
                if base.startswith(("reader-", "judge-")):
                    continue
                try:
                    row = json.load(open(path))
                except Exception:
                    continue
                if row.get("error"):
                    continue
                req = row.get("request") or {}
                if cached_phase(req) != phase:
                    continue
                k = replay_key(phase, req)
                if k is None:
                    continue
                index.setdefault(k, path)
        # Several resolver processes may build the same index concurrently; a per-process temp
        # file and a tolerant replace keep a lost race from failing the replay.
        tmp = f"{index_path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w") as handle:
                json.dump(index, handle)
            os.replace(tmp, index_path)
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    path = index.get(key)
    if not path:
        # Decision phases fail closed without a cached verdict: nothing is accepted/resolved,
        # so a replay can never admit a repair the original run did not verify.
        candidates = request.get("candidates") or []
        ids = [c.get("candidate_id") for c in candidates if isinstance(c, dict)]
        if phase in ("verify_lifecycle_repair", "verify_dependency_rule_repair", "confirm_lifecycle_repair_slot"):
            json.dump({"decisions": [{"candidate_id": i, "accepted": False} for i in ids], "_replayed_from": None}, sys.stdout)
            return 0
        if phase == "resolve_correction_targets":
            json.dump({"resolutions": [], "_replayed_from": None}, sys.stdout)
            return 0
        if phase == "recover_lifecycle_repair_grounding":
            json.dump({"decisions": [], "_replayed_from": None}, sys.stdout)
            return 0
        print(f"replay_resolver: no cached {purpose} response for request", file=sys.stderr)
        return 4
    row = json.load(open(path))
    response = row["response"]
    if phase == "select_state":
        response = translate_selector_slots(response, (row.get("request") or {}).get("slots") or [], request.get("slots") or [])
    response["_replayed_from"] = os.path.basename(path)
    json.dump(response, sys.stdout, ensure_ascii=False)
    return 0


def slot_surface(slot):
    return (
        (slot.get("subject") or "").strip().lower(),
        (slot.get("predicate") or "").strip().lower(),
        (slot.get("subject_entity_id") or ""),
    )


def translate_selector_slots(response, cached_slots, live_slots):
    """Re-map replayed picks onto the live catalog. Slot ids are store-derived, so a store-side
    change can renumber a slot without changing what it is; a pick is kept when its id still
    exists, re-mapped when its cached surface names exactly one live slot, dropped otherwise."""
    live_ids = {slot.get("slot_id") for slot in live_slots if isinstance(slot, dict)}
    cached_by_id = {slot.get("slot_id"): slot for slot in cached_slots if isinstance(slot, dict)}
    live_by_surface = {}
    live_by_loose = {}
    for slot in live_slots:
        if not isinstance(slot, dict):
            continue
        surface = slot_surface(slot)
        live_by_surface.setdefault(surface, []).append(slot.get("slot_id"))
        live_by_loose.setdefault(surface[:2], []).append(slot.get("slot_id"))
    kept, dropped, translated = [], 0, 0
    for selection in response.get("selections") or []:
        slot_id = selection.get("slot_id")
        if slot_id in live_ids:
            kept.append(selection)
            continue
        cached = cached_by_id.get(slot_id)
        if cached is None:
            dropped += 1
            continue
        surface = slot_surface(cached)
        ids = live_by_surface.get(surface) or live_by_loose.get(surface[:2]) or []
        if len(ids) == 1:
            kept.append({**selection, "slot_id": ids[0]})
            translated += 1
        else:
            dropped += 1
    out = dict(response)
    out["selections"] = kept
    out["_replay_dropped_selections"] = dropped
    out["_replay_translated_selections"] = translated
    return out


if __name__ == "__main__":
    sys.exit(main())
