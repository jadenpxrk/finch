#!/usr/bin/env python3
"""Compare packed contexts of two memorystress runs (no gold, no labels).

Reports, per run and as a diff: answer-target slot sets, packed current_value,
co-current facet counts, support states, truncation, and body size.
"""
import collections
import json
import re
import sys


def load(run_dir):
    rows = {}
    with open(f"{run_dir}/packing/packed_contexts.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("mode") != "vector":
                continue
            rows[r["case_id"]] = r
    return rows


def resolved_blocks(body):
    blocks = []
    for m in re.finditer(r"### ResolvedAnswerState (\S+)\n(.*?)(?=\n### |\Z)", body, re.S):
        slot_id = m.group(1)
        text = m.group(2)
        fields = dict(re.findall(r"^([a-z_]+): (.*)$", text, re.M))
        facets = re.findall(r"^- facet: (.*)$", text, re.M)
        blocks.append((slot_id, fields, facets))
    return blocks


def summarize(rows):
    s = collections.Counter()
    per_case = {}
    for cid, r in rows.items():
        ctx = r["context"]
        body = ctx["body"]
        blocks = resolved_blocks(body)
        targets = tuple(sorted(b[0] for b in blocks))
        support = r.get("support", {}).get("state")
        s["cases"] += 1
        s[f"support:{support}"] += 1
        s["truncated"] += int(bool(ctx.get("truncated")))
        s["tokens_total"] += ctx.get("estimated_tokens", 0)
        s["resolved_blocks"] += len(blocks)
        n_facet_blocks = sum(1 for b in blocks if b[2])
        s["blocks_with_facets"] += n_facet_blocks
        s["cases_with_facets"] += int(n_facet_blocks > 0)
        null_values = sum(1 for b in blocks if b[1].get("current_value") == "null")
        s["blocks_current_value_null"] += null_values
        s["blocks_answer"] += sum(1 for b in blocks if b[1].get("answer_disposition") == "answer")
        s["blocks_refuse"] += sum(1 for b in blocks if b[1].get("answer_disposition") == "refuse")
        s["spans"] += sum(1 for it in ctx.get("included", []) if it.get("kind") == "span")
        per_case[cid] = {
            "targets": targets,
            "values": tuple((b[0], b[1].get("current_value"), b[1].get("support_state")) for b in blocks),
            "facets": tuple((b[0], len(b[2])) for b in blocks),
            "truncated": bool(ctx.get("truncated")),
            "support": support,
        }
    return s, per_case


def main():
    base_dir, cand_dir = sys.argv[1], sys.argv[2]
    base, cand = load(base_dir), load(cand_dir)
    bs, bp = summarize(base)
    cs, cp = summarize(cand)
    print("== baseline", base_dir)
    for k in sorted(bs):
        print(f"  {k}: {bs[k]}")
    print("== candidate", cand_dir)
    for k in sorted(cs):
        print(f"  {k}: {cs[k]}")
    diff = collections.Counter()
    changed_targets, changed_values = [], []
    for cid in sorted(set(bp) & set(cp)):
        b, c = bp[cid], cp[cid]
        if b["targets"] != c["targets"]:
            diff["target_set_changed"] += 1
            changed_targets.append(cid)
        if b["values"] != c["values"]:
            diff["packed_value_or_state_changed"] += 1
            changed_values.append(cid)
        if b["truncated"] != c["truncated"]:
            diff[f"truncated_{b['truncated']}->{c['truncated']}"] += 1
        if b["support"] != c["support"]:
            diff[f"support_{b['support']}->{c['support']}"] += 1
    print("== diff")
    for k in sorted(diff):
        print(f"  {k}: {diff[k]}")
    print("  changed target cases:", ", ".join(changed_targets[:40]))
    print("  changed value cases:", ", ".join(changed_values[:60]))


if __name__ == "__main__":
    main()
