#!/usr/bin/env python3
"""Make a MEME run whose contexts are the conversation itself instead of Finch's packets.

usage: meme-oracle.py <source-run> <new-run> <gold|full>

gold keeps only the evidence sessions (the ones that state the facts); full keeps every session,
filler included. Either way a question sees only the sessions before it is asked. The new run
copies the source run's stage files and has no LLM cache, so `meme-luna.sh <new-run> "" answer,judge`
answers and judges it with the official protocol.
"""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DATA_DIR = Path(os.environ.get("FINCH_BENCH_DATA_DIR", ROOT / "target/keep/bench-data"))
DATASET = Path(os.environ.get("MEME_DATASET", BENCH_DATA_DIR / "MEME/MEME-public/dataset/meme_filler32k.json"))


def render(episode: dict, upto: int, gold: bool) -> str:
    parts = []
    for index, session in enumerate(episode["sessions"][: upto + 1]):
        if gold and session["type"] != "evidence":
            continue
        turns = "\n".join(f'{turn["role"]}: {turn["content"]}' for turn in session["conversation"])
        parts.append(f"Session {index + 1} ({session.get('timestamp', '')}):\n{turns}")
    return "\n\n".join(parts)


def main() -> int:
    source, target, kind = ROOT / "target/bench-runs" / sys.argv[1], ROOT / "target/bench-runs" / sys.argv[2], sys.argv[3]
    episodes = {episode["episode_id"]: episode for episode in json.load(open(DATASET))}
    target.mkdir(parents=True)
    for name in ("config.json", "dataset_manifest.json", "manifest.json", "stages", "packing", "retrieval", "reports"):
        path = source / name
        if path.is_dir():
            shutil.copytree(path, target / name)
        elif path.exists():
            shutil.copy2(path, target / name)
    packed = target / "packing/packed_contexts.jsonl"
    rows = []
    for line in open(packed):
        row = json.loads(line)
        if row["mode"] != "vector":
            continue
        _, episode_part, block, _ = row["case_id"].split(":")
        episode = episodes[episode_part.removeprefix("episode_")]
        body = render(episode, episode[block]["position_after_session"], kind == "gold")
        row["context"]["body"] = body
        row["context"]["estimated_tokens"] = len(body) // 4
        row["context"]["included"] = []
        rows.append(row)
    with open(packed, "w") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    tokens = sum(row["context"]["estimated_tokens"] for row in rows)
    print(f"{kind}: {len(rows)} contexts, about {tokens:,} context tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
