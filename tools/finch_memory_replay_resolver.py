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


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def main():
    if len(sys.argv) < 2:
        print("usage: replay_resolver.py <cache_dir>[:<cache_dir>...]", file=sys.stderr)
        return 2
    cache_dirs = sys.argv[1].split(":")
    request = json.load(sys.stdin)
    phase = request.get("phase")
    if phase == "extract_records":
        purpose = "extractor"
    elif phase == "extract_identity_records":
        purpose = "identity-extractor"
    elif phase == "bind_slots":
        purpose = "slot-binder"
    elif phase is None and "question" in request and "slots" in request:
        purpose = "state-selector"
    else:
        print(f"replay_resolver: unsupported request phase {phase!r}", file=sys.stderr)
        return 3

    if purpose in ("extractor", "identity-extractor"):
        key = canon(request)
    elif purpose == "slot-binder":
        key = canon(request.get("candidates"))
    elif purpose == "state-selector":
        key = canon({"q": request.get("question"), "t": request.get("question_time_ms")})
    else:
        print(f"replay_resolver: unsupported purpose {purpose}", file=sys.stderr)
        return 3

    prefix = {
        "extractor": "extractor-",
        "identity-extractor": "identity-extractor-",
        "slot-binder": "slot-binder-",
        "state-selector": "state-selector-",
    }[purpose]

    index_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"finch-replay-index-{purpose}.json")
    index = None
    if os.path.exists(index_path):
        try:
            index = json.load(open(index_path))
        except Exception:
            index = None
    if index is None:
        index = {}
        for cache_dir in cache_dirs:
            for path in sorted(glob.glob(os.path.join(cache_dir, prefix + "*.json"))):
                try:
                    row = json.load(open(path))
                except Exception:
                    continue
                cached_purpose = (row.get("purpose") or "").replace("_", "-")
                if row.get("error") or cached_purpose != purpose:
                    continue
                req = row.get("request") or {}
                if purpose in ("extractor", "identity-extractor"):
                    k = canon(req)
                elif purpose == "slot-binder":
                    k = canon(req.get("candidates"))
                else:
                    k = canon({"q": req.get("question"), "t": req.get("question_time_ms")})
                index.setdefault(k, path)
        tmp = index_path + ".tmp"
        json.dump(index, open(tmp, "w"))
        os.replace(tmp, index_path)

    path = index.get(key)
    if not path:
        print(f"replay_resolver: no cached {purpose} response for request", file=sys.stderr)
        return 4
    row = json.load(open(path))
    response = row["response"]
    response["_replayed_from"] = os.path.basename(path)
    json.dump(response, sys.stdout, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
