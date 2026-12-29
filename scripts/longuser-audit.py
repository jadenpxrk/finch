#!/usr/bin/env python3
"""Count split and merged slots in a long-user run's store.

usage: longuser-audit.py <run-dir> <dataset.json>

Each scripted track (one attribute of one person or thing) should land in exactly one slot.
A track whose values sit in two or more slots is split; a slot that holds values of two or more
tracks is merged. Only values that belong to one track are matched, against claim object values.
"""
import collections
import json
import subprocess
import sys
from pathlib import Path


def schema(run: Path) -> str:
    value = 0xCBF29CE484222325
    for byte in str(run / "work" / "stream_0000").encode():
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"b_{value:016x}"


def main() -> int:
    run, data = Path(sys.argv[1]).resolve(), json.load(open(sys.argv[2]))
    owners = collections.defaultdict(set)
    for event in data["events"]:
        owners[event["value"].lower()].add(event["track"])
    unique = {value: next(iter(tracks)) for value, tracks in owners.items() if len(tracks) == 1}
    labels = {event["track"]: f'{event["person"]} / {event["label"]}' for event in data["events"]}
    rows = subprocess.run(
        ["docker", "exec", "finch-pg", "psql", "-U", "finch", "-d", "finch", "-AtF", "\t", "-c",
         f"select slot_id, subject, predicate, object_value from {schema(run)}.memory_claims"],
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    track_slots = collections.defaultdict(set)
    slot_tracks = collections.defaultdict(set)
    surfaces = {}
    for row in rows:
        slot, subject, predicate, value = (row.split("\t") + ["", "", "", ""])[:4]
        value = value.lower()
        for known, track in unique.items():
            if known == value or (len(known) > 4 and known in value and len(value) <= len(known) + 20):
                track_slots[track].add(slot)
                slot_tracks[slot].add(track)
                surfaces[slot] = f"{subject} / {predicate}"
    tracks = sorted(labels)
    found = [track for track in tracks if track_slots[track]]
    split = [track for track in found if len(track_slots[track]) > 1]
    merged = [slot for slot, owned in slot_tracks.items() if len(owned) > 1]
    print(f"tracks {len(tracks)}, found {len(found)}, split {len(split)}, merged slots {len(merged)}, "
          f"extra slots {sum(len(track_slots[track]) - 1 for track in found)}")
    for track in split:
        print(f"  split {labels[track]}: " + " | ".join(sorted(surfaces[slot] for slot in track_slots[track])))
    for slot in merged:
        print(f"  merged {surfaces[slot]}: " + ", ".join(labels[track] for track in sorted(slot_tracks[slot])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
