#!/usr/bin/env python3
"""Generate a long-user memory test in the MemoryStress input format.

usage: longuser-gen.py <consumer|company> <out.json> [--sessions N] [--seed S]

A seeded script decides every fact, change, and question, so each gold answer is exact. An LLM
(gpt-6-luna, low reasoning) only writes each session as a chat that states that session's facts.
The worlds hold two people who share a first name and people known by a nickname, so the test
shows when memory splits one thing into two or merges two people into one.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "gpt-6-luna"
START = dt.datetime(2024, 1, 1, 9, 0)
DAYS = 730

WORLDS = {
    "consumer": {
        "persona": "The user is Dana, an adult chatting with a personal assistant about everyday life.",
        "people": {
            "me": (["I", "me"], "my"),
            "sister": (["my sister Sarah", "Sarah (my sister)"], "my sister Sarah's"),
            "sarah_kim": (["Sarah Kim from work", "my coworker Sarah"], "my coworker Sarah Kim's"),
            "mike": (["my friend Michael Chen, who goes by Mike", "Mike", "my friend Mike"], "Michael Chen's"),
            "dr_lee": (["my dentist Dr. Lee", "Dr. Lee"], "my dentist Dr. Lee's"),
            "jenny": (["my friend Jenny Lee", "Jenny", "my friend Jenny"], "my friend Jenny Lee's"),
            "dad": (["my dad", "Dad"], "my dad's"),
            "omar": (["my neighbor Omar", "Omar"], "my neighbor Omar's"),
        },
        "tracks": [
            ("me", "city of residence", ["Portland", "Seattle", "Denver"]),
            ("me", "employer", ["Brightline Health", "Cobalt Analytics"]),
            ("me", "job title", ["data analyst", "senior data analyst", "analytics manager"]),
            ("me", "gym", ["Iron Works Gym", "Summit Climbing", "Iron Works Gym"]),
            ("me", "diet", ["vegetarian", "pescatarian"]),
            ("me", "car", ["2014 Honda Civic", "2021 Subaru Outback"]),
            ("me", "usual coffee order", ["oat milk latte", "cortado", "black drip coffee"]),
            ("me", "half-marathon goal time", ["2:10", "1:58", "1:52"]),
            ("me", "dog's name", ["Biscuit"]),
            ("me", "favorite author", ["Ursula K. Le Guin"]),
            ("sister", "city of residence", ["Austin", "Chicago"]),
            ("sister", "job", ["nurse", "nurse practitioner"]),
            ("sister", "partner's name", ["Noah", "Marcus"]),
            ("sarah_kim", "team", ["growth team", "platform team", "growth team"]),
            ("sarah_kim", "role", ["product manager", "director of product"]),
            ("sarah_kim", "hometown", ["Busan"]),
            ("mike", "employer", ["Ferris Logistics", "Harbor Freight Labs", "Nimbus Robotics"]),
            ("mike", "dog's name", ["Pepper"]),
            ("mike", "wedding date", ["June 14, 2025", "September 6, 2025"]),
            ("dr_lee", "office location", ["Elm Street", "Maple Avenue"]),
            ("jenny", "city of residence", ["Boston", "Providence"]),
            ("jenny", "favorite restaurant", ["Lola's Taqueria", "Saffron House"]),
            ("dad", "hobby", ["woodworking", "birdwatching"]),
            ("dad", "medication", ["lisinopril", "losartan"]),
            ("omar", "car", ["blue Toyota Prius", "white Ford F-150"]),
        ],
        "topics": [
            "weekend plans", "meal prep ideas", "a book recommendation", "budgeting for the month",
            "a work presentation", "travel planning", "a home repair", "training for a race",
            "a birthday gift idea", "sleep habits", "a movie night", "learning to cook a new dish",
        ],
    },
    "company": {
        "persona": "The user is Jordan, an engineering manager at Northwind Labs, chatting with a work assistant.",
        "people": {
            "me": (["I", "me"], "my"),
            "alex_r": (["Alex Rivera", "Alex from product"], "Alex Rivera's"),
            "alex_c": (["Alex Chen", "Alex on the infra team"], "Alex Chen's"),
            "priya": (["our CTO Priya Nair", "Priya", "our CTO Priya"], "Priya Nair's"),
            "atlas": (["Project Atlas", "Atlas"], "Project Atlas's"),
            "atlas_mobile": (["Atlas Mobile", "the Atlas mobile app"], "the Atlas Mobile app's"),
            "vendor": (["Kestrel Cloud", "our hosting vendor Kestrel"], "Kestrel Cloud's"),
            "bob": (["Robert Diaz from finance, who goes by Bob", "Bob from finance", "Bob"], "Robert Diaz's"),
            "company": (["Northwind", "the company"], "Northwind Labs'"),
        },
        "tracks": [
            ("me", "team size", ["6 engineers", "9 engineers", "7 engineers"]),
            ("me", "on-call rotation", ["weekly", "every two weeks"]),
            ("me", "office", ["the Oakland office", "remote", "the San Francisco office"]),
            ("alex_r", "role", ["product manager", "group product manager"]),
            ("alex_r", "focus area", ["onboarding", "billing", "onboarding"]),
            ("alex_c", "role", ["site reliability engineer", "staff engineer"]),
            ("alex_c", "team", ["infra team", "data platform team"]),
            ("alex_c", "location", ["Toronto"]),
            ("priya", "top priority", ["reliability", "cost reduction", "enterprise sales readiness"]),
            ("priya", "title", ["CTO", "CTO and co-founder"]),
            ("atlas", "launch date", ["March 15, 2024", "April 30, 2024", "June 3, 2024"]),
            ("atlas", "tech lead", ["Alex Chen", "Mina Park"]),
            ("atlas", "database", ["Postgres", "CockroachDB", "Postgres"]),
            ("atlas", "status", ["in design", "in beta", "generally available"]),
            ("atlas_mobile", "launch date", ["August 1, 2024", "October 15, 2024"]),
            ("atlas_mobile", "framework", ["React Native", "Flutter"]),
            ("vendor", "contract value", ["$180,000 per year", "$150,000 per year", "$165,000 per year"]),
            ("vendor", "account manager", ["Lena Ortiz", "Sam Whitfield"]),
            ("vendor", "renewal date", ["November 1, 2024", "January 15, 2025"]),
            ("bob", "approval limit", ["$25,000", "$50,000"]),
            ("company", "headcount", ["85 employees", "120 employees", "110 employees"]),
            ("company", "fiscal year start", ["February 1"]),
        ],
        "topics": [
            "sprint planning", "a hiring loop", "an incident postmortem", "quarterly goals",
            "a design review", "a 1:1 agenda", "team morale", "a budget request",
            "a migration plan", "a customer escalation", "interview questions", "a roadmap update",
        ],
    },
}

SYSTEM = (
    "You write realistic chat transcripts between a user and an AI assistant. "
    "The user states the given facts naturally, as part of the conversation topic. "
    "Return only JSON matching the schema."
)


def build_script(world: dict, sessions: int, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Session plans with their facts, and the dated fact events in order."""
    days = sorted(rng.sample(range(DAYS), sessions))
    plans = [{"day": day, "facts": []} for day in days]
    events = []
    for track_id, (person, label, values) in enumerate(world["tracks"]):
        values = [value for value in values for _ in range(rng.randint(1, 3))]
        slots = sorted(rng.sample(range(sessions), len(values)))
        for index, (slot, value) in enumerate(zip(slots, values)):
            mention = rng.choice(world["people"][person][0])
            kind = "first" if index == 0 else ("repeat" if value == values[index - 1] else "change")
            fact = {"track": track_id, "person": person, "label": label, "value": value,
                    "mention": mention, "kind": kind, "session": slot}
            plans[slot]["facts"].append(fact)
            events.append(fact)
    events.sort(key=lambda event: event["session"])
    introduced = set()
    for event in events:
        if event["person"] not in introduced:
            event["mention"] = world["people"][event["person"]][0][0]
            introduced.add(event["person"])
    return plans, events


def fact_line(fact: dict, previous: str | None) -> str:
    who = fact["mention"]
    if fact["person"] == "me":
        subject = "the user's own"
    else:
        subject = f"{who}'s"
    line = f'- {subject} {fact["label"]} is "{fact["value"]}"'
    if fact["kind"] == "change" and previous:
        line += f' (this changed from "{previous}"; say that it changed)'
    if fact["person"] != "me":
        line += f'. Refer to this person or thing as "{who}" in this session.'
    return line


def session_prompt(world: dict, plan: dict, date: dt.datetime, topic: str, previous: dict) -> str:
    facts = [fact_line(fact, previous.get(fact["track"])) for fact in plan["facts"]]
    return "\n".join([
        world["persona"],
        f"Date: {date:%Y-%m-%d}. Conversation topic: {topic}.",
        "Write 8 to 14 turns, starting with the user. Fill the chat with ordinary detail about the topic, so the facts are a small part of it.",
        ("The user must state each of these facts once, in their own words, with the value exactly as given:\n"
         + "\n".join(facts)) if facts else "The user states no personal facts in this session.",
        "Do not state any other fact about these people or things. The assistant never invents facts about the user.",
    ])


SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["turns"],
    "properties": {"turns": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["role", "content"],
        "properties": {"role": {"type": "string", "enum": ["user", "assistant"]}, "content": {"type": "string"}},
    }}},
}


def write_session(prompt: str, plan: dict) -> list[dict]:
    payload = {
        "model": MODEL,
        "reasoning": {"effort": "low"},
        "input": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "text": {"format": {"type": "json_schema", "name": "session", "strict": True, "schema": SCHEMA}},
    }
    for attempt in range(6):
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                raw = json.loads(response.read())
            text = next(part["text"] for item in raw["output"] if item["type"] == "message"
                        for part in item["content"] if part["type"] == "output_text")
            turns = json.loads(text)["turns"]
        except Exception as error:
            print(f"retry {attempt + 1}: {error}", file=sys.stderr)
            time.sleep(2 ** attempt)
            continue
        said = " ".join(turn["content"] for turn in turns if turn["role"] == "user").lower()
        if all(fact["value"].lower() in said for fact in plan["facts"]):
            return turns
        print(f"retry {attempt + 1}: a planted value is missing", file=sys.stderr)
    raise RuntimeError("session generation failed")


def questions_for(world: dict, events: list[dict], sessions: int, rng: random.Random) -> list[dict]:
    """Current and earlier values at three checkpoints, from the script only."""
    questions = []
    for phase in (1, 2, 3):
        cutoff = sessions * phase // 3
        seen: dict[int, list[str]] = {}
        for event in events:
            if event["session"] < cutoff:
                seen.setdefault(event["track"], []).append(event["value"])
        for track, values in sorted(seen.items()):
            person, label, _ = world["tracks"][track]
            reference = world["people"][person][1]
            changed = len(set(values)) > 1
            shares_name = person in ("sister", "sarah_kim", "alex_r", "alex_c", "atlas", "atlas_mobile")
            qtype = ("name_collision" if shares_name else
                     "alias" if person in ("mike", "bob") else
                     "updated_value" if changed else "stable_value")
            questions.append({
                "question": f"What is {reference} {label} now?",
                "answer": values[-1], "question_type": qtype, "phase_asked": phase,
            })
            distinct = [value for index, value in enumerate(values) if index == 0 or value != values[index - 1]]
            if len(distinct) > 1 and rng.random() < 0.5:
                questions.append({
                    "question": f"What was {reference} {label} right before it became {distinct[-1]}?",
                    "answer": distinct[-2], "question_type": "previous_value", "phase_asked": phase,
                })
    for index, question in enumerate(questions):
        question["question_id"] = f"Q{index + 1:03d}"
    return questions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=sorted(WORLDS))
    parser.add_argument("out", type=Path)
    parser.add_argument("--sessions", type=int, default=240)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    world = WORLDS[args.profile]
    rng = random.Random(args.seed)
    plans, events = build_script(world, args.sessions, rng)
    previous: dict[int, str] = {}
    prompts = []
    for index, plan in enumerate(plans):
        date = START + dt.timedelta(days=plan["day"], minutes=rng.randrange(600))
        prompts.append((date, session_prompt(world, plan, date, rng.choice(world["topics"]), previous)))
        for fact in plan["facts"]:
            previous[fact["track"]] = fact["value"]
    cache_dir = args.out.with_suffix(".sessions")
    cache_dir.mkdir(parents=True, exist_ok=True)

    def render(index: int) -> list[dict]:
        cached = cache_dir / f"{index:04d}.json"
        if cached.exists():
            return json.loads(cached.read_text())
        turns = write_session(prompts[index][1], plans[index])
        cached.write_text(json.dumps(turns, ensure_ascii=False))
        return turns

    with ThreadPoolExecutor(8) as pool:
        all_turns = list(pool.map(render, range(len(plans))))
    sessions = [{
        "session_id": f"S{index + 1:04d}", "session_index": index,
        "phase": 1 + index * 3 // len(plans), "simulated_date": f"{date:%Y-%m-%dT%H:%M:%S}",
        "turns": turns,
    } for index, ((date, _), turns) in enumerate(zip(prompts, all_turns))]
    questions = questions_for(world, events, args.sessions, rng)
    args.out.write_text(json.dumps({
        "version": "longuser-1", "profile": args.profile, "seed": args.seed,
        "events": events, "sessions": sessions, "questions": questions,
    }, ensure_ascii=False, indent=1))
    print(f"{args.profile}: {len(sessions)} sessions, {len(events)} fact events, {len(questions)} questions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
