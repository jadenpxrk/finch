#!/usr/bin/env python3
"""PersonaMem-v2 (32k, text) on the MEME bench pipeline, scored the way Memorilla scores it.

usage: personamem.py convert PERSONAS DATASET.json CACHE.jsonl   first PERSONAS test users as MEME episodes
       personamem.py reader [closed]                              bench reader command: Qwen3-8B on Ollama
       personamem.py baseline DATASET.json OUT.jsonl              closed-book answers without the bench
       personamem.py replay RUN_DIR OUT.jsonl                     answer a bench run's saved contexts again
       personamem.py score DATASET.json OUTPUTS.jsonl             short-answer accuracy

The reader asks for a short answer and removes ids and bookkeeping fields from the packed context.
A history has no session breaks or times, so every SESSION_MESSAGES messages form one session, one day apart.
score embeds the answer and the four choices with Qwen3-Embedding-4B; the answer is correct when the
nearest choice is the correct one.
"""
import ast, collections, concurrent.futures, csv, datetime, json, math, os, sys, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("FINCH_BENCH_DATA_DIR", ROOT / "target/keep/bench-data")) / "PersonaMem-v2"
HF = "https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/main/"
SUFFIX = " Please recall my related preferences from our conversation history to give personalized responses."
SESSION_MESSAGES = 10
READER, EMBEDDER = "qwen3:8b-q8_0", "qwen3-embedding:4b"
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
KEEP = ("slot", "value", "current_value", "members", "valid_from", "source_actor", "operation", "target_slot")


def fnv1a(text: str) -> str:
    value = 0xCBF29CE484222325
    for byte in text.encode():
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def post(url: str, body: dict, headers: dict | None = None) -> dict:
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.load(response)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == 5:
                raise
            time.sleep(10 * (attempt + 1))


def history(link: str) -> list[dict]:
    path = DATA / "chat_history_32k" / Path(link).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HF + link, path)
    return json.load(open(path))["chat_history"]


def convert(personas: int, dataset: str, cache: str) -> int:
    csv.field_size_limit(10**9)
    by_persona = collections.defaultdict(list)
    for row in csv.DictReader(open(DATA / "benchmark.csv")):
        by_persona[row["persona_id"]].append(row)
    start = datetime.datetime(2025, 1, 1, 9, 0)
    stamp = lambda days: (start + datetime.timedelta(days=days)).strftime("%Y/%m/%d (%a) %H:%M")
    episodes = []
    for persona_id, rows in list(by_persona.items())[:personas]:
        messages = history(rows[0]["chat_history_32k_link"])
        sessions = [{"session_id": f"s{i // SESSION_MESSAGES}", "conversation": messages[i:i + SESSION_MESSAGES],
                     "timestamp": stamp(i // SESSION_MESSAGES)} for i in range(0, len(messages), SESSION_MESSAGES)]
        questions = [{"task_type": row["pref_type"], "question": ast.literal_eval(row["user_query"])["content"] + SUFFIX,
                      "expected_answer": row["correct_answer"], "incorrect_answers": json.loads(row["incorrect_answers"])}
                     for row in rows]
        episodes.append({"episode_id": f"persona{persona_id}", "sessions": sessions,
                         "after_questions": {"timestamp": stamp(len(sessions)), "position_after_session": len(sessions) - 1,
                                             "questions": questions}})
    json.dump(episodes, open(dataset, "w"), ensure_ascii=False)
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        env_path = Path(os.environ.get("FINCH_ENV_FILE", ROOT / ".env"))
        if env_path.exists():
            key = next(
                (l.split("=", 1)[1].strip() for l in open(env_path) if l.startswith("OPENAI_API_KEY=")),
                "",
            )
    if not key:
        raise SystemExit("OPENAI_API_KEY not found in environment or FINCH_ENV_FILE/.env")
    texts = sorted({t["content"] for e in episodes for s in e["sessions"] for t in s["conversation"] if t["content"].strip()}
                   | {q["question"] for e in episodes for q in e["after_questions"]["questions"]})
    with open(cache, "w") as out:
        for i in range(0, len(texts), 128):
            batch = texts[i:i + 128]
            data = post("https://api.openai.com/v1/embeddings", {"model": "text-embedding-3-small", "input": batch, "dimensions": 1536},
                        {"Authorization": f"Bearer {key}"})["data"]
            for text, row in zip(batch, data):
                out.write(json.dumps({"text_hash": fnv1a(text), "model": "text-embedding-3-small", "vector": row["embedding"]}) + "\n")
    print(f"{len(episodes)} personas, {sum(len(e['after_questions']['questions']) for e in episodes)} questions, {len(texts)} texts embedded")
    return 0


def clean(context: str) -> str:
    lines = []
    for line in context.splitlines():
        key, sep, value = line.partition(": ")
        if line.startswith("### "):
            line = " ".join(line.split()[:2])
        elif sep and key.isidentifier() and (key not in KEEP or value.strip() in ("", "[]", "null")):
            continue
        lines.append(line)
    return "\n".join(lines)


def answer(question: str, context: str | None) -> str:
    system = "You are a helpful assistant."
    if context is not None:
        system += f" This is what you remember about the user from earlier conversations:\n\n{clean(context)}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question + "\n\nAnswer in two or three sentences, with no list."}]
    response = post(f"{OLLAMA}/api/chat", {"model": READER, "messages": messages, "stream": False, "think": False,
                                           "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 160}})
    return response["message"]["content"].strip()


def reader(closed: bool) -> int:
    request = json.load(sys.stdin)
    text = answer(request.get("question", ""), None if closed else request.get("context", ""))
    print(json.dumps({"evidence_notes": [], "answer": text, "citations": [], "confidence": "medium"}, ensure_ascii=False))
    return 0


def cases(dataset: str):
    for episode in json.load(open(dataset)):
        for i, q in enumerate(episode["after_questions"]["questions"]):
            yield f"{Path(dataset).name}:episode_{episode['episode_id']}:after_questions:{i}", q


def baseline(dataset: str, out: str) -> int:
    todo = list(cases(dataset))
    with open(out, "w") as f, concurrent.futures.ThreadPoolExecutor(4) as pool:
        for (case_id, _), text in zip(todo, pool.map(lambda c: answer(c[1]["question"], None), todo)):
            f.write(json.dumps({"case_id": case_id, "answer": text}, ensure_ascii=False) + "\n")
    return 0


def replay(run: str, out: str) -> int:
    case_ids = {r["cache_key"]: r["case_id"] for r in map(json.loads, open(Path(run) / "answers/reader_outputs.jsonl"))}
    with open(out, "w") as f:
        for r in map(json.loads, open(Path(run) / "answers/reader_requests.jsonl")):
            text = answer(r["request"]["question"], r["request"]["context"])
            f.write(json.dumps({"case_id": case_ids[r["cache_key"]], "answer": text}, ensure_ascii=False) + "\n")
    return 0


def embed(texts: list[str]) -> list[list[float]]:
    return post(f"{OLLAMA}/api/embed", {"model": EMBEDDER, "input": texts})["embeddings"]


def score(dataset: str, outputs: str) -> int:
    answers = {r["case_id"]: r.get("answer", "") for r in map(json.loads, open(outputs))}
    cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))
    hits, total = collections.Counter(), collections.Counter()
    for case_id, q in cases(dataset):
        if case_id not in answers:
            continue
        vectors = embed([answers[case_id] or " ", q["expected_answer"], *q["incorrect_answers"]])
        sims = [cos(vectors[0], v) for v in vectors[1:]]
        for group in ("all", q["task_type"]):
            total[group] += 1
            hits[group] += sims.index(max(sims)) == 0
    for group in sorted(total, key=lambda g: (g != "all", g)):
        print(f"{group:32s} {hits[group]:5d}/{total[group]:<5d} {100 * hits[group] / total[group]:6.2f}")
    return 0


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "convert":
        sys.exit(convert(int(args[0]), args[1], args[2]))
    if cmd == "reader":
        sys.exit(reader(args[:1] == ["closed"]))
    if cmd == "baseline":
        sys.exit(baseline(*args))
    if cmd == "replay":
        sys.exit(replay(*args))
    sys.exit(score(*args))
