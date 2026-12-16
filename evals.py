"""Run the RAG eval.

    python evals.py --retrieval-only          # free: scores retrieval only, no LLM calls
    python evals.py --label baseline          # full run: retrieval + answers + judge
    python evals.py --label top_k_5 --k 5     # an experiment; compared to the previous run
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from rag import TOP_K, generate, load_chunks, retrieve

HERE = Path(__file__).parent
GOLDEN = HERE / "golden_set.jsonl"
RESULTS_DIR = HERE / "results"

JUDGE_SYSTEM = """You grade answers from a customer-support bot. Be strict and consistent.

You get: the question, a reference answer written by a human, the context the bot was given,
and the bot's answer.

Decide two things:

correct:
- true if the bot's answer means the same as the reference answer. Wording can differ.
- If the question has several parts, every part must be answered correctly.
- Numbers must match the reference (rounding to the cent is fine: 224.4 = 224.40).
- If the reference is "I don't know", the bot is correct ONLY if it says it doesn't know
  (or that the information isn't available). Any invented answer is incorrect.
- Extra correct details are fine. Extra wrong details make it incorrect.

grounded:
- true if every fact in the bot's answer can be found in the context.
- "I don't know" is always grounded.
- Simple arithmetic on facts from the context counts as grounded.

Write a one-sentence reason first, then the two verdicts."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "correct": {"type": "boolean"},
        "grounded": {"type": "boolean"},
    },
    "required": ["reason", "correct", "grounded"],
    "additionalProperties": False,
}


# ---------- 1. Load and check the golden set ----------


def load_golden() -> list[dict]:
    cases = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = load_chunks()
    problems = []
    for case in cases:
        for ev in case["evidence"]:
            if not any(_matches(chunk, ev) for chunk in chunks):
                problems.append(f"{case['id']}: no chunk in {ev['doc']} contains {ev['contains']!r}")
    if problems:
        # A label that points at nothing would silently score as a retrieval miss.
        raise SystemExit("Golden set is out of date with docs/:\n  " + "\n  ".join(problems))
    return cases


def _matches(chunk: dict, evidence: dict) -> bool:
    return chunk["doc"] == evidence["doc"] and evidence["contains"].lower() in chunk["text"].lower()


# ---------- 2. Score retrieval (no LLM needed) ----------


def score_retrieval(case: dict, chunks: list[dict]) -> dict:
    if not case["evidence"]:  # unanswerable: nothing to find
        return {"hit": None, "recall": None, "rr": None}
    ranks = []
    for ev in case["evidence"]:
        rank = next((i + 1 for i, c in enumerate(chunks) if _matches(c, ev)), None)
        ranks.append(rank)
    found = [r for r in ranks if r is not None]
    return {
        "hit": bool(found),  # at least one needed chunk came back
        "recall": len(found) / len(ranks),  # share of needed chunks that came back
        "rr": 1 / min(found) if found else 0.0,  # 1 if the first needed chunk is rank 1, 0.5 if rank 2...
    }


# ---------- 3. Score the answer ----------


def keyword_check(answer: str, must_include: list[str]) -> bool:
    """Free, exact check. Each item may list alternatives with '|', e.g. '3|three'."""
    text = answer.lower()
    return all(any(alt.lower() in text for alt in item.split("|")) for item in must_include)


def judge(case: dict, chunks: list[dict], answer: str) -> dict:
    from llm import ask_json

    context = "\n\n".join(c["text"] for c in chunks)
    prompt = (
        f"Question: {case['question']}\n\n"
        f"Reference answer: {case['reference_answer']}\n\n"
        f"Context given to the bot:\n{context}\n\n"
        f"Bot's answer: {answer}"
    )
    return ask_json(JUDGE_SYSTEM, prompt, JUDGE_SCHEMA)


# ---------- 4. Run everything ----------


def run(k: int, retrieval_only: bool) -> list[dict]:
    rows = []
    for case in load_golden():
        chunks = retrieve(case["question"], k)
        row = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "retrieved": [c["id"] for c in chunks],
            **score_retrieval(case, chunks),
        }
        if not retrieval_only:
            try:
                answer = generate(case["question"], chunks)
                verdict = judge(case, chunks, answer)
                row.update(
                    answer=answer,
                    keywords_ok=keyword_check(answer, case["must_include"]),
                    correct=verdict["correct"],
                    grounded=verdict["grounded"],
                    reason=verdict["reason"],
                )
                row["passed"] = row["keywords_ok"] and row["correct"] and row["grounded"]
            except Exception as err:  # a broken API call is not a wrong answer: keep them apart
                row.update(error=f"{type(err).__name__}: {err}", passed=False)
        rows.append(row)
        print(f"  {row['id']} done", flush=True)
    return rows


# ---------- 5. Report ----------


def _avg(values: list) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "  -  "
    return f"{100 * sum(values) / len(values):4.0f}%"


def summarize(rows: list[dict], retrieval_only: bool) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[r["category"]].append(r)
    groups["ALL"] = rows

    cols = ["hit", "recall", "rr"] if retrieval_only else ["hit", "recall", "rr", "keywords_ok", "correct", "grounded", "passed"]
    names = {"hit": "hit@k", "recall": "recall@k", "rr": "MRR", "keywords_ok": "keywords",
             "correct": "correct", "grounded": "grounded", "passed": "PASS"}
    print("\n" + "category".ljust(14) + " n " + "".join(names[c].rjust(10) for c in cols))
    summary = {}
    for name, group in groups.items():
        cells = {c: _avg([r.get(c) for r in group]) for c in cols}
        summary[name] = cells
        print(name.ljust(14) + str(len(group)).rjust(2) + " " + "".join(cells[c].rjust(10) for c in cols))

    errors = [r for r in rows if "error" in r]
    if errors:
        print(f"\n{len(errors)} case(s) hit an API error (counted as fails):")
        for r in errors:
            print(f"  {r['id']}: {r['error']}")

    failures = [r for r in rows if r.get("passed") is False and "error" not in r]
    if failures:
        print("\nFAILED CASES (read these, they tell you what to fix):")
        for r in failures:
            print(f"\n  {r['id']} [{r['category']}] {r['question']}")
            print(f"    retrieved: {r['retrieved']}  recall={r['recall']}")
            print(f"    answer:    {r['answer']}")
            print(f"    judge:     correct={r['correct']} grounded={r['grounded']} - {r['reason']}")
            if not r["keywords_ok"]:
                print("    keywords:  a required word/number is missing")

    misses = [r for r in rows if r["recall"] is not None and r["recall"] < 1]
    if misses:
        print("\nRETRIEVAL MISSES (needed chunk not in top k):")
        for r in misses:
            print(f"  {r['id']} recall={r['recall']:.2f} got {r['retrieved']}  - {r['question']}")

    print(f"\nNote: with {len(rows)} cases, one case = {100 / len(rows):.0f} points. Small moves can be noise.")
    return summary


def compare(current: dict, previous_file: Path) -> None:
    prev = json.loads(previous_file.read_text(encoding="utf-8"))
    print(f"\nCOMPARED WITH {previous_file.name}:")
    for metric, value in current["summary"]["ALL"].items():
        before = prev["summary"]["ALL"].get(metric, "  -  ")
        print(f"  {metric:12} {before.strip():>5} -> {value.strip():>5}")
    before = {r["id"]: r for r in prev["rows"]}
    for r in current["rows"]:
        old = before.get(r["id"])
        if old and "passed" in r and "passed" in old and old["passed"] != r["passed"]:
            change = "FIXED " if r["passed"] else "BROKEN"
            print(f"  {change} {r['id']} {r['question']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=TOP_K, help="chunks to retrieve")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM (free)")
    parser.add_argument("--label", default="run", help="name for this run, e.g. baseline")
    args = parser.parse_args()

    print(f"Running {args.label} (k={args.k}, retrieval_only={args.retrieval_only})")
    rows = run(args.k, args.retrieval_only)
    summary = summarize(rows, args.retrieval_only)

    RESULTS_DIR.mkdir(exist_ok=True)
    previous = sorted(RESULTS_DIR.glob("*.json"))
    out = RESULTS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.label}.json"
    result = {"label": args.label, "k": args.k, "retrieval_only": args.retrieval_only, "summary": summary, "rows": rows}
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved {out.relative_to(HERE)}")
    if previous:
        compare(result, previous[-1])


if __name__ == "__main__":
    main()
