"""Check the judge against YOUR OWN grades. Do this once after your first full run.

1. python check_judge.py        -> writes human_labels.csv from the latest full run
2. Open human_labels.csv, fill the human_correct column with yes / no (read each answer yourself)
3. python check_judge.py        -> prints how often the judge agrees with you
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
LABELS = HERE / "human_labels.csv"


def latest_full_run() -> dict:
    for path in sorted((HERE / "results").glob("*.json"), reverse=True):
        run = json.loads(path.read_text(encoding="utf-8"))
        if not run["retrieval_only"]:
            print(f"Using {path.name}")
            return run
    raise SystemExit("No full run found. Run: python evals.py --label baseline")


def main() -> None:
    run = latest_full_run()
    rows = [r for r in run["rows"] if "error" not in r]

    if not LABELS.exists():
        with LABELS.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "question", "answer", "judge_correct", "human_correct"])
            for r in rows:
                writer.writerow([r["id"], r["question"], r["answer"], "yes" if r["correct"] else "no", ""])
        print(f"Wrote {LABELS.name}. Fill the human_correct column (yes/no), then run this again.")
        return

    with LABELS.open(encoding="utf-8") as f:
        labels = [row for row in csv.DictReader(f) if row["human_correct"].strip()]
    if not labels:
        raise SystemExit(f"{LABELS.name} has no human_correct values yet.")

    agree = [row for row in labels if row["judge_correct"] == row["human_correct"].strip().lower()]
    print(f"Judge agrees with you on {len(agree)}/{len(labels)} answers ({100 * len(agree) / len(labels):.0f}%).")
    for row in labels:
        if row not in agree:
            print(f"  DISAGREE {row['id']}: judge={row['judge_correct']} you={row['human_correct']} - {row['question']}")
    print("Aim for 90%+. If lower, read the disagreements and make JUDGE_SYSTEM in evals.py clearer.")


if __name__ == "__main__":
    main()
