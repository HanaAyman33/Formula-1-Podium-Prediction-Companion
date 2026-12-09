"""Score the quality sheet in the terminal, one answer at a time.

    python eval/rate.py --rater 1
    python eval/rate.py --rater 2

Shows each question and answer (the model name and the other rater's scores are hidden), asks for
fluency 1-5 and causal language y/n, and saves to eval/results/quality_sheet.csv after every answer.
Stop any time with q (or Ctrl+C) and run the same command again to continue where you left off.
Rubric: eval/results/rating_rubric.md
"""
import argparse
import csv
import random
import sys
from pathlib import Path

SHEET = Path(__file__).resolve().parent / "results" / "quality_sheet.csv"
RUBRIC = ("  5 reads like a knowledgeable fan wrote it   4 clear, slightly stiff   3 understandable but clumsy\n"
          "  2 hard to follow / shows internal names     1 broken: loops, garbled names, cut off")


def save(rows, fields):
    tmp = SHEET.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(SHEET)


def ask(prompt, valid):
    while True:
        value = input(prompt).strip().casefold()
        if value == "q":
            raise KeyboardInterrupt
        if value in valid:
            return value
        print("    please type one of: " + ", ".join(sorted(valid)) + "  (q to stop)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rater", type=int, choices=(1, 2), required=True)
    args = ap.parse_args()
    flu, cau = f"rater_{args.rater}_fluency_1_5", f"rater_{args.rater}_causal_language"
    with SHEET.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    todo = [i for i, r in enumerate(rows) if not (r.get(flu) or "").strip() or not (r.get(cau) or "").strip()]
    random.Random(args.rater).shuffle(todo)          # mixed order, so the three models are not rated in blocks
    print(f"Rater {args.rater}: {len(rows) - len(todo)}/{len(rows)} done, {len(todo)} to go. Type q to stop.\n{RUBRIC}")
    try:
        for n, i in enumerate(todo, 1):
            r = rows[i]
            print("\n" + "=" * 78 + f"\n[{len(rows) - len(todo) + n}/{len(rows)}]  Q: {r['question']}\n" + "-" * 78)
            print(r["answer"])
            print("-" * 78)
            r[flu] = ask("Fluency 1-5: ", {"1", "2", "3", "4", "5"})
            r[cau] = "yes" if ask("Causal language? y/n: ", {"y", "n", "yes", "no"}) in {"y", "yes"} else "no"
            save(rows, fields)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped; everything scored so far is saved. Run the same command to continue.")
        sys.exit(0)
    print(f"\nRater {args.rater} finished all {len(rows)} answers. Saved to {SHEET}")


if __name__ == "__main__":
    main()
