"""Summarise the two-rater quality sheet (Section 6, qualitative sheet).

    python eval/summarize_ratings.py                       # reads eval/results/quality_sheet.csv
    python eval/summarize_ratings.py --check               # only report empty or invalid cells

Each rater fills only their own two columns:
    rater_N_fluency_1_5       1 to 5 (rubric in eval/results/rating_rubric.md)
    rater_N_causal_language   yes / no

Prints the per-model table for the report and writes eval/results/quality_summary.md.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
YES, NO = {"yes", "y", "1", "true"}, {"no", "n", "0", "false"}
LABEL = {"gpt_oss_20b": "gpt-oss-20b", "gpt_oss_120b": "gpt-oss-120b", "qwen3_8_27b": "Qwen 27B"}


def parse(row):
    """Return (fluency1, fluency2, causal1, causal2) or a list of problems."""
    problems, out = [], []
    for rater in (1, 2):
        raw = (row.get(f"rater_{rater}_fluency_1_5") or "").strip()
        try:
            value = float(raw)
            if not 1 <= value <= 5:
                raise ValueError
            out.append(value)
        except ValueError:
            problems.append(f"rater {rater} fluency {raw!r}")
    for rater in (1, 2):
        raw = (row.get(f"rater_{rater}_causal_language") or "").strip().casefold()
        if raw in YES:
            out.append(True)
        elif raw in NO:
            out.append(False)
        else:
            problems.append(f"rater {rater} causal {raw!r}")
    return problems or out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=RESULTS / "quality_sheet.csv")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    with args.input.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    scored, bad = defaultdict(list), []
    for row in rows:
        result = parse(row)
        if result and isinstance(result[0], str):
            bad.append(f"{row['qa_case_id']} {row['model_key']}: " + ", ".join(result))
        else:
            scored[row["model_key"]].append(result)
    print(f"{len(rows)} answers, {len(rows) - len(bad)} fully scored, {len(bad)} still empty or invalid")
    for line in bad[:15]:
        print("  " + line)
    if len(bad) > 15:
        print(f"  ... and {len(bad) - 15} more")
    if args.check or bad:
        sys.exit(1 if bad else 0)

    mean = lambda xs: sum(xs) / len(xs)
    lines = ["| Model | Rater 1 mean fluency | Rater 2 mean fluency | Both raters | Answers flagged for causal language |",
             "| --- | --- | --- | --- | --- |"]
    all_pairs = []
    for key in sorted(scored, key=lambda k: list(LABEL).index(k) if k in LABEL else 99):
        s = scored[key]
        f1, f2 = [x[0] for x in s], [x[1] for x in s]
        flagged = sum(x[2] or x[3] for x in s)
        all_pairs += list(zip(f1, f2))
        lines.append(f"| {LABEL.get(key, key)} | {mean(f1):.2f} | {mean(f2):.2f} | {mean(f1 + f2):.2f} | "
                     f"{flagged} of {len(s)} |")
    exact = sum(a == b for a, b in all_pairs) / len(all_pairs)
    within = sum(abs(a - b) <= 1 for a, b in all_pairs) / len(all_pairs)
    causal_agree = sum((x[2] == x[3]) for s in scored.values() for x in s) / len(all_pairs)
    lines += ["", f"Rater agreement on fluency: {exact:.0%} identical, {within:.0%} within one point. "
                  f"Agreement on the causal flag: {causal_agree:.0%}. "
                  "An answer counts as flagged when either rater flagged it."]
    text = "\n".join(lines)
    print("\n" + text)
    out = RESULTS / "quality_summary.md"
    out.write_text("# Qualitative sheet: summary\n\n" + text + "\n", encoding="utf-8")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
