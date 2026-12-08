"""Before-and-after table for the LLM benchmark (Section 6, "before-and-after note").

    python eval/compare_benchmark.py
    python eval/compare_benchmark.py --before eval/results/benchmark_llm_before.json --after eval/results/benchmark_llm.json

Both runs are re-scored with the same (current) numeric checker, so a checker fix never shows up as a model gain.
Writes eval/results/benchmark_before_after.md.

Columns
    correct          live answer that contains every headline value and no unsupported number
    unsupported      numbers in the answer that match no retrieved row and no year in the question
    missing          headline values the rows contain but the answer leaves out
    scope            answer states its scope (a "Scope:" line or the Grand Prix / sprints wording)
    internal leak    answer mentions a template name, a parameter name or a default year bound
    fallback         call failed or the answer was rejected as degenerate, so the direct reading was shown
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from benchmark_llm import score_answer  # noqa: E402

RESULTS = ROOT / "eval" / "results"
SCOPE = re.compile(r"\bscope\b|\bsprints?\b", re.I)
LEAK = re.compile(r"\b(?:driver_stats|constructor_stats|head_to_head|race_result|circuit_info|qualifying\.|pit_stops|"
                  r"season_history|yearFrom|yearTo|driverId|constructorId|circuitId|raceId)\b|\b1950\b")


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["records"] if isinstance(data, dict) else data


def summarize(records):
    groups = {}
    for r in records:
        live = not r.get("error_status")
        m = score_answer(r) if live else {"unsupported_numerical_claims": [], "missing_expected_headline_values": []}
        text = r.get("answer") or ""
        g = groups.setdefault((r["model_key"], r["prompt_style"]), {
            "n": 0, "correct": 0, "unsupported": 0, "missing": 0, "scope": 0, "leak": 0, "fallback": 0,
            "latency": [], "inp": [], "out": []})
        g["n"] += 1
        g["fallback"] += bool(r.get("fallback_status") or r.get("error_status"))
        if live:
            g["unsupported"] += len(m["unsupported_numerical_claims"])
            g["missing"] += len(m["missing_expected_headline_values"])
            g["correct"] += not m["unsupported_numerical_claims"] and not m["missing_expected_headline_values"]
            g["scope"] += bool(SCOPE.search(text))
            g["leak"] += bool(LEAK.search(text))
        for key, field in (("latency", "latency"), ("inp", "input_tokens"), ("out", "output_tokens")):
            if r.get(field) is not None:
                g[key].append(float(r[field]))
    return groups


def row(name, g):
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return (f"| {name} | {g['correct']}/{g['n']} | {g['unsupported']} | {g['missing']} | {g['scope']}/{g['n']} | "
            f"{g['leak']} | {g['fallback']} | {mean(g['latency']):.2f} | {mean(g['inp']):.0f} | {mean(g['out']):.0f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default=RESULTS / "benchmark_llm_before.json")
    ap.add_argument("--after", default=RESULTS / "benchmark_llm.json")
    args = ap.parse_args()
    before, after = summarize(load(args.before)), summarize(load(args.after))
    head = ["| model / style | correct | unsupported | missing | scope stated | internal leak | fallback | "
            "latency s | input tok | output tok |", "|---|---|---|---|---|---|---|---|---|---|"]
    lines = ["# LLM benchmark: before and after", "",
             "Same 10 QA cases, same retrieved rows, 3 models x zero-shot / few-shot. Both runs re-scored with the "
             "same checker.", ""]
    for title, groups in (("Before", before), ("After", after)):
        lines += [f"## {title}", ""] + head + [row(f"{m} {s}", g) for (m, s), g in sorted(groups.items())] + [""]
    lines += ["## Totals", "", "| metric | before | after |", "|---|---|---|"]
    for key, label in (("correct", "correct answers"), ("unsupported", "unsupported numbers"),
                       ("missing", "missing headline values"), ("scope", "answers stating their scope"),
                       ("leak", "answers leaking internal names"), ("fallback", "fallbacks")):
        b, a = sum(g[key] for g in before.values()), sum(g[key] for g in after.values())
        lines.append(f"| {label} | {b} | {a} |")
    text = "\n".join(lines) + "\n"
    print(text)
    out = RESULTS / "benchmark_before_after.md"
    out.write_text(text, encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
