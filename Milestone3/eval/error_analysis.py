"""Task F: group the QA failures by stage and show one example of each.

    python eval/run_testsets.py --qa-only [--llm mymodule:answer_fn]     # writes eval/results/qa_results.json
    python eval/error_analysis.py [path/to/qa_results.json]              # prints + writes eval/results/error_analysis.md

Stages come from run_testsets.py (first failing stage wins). rows_misread and hallucination are only produced
when run_testsets.py is given --llm; without it those two sections stay empty.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "qa_results.json"
OUT = SRC.with_name(SRC.stem.replace("qa_results", "error_analysis") + ".md")   # qa_results_drop.json -> error_analysis_drop.md

STAGES = [
    ("intent", "wrong label, or refused / 'rephrase' when it should answer"),
    ("entity", "wrong or missing ids / years, or answered where it should ask (or the reverse)"),
    ("query", "wrong template, wrong rows, or a database error"),
    ("rows_misread", "answer leaves out the headline value the rows contain (needs --llm)"),
    ("hallucination", "a number in the answer is not in the rows or question, or no-data message missing (needs --llm)"),
    ("pipeline_error", "the pipeline raised an exception (a bug)"),
    ("invalid_item", "the test item disagrees with the graph: fix the item"),
]


def short(rec):
    g, e = rec.get("got") or {}, rec["expected"]
    gold = (rec.get("gold") or {}).get("template")
    lines = [f"- **{rec['id']}** ({rec['category']}): {' → '.join(repr(t) for t in rec['turns'])}",
             f"  - expected: behavior={e['behavior']}, intent={e.get('intent')}" + (f", gold template={gold}" if gold else ""),
             f"  - got: label={g.get('label')}, intent={g.get('intent')}, behavior={g.get('behavior')}, template={g.get('template')}",
             f"  - why it failed: {rec.get('detail')}"]
    if rec.get("probe"):
        lines.append(f"  - probe note: {rec['probe']}")
    return "\n".join(lines)


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    res = data["results"]
    failed = [r for r in res if not r["passed"]]
    by = defaultdict(list)
    for r in failed:
        by[r["stage"]].append(r)

    out = [f"# Task F: error analysis\n", f"Run at {data.get('run_at')} · follow-up message mode: {data.get('followup_message')}\n",
           f"**{len(res) - len(failed)}/{len(res)} QA items passed, {len(failed)} failed.**\n",
           "| stage | failures | meaning |", "|---|---|---|"]
    for s, meaning in STAGES:
        out.append(f"| {s} | {len(by[s])} | {meaning} |")
    cats = Counter(r["category"] for r in failed)
    out.append("\nFailures by category: " + (", ".join(f"{c} {n}" for c, n in sorted(cats.items())) or "none") + "\n")

    for s, meaning in STAGES:
        rows = by[s]
        out.append(f"## {s} ({len(rows)})\n")
        if not rows:
            out.append("No failures at this stage." + (" (Run with `--llm` to enable it.)\n" if s in ("rows_misread", "hallucination") else "\n"))
            continue
        out.append("Example:\n\n" + short(rows[0]) + "\n")
        if len(rows) > 1:
            out.append("Others: " + ", ".join(r["id"] for r in rows[1:]) + "\n")
    text = "\n".join(out)
    print(text)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
