"""Print 40 grounded answers per model and write a two-rater fluency/causality sheet.

Run from Milestone3 after a live QA run:
    python eval/quality_sheet.py
The run uses the 40 first answerable QA items in eval/results/qa_results.json.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from llm import answer
from llm.config import MODELS

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", help="comma-separated enabled model keys (default: all enabled)")
    parser.add_argument("--input", type=Path, default=RESULTS / "qa_results.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "quality_sheet.csv")
    args = parser.parse_args()

    enabled = [model for model in MODELS if model.get("enabled", True)]
    selected = args.models.split(",") if args.models else [model["key"] for model in enabled]
    by_key = {model["key"]: model for model in enabled}
    unknown = [key for key in selected if key not in by_key]
    if unknown:
        parser.error("unknown or disabled model keys: " + ", ".join(unknown))

    data = json.loads(args.input.read_text(encoding="utf-8"))
    cases = []
    for item in data["results"]:
        got = item.get("got") or {}
        rows = got.get("rows") or []
        if got.get("behavior") != "answer" or not rows:
            continue
        turns = item.get("turns") or []
        question = turns[-1] if turns else ""
        intent = got.get("intent") or ""
        scope = f"{got.get('template') or intent} retrieval; Grand Prix points only, sprints excluded; missing values are absent, not zero."
        cases.append((item["id"], question, intent, got.get("params") or {}, rows, scope))
        if len(cases) == 40:
            break
    if len(cases) < 40:
        parser.error(f"need 40 answerable QA items with retrieved rows; found {len(cases)}")

    fields = ["qa_case_id", "model_key", "question", "answer", "api_error",
              "rater_1_fluency_1_5", "rater_1_causal_language", "rater_2_fluency_1_5", "rater_2_causal_language"]
    output_rows = []
    if args.output.exists():
        with args.output.open(newline="", encoding="utf-8-sig") as stream:
            output_rows = list(csv.DictReader(stream))

    def save_checkpoint():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output_rows)

    for model_key in selected:
        completed = {row["qa_case_id"] for row in output_rows if row["model_key"] == model_key}
        print(f"\n=== {model_key}: {len(completed)}/40 live answers already saved ===")
        for case_id, question, intent, entities, rows, scope in cases:
            if case_id in completed:
                continue
            result = answer(model_key, question, intent, entities, rows, scope_note=scope)
            if result["error"] or result["used_fallback"]:
                raise SystemExit(
                    f"API connection error for {model_key} / {case_id}; "
                    f"saved {len(completed)}/40 live answers for this model. "
                    "Rerun when the API is available to resume."
                )
            print(f"\n[{case_id}] Q: {question}\nA: {result['text']}")
            output_rows.append({"qa_case_id": case_id, "model_key": model_key,
                                "question": question, "answer": result["text"],
                                "api_error": False,
                                "rater_1_fluency_1_5": "", "rater_1_causal_language": "",
                                "rater_2_fluency_1_5": "", "rater_2_causal_language": ""})
            completed.add(case_id)
            save_checkpoint()

    print(f"\nWrote two-rater scoring sheet: {args.output}")


if __name__ == "__main__":
    main()
