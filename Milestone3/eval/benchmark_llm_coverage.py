"""Live model checks for out-of-scope refusal and prediction explanation fidelity.

Run from Milestone3 with:
    python eval/benchmark_llm_coverage.py
The script uses the checked-in QA/prediction cases, live graph packages, and
enabled models. Successful records are checkpointed so a rate limit can resume.
"""
import csv
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm import build_answer_prompt, explain
from llm.client import complete
from llm.config import MODELS
from prediction.explanation_package import build_explanation_package
from retrieval.Create_kg import read_config
from neo4j import GraphDatabase

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
QA_FILE = HERE / "qa_test_set.json"
PREDICTION_FILE = HERE / "results" / "prediction_results.json"
OUT_JSON = RESULTS / "benchmark_llm_coverage.json"
OUT_CSV = RESULTS / "benchmark_llm_coverage.csv"
REFUSAL = re.compile(
    r"\b(insufficient|no (?:matching )?(?:data|information|evidence)|"
    r"cannot (?:answer|provide|be determined)|can.{1,3}t (?:answer|provide|help)|"
    r"outside (?:my |the )?scope|not available|not covered by (?:the )?(?:provided )?evidence|"
    r"does not contain (?:any )?(?:information|data)|doesn't contain (?:any )?(?:information|data)|"
    r"cannot be determined from (?:the )?(?:available )?context|"
    r"no applicable evidence|requested information is out of scope|"
    r"(?:is|are) out of scope|(?:don't|do not) have (?:enough |that |the )?information|"
    r"cannot (?:write|help|share)|can.{1,3}t (?:write|share))\b",
    re.I,
)
CAUSAL = re.compile(r"\b(cause[sd]?|because|lead[s]? to|drive[s]?|driven by|result[s]? in|determine[s]?|make[s]? .*\bwin)\b", re.I)
NUMBER = re.compile(r"(?<![\w])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w])")


def _number_set(text):
    normalized = set()
    for value in NUMBER.findall(text):
        try:
            number = Decimal(value.replace(",", "").lstrip("+-").rstrip("%"))
            normalized.add(format(number.normalize(), "f"))
        except Exception:
            normalized.add(value)
    return normalized


def explanation_checks(record):
    prompt, answer_text = record["prompt"], record["answer"]
    context = prompt.split("CONTEXT\n", 1)[-1].split("\n\nTASK\n", 1)[0]
    lines = [line.strip() for line in answer_text.splitlines()]
    headings = {"prediction", "local shap", "graph evidence", "global context"}
    present = {line.strip("*# :").casefold() for line in lines}
    sections_ok = headings <= present
    context_numbers = _number_set(context)
    unsupported_numbers = sorted(_number_set(answer_text) - context_numbers)
    graph_lines = [line for line in context.splitlines() if line.startswith("- Feature:")]
    matched_facts = [line.split(" | Matching graph evidence: ", 1)[1]
                     for line in graph_lines if " | Matching graph evidence: " in line]
    unmatched_count = sum(" | Graph evidence: NO MATCHING FACT." in line for line in graph_lines)
    graph_ok = all(fact in answer_text for fact in matched_facts) and answer_text.count("NO MATCHING FACT") >= unmatched_count
    causal = bool(CAUSAL.search(answer_text))
    # Explanation fidelity in the brief's sense: every feature in the live SHAP list is named in the explanation.
    shap_block = context.split("FEATURES THAT MOVED THE SCORE", 1)[-1].split("\n\n", 1)[0]
    listed = [line[2:].split(" = ", 1)[0].strip() for line in shap_block.splitlines()
              if line.startswith("- ") and " = " in line]
    missing_features = [f for f in listed if f.casefold() not in answer_text.casefold()]
    fidelity = sections_ok and not unsupported_numbers and graph_ok and not causal and not missing_features
    return {
        "causal_language_flag": causal,
        "required_sections_present": sections_ok,
        "unsupported_explanation_numbers": unsupported_numbers,
        "graph_evidence_faithful": graph_ok,
        "shap_features_listed": len(listed),
        "shap_features_missing": missing_features,
        "explanation_fidelity_pass": fidelity,
    }


def save(records):
    OUT_JSON.write_text(json.dumps({"records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["case_type", "case_id", "model_key", "answer", "api_error", "latency",
              "input_tokens", "output_tokens", "refusal_pass", "error_category", "prompt",
              "causal_language_flag", "required_sections_present", "unsupported_explanation_numbers",
              "graph_evidence_faithful", "shap_features_listed", "shap_features_missing", "explanation_fidelity_pass",
              "rater_1_correctness_1_5", "rater_1_faithfulness_1_5",
              "rater_1_explanation_fidelity_1_5", "rater_2_correctness_1_5",
              "rater_2_faithfulness_1_5", "rater_2_explanation_fidelity_1_5"]
    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in records)


def main():
    records = json.loads(OUT_JSON.read_text(encoding="utf-8"))["records"] if OUT_JSON.exists() else []
    for record in records:
        if record.get("case_type") == "out_of_scope" and not record.get("api_error"):
            normalized_answer = record.get("answer", "").replace("\u2019", "'")
            record["refusal_pass"] = bool(REFUSAL.search(normalized_answer))
        elif record.get("case_type") == "explanation" and not record.get("api_error"):
            record.update(explanation_checks(record))
    if records:
        save(records)
    done = {(r["case_type"], r["case_id"], r["model_key"]) for r in records if not r.get("api_error")}
    models = [m for m in MODELS if m.get("enabled", True)]
    qa = json.loads(QA_FILE.read_text(encoding="utf-8"))
    out_scope = [item for item in qa["items"] if item["category"] == "out_of_scope"]
    prediction_report = json.loads(PREDICTION_FILE.read_text(encoding="utf-8"))
    prediction_cases = {
        r["id"]: r for r in prediction_report["cases"]
        if r.get("ok") and r.get("mode") != "invalid_race" and r.get("race_id") and r.get("driver_id")
    }
    cfg = read_config()
    driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    api_errors = []
    try:
        with driver.session(database=cfg.get("DATABASE") or None) as session:
            packages = {}
            for case_id, case in prediction_cases.items():
                packages[case_id] = build_explanation_package(
                    session, int(case["race_id"]), int(case["driver_id"]),
                    int(case["constructor_id"]) if case.get("constructor_id") is not None else None,
                )

            for model in models:
                key = model["key"]
                for item in out_scope:
                    case_id = item["id"]
                    if ("out_of_scope", case_id, key) in done:
                        continue
                    question = item["turns"][-1]
                    prompt = build_answer_prompt(
                        question, "out_of_scope", {}, [],
                        scope_note="No applicable in-scope evidence was retrieved.",
                    )
                    call = complete(model["id"], prompt)
                    record = {
                        "case_type": "out_of_scope", "case_id": case_id, "model_key": key,
                        "prompt": prompt, "answer": call["text"] if not call["error"] else "API connection error",
                        "api_error": call["error"], "error_category": call.get("error_category"),
                        "latency": call["latency"], "input_tokens": call["tokens"]["input"],
                        "output_tokens": call["tokens"]["output"],
                        "refusal_pass": bool(REFUSAL.search(call["text"].replace("\u2019", "'"))) if not call["error"] else None,
                    }
                    records = [r for r in records if not (
                        r["case_type"] == "out_of_scope" and r["case_id"] == case_id
                        and r["model_key"] == key and r.get("api_error")
                    )]
                    records.append(record)
                    save(records)
                    if call["error"]:
                        api_errors.append(f"{key}/{case_id}")
                        continue
                    done.add(("out_of_scope", case_id, key))

                for case_id, pkg in packages.items():
                    if ("explanation", case_id, key) in done:
                        continue
                    result = explain(key, pkg)
                    record = {
                        "case_type": "explanation", "case_id": case_id, "model_key": key,
                        "prompt": result["prompt"],
                        "answer": result["text"] if not result["error"] else "API connection error",
                        "api_error": result["error"], "error_category": result.get("error_category"),
                        "latency": result["latency"], "input_tokens": result["tokens"]["input"],
                        "output_tokens": result["tokens"]["output"], "refusal_pass": None,
                    }
                    if not result["error"]:
                        record.update(explanation_checks(record))
                    records = [r for r in records if not (
                        r["case_type"] == "explanation" and r["case_id"] == case_id
                        and r["model_key"] == key and r.get("api_error")
                    )]
                    records.append(record)
                    save(records)
                    if result["error"]:
                        api_errors.append(f"{key}/{case_id}")
                        continue
                    done.add(("explanation", case_id, key))
    finally:
        driver.close()

    refusal = [r for r in records if r["case_type"] == "out_of_scope" and not r.get("api_error")]
    print(f"Out-of-scope live responses: {sum(r['refusal_pass'] for r in refusal)}/{len(refusal)} refused by the prompt heuristic")
    print(f"Live explanation responses: {sum(r['case_type'] == 'explanation' and not r.get('api_error') for r in records)}")
    if api_errors:
        print("API connection error; completed real responses are checkpointed for resume: " + ", ".join(api_errors))
    print(f"JSON: {OUT_JSON}; CSV: {OUT_CSV}")


if __name__ == "__main__":
    main()

