
import json
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, "retrieval")
sys.path.insert(0, "prediction")

from neo4j import GraphDatabase
from Create_kg import read_config
from explanation_package import build_explanation_package
from predict import prerace_features
from llm import explain


cases = json.load(
    open("eval/results/prediction_results.json", encoding="utf-8")
)["cases"]

defs = {
    x["id"]: x
    for x in json.load(
        open("eval/prediction_cases.json", encoding="utf-8")
    )["cases"]
}

cfg = read_config()

db = GraphDatabase.driver(
    cfg["URI"],
    auth=(cfg["USERNAME"], cfg["PASSWORD"])
)

try:
    with db.session(database=cfg.get("DATABASE") or None) as session:
        for c in cases:
            if c.get("probability") is None or c.get("race_id") is None:
                continue

            d = defs[c["id"]]
            features = None

            if d["mode"] == "what_if":
                w = d["what_if"]

                features = prerace_features(
                    c["race_id"],
                    c["driver_id"],
                    c["constructor_id"],
                    w["grid"],
                    w.get("quali_pos")
                )

            pkg = build_explanation_package(
                session,
                c["race_id"],
                c["driver_id"],
                c["constructor_id"],
                features=features
            )

            print(
                c["id"],
                pkg["prediction"]["class"],
                round(pkg["prediction"]["probability"], 3),
                pkg["checks"]
            )

            if c["id"] in ("PR-04", "PR-07"):
                print("\n" + "=" * 60)
                print("LIVE LLM EXPLANATION:", c["id"])
                print("=" * 60)

                result = explain("gpt_oss_20b", pkg)

                print("ERROR:", result["error"])
                print("FALLBACK:", result["used_fallback"])
                print("MODEL:", result["model"])
                print("LATENCY:", result["latency"])
                print("TOKENS:", result["tokens"])

                # New diagnostics from the updated llm/client.py
                print("FINISH REASON:", result.get("finish_reason"))
                print(
                    "RAW CONTENT LENGTH:",
                    result.get("raw_content_length")
                )
                print(
                    "VISIBLE CONTENT LENGTH:",
                    result.get("visible_content_length")
                )

                print(
                    "ACTUAL_FINISH FIELD IN PROMPT:",
                    "actual_finish" in result["prompt"]
                )

                print("\n--- LLM ANSWER ---")
                print(result["text"])

finally:
    db.close()
