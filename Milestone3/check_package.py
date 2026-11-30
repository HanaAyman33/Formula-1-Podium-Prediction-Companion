import json, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "retrieval")
sys.path.insert(0, "prediction")
from neo4j import GraphDatabase
from Create_kg import read_config
from explanation_package import build_explanation_package
from predict import prerace_features

cases = json.load(open("eval/results/prediction_results.json"))["cases"]
defs = {x["id"]: x for x in json.load(open("eval/prediction_cases.json"))["cases"]}
cfg = read_config()
db = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
with db.session(database=cfg.get("DATABASE") or None) as session:
    for c in cases:
        if c.get("probability") is None or c.get("race_id") is None:
            continue
        d = defs[c["id"]]
        features = None
        if d["mode"] == "what_if":
            w = d["what_if"]
            features = prerace_features(c["race_id"], c["driver_id"], c["constructor_id"], w["grid"], w.get("quali_pos"))
        pkg = build_explanation_package(session, c["race_id"], c["driver_id"], c["constructor_id"], features=features)
        print(c["id"], pkg["prediction"]["class"], round(pkg["prediction"]["probability"], 3), pkg["checks"])
        if c["id"] in ("PR-04", "PR-07"):
            print(pkg["prompt_block"])
db.close()