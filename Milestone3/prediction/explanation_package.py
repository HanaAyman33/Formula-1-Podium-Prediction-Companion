"""One package for Member 3: the prediction, its SHAP contributions, the pre-race graph facts and the global context.

    from prediction.explanation_package import build_explanation_package, merge_package
    pkg = build_explanation_package(session, race_id=1073, driver_id=830)            # stored entry (past race, demo, tests)
    pkg = build_explanation_package(session, 1073, 830, features=row, constructor_id=9)   # form / chat path (row from prerace_features)

    pkg["prompt_block"]   # everything the explanation LLM may use, as text. Contains NO result of the race.
    pkg["display"]        # for the prediction view only (actual finish). Never goes into the prompt.
    pkg["contributions"]  # top up / down features, each linked to the graph sentence that states the same quantity
    pkg["checks"]         # consistency checks the app can show or log

merge_package(prediction, facts) is the same merge without a Neo4j session (used by the tests).

Rules kept: nothing is refitted, nothing is written to the graph, every graph fact is strictly before the race date,
the model score is not a calibrated probability, and the LLM is told to describe the model, never to claim causes.
"""
import sys
from pathlib import Path
import pandas as pd
try:
    from . import predict as P
    from . import global_importance as G
except ImportError:                                   # run as a plain script
    import predict as P
    import global_importance as G

_RETRIEVAL = Path(__file__).resolve().parent.parent / "retrieval"
if str(_RETRIEVAL) not in sys.path:                   # prerace_facts and cypher_templates import each other by plain name
    sys.path.insert(0, str(_RETRIEVAL))
import prerace_facts as PF                            # noqa: E402

DRIVER_FORM_RACES = 10                                # the model's driver form features use a 10-race window (drv_*_w10)

LABELS = {
    "grid_clean": "starting grid position", "pole": "starting on pole", "pit_lane_start": "starting from the pit lane",
    "front_row": "starting on the front row", "team_best_grid": "the team's best grid slot in this race",
    "grid_vs_team": "grid position compared with the team-mate", "quali_pos": "qualifying position",
    "quali_gap_pct": "qualifying gap to the fastest car", "q1_gap_pct": "Q1 gap to the fastest car",
    "grid_minus_quali": "grid position minus qualifying position (penalties)",
    "drv_podium_rate_w10": "the driver's podium rate over the last 10 races",
    "drv_finish_rel_w10": "the driver's relative finishing position over the last 10 races",
    "drv_career_starts": "the driver's career starts", "drv_career_podium_rate": "the driver's career podium rate",
    "team_podium_rate_w10": "the team's podium rate over the last 10 races",
    "team_finish_rel_w10": "the team's relative finishing position over the last 10 races",
    "drv_champ_pos_prev": "the driver's championship position before the race",
    "drv_pts_share_prev": "the driver's points as a share of the leader's before the race",
    "drv_wins_prev": "the driver's wins this season before the race",
    "con_champ_pos_prev": "the team's championship position before the race",
    "con_pts_share_prev": "the team's points as a share of the leader's before the race",
    "con_wins_prev": "the team's wins this season before the race",
    "drv_circuit_prev_starts": "the driver's earlier starts at this circuit",
    "drv_circuit_prev_podiums": "the driver's earlier podiums at this circuit",
    "circuit_front_row_podium_rate": "how often front-row starters reached the podium at this circuit",
    "field_size": "number of cars in the race", "season_progress": "how far into the season the race is",
    "age": "the driver's age", "home_race": "racing in the driver's home country",
}

# Only where a graph fact states the same quantity as the feature (same window, same cutoff). Everything else is unlinked
# on purpose, so the LLM is told the graph has nothing on it instead of getting a loosely related fact.
FEATURE_TO_FACT = {
    "grid_clean": "entry", "pole": "entry", "front_row": "entry", "pit_lane_start": "entry", "quali_pos": "entry",
    "grid_minus_quali": "entry",
    "drv_podium_rate_w10": "driver_form", "drv_finish_rel_w10": "driver_form",
    "drv_circuit_prev_starts": "driver_circuit", "drv_circuit_prev_podiums": "driver_circuit",
    "team_podium_rate_w10": "constructor_form", "team_finish_rel_w10": "constructor_form",
    "drv_champ_pos_prev": "driver_season", "drv_pts_share_prev": "driver_season", "drv_wins_prev": "driver_season",
    "circuit_front_row_podium_rate": "circuit_front_row",
}
HISTORY_KEYS = ["driver_circuit", "driver_form", "driver_season", "constructor_reliability", "constructor_form", "circuit_front_row"]
NO_FACT = "The knowledge graph has no fact stating this."


# ---- one sentence per graph fact --------------------------------------------------------------------------------
def sentences_by_key(facts, cutoff):
    """prerace_facts.sentences_from returns an ordered list; this recovers which sentence belongs to which fact."""
    empty = {**facts, **{k: None for k in HISTORY_KEYS}}
    base = PF.sentences_from(empty, cutoff)
    out = {}
    start = PF.sentences_from({**empty}, cutoff)
    out["entry"] = start[0] if facts["entry"].get("grid") is not None or facts["entry"].get("quali_position") is not None else None
    for k in HISTORY_KEYS:
        one = PF.sentences_from({**empty, k: facts[k]}, cutoff)
        new = [s for s in one if s not in base]
        out[k] = new[0] if new else None
    return out


def _effect(shap):
    return round(100 * shap, 1)                       # percentage points of the model score


def _contribs(items, sign, by_key, global_flags):
    out = []
    for c in items:
        key = FEATURE_TO_FACT.get(c["feature"])
        out.append(dict(feature=c["feature"], label=LABELS.get(c["feature"], c["feature"]), value=c["value"], shap=c["shap"],
                        score_points=_effect(c["shap"]), pushes="up" if sign > 0 else "down",
                        fact_key=key, fact=(by_key.get(key) if key else None) or NO_FACT,
                        interpret_with_care=c["feature"] in global_flags))
    return out


def _global_lines(g, top):
    out = [f"- Across {g['n_rows']} held-out races from {g['years'][0]} to {g['years'][1]}, the features below moved the score the most on average:"]
    for r in g["features"][:top]:
        note = " (sign partly an artefact of overlapping features)" if r.get("sign_flip") else ""
        out.append(f"  {r['rank']}. {LABELS.get(r['feature'], r['feature'])}: {r['share_pct']:.0f}% of the total effect, {r['direction']}{note}")
    out.append("- By group: " + ", ".join(f"{k} {v:.0f}%" for k, v in g["group_share_pct"].items()) + ".")
    return out


# ---- the merge --------------------------------------------------------------------------------------------------
def merge_package(prediction, facts=None, race_id=None, driver_id=None, constructor_id=None, top_global=6):
    """prediction: output of predict.predict / predict_known. facts: output of prerace_facts (or None if the graph has no entry)."""
    g = G.load_global_importance()
    flags = {r["feature"] for r in g["features"] if r.get("sign_flip")}
    cutoff = facts["cutoff_date"] if facts else None
    by_key = sentences_by_key(facts["facts"], cutoff) if facts else {}
    shap = prediction["shap"]
    up, down = _contribs(shap["top_positive"], +1, by_key, flags), _contribs(shap["top_negative"], -1, by_key, flags)
    entry = facts["facts"]["entry"] if facts else {}

    checks = {"prediction_has_shap": bool(up or down), "facts_present": facts is not None,
              "facts_before_race_date": True if facts else None}
    grid_feature = next((c["value"] for c in up + down if c["feature"] == "grid_clean"), None)
    if facts and entry.get("grid") not in (None, 0) and grid_feature is not None:
        checks["graph_grid_matches_model_grid"] = float(entry["grid"]) == float(grid_feature)
    if facts:
        window = (facts["facts"]["driver_form"] or {}).get("races_considered")
        checks["driver_form_window_matches_model"] = window is None or window == DRIVER_FORM_RACES

    p = prediction
    lines = [
        "PODIUM PREDICTION (saved Milestone 1 logistic regression, scored on information available before the race)",
        f"- Model score {p['probability']:.3f} against a decision threshold of {p['threshold']:.3f}: predicted class is {p['class']}.",
        "- The score is not a calibrated probability: the model was trained with up-weighted podiums, so do not read 0.80 as an 80% chance. "
        "Compare it with the threshold.",
    ]
    if p.get("missing_features"):
        lines.append("- Missing inputs filled by the model's own imputer: " + ", ".join(LABELS.get(f, f) for f in p["missing_features"]) + ".")
    lines.append("FEATURES THAT MOVED THE SCORE FOR THIS ROW (live SHAP, in percentage points of the model score)")
    for c in up + down:
        v = "missing" if c["value"] is None else f"{c['value']:.3g}"
        care = " [sign is partly an artefact of overlapping features: state the size, do not explain the direction]" if c["interpret_with_care"] else ""
        lines.append(f"- {c['label']} = {v}: {'raised' if c['pushes'] == 'up' else 'lowered'} the score by about {abs(c['score_points']):.1f} points.{care}")
        lines.append(f"  Graph fact: {c['fact']}")
    lines.append("HOW THE MODEL WORKS ACROSS ALL RACES (global SHAP importance, model behaviour only)")
    lines += _global_lines(g, top_global)
    if facts:
        lines.append(facts["prompt_block"])
    else:
        lines.append("PRE-RACE FACTS FROM THE KNOWLEDGE GRAPH: none, the graph has no entry for this race and driver. Say so and use only the model contributions above.")
    lines.append("RULES: use only the facts above; describe what the model used, never claim what caused a result; do not name or count anything that is not listed; "
                 "if a feature has no graph fact, say the graph has no fact for it; the race result is not part of this prompt.")

    return {
        "race_id": None if race_id is None else int(race_id), "driver_id": None if driver_id is None else int(driver_id),
        "constructor_id": None if constructor_id is None else int(constructor_id), "cutoff_date": cutoff,
        "entry": entry,
        "prediction": {k: p[k] for k in ("probability", "threshold", "class", "predicted_podium", "missing_features")}
                      | {"base_value": shap["base_value"],
                         "calibration_note": "ranking score, not a calibrated probability"},
        "contributions": {"up": up, "down": down},
        "global_context": {"sentences": _global_lines(g, top_global), "group_share_pct": g["group_share_pct"],
                           "n_rows": g["n_rows"], "years": g["years"]},
        "facts": {"sentences": facts["sentences"], "by_key": by_key} if facts else None,
        "queries": facts["queries"] if facts else [],
        "prompt_block": "\n".join(lines),
        "display": {"actual_finish": p.get("actual_finish")},   # prediction view only, never in the prompt
        "checks": checks,
    }


def build_explanation_package(session, race_id, driver_id, constructor_id=None, features=None, k=3, lime=False):
    """Runs the prediction and the pre-race graph facts and merges them. features=None uses the entry stored in the tables."""
    if features is None:
        prediction = P.predict_known(int(race_id), int(driver_id), k=k, lime=lime)
    else:
        prediction = P.predict(features, int(race_id), int(driver_id), k=k, lime=lime)
    try:
        facts = PF.prerace_facts(session, race_id, driver_id, constructor_id, n_races=DRIVER_FORM_RACES)
    except ValueError:                                # no entry in the graph (e.g. a race that has not been loaded)
        facts = None
    if facts and features is not None:                # what-if / form input: the entry fact must show the values that were scored
        e, row = facts["facts"]["entry"], P._to_row(features).iloc[0]
        e["grid"] = None if pd.isna(row["grid_clean"]) else int(row["grid_clean"])
        e["quali_position"] = None if pd.isna(row["quali_pos"]) else int(row["quali_pos"])
        e["q1"] = e["q2"] = e["q3"] = None
        facts["sentences"] = PF.sentences_from(facts["facts"], facts["cutoff_date"])
        facts["prompt_block"] = PF.to_prompt_block(facts["sentences"], facts["cutoff_date"])
    return merge_package(prediction, facts, race_id, driver_id, facts["constructor_id"] if facts else constructor_id)