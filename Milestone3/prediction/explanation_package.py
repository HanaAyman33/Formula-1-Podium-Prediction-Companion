
"""One package for Member 3: prediction, SHAP contributions,
pre-race graph facts, and global context.

The LLM receives only pkg["prompt_block"].
The prediction view may use pkg["display"], but actual_finish
must never enter the LLM prompt.

Nothing is refitted or written to the graph.
All graph facts must be strictly before the race date.
The model score is not a calibrated probability.
"""

import sys
from pathlib import Path

import pandas as pd

try:
    from . import predict as P
    from . import global_importance as G
except ImportError:
    import predict as P
    import global_importance as G


_RETRIEVAL = Path(__file__).resolve().parent.parent / "retrieval"

if str(_RETRIEVAL) not in sys.path:
    sys.path.insert(0, str(_RETRIEVAL))

import prerace_facts as PF  # noqa: E402


DRIVER_FORM_RACES = 10


LABELS = {
    "grid_clean": "starting grid position",
    "pole": "starting on pole",
    "pit_lane_start": "starting from the pit lane",
    "front_row": "starting on the front row",
    "team_best_grid": "the team's best grid slot in this race",
    "grid_vs_team": "grid position compared with the team-mate",
    "quali_pos": "qualifying position",
    "quali_gap_pct": "qualifying gap to the fastest car",
    "q1_gap_pct": "Q1 gap to the fastest car",
    "grid_minus_quali": "grid position minus qualifying position (penalties)",
    "drv_podium_rate_w10": "the driver's podium rate over the last 10 races",
    "drv_finish_rel_w10": "the driver's relative finishing position over the last 10 races",
    "drv_career_starts": "the driver's career starts",
    "drv_career_podium_rate": "the driver's career podium rate",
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
    "field_size": "number of cars in the race",
    "season_progress": "how far into the season the race is",
    "age": "the driver's age",
    "home_race": "racing in the driver's home country",
}


# Only link a feature when the graph fact states the same quantity
# with the same window and cutoff. Otherwise leave it unlinked.
FEATURE_TO_FACT = {
    "grid_clean": "entry",
    "pole": "entry",
    "front_row": "entry",
    "pit_lane_start": "entry",
    "quali_pos": "entry",
    "grid_minus_quali": "entry",
    "drv_podium_rate_w10": "driver_form",
    "drv_circuit_prev_starts": "driver_circuit",
    "drv_circuit_prev_podiums": "driver_circuit",
    "drv_champ_pos_prev": "driver_season",
    "drv_wins_prev": "driver_season",
    "circuit_front_row_podium_rate": "circuit_front_row",
}


HISTORY_KEYS = [
    "driver_circuit",
    "driver_form",
    "driver_season",
    "constructor_reliability",
    "constructor_form",
    "circuit_front_row",
]

NO_FACT = "The knowledge graph has no fact stating this."


# -------------------------------------------------------------------
# Map each graph fact category to its correct sentence
# -------------------------------------------------------------------

def sentences_by_key(facts, cutoff):
    """
    Map each graph fact category to its own sentence.

    PF.sentences_from() generates sentences in a fixed order.
    Generate the complete sentence list once, then select the
    correct sentence for each category.

    This avoids mixing driver_form with driver_circuit or entry facts.
    """
    sentences = PF.sentences_from(facts, cutoff)

    entry = facts.get("entry") or {}

    # The entry sentence exists only when grid or qualifying position
    # is available.
    has_entry_sentence = (
        entry.get("grid") is not None
        or entry.get("quali_position") is not None
    )

    offset = 1 if has_entry_sentence else 0

    out = {}

    # Entry sentence, when present.
    out["entry"] = (
        sentences[0]
        if has_entry_sentence
        else None
    )

    # 1. Driver circuit record.
    out["driver_circuit"] = sentences[offset]

    # 2. Driver recent form.
    out["driver_form"] = sentences[offset + 1]

    # 3. Driver season.
    out["driver_season"] = sentences[offset + 2]

    # 4. Constructor reliability.
    out["constructor_reliability"] = sentences[offset + 3]

    # Constructor form is included only when its graph result exists.
    has_constructor_form = (
        facts.get("constructor_form") is not None
    )

    if has_constructor_form:
        out["constructor_form"] = sentences[offset + 4]
        circuit_index = offset + 5
    else:
        out["constructor_form"] = None
        circuit_index = offset + 4

    # Last sentence: circuit front-row conversion.
    out["circuit_front_row"] = sentences[circuit_index]

    return out


def _effect(shap):
    return round(100 * shap, 1)


def _contribs(items, sign, by_key, global_flags, entry_values=None):
    out = []
    entry_values = entry_values or {}

    for c in items:
        feature = c["feature"]
        key = FEATURE_TO_FACT.get(feature)
        fact = by_key.get(key) if key else None

        # The entry sentence can contain a grid value without a qualifying
        # value (notably what-if rows with no qualifying time). Do not treat
        # that grid-only sentence as evidence for qualifying-derived features.
        if key == "entry":
            grid = entry_values.get("grid")
            qualifying = entry_values.get("quali_position")

            if feature == "grid_clean" and (
                grid in (None, 0)
                or c["value"] is None
                or float(c["value"]) != float(grid)
            ):
                fact = None
            elif feature == "pole" and (
                grid is None
                or c["value"] is None
                or float(c["value"]) != float(grid == 1)
            ):
                fact = None
            elif feature == "front_row" and (
                grid is None
                or c["value"] is None
                or float(c["value"]) != float(grid in (1, 2))
            ):
                fact = None
            elif feature == "pit_lane_start" and (
                grid is None
                or c["value"] is None
                or float(c["value"]) != float(grid == 0)
            ):
                fact = None
            elif feature == "quali_pos" and (
                qualifying is None
                or (
                    c["value"] is not None
                    and float(c["value"]) != float(qualifying)
                )
            ):
                fact = None
            elif feature == "grid_minus_quali" and (
                grid is None
                or qualifying is None
                or c["value"] is None
                or float(c["value"]) != float(grid - qualifying)
            ):
                fact = None

        out.append(
            dict(
                feature=c["feature"],
                label=LABELS.get(c["feature"], c["feature"]),
                value=c["value"],
                shap=c["shap"],
                score_points=_effect(c["shap"]),
                pushes="up" if sign > 0 else "down",
                fact_key=key,
                fact=fact or NO_FACT,
                interpret_with_care=c["feature"] in global_flags,
            )
        )

    return out


def _feature_fact_line(contribution):
    """
    Explicitly identify whether an exact matching graph fact exists.
    Never substitute a loosely related graph fact.
    """
    label = contribution["label"]
    value = contribution["value"]
    fact = contribution["fact"]

    value_text = (
        "missing"
        if value is None
        else f"{value:.3g}"
    )

    if fact == NO_FACT:
        return (
            f"- Feature: {label} | "
            f"Model input: {value_text} | "
            "Graph evidence: NO MATCHING FACT. "
            "The knowledge graph has no fact stating this feature's value."
        )

    return (
        f"- Feature: {label} | "
        f"Model input: {value_text} | "
        f"Matching graph evidence: {fact}"
    )


def _global_lines(g, top):
    out = [
        f"- Across {g['n_rows']} held-out races from "
        f"{g['years'][0]} to {g['years'][1]}, "
        "the features below moved the score the most on average:"
    ]

    for r in g["features"][:top]:
        note = (
            " (sign partly an artefact of overlapping features)"
            if r.get("sign_flip")
            else ""
        )

        out.append(
            f"  {r['rank']}. "
            f"{LABELS.get(r['feature'], r['feature'])}: "
            f"{r['share_pct']:.0f}% of the total effect, "
            f"{r['direction']}{note}"
        )

    out.append(
        "- By group: "
        + ", ".join(
            f"{key} {value:.0f}%"
            for key, value in g["group_share_pct"].items()
        )
        + "."
    )

    return out


# -------------------------------------------------------------------
# Merge prediction and graph facts
# -------------------------------------------------------------------

def merge_package(
    prediction,
    facts=None,
    race_id=None,
    driver_id=None,
    constructor_id=None,
    top_global=6,
):
    """
    prediction: output of predict.predict / predict_known.
    facts: output of prerace_facts, or None if no graph entry exists.
    """
    g = G.load_global_importance()

    flags = {
        r["feature"]
        for r in g["features"]
        if r.get("sign_flip")
    }

    cutoff = facts["cutoff_date"] if facts else None

    by_key = (
        sentences_by_key(facts["facts"], cutoff)
        if facts
        else {}
    )
    shap = prediction["shap"]
    entry_values = (
        (facts["facts"].get("entry") or {})
        if facts
        else {}
    )

    up = _contribs(
        shap["top_positive"],
        +1,
        by_key,
        flags,
        entry_values,
    )

    down = _contribs(
        shap["top_negative"],
        -1,
        by_key,
        flags,
        entry_values,
    )

    entry = facts["facts"]["entry"] if facts else {}

    checks = {
        "prediction_has_shap": bool(up or down),
        "facts_present": facts is not None,
        "facts_before_race_date": True if facts else None,
    }

    grid_feature = next(
        (
            c["value"]
            for c in up + down
            if c["feature"] == "grid_clean"
        ),
        None,
    )

    if (
        facts
        and entry.get("grid") not in (None, 0)
        and grid_feature is not None
    ):
        checks["graph_grid_matches_model_grid"] = (
            float(entry["grid"]) == float(grid_feature)
        )

    if facts:
        window = (
            facts["facts"]["driver_form"] or {}
        ).get("races_considered")

        checks["driver_form_window_matches_model"] = (
            window is None or window == DRIVER_FORM_RACES
        )

    p = prediction

    lines = [
        "PODIUM PREDICTION "
        "(saved Milestone 1 logistic regression, "
        "scored on information available before the race)",
        (
            f"- Model score {p['probability']:.3f} "
            f"against a decision threshold of {p['threshold']:.3f}: "
            f"predicted class is {p['class']}."
        ),
        (
            "- The score is not a calibrated probability: "
            "it is a ranking score. Compare the supplied score "
            "with the supplied threshold."
        ),
    ]

    if p.get("missing_features"):
        lines.append(
            "- Missing inputs filled by the model's own imputer: "
            + ", ".join(
                LABELS.get(feature, feature)
                for feature in p["missing_features"]
            )
            + "."
        )

    lines.append(
        "FEATURES THAT MOVED THE SCORE FOR THIS ROW "
        "(live SHAP, in percentage points of the model score)"
    )

    for c in up + down:
        value_text = (
            "missing"
            if c["value"] is None
            else f"{c['value']:.3g}"
        )

        if c["interpret_with_care"]:
            effect = (
                f"changed the score by about "
                f"{abs(c['score_points']):.1f} points"
            )
        else:
            direction = (
                "raised"
                if c["pushes"] == "up"
                else "lowered"
            )
            effect = (
                f"{direction} the score by about "
                f"{abs(c['score_points']):.1f} points"
            )

        lines.append(
            f"- {c['label']} = {value_text}: {effect}."
        )

    lines.append(
        "SHAP INSTRUCTION: for features marked interpret_with_care, "
        "describe the contribution magnitude neutrally without direction."
    )

    # Explicit per-feature graph evidence section.
    lines.append(
        "EXACT GRAPH FACT MATCHING FOR EACH LOCAL SHAP FEATURE"
    )

    for c in up + down:
        lines.append(_feature_fact_line(c))

    lines.append(
        "IMPORTANT: Evaluate graph evidence separately for every feature. "
        "A missing graph fact for one feature does not mean that other "
        "features also lack graph facts. Never claim that all local SHAP "
        "features lack graph evidence unless every individual feature "
        "is explicitly marked NO MATCHING FACT above."
    )

    lines.append(
        "HOW THE MODEL WORKS ACROSS ALL RACES "
        "(global SHAP importance, model behaviour only)"
    )

    lines += _global_lines(g, top_global)

    if facts:
        lines.append(facts["prompt_block"])
    else:
        lines.append(
            "PRE-RACE FACTS FROM THE KNOWLEDGE GRAPH: none, "
            "the graph has no entry for this race and driver. "
            "Say so and use only the model contributions above."
        )

    lines.append(
        "RULES: use only the supplied context; describe model behaviour, "
        "never claim causes; preserve all supplied numbers; "
        "evaluate graph evidence separately for each local SHAP feature; "
        "when matching graph evidence exists, report that exact evidence; "
        "when NO MATCHING FACT is specified, explicitly say the graph has "
        "no fact for that particular feature; never generalize missing "
        "evidence from one feature to another; do not invent names, "
        "numbers, counts, or graph facts; the race result is not part "
        "of this prompt."
    )

    return {
        "race_id": (
            None if race_id is None else int(race_id)
        ),
        "driver_id": (
            None if driver_id is None else int(driver_id)
        ),
        "constructor_id": (
            None if constructor_id is None else int(constructor_id)
        ),
        "cutoff_date": cutoff,
        "entry": entry,
        "prediction": {
            key: p[key]
            for key in (
                "probability",
                "threshold",
                "class",
                "predicted_podium",
                "missing_features",
            )
        }
        | {
            "base_value": shap["base_value"],
            "calibration_note": "ranking score, not a calibrated probability",
        },
        "contributions": {
            "up": up,
            "down": down,
        },
        "global_context": {
            "sentences": _global_lines(g, top_global),
            "group_share_pct": g["group_share_pct"],
            "n_rows": g["n_rows"],
            "years": g["years"],
        },
        "facts": (
            {
                "sentences": facts["sentences"],
                "by_key": by_key,
            }
            if facts
            else None
        ),
        "queries": facts["queries"] if facts else [],
        "prompt_block": "\n".join(lines),
        "display": {
            "actual_finish": p.get("actual_finish")
        },
        "checks": checks,
    }


# -------------------------------------------------------------------
# Build complete package
# -------------------------------------------------------------------

def build_explanation_package(
    session,
    race_id,
    driver_id,
    constructor_id=None,
    features=None,
    k=3,
    lime=False,
):
    """
    Runs the prediction and pre-race graph retrieval, then merges them.

    features=None uses the entry stored in the tables.
    """
    if features is None:
        prediction = P.predict_known(
            int(race_id),
            int(driver_id),
            k=k,
            lime=lime,
        )
    else:
        prediction = P.predict(
            features,
            int(race_id),
            int(driver_id),
            k=k,
            lime=lime,
        )

    try:
        facts = PF.prerace_facts(
            session,
            race_id,
            driver_id,
            constructor_id,
            n_races=DRIVER_FORM_RACES,
        )
    except ValueError:
        facts = None

    if facts and features is not None:
        # What-if / form input: the entry fact must show the values scored.
        entry = facts["facts"]["entry"]
        row = P._to_row(features).iloc[0]

        entry["grid"] = (
            None
            if pd.isna(row["grid_clean"])
            else int(row["grid_clean"])
        )

        entry["quali_position"] = (
            None
            if pd.isna(row["quali_pos"])
            else int(row["quali_pos"])
        )

        entry["q1"] = None
        entry["q2"] = None
        entry["q3"] = None

        facts["sentences"] = PF.sentences_from(
            facts["facts"],
            facts["cutoff_date"],
        )

        facts["prompt_block"] = PF.to_prompt_block(
            facts["sentences"],
            facts["cutoff_date"],
        )

    return merge_package(
        prediction,
        facts,
        race_id,
        driver_id,
        facts["constructor_id"] if facts else constructor_id,
    )
