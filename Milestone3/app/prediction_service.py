"""Member 4: everything the prediction view needs that is not Streamlit.

    spec = form_spec()                                  # options + data-justified ranges, units and help text
    defaults = defaults_for(race_id, driver_id)         # stored entry (grid, qualifying, team) when the data has it
    clean, errors = validate(raw_inputs)                # errors -> refuse, no probability is shown
    out = run(clean, neo4j_session, lime=True)          # {"pkg", "lime", "actual_finish"}

The model is the saved Milestone 1 pipeline (prediction.predict loads it with joblib; nothing is refitted).
Features are built by prediction.predict.prerace_features, i.e. the Milestone 1 build_modeling_table with its
leakage rules: the scored entry's own result is removed first, form and standings use earlier races only.
"""
from __future__ import annotations

import functools
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "retrieval"):        # prediction/ is imported as a package (one copy of its caches)
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

from prediction import predict as P  # noqa: E402

TIME_RE = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,2}(?:\.\d{1,3})?)\s*$")


def parse_lap_time(text) -> float | None:
    """'1:26.572' or '86.572' -> seconds. Empty -> None. Malformed -> ValueError."""
    if text is None or (isinstance(text, float) and math.isnan(text)) or str(text).strip() in ("", r"\N", "nan", "<NA>"):
        return None
    m = TIME_RE.match(str(text))
    if not m:
        raise ValueError(f"'{text}' is not a lap time like 1:26.572")
    minutes = int(m.group(1) or 0)
    seconds = float(m.group(2))
    if m.group(1) and seconds >= 60:
        raise ValueError(f"'{text}': seconds must be below 60")
    return minutes * 60 + seconds


def format_lap_time(seconds: float | None) -> str:
    if seconds is None:
        return ""
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:06.3f}"


@functools.lru_cache(maxsize=1)
def form_spec() -> dict:
    """Options and ranges taken from the same tables the model was trained on."""
    t = P._tables()
    races = t["races"].copy()
    races["raceId"] = races["raceId"].astype(int)
    res, q = t["results"], t["qualifying"]
    drivers = t["drivers"]
    cons = pd.read_parquet(P.CLEAN / "constructors.parquet") if (P.CLEAN / "constructors.parquet").exists() else None

    q_secs = pd.concat([q[c] for c in ("q1", "q2", "q3")]).dropna().map(lambda v: _safe_secs(v)).dropna()
    grid_max = int(res["grid"].astype(int).max())
    quali_max = int(pd.to_numeric(q["position"], errors="coerce").max())
    # races the model can score: present in the races table, from 1950 to the last season in the data
    race_rows = races.sort_values(["year", "round"])
    seasons = sorted(race_rows["year"].astype(int).unique().tolist(), reverse=True)
    by_season = {int(y): [(int(r.raceId), f"R{int(r.round)} {r.name} ({pd.Timestamp(r.date).date()})")
                          for r in g.itertuples()] for y, g in race_rows.groupby("year")}
    seasons_of_driver = res.merge(races[["raceId", "year"]], on="raceId").groupby("driverId")["year"].agg(["min", "max"])
    return {
        "seasons": seasons,
        "races_by_season": by_season,
        "race_info": {int(r.raceId): {"name": r.name, "year": int(r.year), "round": int(r.round),
                                      "date": str(pd.Timestamp(r.date).date()), "circuit_id": int(r.circuitId)}
                      for r in races.itertuples()},
        "drivers": {int(r.driverId): f"{r.forename} {r.surname}" for r in drivers.itertuples()},
        "driver_years": {int(i): (int(a), int(b)) for i, (a, b) in seasons_of_driver.iterrows()},
        "constructors": ({int(r.constructorId): r.name for r in cons.itertuples()} if cons is not None else {}),
        "ranges": {
            "grid": {"min": 0, "max": grid_max, "unit": "grid slot",
                     "help": f"Starting grid slot, 1 = pole. 0 = pit-lane start. The data holds slots 0 to {grid_max}."},
            "quali_pos": {"min": 1, "max": quali_max, "unit": "position",
                          "help": f"Qualifying classification (1 to {quali_max} in the data). Leave empty if unknown: "
                                  "the model's imputer fills it, as for historical rows without qualifying."},
            "lap_time": {"min": round(float(q_secs.min()), 3), "max": round(float(q_secs.max()), 3), "unit": "m:ss.sss",
                         "help": "Best lap of that session, e.g. 1:26.572. The data holds times from "
                                 f"{format_lap_time(float(q_secs.min()))} to {format_lap_time(float(q_secs.max()))}. "
                                 "Leave empty if the driver did not run in that session."},
        },
    }


def _safe_secs(v):
    try:
        return parse_lap_time(v)
    except ValueError:
        return None


def drivers_for_season(year: int) -> dict[int, str]:
    spec = form_spec()
    ids = [d for d, (a, b) in spec["driver_years"].items() if a <= year <= b]
    return {d: spec["drivers"][d] for d in sorted(ids, key=lambda d: spec["drivers"][d])}


def defaults_for(race_id: int | None, driver_id: int | None) -> dict:
    """Pre-race values the data already holds for this entry. Only pre-race fields: never the result."""
    out: dict = {}
    if race_id is None or driver_id is None:
        return out
    t = P._tables()
    res = t["results"]
    hit = res[(res["raceId"].astype(int) == int(race_id)) & (res["driverId"].astype(int) == int(driver_id))]
    if len(hit):
        out["constructor_id"] = int(hit.iloc[0]["constructorId"])
        out["grid"] = int(hit.iloc[0]["grid"])
    else:
        c = latest_constructor(race_id, driver_id)
        if c is not None:
            out["constructor_id"] = c
    q = t["qualifying"]
    qh = q[(q["raceId"].astype(int) == int(race_id)) & (q["driverId"].astype(int) == int(driver_id))]
    if len(qh):
        out["quali_pos"] = int(qh.iloc[0]["position"])
        for k in ("q1", "q2", "q3"):
            s = _safe_secs(qh.iloc[0][k])
            if s is not None:
                out[k] = format_lap_time(s)
    return out


def latest_constructor(race_id: int, driver_id: int) -> int | None:
    """The team the driver raced for most recently before this race (a default, shown as such)."""
    t = P._tables()
    races = t["races"][["raceId", "date"]].copy()
    races["raceId"] = races["raceId"].astype(int)
    date = races.loc[races["raceId"] == int(race_id), "date"]
    if date.empty:
        return None
    res = t["results"].copy()
    res["raceId"] = res["raceId"].astype(int)
    res = res[res["driverId"].astype(int) == int(driver_id)].merge(races, on="raceId")
    res = res[res["date"] < date.iloc[0]].sort_values("date")
    return int(res.iloc[-1]["constructorId"]) if len(res) else None


def _int_or_none(v):
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    f = float(v)
    if not f.is_integer():
        raise ValueError
    return int(f)


def validate(raw: dict) -> tuple[dict, list[str]]:
    """Check every input; any error means the prediction is refused (no probability is computed)."""
    spec, errors, clean = form_spec(), [], {}
    rng = spec["ranges"]

    for key, label in (("race_id", "race"), ("driver_id", "driver"), ("constructor_id", "constructor")):
        try:
            v = _int_or_none(raw.get(key))
        except (TypeError, ValueError):
            v = None
        if v is None:
            errors.append(f"The {label} is missing.")
        clean[key] = v
    if clean["race_id"] is not None and clean["race_id"] not in spec["race_info"]:
        errors.append("That race is not in the data the model was built on.")
    if clean["driver_id"] is not None and clean["driver_id"] not in spec["drivers"]:
        errors.append("Unknown driver.")
    if clean["constructor_id"] is not None and spec["constructors"] and clean["constructor_id"] not in spec["constructors"]:
        errors.append("Unknown constructor.")

    try:
        grid = _int_or_none(raw.get("grid"))
    except (TypeError, ValueError):
        grid, _ = None, errors.append("Grid position must be a whole number.")
    else:
        if grid is None:
            errors.append("Grid position is missing: the model needs the starting slot (0 for a pit-lane start).")
        elif not rng["grid"]["min"] <= grid <= rng["grid"]["max"]:
            errors.append(f"Grid position must be between {rng['grid']['min']} and {rng['grid']['max']}.")
    clean["grid"] = grid

    try:
        qp = _int_or_none(raw.get("quali_pos"))
    except (TypeError, ValueError):
        qp, _ = None, errors.append("Qualifying position must be a whole number.")
    else:
        if qp is not None and not rng["quali_pos"]["min"] <= qp <= rng["quali_pos"]["max"]:
            errors.append(f"Qualifying position must be between 1 and {rng['quali_pos']['max']}.")
    clean["quali_pos"] = qp

    lo, hi = rng["lap_time"]["min"], rng["lap_time"]["max"]
    for k in ("q1", "q2", "q3"):
        try:
            s = parse_lap_time(raw.get(k))
        except ValueError as e:
            errors.append(f"{k.upper()}: {e}.")
            s = None
        if s is not None and not lo <= s <= hi:
            errors.append(f"{k.upper()} must be between {format_lap_time(lo)} and {format_lap_time(hi)}.")
            s = None
        clean[k] = format_lap_time(s) if s is not None else None
    if any(clean[k] for k in ("q1", "q2", "q3")) and clean["quali_pos"] is None:
        errors.append("Lap times were given without a qualifying position: add the position or clear the times.")
    if clean["q3"] and not clean["q2"] or clean["q2"] and not clean["q1"]:
        errors.append("A later session time needs the earlier ones (Q3 needs Q2, Q2 needs Q1).")
    return clean, errors


def features_for(clean: dict) -> pd.Series:
    """The 29 model inputs for this entry, built with the Milestone 1 feature code and leakage rules."""
    secs = {k: parse_lap_time(clean[k]) for k in ("q1", "q2", "q3")}     # the clean tables hold times in seconds
    return P.prerace_features(clean["race_id"], clean["driver_id"], clean["constructor_id"], clean["grid"],
                              quali_pos=clean["quali_pos"], **secs)


def run(clean: dict, neo4j_session=None, lime: bool = True, k: int = 3) -> dict:
    """Score the validated entry: probability, class, SHAP (+ LIME), pre-race graph facts, the LLM package."""
    from prediction.explanation_package import build_explanation_package, merge_package

    x = features_for(clean)
    if neo4j_session is not None:
        pkg = build_explanation_package(neo4j_session, clean["race_id"], clean["driver_id"], clean["constructor_id"],
                                        features=x, k=k, lime=False)
    else:   # no graph: the model still runs, the prompt says there are no graph facts
        pkg = merge_package(P.predict(x, clean["race_id"], clean["driver_id"], k=k), None,
                            clean["race_id"], clean["driver_id"], clean["constructor_id"])
    out = {"pkg": pkg, "features": {f: (None if pd.isna(v) else float(v)) for f, v in x.items()},
           "actual_finish": pkg["display"]["actual_finish"], "lime": None}
    if lime:
        try:
            out["lime"] = P.explain_lime(x)
        except Exception:          # LIME is a second view only; the SHAP explanation stands on its own
            out["lime"] = None
    return out
