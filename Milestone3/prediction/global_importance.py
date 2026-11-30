"""Global SHAP importance of the saved podium model (Member 2, Task C add-on).

Same explainer, background and permutation count as the live per-row explanation in predict.py, applied to a
fixed random sample of held-out test rows (2022-2024). Nothing is refitted.

    python global_importance.py            # 400 test rows, writes global_importance.json / .csv / .png
    python global_importance.py 1351       # whole test split (about 12 minutes)

    from global_importance import load_global_importance
    g = load_global_importance()           # dict, see below

Output keys: n_rows, split, base_value, features = [{feature, mean_abs_shap, share_pct, direction, corr_value_shap}]
`direction` is the sign of the correlation between the feature value and its SHAP value across the sample
("higher value -> higher score", "higher value -> lower score" or "mixed"). It describes the model, not causes in F1.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import predict as P
except ImportError:                                   # run as a plain script
    import predict as P

GROUPS = {
    "starting position": ["grid_clean", "team_best_grid", "quali_pos", "grid_vs_team", "grid_minus_quali", "front_row",
                          "pole", "pit_lane_start"],
    "qualifying pace gap": ["quali_gap_pct", "q1_gap_pct"],
    "team form and standing": ["team_finish_rel_w10", "team_podium_rate_w10", "con_pts_share_prev", "con_champ_pos_prev",
                               "con_wins_prev"],
    "driver form and record": ["drv_podium_rate_w10", "drv_career_podium_rate", "drv_pts_share_prev", "drv_career_starts",
                               "drv_champ_pos_prev", "drv_wins_prev", "drv_finish_rel_w10", "drv_circuit_prev_podiums",
                               "drv_circuit_prev_starts"],
    "race context": ["season_progress", "age", "circuit_front_row_podium_rate", "home_race", "field_size"],
}

OUT_JSON = P.HERE / "global_importance.json"
OUT_CSV = P.HERE / "global_importance.csv"
OUT_PNG = P.HERE / "global_importance.png"


def compute(n_rows=400, n_perm=P.N_PERMUTATIONS, split="test"):
    a = P._artifacts()
    F = a["features"]
    mdl = P._read(P.CLEAN, "modeling_table").sort_values(["race_order", "driverId"]).reset_index(drop=True)
    pool = mdl[mdl["split"] == split]
    sample = pool.sample(min(n_rows, len(pool)), random_state=a["seed"])
    X = sample[F].to_numpy(float)

    explainer, max_evals = P._shap_explainer(n_perm)
    sv = explainer(X, max_evals=max_evals, silent=True)
    V = pd.DataFrame(sv.values, columns=F)
    base = float(np.mean(np.ravel(sv.base_values)))
    p = P._proba(X)
    assert np.abs(sv.base_values.ravel() + V.sum(axis=1).to_numpy() - p).max() < 1e-6, "SHAP does not add up"

    imp = V.abs().mean()
    rows = []
    for f in F:
        x = sample[f].reset_index(drop=True)
        ok = x.notna()
        c = np.corrcoef(x[ok], V.loc[ok, f])[0, 1] if ok.sum() > 2 and x[ok].nunique() > 1 and V.loc[ok, f].nunique() > 1 else np.nan
        direction = ("mixed" if np.isnan(c) or abs(c) < 0.3 else
                     "higher value -> higher score" if c > 0 else "higher value -> lower score")
        y = sample["podium"].reset_index(drop=True)
        raw = np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 2 and x[ok].nunique() > 1 else np.nan
        # the model pushes the opposite way to the feature's own raw relationship with podium: a collinearity effect
        flip = bool(not np.isnan(raw) and not np.isnan(c) and abs(c) >= 0.3 and abs(raw) >= 0.05 and np.sign(raw) != np.sign(c))
        rows.append(dict(feature=f, mean_abs_shap=float(imp[f]), share_pct=float(100 * imp[f] / imp.sum()),
                         direction=direction, corr_value_shap=None if np.isnan(c) else float(c),
                         corr_value_podium=None if np.isnan(raw) else float(raw), sign_flip=flip,
                         share_missing_pct=float(100 * (~ok).mean())))
    rows.sort(key=lambda r: -r["mean_abs_shap"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    groups = {g: float(sum(r["share_pct"] for r in rows if r["feature"] in fs)) for g, fs in GROUPS.items()}
    assert set(sum(GROUPS.values(), [])) == set(F), "GROUPS must cover every model feature exactly once"
    out = dict(n_rows=int(len(sample)), split=split, years=[int(sample["year"].min()), int(sample["year"].max())],
               n_permutations=n_perm, base_value=base, units="change in model score (probability scale)",
               podium_rate_in_sample=float(sample["podium"].mean()),
               group_share_pct=dict(sorted(groups.items(), key=lambda kv: -kv[1])), features=rows)
    return out


def save(out):
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    pd.DataFrame(out["features"]).to_csv(OUT_CSV, index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = out["features"][:12][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh([r["feature"] for r in top], [r["mean_abs_shap"] for r in top], color="#444")
    ax.set_xlabel("mean |SHAP| (change in model score)")
    ax.set_title(f"Global importance, {out['n_rows']} test rows ({out['years'][0]}-{out['years'][1]})", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)


def load_global_importance():
    if not OUT_JSON.exists():
        raise FileNotFoundError("run `python prediction/global_importance.py` once to create global_importance.json")
    return json.load(open(OUT_JSON))


def global_sentences(top=6):
    """Plain sentences for the explanation prompt: what the model relies on overall, described as model behaviour."""
    g = load_global_importance()
    out = [f"Across {g['n_rows']} held-out races from {g['years'][0]} to {g['years'][1]}, these features moved the model's "
           f"podium score the most on average (mean absolute SHAP, in score units):"]
    for r in g["features"][:top]:
        note = " (its sign is partly an artefact of overlapping features, do not interpret it)" if r.get("sign_flip") else ""
        out.append(f"{r['rank']}. {r['feature']}: {r['mean_abs_shap']:.3f} ({r['share_pct']:.0f}% of total), {r['direction']}{note}.")
    out.append("By group: " + ", ".join(f"{k} {v:.0f}%" for k, v in g["group_share_pct"].items()) + ".")
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    res = compute(n)
    save(res)
    for r in res["features"][:12]:
        print(f"{r['rank']:>2} {r['feature']:<30} {r['mean_abs_shap']:.4f} {r['share_pct']:5.1f}%  {r['direction']}" + ("  [sign flip]" if r["sign_flip"] else ""))
    print(res["group_share_pct"])
