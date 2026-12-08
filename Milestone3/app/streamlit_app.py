"""Milestone 3 Streamlit interface (Member 4).

Run from Milestone3/:   streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "retrieval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import os  # noqa: E402

import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")   # Streamlit runs the script in a worker thread; the macOS GUI backend cannot draw there
import streamlit as st  # noqa: E402

# API key: .env (read by llm.client) or .streamlit/secrets.toml; both are git-ignored, the key is never shown.
try:
    if "GROQ_API_KEY" in st.secrets and not os.environ.get("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:   # no secrets.toml
    pass

from app.assistant import Assistant  # noqa: E402
from llm.config import MODELS  # noqa: E402

st.set_page_config(page_title="F1 Graph-RAG Assistant", page_icon="🏁", layout="wide")

ASSETS = Path(__file__).resolve().parent / "assets"
LOGO = str(ASSETS / "podium.gif")       # main logo (animated)
BOT_AVATAR = str(ASSETS / "helmet.gif")  # assistant messages
USER_AVATAR = str(ASSETS / "user.png")   # user messages
TAGLINE = "Lights out and away we go! What do you want to know about Formula 1?"

# Chat layout: user bubbles on the right (avatar right), assistant bubbles on the left, with a gap between turns.
# Each message carries an invisible marker (msg-user / msg-bot) so the CSS can tell them apart.
st.markdown("""
<style>
[data-testid="stChatMessage"] { border-radius: 14px; padding: 0.75rem 1rem; margin-bottom: 1.4rem; }
[data-testid="stChatMessage"]:has(.msg-user) {
    flex-direction: row-reverse; margin-left: auto; max-width: 78%;
    background: rgba(41, 182, 246, 0.10); border: 1px solid rgba(41, 182, 246, 0.35);
}
[data-testid="stChatMessage"]:has(.msg-bot) {
    margin-right: auto; max-width: 92%; background: rgba(255, 99, 71, 0.06); border: 1px solid rgba(255, 99, 71, 0.30);
}
[data-testid="stChatMessage"] img { border-radius: 50%; }
/* the invisible markers must not take a line of their own */
[data-testid="stElementContainer"]:has(.msg-user), [data-testid="stElementContainer"]:has(.msg-bot) { display: none; }
.f1-tagline { font-size: 1.15rem; opacity: 0.85; margin-top: -0.4rem; }
</style>
""", unsafe_allow_html=True)


def user_bubble():
    st.markdown('<span class="msg-user"></span>', unsafe_allow_html=True)


def bot_bubble():
    st.markdown('<span class="msg-bot"></span>', unsafe_allow_html=True)


ENABLED = [m for m in MODELS if m.get("enabled", True)]
MODEL_LABEL = {m["key"]: f'{m["id"]}  ({m["family"]}, {m["size"]})' for m in ENABLED}
API_ERROR = "API connection error"

# ---------------------------------------------------------------------------------------------- state
ss = st.session_state
if "assistant" not in ss:
    ss.assistant = Assistant()
    ss.history = []                 # [{"role": "user", "text"} | {"role": "assistant", "out"}]
    ss.prefill = {}                 # values the chat handed to the prediction view
    ss.prefill_source = {}
    ss.prediction = None
if ss.pop("goto_prediction", False):
    ss.view = "Prediction"
assistant: Assistant = ss.assistant


# ---------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.image(LOGO, width=90)
    st.title("F1 Graph-RAG")
    st.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)
    st.subheader("Models")
    keys = [m["key"] for m in ENABLED]
    model_a = st.selectbox("Model A", keys, index=0, format_func=MODEL_LABEL.get, key="model_a")
    model_b = st.selectbox("Model B", keys, index=min(1, len(keys) - 1), format_func=MODEL_LABEL.get, key="model_b")
    style = st.radio("Prompt", ["zero_shot", "few_shot"], horizontal=True, key="prompt_style",
                     help="few_shot adds three verified demonstrations (examples only, never evidence).")
    show_trace = st.toggle("Show retrieval trace", value=True)

    st.subheader("Session cache")
    cache = assistant.chat_session.cache_view()
    st.caption("What a follow-up such as “And in 2020?” or “he” will reuse.")
    st.json({"intent": cache["intent"], **cache["entities"]} if cache["intent"] else {}, expanded=True)
    if cache["pending_question"]:
        st.info(f"Waiting for: {cache['pending_question']}")
    if st.button("New conversation", use_container_width=True):
        assistant.reset()
        ss.history, ss.prefill, ss.prefill_source, ss.prediction = [], {}, {}, None
        st.rerun()

    st.subheader("Status")
    st.caption("Neo4j: " + ("connected" if assistant.graph.get() is not None else assistant.graph.error or "not connected"))
    st.caption(f"Log: logs/turns.jsonl · session {assistant.session_id}")


# ---------------------------------------------------------------------------------------------- chat helpers
def graph_dot(graph: dict) -> str:
    colors = {"Driver": "#9ecae1", "Constructor": "#fdae6b", "Race": "#a1d99b", "Circuit": "#bcbddc",
              "Season": "#d9d9d9", "Result": "#fdd0a2", "Qualifying": "#c7e9c0", "PitStop": "#fcbba1",
              "Status": "#e5e5e5"}
    lines = ["digraph G {", 'rankdir=LR; node [shape=box, style="rounded,filled", fontsize=10]; edge [fontsize=9];']
    for n in graph["nodes"]:
        label = f'{n["label"]}\\n{n["name"]}'.replace('"', "'")
        lines.append(f'"{n["id"]}" [label="{label}", fillcolor="{colors.get(n["label"], "#ffffff")}"];')
    for e in graph["edges"]:
        lines.append(f'"{e["source"]}" -> "{e["target"]}" [label="{e["type"]}"];')
    lines.append("}")
    return "\n".join(lines)


def render_trace(turn: dict):
    r = turn.get("retrieval") or {}
    with st.expander("Retrieval trace", expanded=False):
        c1, c2 = st.columns(2)
        c1.markdown(f"**Intent:** `{turn['intent']}`  \n**Classifier label:** `{turn['label']}`  \n"
                    f"**Template:** `{r.get('template')}`  \n**Status:** `{r.get('status')}`")
        if turn.get("resolved_from"):
            c1.caption(f"Answer to the clarifying question: {turn['resolved_from']}")
        c2.markdown("**Entities (after the session cache)**")
        c2.json(turn.get("entities") or {}, expanded=False)
        st.markdown("**Cypher**")
        st.code(r.get("cypher") or "", language="cypher")
        st.markdown("**Parameters**")
        st.json(r.get("params") or {}, expanded=False)
        rows = r.get("rows") or []
        st.markdown(f"**Raw rows** ({len(rows)})")
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        g = r.get("graph") or {}
        if g.get("kind") == "graph" and g.get("nodes"):
            st.markdown("**Subgraph**")
            st.graphviz_chart(graph_dot(g), use_container_width=True)
            t1, t2, t3 = st.tabs(["Nodes", "Edges", "Statements"])
            t1.dataframe(pd.DataFrame([{"id": n["id"], "label": n["label"], "name": n["name"]} for n in g["nodes"]]),
                         use_container_width=True, hide_index=True)
            t2.dataframe(pd.DataFrame(g["edges"]), use_container_width=True, hide_index=True)
            t3.code("\n".join(g["statements"]), language="text")


def render_answer(a: dict):
    st.markdown(f"**`{a['model']}`**")
    if a.get("error"):
        st.error(API_ERROR)
        st.caption("Direct reading of the retrieved rows:")
        st.markdown(a["text"])
    else:
        st.markdown(a["ui_text"])
    tok = a.get("tokens") or {}
    st.caption(f"{a.get('latency', 0):.2f} s · {tok.get('input', 0)} in / {tok.get('output', 0)} out tokens")


def render_assistant(out: dict, idx: int):
    turn, answers = out["turn"], out["answers"]
    kind = turn["kind"]
    if kind in ("refuse", "rephrase", "clarify", "error"):
        (st.warning if kind == "refuse" else st.info if kind != "error" else st.error)(turn["text"])
        if kind == "error" and show_trace and turn.get("retrieval"):
            render_trace(turn)
        return
    if kind == "predict":
        names = turn.get("entities") or {}
        st.success(f"Prediction request for {', '.join(names.get('drivers', []))} at "
                   f"{(names.get('race') or {}).get('year')} {(names.get('race') or {}).get('name')}. "
                   "The prediction view is pre-filled with these values.")
        if st.button("Open prediction view", key=f"open_pred_{idx}"):
            load_prefill(turn)
            ss.goto_prediction = True
            st.rerun()
        return
    if kind == "no_data":
        st.info(turn["text"])
    else:
        cols = st.columns(len(answers)) if answers else []
        for col, a in zip(cols, answers):
            with col:
                render_answer(a)
    if show_trace:
        render_trace(turn)


def load_prefill(turn: dict):
    pre = dict(turn.get("prefill") or {})
    ss.prefill = pre
    ss.prefill_source = {k: "your message" for k in pre if k not in ("race_id", "driver_id", "constructor_id")}
    ss.prefill_source.update({k: "your message" for k in ("race_id", "driver_id") if k in pre})
    ss.prediction = None
    for k in list(ss.keys()):             # drop old form widgets so the new values show
        if str(k).startswith("pf_"):
            del ss[k]


# ---------------------------------------------------------------------------------------------- chat view
def chat_view():
    logo, title = st.columns([1, 5], vertical_alignment="center")
    logo.image(LOGO, use_container_width=True)
    title.title("F1 Podium Prediction Assistant")
    title.markdown(f'<div class="f1-tagline">{TAGLINE}</div>', unsafe_allow_html=True)
    st.caption("Answers come only from the knowledge graph rows. Points are Grand Prix only (sprints excluded); "
               "missing values are absent, not zero.")
    for i, h in enumerate(ss.history):
        if h["role"] == "user":
            with st.chat_message("user", avatar=USER_AVATAR):
                user_bubble()
                st.markdown(h["text"])
        else:
            with st.chat_message("assistant", avatar=BOT_AVATAR):
                bot_bubble()
                render_assistant(h["out"], i)

    msg = st.chat_input("e.g. How many podiums did Leclerc get in 2022?")
    if msg:
        ss.history.append({"role": "user", "text": msg})
        with st.chat_message("user", avatar=USER_AVATAR):       # show the question right away
            user_bubble()
            st.markdown(msg)
        with st.chat_message("assistant", avatar=BOT_AVATAR):   # loading indicator inside the bot's bubble
            bot_bubble()
            with st.spinner("Checking the knowledge graph and asking both models…"):
                out = assistant.chat(msg, [model_a, model_b], prompt_style=style)
        ss.history.append({"role": "assistant", "out": out})
        if out["turn"]["kind"] == "predict":
            load_prefill(out["turn"])
            ss.goto_prediction = True
        st.rerun()


# ---------------------------------------------------------------------------------------------- prediction view
def shap_figure(contribs: dict):
    import matplotlib.pyplot as plt
    items = contribs["up"] + contribs["down"]
    items = sorted(items, key=lambda c: c["shap"])
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(items) + 1))
    labels = [f'{c["feature"]} = {"missing" if c["value"] is None else round(c["value"], 3)}' for c in items]
    ax.barh(labels, [c["shap"] for c in items], color=["#2b8cbe" if c["shap"] > 0 else "#e34a33" for c in items])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP contribution to the model score")
    ax.set_title("Local SHAP: features that moved this score")
    fig.tight_layout()
    return fig


def lime_figure(lime: dict):
    import matplotlib.pyplot as plt
    w = sorted(lime["weights"], key=lambda r: r["weight"])
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(w) + 1))
    ax.barh([r["rule"] for r in w], [r["weight"] for r in w],
            color=["#2b8cbe" if r["weight"] > 0 else "#e34a33" for r in w])
    ax.axvline(0, color="black", lw=0.8)
    r2 = lime.get("local_r2")
    ax.set_title("LIME (local surrogate" + (f", R² = {r2:.2f})" if r2 is not None else ")"))
    fig.tight_layout()
    return fig


def _src(key):
    return ss.prefill_source.get(key)


def prediction_view():
    from app import prediction_service as PS

    logo, title = st.columns([1, 5], vertical_alignment="center")
    logo.image(LOGO, use_container_width=True)
    title.title("Podium prediction")
    st.caption("Saved Milestone 1 logistic regression, scored on pre-race information only. "
               "Gray values are defaults taken from the data: leave them or type your own.")
    spec = PS.form_spec()
    pre = ss.prefill
    info = spec["race_info"]

    c1, c2 = st.columns(2)
    race_pre = pre.get("race_id")
    season_default = info[race_pre]["year"] if race_pre in info else spec["seasons"][0]
    season = c1.selectbox("Season", spec["seasons"], index=spec["seasons"].index(season_default), key="pf_season",
                          help="Seasons available in the Milestone 1 data.")
    race_opts = spec["races_by_season"][season]
    race_ids = [r for r, _ in race_opts]
    race_id = c1.selectbox("Grand Prix", race_ids, format_func=dict(race_opts).get, key="pf_race",
                           index=race_ids.index(race_pre) if race_pre in race_ids else 0,
                           help="The race to score. Only races before it feed the form and standings features.")
    drivers = PS.drivers_for_season(season)
    if pre.get("driver_id") and pre["driver_id"] not in drivers:
        drivers = {pre["driver_id"]: spec["drivers"][pre["driver_id"]], **drivers}
    driver_ids = list(drivers)
    driver_id = c2.selectbox("Driver", driver_ids, format_func=drivers.get, key="pf_driver",
                             index=driver_ids.index(pre["driver_id"]) if pre.get("driver_id") in driver_ids else 0,
                             help="Drivers who raced in this season.")
    stored = PS.defaults_for(race_id, driver_id)
    cons = spec["constructors"]
    cons_ids = sorted(cons, key=cons.get)
    con_default = pre.get("constructor_id") or stored.get("constructor_id")
    constructor_id = c2.selectbox("Constructor", cons_ids, format_func=cons.get, key="pf_con",
                                  index=cons_ids.index(con_default) if con_default in cons_ids else 0,
                                  help="Default: the team in the stored entry, else the driver's latest team "
                                       "before this race.")
    if con_default and not pre.get("constructor_id"):
        c2.caption(f"Default from the data: {cons.get(con_default)}")

    rng = spec["ranges"]
    st.markdown("**Pre-race entry**")
    g1, g2 = st.columns(2)

    def num_field(col, key, label, r, default):
        typed = pre.get(key)
        ph = f"default {default}" if default is not None else "required" if key == "grid" else "empty = unknown"
        v = col.number_input(f"{label} ({r['unit']})", min_value=r["min"], max_value=r["max"], step=1,
                             value=typed, placeholder=ph, help=r["help"], key=f"pf_{key}")
        if typed is not None and _src(key):
            col.caption(f"From {_src(key)}")
        return v if v is not None else default

    grid = num_field(g1, "grid", "Grid position", rng["grid"], stored.get("grid"))
    quali = num_field(g2, "quali_pos", "Qualifying position", rng["quali_pos"], stored.get("quali_pos"))
    t1, t2, t3 = st.columns(3)
    times = {}
    for col, k in zip((t1, t2, t3), ("q1", "q2", "q3")):
        d = stored.get(k)
        v = col.text_input(f"{k.upper()} time ({rng['lap_time']['unit']})", value="",
                           placeholder=f"default {d}" if d else "empty = no time", help=rng["lap_time"]["help"],
                           key=f"pf_{k}")
        times[k] = v.strip() or d

    p1, p2 = st.columns([1, 1])
    exp_model = p1.selectbox("Explanation model", [m["key"] for m in ENABLED], format_func=MODEL_LABEL.get,
                             key="pf_model")
    use_lime = p2.toggle("Also compute LIME (slower)", value=True, key="pf_lime")
    if st.button("Predict", type="primary"):
        raw = {"race_id": race_id, "driver_id": driver_id, "constructor_id": constructor_id,
               "grid": grid, "quali_pos": quali, **times}
        with st.spinner("Building pre-race features, scoring, explaining…"):
            ss.prediction = assistant.explain_prediction(raw, exp_model, lime=use_lime, prompt_style=style)

    out = ss.prediction
    if not out:
        return
    if out["errors"]:
        st.error("Prediction refused: the inputs are not valid, so no probability is shown.")
        for e in out["errors"]:
            st.markdown(f"- {e}")
        return

    pkg, pred = out["pkg"], out["pkg"]["prediction"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model score", f'{pred["probability"]:.3f}', help="A ranking score, not a calibrated probability.")
    m2.metric("Threshold", f'{pred["threshold"]:.3f}', help="Chosen on the validation set in Milestone 1.")
    m3.metric("Predicted class", pred["class"])
    af = out["actual_finish"]
    m4.metric("Actual finish", f"P{af}" if af else "not in data",
              help="Shown for comparison only; it never enters the model or the LLM prompt.")
    if pred.get("missing_features"):
        st.caption("Filled by the model's imputer: " + ", ".join(pred["missing_features"]))
    if out.get("graph_status"):
        st.caption(f"Graph facts unavailable: {out['graph_status']}")

    left, right = st.columns(2)
    with left:
        tabs = st.tabs(["SHAP", "LIME"])
        with tabs[0]:
            st.pyplot(shap_figure(pkg["contributions"]))
            st.dataframe(pd.DataFrame([{"feature": c["feature"], "value": c["value"], "shap": round(c["shap"], 4),
                                        "pushes": c["pushes"]} for c in pkg["contributions"]["up"] +
                                       pkg["contributions"]["down"]]), hide_index=True, use_container_width=True)
        with tabs[1]:
            if out.get("lime"):
                st.pyplot(lime_figure(out["lime"]))
            else:
                st.caption("LIME was not computed.")
    with right:
        exp = out["explanation"]
        st.markdown(f"**Explanation by `{exp['model']}`**")
        if exp.get("error"):
            st.error(API_ERROR)
            st.caption("Direct reading of the model output:")
        st.markdown((exp["text"]).replace("\n", "  \n"))
        tok = exp.get("tokens") or {}
        st.caption(f"{exp.get('latency', 0):.2f} s · {tok.get('input', 0)} in / {tok.get('output', 0)} out tokens")
    with st.expander("Model inputs (29 features)"):
        st.dataframe(pd.DataFrame([out["features"]]).T.rename(columns={0: "value"}), use_container_width=True)
    with st.expander("Prompt sent to the LLM"):
        st.code(exp.get("prompt") or "", language="text")


if ss.view == "Chat":
    chat_view()
else:
    prediction_view()
