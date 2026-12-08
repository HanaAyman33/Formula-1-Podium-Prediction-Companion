"""End-to-end tests of the Streamlit app, run headless with Streamlit's AppTest (no browser).

    python -m pytest -q tests/test_streamlit_app.py            # needs Neo4j running + GROQ_API_KEY in .env
    python -m pytest -q tests/test_streamlit_app.py -k refus   # one test

Each test opens a fresh app session, types into the chat box / fills the prediction form exactly as a user
would, and checks both what the app stored (session state) and what it rendered (labels, warnings, metrics).
Skipped automatically when Neo4j is not reachable. Live LLM calls are made (about 2 per chat message).
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
LOG = ROOT / "logs" / "turns.jsonl"
TIMEOUT = 300                                  # first run loads MiniLM, SHAP + LIME + LLM take a while


def _neo4j_up() -> bool:
    try:
        from neo4j import GraphDatabase
        cfg = dict(l.strip().split("=", 1) for l in open(ROOT / "retrieval" / "config.txt") if "=" in l)
        d = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
        d.verify_connectivity()
        d.close()
        return True
    except Exception:                          # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _neo4j_up(), reason="Neo4j is not running (start the Milestone2 instance)")


# ---------------------------------------------------------------------------------------------- helpers
def start():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def send(at, msg):
    """Type msg into the chat box; return the assistant's stored output for that turn."""
    at.chat_input[0].set_value(msg).run()
    assert not at.exception, at.exception
    last = at.session_state.history[-1]
    assert last["role"] == "assistant"
    return last["out"]


def texts(elements):
    return " ".join(str(e.value) for e in elements)


def cache(at):
    return at.session_state.assistant.chat_session.cache_view()


def button(at, label):
    return next(b for b in at.button if b.label == label)


# ---------------------------------------------------------------------------------------------- chat view
def test_answer_two_models_and_trace():
    at = start()
    out = send(at, "How many podiums did Leclerc get in 2022?")
    t = out["turn"]
    assert t["kind"] == "answer" and t["intent"] == "driver_stats"
    r = t["retrieval"]
    assert r["status"] == "ok" and r["cypher"] and r["rows"], "trace needs Cypher and rows"
    assert r["params"]["driverId"] == 844 and r["params"]["year"] == 2022
    assert len(out["answers"]) == 2, "model A and model B should both answer"
    shown = texts(at.markdown)
    for a in out["answers"]:
        assert a["model"] in shown, f"answer not labelled with its model id {a['model']}"
        assert not a["error"], f"{a['model']}: API error (check GROQ_API_KEY)"
    assert any("Retrieval trace" in e.label for e in at.expander), "retrieval trace missing"


def test_follow_ups_use_the_cache():
    at = start()
    send(at, "How many podiums did Leclerc get in 2022?")
    t = send(at, "And in 2020?")["turn"]
    assert t["kind"] == "answer" and t["intent"] == "driver_stats"
    assert cache(at)["entities"]["season"] == 2020
    assert cache(at)["entities"]["drivers"] == ["Charles Leclerc"]
    send(at, "What about Norris?")
    assert cache(at)["entities"]["drivers"] == ["Lando Norris"]
    assert cache(at)["entities"]["season"] == 2020          # unchanged
    t = send(at, "How many poles did he get in 2021?")["turn"]
    assert t["intent"] == "qualifying" and cache(at)["entities"]["drivers"] == ["Lando Norris"]


def test_clarifying_question_in_the_same_thread():
    at = start()
    t = send(at, "How many points did Schumacher score?")["turn"]
    assert t["kind"] == "clarify" and "Michael Schumacher" in t["question"]
    assert t["question"] in texts(at.info), "clarifying question not shown in the chat"
    t = send(at, "Michael")["turn"]
    assert t["kind"] == "answer"
    assert cache(at)["entities"]["drivers"] == ["Michael Schumacher"]


def test_out_of_scope_refusal_without_trace_keeps_cache():
    at = start()
    send(at, "How many podiums did Leclerc get in 2022?")
    n_traces = sum("Retrieval trace" in e.label for e in at.expander)
    t = send(at, "Who won the 2022 Champions League?")["turn"]
    assert t["kind"] == "refuse" and t["retrieval"] is None
    assert any("only answer" in w.value for w in at.warning), "refusal not shown"
    assert sum("Retrieval trace" in e.label for e in at.expander) == n_traces, "a refusal must not add a trace"
    assert cache(at)["entities"]["drivers"] == ["Charles Leclerc"], "refusal must not clear the cache"


def test_empty_result_says_no_data():
    at = start()
    out = send(at, "How many points did Leclerc score in 1960?")
    assert out["turn"]["kind"] == "no_data"
    assert "no data" in texts(at.info).lower()
    assert all(a["tokens"]["input"] == 0 for a in out["answers"]), "the LLM must not be called for empty rows"


def test_graph_answer_has_subgraph_tables():
    at = start()
    t = send(at, "Who won the 2019 German Grand Prix?")["turn"]
    g = t["retrieval"]["graph"]
    assert g and g["kind"] == "graph" and g["nodes"] and g["edges"]
    assert any(s.startswith("(Result)-[:") for s in g["statements"])
    assert any(tab.label == "Statements" for tab in at.tabs), "node / edge / statement tabs missing"


def test_every_turn_is_logged():
    before = sum(1 for _ in open(LOG)) if LOG.exists() else 0
    at = start()
    send(at, "How many points did Ferrari score in 2018?")
    lines = open(LOG, encoding="utf-8").read().splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    for k in ("message", "intent", "entities", "template", "cypher", "rows", "answers"):
        assert k in rec, f"log line has no '{k}'"
    a = rec["answers"][0]
    for k in ("model", "prompt", "answer", "latency", "tokens"):
        assert k in a, f"logged answer has no '{k}'"


def test_api_failure_shows_only_api_connection_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")        # .env does not override an existing variable
    at = start()
    out = send(at, "How many podiums did Leclerc get in 2022?")
    assert out["answers"] and all(a["error"] and a["ui_text"] == "API connection error" for a in out["answers"])
    assert all("11" in a["text"] for a in out["answers"]), "fallback must read the retrieved rows"
    assert "API connection error" in texts(at.error)


# ---------------------------------------------------------------------------------------------- prediction view
def test_prediction_from_chat_is_prefilled_and_scored():
    at = start()
    t = send(at, "Predict Norris at the 2024 Miami GP starting from P3")["turn"]
    assert t["kind"] == "predict" and t["prefill"]["grid"] == 3
    at.run()                                       # the app switches to the prediction view
    assert at.session_state.view == "Prediction"
    assert at.number_input(key="pf_grid").value == 3, "grid not pre-filled from the message"
    button(at, "Predict").click().run()
    assert not at.exception, at.exception
    p = at.session_state.prediction
    assert p and not p["errors"], p and p["errors"]
    pred = p["pkg"]["prediction"]
    assert 0 <= pred["probability"] <= 1 and pred["class"] in ("podium", "not podium")
    labels = [m.label for m in at.metric]
    for want in ("Model score", "Threshold", "Predicted class", "Actual finish"):
        assert want in labels, f"metric '{want}' missing"
    assert p["pkg"]["contributions"]["up"] or p["pkg"]["contributions"]["down"], "no SHAP contributions"
    exp = p["explanation"]
    assert not exp["error"], "explanation API error"
    assert "actual_finish" not in exp["prompt"] and "Actual finish" not in exp["prompt"]


def test_invalid_prediction_input_is_refused():
    at = start()
    at.sidebar.radio(key="view").set_value("Prediction").run()
    at.text_input(key="pf_q1").set_value("abc").run()
    button(at, "Predict").click().run()
    assert not at.exception, at.exception
    p = at.session_state.prediction
    assert p["errors"], "a malformed lap time must be refused"
    assert any("refused" in e.value.lower() for e in at.error)
    assert not [m for m in at.metric if m.label == "Model score"], "no score may be shown for invalid input"


def test_grid_input_cannot_exceed_the_data_range():
    at = start()
    at.sidebar.radio(key="view").set_value("Prediction").run()
    grid = at.number_input(key="pf_grid")
    assert grid.proto.has_max and grid.proto.max <= 40, f"grid max {grid.proto.max} is not a data-justified range"
    assert grid.proto.min == 0, "grid must allow 0 (pit-lane start)"
