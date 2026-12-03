"""Member 4: the whole chat flow in one headless object (the Streamlit page only draws what this returns).

    a = Assistant()                                    # opens Neo4j from retrieval/config.txt when it can
    out = a.chat("Who won the 2019 German Grand Prix?", models=["gpt_oss_20b", "qwen3_8_27b"])
    out["turn"]      # session turn: kind, intent, entities, retrieval {template, cypher, params, rows, graph}, cache
    out["answers"]   # one llm.answer() result per model (text, ui_text, model, latency, tokens, prompt)

message -> classify + extract (nlu) -> session cache / clarification (app.session) -> Cypher template on Neo4j
(retrieval.retrieve) -> grounded answer from the rows only (llm.answer) -> log line (app.turn_log)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "retrieval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.session import ChatSession, llm_question  # noqa: E402
from app.turn_log import chat_record, log_turn, new_session_id, prediction_record  # noqa: E402

NO_DATA = "The knowledge graph has no data for that question"


class Graph:
    """Lazily opened Neo4j driver + session. `error` holds a short reason when the graph is unreachable."""

    def __init__(self):
        self.driver = self.session = None
        self.error = None
        self._last_try = 0.0

    def get(self):
        if self.session is not None:
            return self.session
        if self.error and time.monotonic() - self._last_try < 20:      # don't retry a dead server on every rerun
            return None
        self._last_try = time.monotonic()
        try:
            from neo4j import GraphDatabase
            from Create_kg import read_config
            cfg = read_config()
            self.driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
            self.driver.verify_connectivity()
            self.session = self.driver.session(database=cfg.get("DATABASE") or None)
            self.error = None
        except FileNotFoundError:
            self.error = "retrieval/config.txt is missing (copy config.example.txt and fill in the Neo4j login)."
        except Exception as exc:                      # noqa: BLE001 - shown as a status line, never as an answer
            self.error = f"Neo4j is not reachable ({type(exc).__name__})."
            self.close()
        return self.session

    def close(self):
        try:
            if self.session is not None:
                self.session.close()
            if self.driver is not None:
                self.driver.close()
        finally:
            self.driver = self.session = None


def scope_note(turn: dict) -> str:
    r = turn.get("retrieval") or {}
    params = {k: v for k, v in (r.get("params") or {}).items() if v is not None}
    return (f"{r.get('template')} retrieval with validated parameters: "
            f"{json.dumps(params, ensure_ascii=False, sort_keys=True, default=str)}")


class Assistant:
    def __init__(self, graph: Graph | None = None, log: bool = True):
        self.graph = graph or Graph()
        self.session_id = new_session_id()
        self.log = log
        self.chat_session = ChatSession(self._retrieve)

    # retrieval with the shared Neo4j session
    def _retrieve(self, intent, params, message):
        from retrieve import retrieve
        session = self.graph.get()
        if session is None:
            return {"status": "error", "empty": False, "message": self.graph.error, "template": None,
                    "cypher": None, "params": params, "rows": [], "graph": None}
        out = retrieve(intent, params, message=message, session=session)
        if out.get("status") == "error":            # a dropped connection: reopen once on the next turn
            self.graph.close()
        return out

    def reset(self):
        self.chat_session.reset()

    def chat(self, message: str, models: list[str], prompt_style: str = "zero_shot") -> dict:
        from llm import answer

        turn = self.chat_session.handle(message)
        answers = []
        if turn["kind"] in ("answer", "no_data"):
            r = turn["retrieval"]
            question = llm_question(turn)
            turn["llm_question"] = question
            for key in dict.fromkeys(models):          # same model twice -> one call
                a = answer(key, question, turn["intent"], turn.get("entities") or {}, r["rows"],
                           scope_note=scope_note(turn), prompt_style=prompt_style)
                a["model_key"] = key
                answers.append(a)
            if turn["kind"] == "no_data":
                turn["text"] = NO_DATA
        if self.log:
            log_turn(chat_record(self.session_id, turn, answers, prompt_style))
        return {"turn": turn, "answers": answers}

    def explain_prediction(self, inputs: dict, model_key: str, lime: bool = True, prompt_style: str = "zero_shot"):
        """Validate -> score -> explain. Invalid input is refused before the model runs."""
        from app import prediction_service as PS
        from llm import explain

        clean, errors = PS.validate(inputs)
        if errors:
            if self.log:
                log_turn(prediction_record(self.session_id, inputs, None, None, errors))
            return {"errors": errors, "inputs": clean}
        out = PS.run(clean, self.graph.get(), lime=lime)
        exp = explain(model_key, out["pkg"], prompt_style=prompt_style)
        exp["model_key"] = model_key
        out.update(errors=[], inputs=clean, explanation=exp, graph_status=self.graph.error)
        if self.log:
            log_turn(prediction_record(self.session_id, clean, out["pkg"], exp))
        return out
