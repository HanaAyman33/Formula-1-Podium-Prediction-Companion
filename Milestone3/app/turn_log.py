"""One JSON line per turn: message, intent, entities, template, Cypher, rows, prompt, answer, model, latency, tokens.

Default file: Milestone3/logs/turns.jsonl (override with F1_TURN_LOG). The folder is git-ignored.
The prediction's actual finish is never written into a logged prompt (the prompt is the LLM's input only).
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

LOG_FILE = Path(os.environ.get("F1_TURN_LOG", Path(__file__).resolve().parents[1] / "logs" / "turns.jsonl"))
_LOCK = threading.Lock()


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]


def _answer_record(a: dict) -> dict:
    return {"model": a.get("model"), "model_key": a.get("model_key"), "prompt": a.get("prompt"),
            "answer": a.get("text"), "shown": a.get("ui_text"), "api_error": a.get("error"),
            "used_fallback": a.get("used_fallback"), "latency": a.get("latency"), "tokens": a.get("tokens")}


def chat_record(session_id: str, turn: dict, answers: list[dict], prompt_style: str) -> dict:
    r = turn.get("retrieval") or {}
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": session_id,
        "view": "chat",
        "message": turn.get("message"),
        "kind": turn.get("kind"),
        "classifier_label": turn.get("label"),
        "intent": turn.get("intent"),
        "entities": turn.get("entities"),
        "cache": turn.get("cache"),
        "clarifying_question": turn.get("question"),
        "template": r.get("template"),
        "cypher": r.get("cypher"),
        "params": r.get("params"),
        "rows": r.get("rows"),
        "retrieval_status": r.get("status"),
        "prompt_style": prompt_style,
        "answers": [_answer_record(a) for a in answers],
        "shown_text": turn.get("text"),
    }


def prediction_record(session_id: str, inputs: dict, pkg: dict | None, explanation: dict | None,
                      errors: list[str] | None = None) -> dict:
    pred = (pkg or {}).get("prediction") or {}
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": session_id,
        "view": "prediction",
        "message": None,
        "intent": "predict_podium",
        "entities": inputs,
        "refused": bool(errors),
        "errors": errors or [],
        "probability": pred.get("probability"),
        "threshold": pred.get("threshold"),
        "class": pred.get("class"),
        "contributions": (pkg or {}).get("contributions"),
        "graph_queries": [q.get("template") if isinstance(q, dict) else q for q in (pkg or {}).get("queries", [])],
        "answers": [_answer_record(explanation)] if explanation else [],
    }


def log_turn(record: dict, path: Path | None = None) -> None:
    path = Path(path or LOG_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _LOCK, path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
