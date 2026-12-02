"""Adapter for eval/run_testsets.py's `fn(question, retrieval_dict) -> str` interface."""
import json
from typing import Any

from . import answer
from .config import MODELS
from .fallback import NO_DATA_MESSAGE

_EVAL_MODEL_KEY = next(model["key"] for model in MODELS if model.get("role") == "small")


def answer_for_eval(question: str, retrieval: dict[str, Any]) -> str:
    """Call the app contract and return generated/fallback content for evaluator scoring."""
    if retrieval.get("empty"):
        # The QA evaluator compares the retrieval contract's fixed message, including punctuation.
        return retrieval.get("message") or NO_DATA_MESSAGE
    # Evaluator provides the retrieval result (which does not include intent/entities).
    template = retrieval.get("template") or ""
    intent = template.partition(".")[0]
    params = {key: value for key, value in (retrieval.get("params") or {}).items() if value is not None}
    scope = (f"{template} retrieval with validated parameters: "
             f"{json.dumps(params, ensure_ascii=False, sort_keys=True, default=str)}")
    result = answer(_EVAL_MODEL_KEY, question, intent, {}, retrieval.get("rows", []),
                    scope_note=scope)
    return result["text"]
