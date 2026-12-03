
"""Small, headless Groq client wrapper with a uniform failure result."""

import os
import re
import time
import logging
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from .config import MAX_TOKENS, REASONING_EFFORT, RETRIES, TEMPERATURE, TIMEOUT

logger = logging.getLogger(__name__)


def _error_category(exc: Exception, response_received: bool) -> str:
    """Classify failures without relying on provider error text."""
    if isinstance(exc, AuthenticationError):
        return "authentication"
    if isinstance(exc, BadRequestError) or isinstance(exc, TypeError):
        return "request_validation"
    if isinstance(exc, RateLimitError):
        return "rate_limit"
    if isinstance(exc, APITimeoutError):
        return "timeout"
    if isinstance(exc, APIConnectionError):
        return "connection"
    return "response_parsing" if response_received else "request"


def _visible_content(content: str | None) -> str:
    """Remove reasoning blocks and return only user-facing completion content."""
    text = content or ""
    text = re.sub(
        r"<think\b[^>]*>.*?</think\s*>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"<think\b[^>]*>.*$",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    # gpt-oss sometimes appends raw citation markers such as 【{"driver": ...}】: drop them, the trace shows the rows.
    text = re.sub(r"\s*【[^】]*】", "", text)
    # Keep line breaks: answers use Markdown lists/tables and the explanation needs one section per line.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _safe_cause(exc: Exception) -> str:
    """Exception class (and the class + text of a network cause) for the log; never the provider message,
    which can echo the request or the key."""
    cause = exc.__cause__ or exc.__context__
    text = type(exc).__name__
    if cause is not None and isinstance(cause, OSError):
        text += f"; cause {type(cause).__name__}: {cause}"
    return text


def _request_options(model_id: str) -> dict[str, Any]:
    """Reasoning controls per model family. gpt-oss takes reasoning_effort low/medium/high; Qwen3 on Groq does not
    accept 'low', so it only gets reasoning_format=hidden (sending 'low' would turn every Qwen call into an error)."""
    if model_id.startswith("openai/gpt-oss-"):
        return {"reasoning_effort": REASONING_EFFORT, "extra_body": {"include_reasoning": False}}
    if model_id.startswith("qwen/"):
        return {"extra_body": {"reasoning_format": "hidden"}}
    return {}


def complete(model_id: str, prompt: str) -> dict[str, Any]:
    """
    Call Groq and return text, usage, and diagnostics.

    Provider errors are not exposed to the UI.
    """
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    key = os.getenv("GROQ_API_KEY")

    if not key or not key.strip():
        logger.error("API connection error")
        return {
            "error": True,
            "text": "",
            "latency": 0.0,
            "tokens": {"input": 0, "output": 0},
            "finish_reason": None,
            "raw_content_length": 0,
            "visible_content_length": 0,
            "error_category": "missing_key",
        }

    key = key.strip()
    start = time.perf_counter()
    last_category = "request"

    for attempt in range(RETRIES + 1):
        response_received = False
        try:
            # Groq-only fields go through extra_body (the OpenAI SDK has no typed kwargs for them).
            request_options = _request_options(model_id)

            response = OpenAI(
                api_key=key,
                base_url="https://api.groq.com/openai/v1",
                timeout=TIMEOUT,
            ).chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                **request_options,
            )
            response_received = True

            choice = response.choices[0]

            raw_content = choice.message.content or ""
            content = _visible_content(raw_content)
            usage = response.usage
            finish_reason = getattr(choice, "finish_reason", None)

            tokens = {
                "input": int(usage.prompt_tokens),
                "output": int(usage.completion_tokens),
            }

            diagnostics = {
                "finish_reason": finish_reason,
                "raw_content_length": len(raw_content),
                "visible_content_length": len(content),
            }

            incomplete = finish_reason == "length"
            failed = incomplete or not bool(content)
            error_category = "incomplete_response" if incomplete else (
                "empty_response" if failed else None
            )
            if failed:
                logger.warning("API connection error")

            return {
                "error": failed,
                "text": "" if failed else content,
                "latency": time.perf_counter() - start,
                "tokens": tokens,
                "error_category": error_category,
                **diagnostics,
            }

        except Exception as exc:
            last_category = _error_category(exc, response_received)
            logger.error("API connection error (category=%s, attempt %d, %s)",
                         last_category, attempt + 1, _safe_cause(exc))
            if attempt == RETRIES:
                break

    return {
        "error": True,
        "text": "",
        "latency": time.perf_counter() - start,
        "tokens": {"input": 0, "output": 0},
        "finish_reason": None,
        "raw_content_length": 0,
        "visible_content_length": 0,
        "error_category": last_category,
    }
