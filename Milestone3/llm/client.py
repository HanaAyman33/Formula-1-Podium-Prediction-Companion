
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


def _safe_error_message(exc: Exception, key: str | None) -> str:
    """Return a short diagnostic with credentials and bearer tokens redacted."""
    messages = [str(exc)]
    cause = exc.__cause__ or exc.__context__
    if cause is not None:
        messages.append(f"cause {type(cause).__name__}: {cause}")
    message = "; ".join(part for part in messages if part)
    if key:
        message = message.replace(key, "[REDACTED]")
    message = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+|bearer\s+)[^\s,;]+",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)(https?://)[^/@\s]+:[^/@\s]+@",
        r"\1[REDACTED]@",
        message,
    )
    message = re.sub(r"\b(?:gsk_|sk-)[A-Za-z0-9_-]{8,}\b", "[REDACTED]", message)
    return " ".join(message.split())[:240]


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
    return re.sub(r"\s{2,}", " ", text).strip()


def complete(model_id: str, prompt: str) -> dict[str, Any]:
    """
    Call Groq and return text, usage, and diagnostics.

    Provider errors are not exposed to the UI.
    """
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    key = os.getenv("GROQ_API_KEY")

    if not key or not key.strip():
        logger.error(
            "Groq request failed category=missing_key error_type=MissingAPIKey "
            "message=GROQ_API_KEY is not configured"
        )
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
            request_options: dict[str, Any] = {"reasoning_effort": REASONING_EFFORT}
            groq_options: dict[str, Any] = {}
            if model_id.startswith("openai/gpt-oss-"):
                groq_options["include_reasoning"] = False
            elif model_id.startswith("qwen/"):
                groq_options["reasoning_format"] = "hidden"
            if groq_options:
                # The installed OpenAI SDK does not expose these Groq fields
                # as typed kwargs; extra_body serializes them for the endpoint.
                request_options["extra_body"] = groq_options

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
                logger.warning(
                    "Groq response unusable category=%s finish_reason=%s "
                    "output_tokens=%d raw_content_length=%d visible_content_length=%d",
                    error_category,
                    finish_reason,
                    tokens["output"],
                    len(raw_content),
                    len(content),
                )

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
            logger.error(
                "Groq request failed category=%s error_type=%s message=%s",
                last_category,
                type(exc).__name__,
                _safe_error_message(exc, key),
            )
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
