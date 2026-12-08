
"""Grounded answer and prediction explanation interface for the application layer."""

import re
import json
from typing import Any

from . import client as _client
from .config import MODELS
from .fallback import NO_DATA_MESSAGE, direct_reading, explanation_reading

PERSONA = ("You are a careful Formula 1 assistant. Use only supplied evidence for factual claims. "
           "Never invent names, numbers, statistics, counts, or facts; preserve numeric values exactly.")

_DEMONSTRATIONS = (
    ("QA-002", "How many races did Lewis Hamilton win in 2015?", [{"driver": "Lewis Hamilton", "season": 2015, "wins": 10, "podiums": 17, "races_entered": 19}], "Scope: Grand Prix wins in the 2015 season (sprints excluded).\nLewis Hamilton won 10 races in 2015."),
    ("QA-005", "How many points did Ferrari score in 2018?", [{"constructor": "Ferrari", "season": 2018, "points": 571.0, "races": 21}], "Scope: Grand Prix points in the 2018 season (sprint points excluded).\nFerrari scored 571.0 points in 2018."),
    ("QA-007", "How reliable were Mercedes from 2014 to 2020?", [{"constructor": "Mercedes", "entries": 276, "classified_finishes": 259, "retirements": 17, "mechanical_retirements": 14, "finish_rate_pct": 93.8}], "Scope: Mercedes Grand Prix entries from 2014 to 2020 (sprints excluded).\nMercedes had a 93.8% finish rate: 276 entries, 259 classified finishes, 17 retirements, and 14 mechanical retirements."),
)


def build_answer_prompt(question, intent, entities, rows, scope_note="", prompt_style="zero_shot"):
    """Build a grounded prompt without altering evidence rows."""
    style = prompt_style.casefold()
    if style not in {"zero_shot", "few_shot"}:
        raise ValueError("prompt_style must be 'zero_shot' or 'few_shot'")
    scope = "Figures are Grand Prix only; sprint races and sprint points are excluded. Missing values are absent, not zero."
    if scope_note:
        scope += " " + scope_note
    few = style == "few_shot"
    # Few-shot: the demonstrations come first and are labelled as examples, so the current question and its rows
    # are the last thing before the task and cannot be confused with demonstration evidence.
    sections = [f"PERSONA\n{PERSONA}"]
    if few:
        rendered = [f"{case}\nQuestion: {q}\nRetrieved rows:\n{json.dumps(rs, ensure_ascii=False, indent=2)}\nGrounded answer: {a}" for case, q, rs, a in _DEMONSTRATIONS]
        sections.append("VERIFIED DEMONSTRATIONS (examples only; not evidence for the current question)\n\n" + "\n\n".join(rendered))
    q_label, rows_label = ("Current question", "Current retrieved rows") if few else ("Question", "Retrieved rows")
    sections.append(
        "CONTEXT\nScope: " + scope +
        f"\n{q_label}: {question}\nIntent: {intent}\nEntities: {json.dumps(entities, ensure_ascii=False, sort_keys=True, default=str)}" +
        f"\n{rows_label} (only factual evidence; preserve exactly):\n{json.dumps(rows, ensure_ascii=False, indent=2, default=str)}")
    sections.append(
        "TASK\nUse only the current context. Quote numeric values exactly as shown; do not add names or counts that are not supported by it. When the question asks for all or every matching item, include each matching retrieved row and requested field; check that your list includes the first and last matching rows. For a list of Grands Prix, include both the Grand Prix name and its circuit when both are present in a retrieved row. A contextual field such as season or constructor need not be repeated in every row when the question, entities, scope, or parameters already establish it. If the requested information cannot be established from the context, say it is insufficient. Begin with one line 'Scope: ...' that says in plain words what the figures cover: Grand Prix only, sprints excluded, and the season, race, circuit or period the question asks about. Template names, parameter names and default year bounds in the context are internal: never mention them. Do not show your reasoning and never repeat the retrieved rows as JSON. Then answer concisely and readably."
    )
    return "\n\n".join(sections)


def build_explanation_prompt(prompt_block, prompt_style="zero_shot"):
    """Build a prediction prompt whose only context is the supplied prompt block."""
    if prompt_style.casefold() not in {"zero_shot", "few_shot"}:
        raise ValueError("prompt_style must be 'zero_shot' or 'few_shot'")
    return (f"PERSONA\n{PERSONA}\n\nCONTEXT\n{prompt_block}\n\nTASK\n"
            "Write a concise explanation for a Formula 1 fan using only the context above. Aim for about 180 words where possible, but use more space rather than omit required content. Use exactly four labeled sections on separate lines: Prediction, Local SHAP, Graph evidence, and Global context. Put each label on its own line, separated from the prior text, and include at least one context-supported bullet in every section. Never combine section labels with a preceding sentence or bullet. Put every bullet on its own line. State the supplied score, threshold, and class; say the score is not a calibrated probability. Explain which listed features pushed the score up or down and by roughly how much, naming the feature and input value; use neutral wording for interpret_with_care features. You must distinguish starting grid from qualifying position. For qualifying position, state the exact qualified P... graph fact when present, otherwise NO MATCHING FACT. Preserve the driver_form podium count and average-finish evidence when supplied; do not list every historical result. Use only explicit graph matches; never infer evidence from model inputs, claim causes, invent values, or imply contributions sum to the model score. Do not use causal wording such as drives, causes, leads to, or determines; describe contributions only as changes to the model score. Cite shared graph facts once. Include relevant pre-race and global context without repetition.")


def _format_explanation(text: str) -> str:
    """Put inline Markdown section headings and bullets on readable separate lines."""
    text = text.replace("\r\n", "\n").strip()
    # internal flag names from the prompt are not for the reader (seen in the live PR-07 explanation)
    text = re.sub(r"[ \t]*\(?\binterpret_with_care\b\)?", "", text)
    text = re.sub(
        r"(?i)(?<=\S)\s+\*{0,2}(Prediction|Local SHAP|Graph evidence|Global context)\*{0,2}:\s*",
        r"\n\n\1\n",
        text,
    )
    text = re.sub(
        r"(?im)^\s*(Prediction|Local SHAP|Graph evidence|Global context):\s*",
        r"\1\n",
        text,
    )
    text = re.sub(
        r"(?i)(?<=\S)\s+\*{0,2}(Prediction|Local SHAP|Graph evidence|Global context)\*{0,2}(?=\s*(?:\n|[-•]))",
        r"\n\n\1\n",
        text,
    )
    text = re.sub(
        r"\*\*(Prediction|Local SHAP|Graph evidence|Global context)\*\*\s*-\s*",
        r"\n\n\1\n- ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"[ \t]+-[ \t]+", "\n- ", text)
    text = re.sub(
        r"(?i)same (?:fact|as (?:the )?starting grid)[,:]?\s*[\"“]?"
        r"(qualified\s+P\d+\.?)[\"”]?",
        r"\1",
        text,
    )
    text = re.sub(r"(?m)^[ \t]*-[ \t]*$", "", text)
    # a section label is followed directly by its first bullet, never by a blank line
    text = re.sub(r"(?im)^(Prediction|Local SHAP|Graph evidence|Global context)[ \t]*\n(?:[ \t]*\n)+", r"\1\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    sections = text.split("\n\n")
    for index, section in enumerate(sections):
        if not section.startswith("Graph evidence\n"):
            continue
        lines = section.splitlines()
        grouped: dict[str, list[str]] = {}
        order: list[str] = []
        for line in lines[1:]:
            if line.startswith("- ") and ": " in line:
                label, fact = line[2:].split(": ", 1)
                if fact not in grouped:
                    grouped[fact] = []
                    order.append(fact)
                if label not in grouped[fact]:
                    grouped[fact].append(label)
            else:
                order.append(line)
        formatted = [lines[0]]
        for item in order:
            if item in grouped:
                labels = " and ".join(grouped[item])
                formatted.append(f"- {labels}: {item}")
            else:
                formatted.append(item)
        sections[index] = "\n".join(formatted)
    return "\n\n".join(sections).strip()


def _graph_evidence_from_prompt(prompt_block: str) -> list[str]:
    """Render feature evidence from the package's explicit match lines only."""
    inside = False
    matched: dict[str, list[str]] = {}
    unmatched: list[str] = []

    for line in prompt_block.splitlines():
        if line.startswith("EXACT GRAPH FACT MATCHING"):
            inside = True
            continue
        if inside and line.startswith("IMPORTANT:"):
            break
        if not inside or not line.startswith("- Feature: "):
            continue

        feature = line[len("- Feature: "):].split(" | Model input:", 1)[0]
        if " | Matching graph evidence: " in line:
            fact = line.split(" | Matching graph evidence: ", 1)[1]
            matched.setdefault(fact, []).append(feature)
        elif " | Graph evidence: NO MATCHING FACT." in line:
            unmatched.append(feature)

    evidence = [
        f"- {' and '.join(features)}: {fact}"
        for fact, features in matched.items()
    ]
    evidence.extend(f"- {feature}: NO MATCHING FACT." for feature in unmatched)
    return evidence


def _set_graph_evidence(text: str, prompt_block: str) -> str:
    """Use the package's exact graph-match decisions in the rendered answer."""
    evidence = _graph_evidence_from_prompt(prompt_block)
    if not evidence:
        return text

    lines = text.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.strip().casefold() == "graph evidence"),
        None,
    )
    end = next(
        (
            i for i, line in enumerate(lines)
            if start is not None and i > start and line.strip().casefold() in {
                "global context", "pre-race facts"
            }
        ),
        None,
    )
    replacement = ["Graph evidence", *evidence]
    if start is None:
        insert_at = next(
            (i for i, line in enumerate(lines) if line.strip().casefold() == "global context"),
            len(lines),
        )
        lines[insert_at:insert_at] = replacement + [""]
    else:
        if end is not None:
            replacement.append("")
        lines[start:(end if end is not None else len(lines))] = replacement
    return "\n".join(lines).strip()


def _model_id(model_key: str) -> str:
    return next(
        (m["id"] for m in MODELS if m["key"] == model_key),
        model_key,
    )


def _result(
    model_id: str,
    prompt: str,
    fallback: str,
    call: dict[str, Any],
) -> dict[str, Any]:
    failed = bool(call["error"])

    return {
        "text": fallback if failed else call["text"],
        "ui_text": "API connection error" if failed else call["text"],
        "error": failed,
        "used_fallback": failed,
        "model": model_id,
        "latency": float(call["latency"]),
        "tokens": call["tokens"],
        "prompt": prompt,

        # Diagnostic information from the Groq client.
        "finish_reason": call.get("finish_reason"),
        "raw_content_length": call.get("raw_content_length"),
        "visible_content_length": call.get("visible_content_length"),
        "error_category": call.get("error_category"),
    }


_JSON_ECHO = re.compile(r"```json|^\s*\"\w+\":\s", re.I | re.M)
_SELF_CHECK = re.compile(r"\b(?:wait, let me|let me re-?read|re-?reading the|i am (?:still )?hallucinating)\b", re.I)
MAX_ANSWER_CHARS = 4000


def degenerate(text: str) -> bool:
    """True for an answer that loops, echoes the evidence JSON, shows self-correction, or runs far too long.

    Such an answer is treated like a failed call, so the user sees the direct reading of the rows instead.
    Added after Qwen looped on QA-014 (Silverstone 2020), corrupting the winners' names while re-printing the JSON.
    """
    if len(text) > MAX_ANSWER_CHARS or _JSON_ECHO.search(text) or _SELF_CHECK.search(text):
        return True
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 20]
    return any(lines.count(line) >= 3 for line in set(lines))


def answer(
    model_key: str,
    question: str,
    intent: str,
    entities: dict[str, Any],
    rows: list[dict[str, Any]],
    scope_note: str = "",
    prompt_style: str = "zero_shot",
) -> dict[str, Any]:
    """Answer from retrieved rows. Empty rows short-circuit without an API call."""

    model_id = _model_id(model_key)

    if not rows:
        return {
            "text": NO_DATA_MESSAGE,
            "ui_text": NO_DATA_MESSAGE,
            "error": False,
            "used_fallback": True,
            "model": model_id,
            "latency": 0.0,
            "tokens": {"input": 0, "output": 0},
            "prompt": "",
            "finish_reason": None,
            "raw_content_length": 0,
            "visible_content_length": 0,
            "error_category": None,
        }

    prompt = build_answer_prompt(question, intent, entities, rows, scope_note, prompt_style)
    call = _client.complete(model_id, prompt)
    if not call["error"] and degenerate(call["text"]):
        call = {**call, "error": True, "text": "", "error_category": "degenerate_response"}

    return _result(
        model_id,
        prompt,
        direct_reading(intent, entities, rows),
        call,
    )


def explain(
    model_key: str,
    pkg: dict[str, Any],
    prompt_style: str = "zero_shot",
) -> dict[str, Any]:
    """Explain a prediction using only pkg['prompt_block']; display fields are never read."""

    model_id = _model_id(model_key)
    prompt_block = pkg["prompt_block"]

    prompt = build_explanation_prompt(prompt_block, prompt_style)
    call = _client.complete(model_id, prompt)
    if not call["error"]:
        text = _format_explanation(call["text"])
        call = {**call, "text": _set_graph_evidence(text, prompt_block)}

    return _result(
        model_id,
        prompt,
        explanation_reading(prompt_block),
        call,
    )


__all__ = ["answer", "explain", "build_answer_prompt", "build_explanation_prompt"]
