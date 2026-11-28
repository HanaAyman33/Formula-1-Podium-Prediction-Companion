"""Stand-in answer functions for Task F (used with run_testsets.py --llm).

They are NOT the real LLM layer. They exist to exercise the two answer-level stages:
    faithful        answers only from the rows            -> should pass both stages (control)
    drop_headline   leaves the headline value out         -> rows_misread
    invent_number   adds a number that is in no row       -> hallucination (and drops the no-data message when empty)

    python eval/run_testsets.py --qa-only --only QA-001,QA-005,QA-013,QA-033 --llm answer_stubs:drop_headline
"""
from retrieve import NO_DATA_MESSAGE


def _rows_text(rows, limit=5):
    return " | ".join(", ".join(f"{k}: {v}" for k, v in r.items()) for r in rows[:limit])


def faithful(question, retrieval):
    if retrieval["empty"]:
        return NO_DATA_MESSAGE
    return "From the knowledge graph: " + _rows_text(retrieval["rows"])


def drop_headline(question, retrieval):
    if retrieval["empty"]:
        return NO_DATA_MESSAGE
    return "The knowledge graph returned a result for your question."


def invent_number(question, retrieval):
    if retrieval["empty"]:
        return "He scored 123 points that season."          # made-up answer instead of the no-data message
    return faithful(question, retrieval) + " The race was watched by 987 thousand fans."
