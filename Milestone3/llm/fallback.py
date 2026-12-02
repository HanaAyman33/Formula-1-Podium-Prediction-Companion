"""Deterministic renderers that only state values present in retrieved data."""
from typing import Any

NO_DATA_MESSAGE = "The knowledge graph has no data for that question"


def direct_reading(intent: str, entities: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """Render retrieved rows without adding facts; currently use a deterministic row formatter."""
    del entities
    if not rows:
        return NO_DATA_MESSAGE
    labels = {"driver_stats": "Driver statistics", "constructor_stats": "Constructor statistics",
              "head_to_head": "Comparison", "race_result": "Race result", "circuit_info": "Circuit information",
              "qualifying": "Qualifying", "pit_stops": "Pit stops", "season_history": "Season history"}
    parts = []
    for row in rows:
        fields = [f"{key.replace('_', ' ')}: {value}" for key, value in row.items() if value is not None]
        if fields:
            parts.append(", ".join(fields))
    return (labels.get(intent, "Retrieved facts") + ": " + "; ".join(parts)) if parts else NO_DATA_MESSAGE


def explanation_reading(prompt_block: str) -> str:
    """Render user-facing prediction facts without leaking prompt instructions."""
    import re

    lines = prompt_block.splitlines()

    def section(start: str, end: str | None) -> list[str]:
        begin = next((i for i, line in enumerate(lines) if line.startswith(start)), None)
        if begin is None:
            return []
        finish = next(
            (i for i in range(begin + 1, len(lines)) if end and lines[i].startswith(end)),
            len(lines),
        )
        return [line.strip() for line in lines[begin:finish] if line.strip()]

    def bullets(items: list[str], prefix: str = "- ") -> list[str]:
        return [
            re.sub(r"\s*\[[^\]]*\]", "", line).strip()
            for line in items
            if line.startswith(prefix)
        ]

    prediction = bullets(section("PODIUM PREDICTION", "FEATURES THAT MOVED THE SCORE"))
    contribution_end = (
        "EXACT GRAPH FACT MATCHING"
        if any(line.startswith("EXACT GRAPH FACT MATCHING") for line in lines)
        else "HOW THE MODEL WORKS"
    )
    contributions = bullets(section("FEATURES THAT MOVED THE SCORE", contribution_end))
    graph_evidence = bullets(
        section("EXACT GRAPH FACT MATCHING", "IMPORTANT:"),
        prefix="- Feature:",
    )
    global_section = section("HOW THE MODEL WORKS", "PRE-RACE FACTS FROM THE KNOWLEDGE GRAPH")
    global_context = [
        line
        for line in global_section
        if line.startswith("-") or re.match(r"^\s*\d+\.", line)
    ]
    pre_race_section = section("PRE-RACE FACTS FROM THE KNOWLEDGE GRAPH", None)
    pre_race = bullets(pre_race_section)
    if pre_race_section and ": none," in pre_race_section[0]:
        pre_race.insert(0, pre_race_section[0].split(": ", 1)[1])

    sections = []
    if prediction:
        sections.append("Prediction\n" + "\n".join(prediction))
    if contributions:
        sections.append("Local SHAP contributions\n" + "\n".join(contributions))
    if graph_evidence:
        sections.append("Graph evidence\n" + "\n".join(graph_evidence))
    if global_context:
        sections.append("Global context\n" + "\n".join(global_context))
    if pre_race:
        sections.append("Pre-race facts\n" + "\n".join(pre_race))

    if not sections:
        return "No prediction facts are present in the supplied context."
    return "\n\n".join(sections)
