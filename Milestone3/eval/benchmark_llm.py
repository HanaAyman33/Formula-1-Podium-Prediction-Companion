"""Opt-in LLM benchmark for the ten Milestone 3 QA targets.

Defaults to prompt-only dry run. Network inference requires --run or --run-full.
"""
from __future__ import annotations

import argparse
from datetime import date
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm import answer, build_answer_prompt
from llm.config import MODELS

EVAL_DIR = Path(__file__).resolve().parent
OUT_JSON = EVAL_DIR / "results" / "benchmark_llm.json"
OUT_CSV = EVAL_DIR / "results" / "benchmark_llm.csv"
TARGETS = ("QA-001", "QA-008", "QA-013", "QA-024", "QA-026", "QA-031", "QA-046", "QA-050", "QA-052", "QA-054")
ENABLED_MODELS = {m["key"]: m["id"] for m in MODELS if m["key"] in {"gpt_oss_20b", "gpt_oss_120b", "qwen3_8_27b"}}
STYLES = ("zero_shot", "few_shot")


def standalone_question(item: dict, gold_params: dict) -> str:
    """Resolve short follow-ups into a standalone question while preserving original turns elsewhere."""
    turns = item["turns"]
    if len(turns) == 1:
        return turns[0]
    q = turns[0]
    last = turns[-1]
    target_years = re.findall(r"\b(?:19|20)\d{2}\b", last)
    if target_years:
        years = re.findall(r"\b(?:19|20)\d{2}\b", q)
        if years:
            q = q.replace(years[-1], target_years[-1])
    for kind in ("driver", "constructor", "circuit"):
        value = gold_params.get({"driver": "driverId", "constructor": "constructorId", "circuit": "circuitId"}[kind])
        # Gold specs may contain resolved IDs; use the named entity from the turn when it remains unchanged.
        if isinstance(value, dict):
            value = next(iter(value.values()))
        if isinstance(value, str) and value:
            name = value.replace("_", " ").title()
            matches = re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b", q)
            matches = [m for m in matches if m not in {"How", "What", "Where", "Who", "Which", "And", "In"}]
            if matches:
                q = q.replace(matches[0], name)
    return q


def _param_values(spec):
    out = {}
    for k, v in spec.items():
        if isinstance(v, dict):
            out[k] = next(iter(v.values()))
        else:
            out[k] = v
    return out


def _num(s):
    text = re.sub(r"\bFormula\s+1\b", "", str(s), flags=re.IGNORECASE)
    return {str(int(float(x))) if float(x).is_integer() else str(float(x)) for x in re.findall(r"(?<!\w)-?\d+(?:\.\d+)?", text)}


def _row_numbers(rows):
    return _num(json.dumps(rows, ensure_ascii=False, default=str))


def _normalize_entity(value):
    """Normalize Unicode whitespace while preserving names, accents, and punctuation."""
    return " ".join(str(value).split()).casefold()


_MONTH_NUMBERS = {
    name.casefold(): number for number, name in enumerate(
        ("January", "February", "March", "April", "May", "June",
         "July", "August", "September", "October", "November", "December"), 1)
}
_MONTH_PATTERN = "|".join(_MONTH_NUMBERS)


def _canonical_date(value):
    """Return an ISO date for supported ISO or English month-name date forms."""
    value = str(value).strip()
    iso = re.fullmatch(r"(?P<year>(?:19|20)\d{2})-(?P<month>\d{2})-(?P<day>\d{2})", value)
    if iso:
        year, month, day = (int(iso.group(name)) for name in ("year", "month", "day"))
    else:
        day_first = re.fullmatch(
            rf"(?P<day>\d{{1,2}})\s+(?P<month>{_MONTH_PATTERN})\s+(?P<year>(?:19|20)\d{{2}})",
            value, re.I)
        month_first = re.fullmatch(
            rf"(?P<month>{_MONTH_PATTERN})\s+(?P<day>\d{{1,2}}),?\s+(?P<year>(?:19|20)\d{{2}})",
            value, re.I)
        match = day_first or month_first
        if not match:
            return None
        year = int(match.group("year"))
        month = _MONTH_NUMBERS[match.group("month").casefold()]
        day = int(match.group("day"))
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _recognized_date_spans(text):
    """Return valid ISO and English month-name dates with their exact source spans."""
    months = _MONTH_PATTERN
    patterns = (
        re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b"),
        re.compile(rf"\b\d{{1,2}}\s+(?:{months})\s+(?:19|20)\d{{2}}\b", re.I),
        re.compile(rf"\b(?:{months})\s+\d{{1,2}},?\s+(?:19|20)\d{{2}}\b", re.I),
    )
    spans = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            if _canonical_date(match.group()) is not None and not any(
                    match.start() < end and start < match.end() for start, end in spans):
                spans.append(match.span())
    return [(text[start:end], start, end) for start, end in sorted(spans)]


def _numeric_occurrences(text):
    """Yield numeric occurrences, treating recognized dates as single expressions and Formula 1 as a name."""
    text = str(text)
    dates = _recognized_date_spans(text)
    for value, start, end in dates:
        yield value, start, end
    for match in re.finditer(r"(?<![\w-])-?\d+(?:\.\d+)?(?=(?:st|nd|rd|th)\b|[^\w-]|$)", text, re.I):
        if any(start <= match.start() < end for _, start, end in dates):
            continue
        if re.search(r"\bFormula\s+$", str(text)[:match.start()], re.I):
            continue
        value = float(match.group())
        yield str(int(value)) if value.is_integer() else str(value), match.start(), match.end()
    for match in re.finditer(r"\bP\s*([1-3])\b", text, re.I):
        start, end = match.span(1)
        if not any(date_start <= start < date_end for _, date_start, date_end in dates):
            yield match.group(1), start, end
    ordinal_values = {"first": "1", "second": "2", "third": "3"}
    for match in re.finditer(r"\b(first|second|third)\b", text, re.I):
        if not any(date_start <= match.start() < date_end for _, date_start, date_end in dates):
            yield ordinal_values[match.group().casefold()], match.start(), match.end()


def _claim_context(text, start, end, radius=48):
    return text[max(0, start - radius):min(len(text), end + radius)].casefold()


def _header_fields(header, template, rows):
    """Map a table heading to schema fields, constrained by the retrieval template."""
    norm = re.sub(r"[^a-z0-9]+", " ", header.casefold()).strip()
    keys = {key for row in rows for key in row}
    aliases = {
        "points": ("points",), "point": ("points",),
        "races": ("races", "races_entered"), "race": ("races", "races_entered"),
        "races entered": ("races_entered",), "entries": ("entries",),
        "stops": ("stops",), "pit stops": ("stops",), "pit stop": ("stops",),
        "altitude": ("altitude_m",), "latitude": ("latitude",), "longitude": ("longitude",),
        "grid": ("grid",), "grid position": ("grid",),
        "finish": ("finish",), "finish position": ("finish",),
        "position": ("position",), "place": ("position", "finish"),
        "ordinal finish": ("position", "finish"),
    }
    if norm == "coordinates" and template.startswith("circuit_info."):
        return ("latitude", "longitude")
    candidates = aliases.get(norm, (norm.replace(" ", "_"),))
    if norm in {"races", "race"}:
        candidates = tuple(key for key in candidates if key in keys)
    if norm in {"position", "place", "ordinal finish"}:
        if template == "race_result.podium":
            candidates = ("position",) if "position" in keys else ()
        elif template == "qualifying.grid_gains":
            candidates = ("finish",) if "finish" in keys and norm != "position" else ()
    if norm in {"pit stops", "pit stop", "stops"} and template != "pit_stops.stops_per_driver":
        return ()
    if norm in {"altitude", "latitude", "longitude", "coordinates"} and not template.startswith("circuit_info."):
        return ()
    return tuple(key for key in candidates if key in keys)


def _cell_numeric_values(cell):
    return list(_numeric_occurrences(cell))


def _table_cells(line):
    return list(re.finditer(r"\|([^|]*)(?=\|)", line))


def _transposed_stop_table_grounded_span(headers, values, cells, data_offset, rows, template):
    """Ground one stop-group cell when the table lists drivers in a separate cell."""
    if template != "pit_stops.stops_per_driver" or len(headers) != 2:
        return None
    stop_columns = [i for i, header in enumerate(headers)
                    if "stops" in _header_fields(header, template, rows)]
    driver_columns = [i for i, header in enumerate(headers)
                      if re.fullmatch(r"drivers?(?: names?)?", re.sub(r"[^a-z0-9]+", " ", header.casefold()).strip())]
    if len(stop_columns) != 1 or len(driver_columns) != 1 or stop_columns[0] == driver_columns[0]:
        return None
    stop_col, driver_col = stop_columns[0], driver_columns[0]
    occurrences = _cell_numeric_values(cells[stop_col].group(1))
    if len(occurrences) != 1:
        return None
    stop_value, start, end = occurrences[0]
    raw_names = re.sub(r"\*\*|__|`", "", values[driver_col]).strip()
    names = [name.strip(" *\t\r\n") for name in re.split(r"\s*,\s*|\s+(?:and|&)\s+", raw_names) if name.strip(" *\t\r\n")]
    if not names or len({_normalize_entity(name) for name in names}) != len(names):
        return None

    # Collapse duplicate evidence rows by driver and stop value. A driver with
    # conflicting values is ambiguous and cannot ground this grouped entry.
    evidence_by_driver = {}
    for row in rows:
        driver = row.get("driver")
        stops = row.get("stops")
        if driver and stops is not None:
            evidence_by_driver.setdefault(_normalize_entity(driver), set()).add(
                next(iter(_num(stops)), None))
    for name in names:
        supported = evidence_by_driver.get(_normalize_entity(name), set())
        if supported != {stop_value}:
            return None
    cell_start = data_offset + cells[stop_col].start(1)
    return (cell_start + start, cell_start + end)


def _table_grounded_spans(answer, rows, template):
    """Parse Markdown tables and ground numeric cells against identity-matched evidence rows."""
    grounded = set()
    table_numeric_spans = set()
    lines = answer.splitlines(keepends=True)
    line_offsets = []
    offset = 0
    for line in lines:
        line_offsets.append(offset)
        offset += len(line)
    for index, line in enumerate(lines[:-2]):
        if "|" not in line or "|" not in lines[index + 1]:
            continue
        headers = [cell.group(1).strip() for cell in _table_cells(line)]
        separator = [cell.group(1).strip() for cell in _table_cells(lines[index + 1])]
        if not headers or len(headers) != len(separator) or not all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in separator):
            continue
        header_fields = [_header_fields(header, template, rows) for header in headers]
        row_index = index + 2
        data_offset = line_offsets[row_index]
        while row_index < len(lines) and "|" in lines[row_index]:
            data_line = lines[row_index]
            cells = _table_cells(data_line)
            if len(cells) != len(headers):
                data_offset += len(data_line)
                row_index += 1
                continue
            values = [cell.group(1).strip() for cell in cells]
            transposed_span = _transposed_stop_table_grounded_span(
                headers, values, cells, data_offset, rows, template)
            if transposed_span is not None:
                grounded.add(transposed_span)
            identities = {"driver", "constructor", "circuit", "race"}
            identity_columns = []
            for col, header in enumerate(headers):
                field = re.sub(r"[^a-z0-9]+", " ", header.casefold()).strip().replace(" ", "_")
                if field in identities and any(field in evidence for evidence in rows):
                    identity_columns.append((col, field))
            identity_matches = []
            for evidence in rows:
                if identity_columns and all(
                    field in evidence and _normalize_entity(values[col]) == _normalize_entity(evidence[field])
                    for col, field in identity_columns
                ):
                    identity_matches.append(evidence)
            # Position-only result tables may use the position itself as row identity.
            if not identity_matches and template == "race_result.podium":
                for col, fields in enumerate(header_fields):
                    if "position" in fields:
                        numeric = _cell_numeric_values(values[col])
                        if numeric:
                            identity_matches = [r for r in rows if r.get("position") == int(float(numeric[0][0]))]
            for col, cell in enumerate(cells):
                cell_start = data_offset + cell.start(1)
                table_numeric_spans.update((cell_start + start, cell_start + end)
                                           for _, start, end in _cell_numeric_values(cell.group(1)))
            if len(identity_matches) == 1:
                evidence = identity_matches[0]
                for col, fields in enumerate(header_fields):
                    cell_start = data_offset + cells[col].start(1)
                    cell_text = cells[col].group(1)
                    occurrences = _cell_numeric_values(cell_text)
                    if headers[col].strip().casefold() == "coordinates" and len(occurrences) >= 2:
                        fields = ("latitude", "longitude")
                    for field, occurrence in zip(fields, occurrences):
                        value, start, end = occurrence
                        expected = evidence.get(field)
                        if expected is not None and (
                            (field == "date" and str(expected) == value) or _num(expected) == {value}
                        ):
                            grounded.add((cell_start + start, cell_start + end))
            data_offset += len(data_line)
            row_index += 1
    return grounded, table_numeric_spans


def _podium_list_spans(answer, rows, template):
    """Return candidate and row-validated position spans from numbered podium entries."""
    if template != "race_result.podium":
        return set(), set()
    answer = str(answer)
    marker = re.compile(
        r"(?<![\w])(?:P\s*([1-3])\b|([1-3])(?:st|nd|rd|th)\b|([1-3])\.(?=\s|\*)|\b(first|second|third)\b)",
        re.I,
    )
    matches = list(marker.finditer(answer))
    candidates, grounded = set(), set()
    for index, match in enumerate(matches):
        group = next(i for i, value in enumerate(match.groups(), start=1) if value is not None)
        value = match.group(group).casefold()
        ordinal = {"first": "1", "second": "2", "third": "3"}.get(value, value)
        span = match.span(group)
        candidates.add(span)
        line_start = answer.rfind("\n", 0, match.start()) + 1
        section_end = len(answer)
        if index + 1 < len(matches):
            section_end = matches[index + 1].start()
        newline = answer.find("\n", match.end(), section_end)
        if newline >= 0:
            section_end = newline
        section_start = line_start if index == 0 else max(line_start, matches[index - 1].end())
        entry = _normalize_entity(answer[section_start:section_end])
        for row in rows:
            driver = row.get("driver")
            if (row.get("position") is not None and _num(row["position"]) == {ordinal}
                    and driver and _normalize_entity(driver) in entry):
                grounded.add(span)
                break
    return candidates, grounded


def _pit_stop_list_spans(answer, rows, template):
    """Match prose list counts to the exact named driver and their retrieved stop field."""
    if template != "pit_stops.stops_per_driver":
        return set(), set()
    candidates, grounded = set(), set()
    for row in rows:
        driver = row.get("driver")
        if not driver:
            continue
        name_pattern = r"\s+".join(re.escape(part) for part in _normalize_entity(driver).split())
        # "Name – 3 stops", "Name – 3" and "Name: 3" (Qwen's list style) are all read as a driver-stop pair.
        pattern = re.compile(rf"(?<![\w]){name_pattern}(?![\w])\*{{0,2}}\s*[–—:-]\s*(-?\d+(?:\.\d+)?)(?![\d.])(?:\s+(?:pit\s+)?stops?\b)?", re.I)
        for match in pattern.finditer(answer):
            span = match.span(1)
            candidates.add(span)
            if row.get("stops") is not None and _num(row["stops"]) == _num(match.group(1)):
                grounded.add(span)
    return candidates, grounded


def _context_fields(context, template, rows):
    context = context.casefold()
    terms = {
        "points": ("point",), "wins": ("win",), "podiums": ("podium",),
        "races": ("race",), "races_entered": ("race", "entered"),
        "stops": ("stop",), "position": ("position", "place", "1st", "2nd", "3rd", "first", "second", "third"),
        "grid": ("grid",), "finish": ("finish",), "places_gained": ("gain", "places gained", "positions gained"),
        "altitude_m": ("altitude",), "latitude": ("latitude", "coordinates"),
        "longitude": ("longitude", "coordinates"), "season": ("season",),
        "year": ("year",), "date": ("date",), "entries": ("entries", "entry"),
        "finish_rate_pct": ("finish rate",),
    }
    fields = set()
    for row in rows:
        for field in row:
            if any(term in context for term in terms.get(field, (field.replace("_", " "),))):
                fields.add(field)
    if "coordinates" in context and template.startswith("circuit_info."):
        fields.update(("latitude", "longitude"))
    # Aliases only activate for schemas/templates where those claims have the stated meaning.
    if template == "qualifying.grid_gains" and "place" in context:
        fields.add("places_gained")
    if template == "race_result.podium" and any(term in context for term in terms["position"]):
        fields.add("position")
    if template == "pit_stops.stops_per_driver" and re.search(r"\b(?:fewest|least|most)\b", context):
        fields.add("stops")
    return fields


def _is_grounded_occurrence(value, context, rows, question, template=""):
    """Ground a number against a locally named field and, when present, its entity."""
    context = _normalize_entity(context)
    canonical_date = _canonical_date(value)
    if canonical_date is not None:
        return any(_canonical_date(row.get("date", "")) == canonical_date for row in rows)
    fields = _context_fields(context, template, rows)
    if template == "pit_stops.stops_per_driver" and "stops" in fields:
        stop_values = [row.get("stops") for row in rows
                       if isinstance(row.get("stops"), (int, float)) and not isinstance(row.get("stops"), bool)]
        matching_values = [actual for actual in stop_values if _num(actual) == {value}]
        if "common strategy" in context and matching_values:
            return True
        cue_matches = [(match.start(), "min") for match in re.finditer(r"\b(?:fewest|least)\b", context)]
        cue_matches += [(match.start(), "max") for match in re.finditer(r"\bmost\s+(?:pit\s+)?stops?\b", context)]
        value_positions = [start for candidate, start, _ in _numeric_occurrences(context) if candidate == value]
        if cue_matches and value_positions and stop_values and matching_values:
            target = min(value_positions, key=lambda position: abs(position - len(context) / 2))
            _, relation = min(cue_matches, key=lambda cue: abs(cue[0] - target))
            extremum = min(stop_values) if relation == "min" else max(stop_values)
            return extremum == matching_values[0]
    mentioned_entities = []
    for row in rows:
        for identity in ("driver", "constructor", "circuit"):
            entity = row.get(identity)
            normalized = _normalize_entity(entity) if entity else ""
            if normalized and re.search(rf"(?<![\w]){re.escape(normalized)}(?![\w])", context):
                mentioned_entities.append((identity, normalized))
    mentioned_entities = [item for item in mentioned_entities if not any(
        other[0] == item[0] and len(other[1]) > len(item[1]) and
        re.search(rf"(?<![\w]){re.escape(other[1])}(?![\w])", context)
        for other in mentioned_entities)]
    if (template == "race_result.podium" and re.search(r"\bdriver\b", context)
            and not mentioned_entities):
        return False
    candidates = []
    for row in rows:
        if mentioned_entities and not any(row.get(key) and _normalize_entity(row.get(key)) == entity for key, entity in mentioned_entities):
            continue
        for field in fields:
            actual = row.get(field)
            if isinstance(actual, (int, float)) and not isinstance(actual, bool) and _num(actual) == {value}:
                if field == "stops" and any(term in context for term in ("fewest", "least", "most")):
                    counts = [candidate.get("stops") for candidate in rows
                              if isinstance(candidate.get("stops"), (int, float))]
                    expected = (min(counts) if counts else None) if any(term in context for term in ("fewest", "least")) else (max(counts) if counts else None)
                    if actual != expected:
                        continue
                candidates.append((row, field))
            elif field == "date" and str(actual) == value:
                candidates.append((row, field))
    if candidates:
        return True
    # Preserve requested season/year numerals only when the nearby answer context repeats that topic.
    question_contexts = [_claim_context(question, start, end) for v, start, end in _numeric_occurrences(question) if v == value]
    question_words = set(re.findall(r"[a-z]{3,}", " ".join(question_contexts)))
    answer_words = set(re.findall(r"[a-z]{3,}", context))
    shared = question_words & answer_words - {"how", "many", "what", "about", "from", "with", "that", "were", "did"}
    return bool(question_contexts and shared)


def _derived_numeric_claims(record):
    """Return numerical claims deterministically supported by a recognizable row relation."""
    answer = record.get("answer", "")
    rows = record.get("retrieved_rows", [])
    template = record.get("retrieval_template", "")
    derived = []
    checks = []

    def add_count(match, group=1):
        start, end = match.span(group)
        derived.append((str(int(match.group(group))), start, end))

    if template == "pit_stops.stops_per_driver":
        distinct_drivers = {_normalize_entity(row.get("driver"))
                            for row in rows if _normalize_entity(row.get("driver"))}
        for match in re.finditer(r"\b(\d+)\s+drivers?\s+(?:are\s+)?(?:represented|listed)\b", answer, re.I):
            if int(match.group(1)) == len(distinct_drivers):
                add_count(match)

    if template == "pit_stops.stops_per_driver":
        group_patterns = (
            re.compile(r"\b(\d+)\s+drivers?\b[^.;\n]{0,50}?\b(?:made|had|with)\s+(?:exactly\s+)?(\d+)\s+(?:pit\s+)?stops?\b", re.I),
            re.compile(r"\bthere\s+(?:were|are)\s+(\d+)\s+drivers?\s+with\s+(\d+)\s+(?:pit\s+)?stops?\b", re.I),
            re.compile(r"\b(\d+)\s+stops?\s*\(\s*(\d+)\s+drivers?\s*\)", re.I),
        )
        for pattern in group_patterns:
            for match in pattern.finditer(answer):
                if pattern is group_patterns[2]:
                    stops, claimed_count = map(int, match.groups())
                    count_group = 2
                else:
                    claimed_count, stops = map(int, match.groups())
                    count_group = 1
                supporting = {_normalize_entity(row.get("driver"))
                              for row in rows if _normalize_entity(row.get("driver"))
                              and row.get("stops") == stops}
                if claimed_count == len(supporting):
                    add_count(match, count_group)

    if template == "season_history.team_changes":
        by_driver = {}
        for row in rows:
            driver = str(row.get("driver", "")).strip().casefold()
            before, after = row.get("teams_in_year_a"), row.get("teams_in_year_b")
            def team_values(value):
                if isinstance(value, str):
                    values = [value]
                elif isinstance(value, (list, tuple, set)):
                    values = list(value)
                else:
                    return None
                normalized = {str(item).strip().casefold() for item in values if item is not None and str(item).strip()}
                return normalized or None
            old_teams, new_teams = team_values(before), team_values(after)
            if driver:
                by_driver.setdefault(driver, []).append((old_teams, new_teams))
        valid_drivers = set()
        for driver, transitions in by_driver.items():
            if all(old and new and old != new for old, new in transitions) and len(set(map(repr, transitions))) == 1:
                valid_drivers.add(driver)
        for match in re.finditer(r"\b(\d+)\s+drivers?\b[^.;\n]{0,50}?\bchanged\s+teams\b|\b(\d+)\s+team changes?\b", answer, re.I):
            group = 1 if match.group(1) is not None else 2
            if int(match.group(group)) == len(valid_drivers):
                add_count(match, group)
    checks.append("row_count_and_group_counts")
    return derived, checks


def _required_numeric_fields(record):
    """Select numeric answer fields from the question and the retrieval template."""
    question = " ".join(record.get("original_turns", [])) + " " + record.get("resolved_standalone_question", "")
    template = record.get("retrieval_template", "")
    fields = []
    if template.startswith("driver_stats."):
        if re.search(r"\bpodium", question, re.I):
            fields.append("podiums")
        if re.search(r"\bwin(?:s)?\b", question, re.I):
            fields.append("wins")
        if re.search(r"\b(?:races entered|number of races|how many races)\b", question, re.I):
            fields.append("races_entered")
        if re.search(r"\bpoints?\b", question, re.I):
            fields.append("points")
    elif template.startswith("constructor_stats."):
        if re.search(r"\bpoints?\b", question, re.I):
            fields.append("points")
        if re.search(r"\b(?:races|race count)\b", question, re.I):
            fields.append("races")
    return list(dict.fromkeys(fields))


def score_answer(record):
    ans = record.get("answer", "")
    rows = record.get("retrieved_rows", [])
    question = " ".join(record.get("original_turns", [])) + " " + record.get("resolved_standalone_question", "")
    template = record.get("retrieval_template", "")
    derived, derived_checks = _derived_numeric_claims(record)
    grounded_spans = {(start, end) for _, start, end in derived}
    table_grounded, table_numeric_spans = _table_grounded_spans(ans, rows, template)
    grounded_spans.update(table_grounded)
    podium_candidates, podium_grounded = _podium_list_spans(ans, rows, template)
    grounded_spans.update(podium_grounded)
    stop_list_candidates, stop_list_grounded = _pit_stop_list_spans(ans, rows, template)
    grounded_spans.update(stop_list_grounded)
    unsupported_occurrences = []
    review_occurrences = []
    # A season or year the user asked about is grounded by the question itself (same rule as run_testsets.py).
    question_years = set(re.findall(r"\b(?:19[5-9]\d|20[0-4]\d)\b", question))
    for value, start, end in _numeric_occurrences(ans):
        if (start, end) in grounded_spans:
            continue
        if value in question_years:
            continue
        if (start, end) in podium_candidates:
            item = {"value": value, "text": ans[start:end], "start": start, "end": end}
            unsupported_occurrences.append(item)
            continue
        if (start, end) in stop_list_candidates:
            item = {"value": value, "text": ans[start:end], "start": start, "end": end}
            unsupported_occurrences.append(item)
            continue
        if (start, end) in table_numeric_spans:
            item = {"value": value, "text": ans[start:end], "start": start, "end": end}
            unsupported_occurrences.append(item)
            continue
        if _is_grounded_occurrence(value, _claim_context(ans, start, end), rows, question, template):
            continue
        item = {"value": value, "text": ans[start:end], "start": start, "end": end}
        unsupported_occurrences.append(item)
        # Unsupported is explicit; leave review classification empty unless a future
        # deterministic check can name a specific uncertainty relation.
    headline_missing = []
    for row in rows:
        for col in _required_numeric_fields(record):
            value = row.get(col)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not any(candidate == (str(int(float(value))) if float(value).is_integer() else str(float(value)))
                           and ((start, end) in grounded_spans or
                                _is_grounded_occurrence(candidate, _claim_context(ans, start, end), rows, question, template))
                           for candidate, start, end in _numeric_occurrences(ans)):
                    headline_missing.append(value)
    def numeric_sort(value):
        try:
            return (0, float(value))
        except ValueError:
            return (1, value)
    unsupported = sorted({item["value"] for item in unsupported_occurrences}, key=numeric_sort)
    valid_derived = sorted({value for value, _, _ in derived}, key=numeric_sort)
    review = sorted({item["value"] for item in review_occurrences}, key=numeric_sort)
    return {"unsupported_numerical_claims": unsupported, "missing_expected_headline_values": headline_missing,
            "valid_derived_numerical_claims": valid_derived,
            "derived_claims_requiring_review": review,
            "unsupported_numerical_occurrences": unsupported_occurrences,
            "numeric_grounding_failures": unsupported,
            "numeric_grounding_against_retrieved_rows": not unsupported_occurrences,
            "derived_claim_checks": derived_checks}


def prepare_cases(case_ids):
    """Resolve gold templates using the established evaluator's Neo4j helpers."""
    from eval import run_testsets as qa_eval
    from retrieval import cypher_templates as TPL
    from neo4j import GraphDatabase
    from retrieval.Create_kg import read_config
    config = read_config()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    data = json.loads((EVAL_DIR / "qa_test_set.json").read_text(encoding="utf-8"))
    items = {x["id"]: x for x in data["items"]}
    prepared = []
    try:
        with driver.session(database=config.get("DATABASE") or None) as session:
            resolver = qa_eval.Resolver(session)
            for cid in case_ids:
                item = items[cid]
                gold = qa_eval.compute_gold(item, resolver, session, TPL)
                if gold is None:
                    raise ValueError(f"{cid} has no gold retrieval spec")
                params = gold["params"]
                resolved = standalone_question(item, item.get("gold", {}).get("params", {}))
                intent = TPL.intent_of(gold["template"])
                grounded_params = {k: v for k, v in params.items() if v is not None}
                scope = (f"{gold['template']} for the resolved question: {resolved}. "
                         f"Retrieval parameters: {json.dumps(grounded_params, ensure_ascii=False, sort_keys=True)}.")
                prepared.append({"qa_case_id": cid, "original_turns": list(item["turns"]),
                    "resolved_standalone_question": resolved, "intent": intent,
                    "retrieval_template": gold["template"], "retrieval_parameters": params,
                    "retrieved_rows": gold["rows"], "scope": scope})
    finally:
        driver.close()
    return prepared


def build_record(case, model_key, style):
    model_id = ENABLED_MODELS[model_key]
    prompt = build_answer_prompt(case["resolved_standalone_question"], case["intent"], {},
                                 case["retrieved_rows"], case["scope"], style)
    return {**case, "model_key": model_key, "model_id": model_id, "prompt_style": style,
            "exact_prompt": prompt, "answer": "", "error_status": False, "fallback_status": False,
            "sanitized_error_category": None, "latency": None,
            "input_tokens": None, "output_tokens": None, "finish_reason": None}


def run(records):
    for rec in records:
        result = answer(rec["model_key"], rec["resolved_standalone_question"], rec["intent"], {},
                       rec["retrieved_rows"], scope_note=rec["scope"], prompt_style=rec["prompt_style"])
        rec.update(answer=result["text"], error_status=result["error"], fallback_status=result["used_fallback"],
                   sanitized_error_category=result.get("error_category"), latency=result["latency"],
                   input_tokens=result["tokens"].get("input"), output_tokens=result["tokens"].get("output"),
                   finish_reason=result.get("finish_reason"))
        rec["metrics"] = score_answer(rec)
    return records


def save(records):
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(records, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    fields = sorted({k for r in records for k in r if k != "metrics"}) + ["metrics"]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (dict, list)) else v for k, v in r.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="build and display prompts without API calls (default)")
    parser.add_argument("--cases", help="comma-separated target case IDs")
    parser.add_argument("--models", help="comma-separated model keys")
    parser.add_argument("--run", action="store_true", help="run only the selected --case, --model, and --style")
    parser.add_argument("--run-full", action="store_true", help="explicitly authorize all 60 live combinations")
    parser.add_argument("--case", choices=TARGETS)
    parser.add_argument("--model", choices=tuple(ENABLED_MODELS))
    parser.add_argument("--style", choices=STYLES)
    args = parser.parse_args(argv)
    if args.run and not (args.case and args.model and args.style):
        parser.error("--run requires --case, --model, and --style")
    if args.run and args.run_full:
        parser.error("choose either --run or --run-full")
    cases = [args.case] if args.run else (args.cases.split(",") if args.cases else list(TARGETS))
    models = [args.model] if args.run else (args.models.split(",") if args.models else list(ENABLED_MODELS))
    if any(c not in TARGETS for c in cases) or any(m not in ENABLED_MODELS for m in models):
        parser.error("unknown benchmark case or model key")
    try:
        prepared = prepare_cases(cases)
    except Exception as exc:
        print(f"Benchmark retrieval preparation failed ({type(exc).__name__}); check the Neo4j setup. No Groq inference calls were made.", file=sys.stderr)
        raise SystemExit(2)
    combos = [(m, args.style) for m in models] if args.run else [(m, s) for m in models for s in STYLES]
    records = [build_record(c, m, style) for c in prepared for m, style in combos]
    if args.dry_run or not args.run and not args.run_full:
        for r in records:
            print(f"\n=== {r['qa_case_id']} | {r['model_key']} | {r['prompt_style']} ===\n{r['exact_prompt']}")
        save(records)
        print(f"\nDry run: {len(records)} prompts; 0 API calls. JSON: {OUT_JSON}; CSV: {OUT_CSV}")
        return
    if args.run_full and len(records) != 60:
        parser.error("--run-full must select the complete 10-case, 3-model, 2-style benchmark")
    started = time.perf_counter()
    run(records)
    save(records)
    calls = len(records)
    failures = sum(bool(r["error_status"]) for r in records)
    fallbacks = sum(bool(r["fallback_status"]) for r in records)
    input_tokens = sum(r["input_tokens"] or 0 for r in records)
    output_tokens = sum(r["output_tokens"] or 0 for r in records)
    latencies = [r["latency"] for r in records if r["latency"] is not None]
    unsupported = sum(len(r.get("metrics", {}).get("unsupported_numerical_claims", [])) for r in records)
    missing = sum(len(r.get("metrics", {}).get("missing_expected_headline_values", [])) for r in records)
    print(f"Live responses: {calls-failures}/{calls}; API failures: {failures}; fallback rate: {fallbacks}/{calls}")
    print(f"Latency: {sum(latencies):.3f}s total, {sum(latencies)/len(latencies):.3f}s average; tokens: {input_tokens} input, {output_tokens} output")
    print(f"Unsupported numerical claims: {unsupported}; missing expected headline values: {missing}")
    print("Per-model/style means (latency seconds, input tokens, output tokens; numeric-grounding failures):")
    groups = sorted({(r["model_key"], r["prompt_style"]) for r in records})
    for model_key, style in groups:
        subset = [r for r in records if r["model_key"] == model_key and r["prompt_style"] == style]
        count = len(subset)
        mean = lambda key: sum((r.get(key) or 0) for r in subset) / count
        grounding_failures = sum(
            len((r.get("metrics") or {}).get("numeric_grounding_failures", []))
            for r in subset
        )
        missing_values = sum(
            len((r.get("metrics") or {}).get("missing_expected_headline_values", []))
            for r in subset
        )
        print(f"  {model_key} {style}: n={count}, latency={mean('latency'):.3f}, "
              f"input={mean('input_tokens'):.1f}, output={mean('output_tokens'):.1f}, "
              f"grounding_failures={grounding_failures}, missing_headlines={missing_values}")
    print(f"Elapsed wall time: {time.perf_counter()-started:.2f}s")
    print(f"JSON: {OUT_JSON}; CSV: {OUT_CSV}")

if __name__ == "__main__":
    main()
