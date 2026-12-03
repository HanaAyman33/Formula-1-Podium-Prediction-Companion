"""Member 4: the session (entity cache + clarification turns) between the NLU and the retrieval layer.

    s = ChatSession(retrieve_fn)          # retrieve_fn(intent, params, message) -> Member 2's retrieve() dict
    turn = s.handle("How many podiums did Leclerc get in 2022?")
    turn = s.handle("And in 2020?")       # follow-up: same intent, season replaced
    turn = s.handle("What about Norris?") # follow-up: driver replaced
    turn = s.handle("How many poles did he get?")   # new intent, "he" reuses the cached driver

turn["kind"] is one of
    answer      rows came back                   -> the LLM answers from turn["retrieval"]["rows"]
    no_data     the graph returned nothing       -> fixed no-data message, the LLM is not asked to fill it
    clarify     a slot is missing or ambiguous   -> turn["question"]; the next message fills that slot
    refuse      out of scope                     -> refusal, no query, no trace; the cache is kept
    rephrase    the classifier is unsure         -> ask to rephrase; the cache is kept
    predict     predict_podium with driver+race  -> the app opens the prediction view, pre-filled
    error       the graph could not be queried   -> no answer is invented

Cache rules (Milestone 3 plan, Member 4):
    * "And in 2020?"        replaces the season (and moves a cached race to that year's edition)
    * "What about Norris?"  replaces the driver (in a head-to-head: the second driver)
    * "he / his / they"     reuse the cached driver / team
    * a follow-up without a new intent keeps the cached intent
    * out-of-domain and "please rephrase" turns do not touch the cache
    * a clarifying question is answered in the same thread: the reply fills the missing slot
"""
from __future__ import annotations

import re
from copy import deepcopy
from typing import Any, Callable

import nlu
from nlu.entities import empty_entities
from nlu.lexicon import load as load_lexicon, race_stem
from nlu.rules import NON_F1, unanswerable
from nlu.text import normalize

REFUSAL = ("I can only answer questions about Formula 1 race data held in the knowledge graph "
           "(results, points, standings, qualifying, pit stops, circuits) or run the podium model. "
           "That question is outside what the graph holds, so I won't guess.")
REPHRASE = "I'm not sure what you're asking. Could you rephrase it (e.g. name the driver, team, race or season)?"
NO_CONTEXT = "There is no earlier question to follow up on. Please ask a full question."
ORDINALS = {"first": 0, "1": 0, "1st": 0, "one": 0, "second": 1, "2": 1, "2nd": 1, "two": 1,
            "third": 2, "3": 2, "3rd": 2, "three": 2, "fourth": 3, "4": 3, "4th": 3, "last": -1}
YEAR_KEYS = ("season", "year_from", "year_to")


def _entity_summary(ents: dict | None) -> dict:
    """Compact, JSON-friendly view of the cached entities (shown in the UI and written to the log)."""
    if not ents:
        return {}
    race = ents.get("race") or {}
    out = {
        "drivers": [d["name"] for d in ents.get("drivers") or []],
        "driver_ids": [d["driver_id"] for d in ents.get("drivers") or []],
        "constructors": [c["name"] for c in ents.get("constructors") or []],
        "constructor_ids": [c["constructor_id"] for c in ents.get("constructors") or []],
        "circuit": (ents.get("circuit") or {}).get("name"),
        "circuit_id": (ents.get("circuit") or {}).get("circuit_id"),
        "race": ({"name": race.get("name") or (race.get("stem") or "").title() or None,
                  "year": race.get("year"), "race_id": race.get("race_id")} if race else None),
        "season": ents.get("season"),
        "year_from": ents.get("year_from"),
        "year_to": ents.get("year_to"),
        "top_n": ents.get("top_n"),
        "country": ents.get("country"),
    }
    return {k: v for k, v in out.items() if v not in (None, [], {})}


class ChatSession:
    """One conversation. Holds the cache; never talks to the LLM (the app does that from the returned rows)."""

    def __init__(self, retrieve_fn: Callable[[str, dict, str], dict] | None = None,
                 classify_fn: Callable | None = None, followup_message: str = "current"):
        self.retrieve_fn = retrieve_fn
        self.classify_fn = classify_fn or nlu.classify
        self.followup_message = followup_message      # "current": last full question + this one; "cached": last full only
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.intent: str | None = None
        self.entities: dict | None = None
        self.last_full_message: str | None = None
        self.last_full_entities: dict = {}
        self.pending: dict | None = None               # {"intent", "slot", "question", "options"?}

    def cache_view(self) -> dict:
        return {"intent": self.intent, "entities": _entity_summary(self.entities),
                "pending_question": (self.pending or {}).get("question")}

    # ------------------------------------------------------------------ merging
    @staticmethod
    def _move_race_to_year(merged: dict, year: int):
        """A cached race + a new season ("And in 2020?") -> the same Grand Prix in that year."""
        race = merged.get("race") or {}
        name = race.get("name")
        stem = race.get("stem") or (race_stem(name) if name else None)
        if stem:
            merged["race"] = {"stem": stem, "name": None, "year": year, "race_id": None}

    def _merge(self, ex, mode: str, intent: str, slot: str | None = None) -> dict:
        """mode: 'new' (own entities, pronouns from the cache), 'follow' (replace what is named),
        'fill' (answer to a clarifying question: add what is named to the cached entities)."""
        new = deepcopy(ex.entities)
        old = deepcopy(self.entities) if self.entities else None
        if not old:
            return new

        if mode == "new":
            if "driver" in ex.references and not new["drivers"]:
                new["drivers"] = old["drivers"][:1]
            if "constructor" in ex.references and not new["constructors"]:
                new["constructors"] = old["constructors"][:1]
            return new

        merged = old
        if mode == "fill":
            known = {d["driver_id"] for d in merged["drivers"]}
            merged["drivers"] += [d for d in new["drivers"] if d["driver_id"] not in known]
            known = {c["constructor_id"] for c in merged["constructors"]}
            merged["constructors"] += [c for c in new["constructors"] if c["constructor_id"] not in known]
        else:   # follow
            if new["drivers"]:
                if intent == "head_to_head" and len(new["drivers"]) == 1 and len(old["drivers"]) >= 2:
                    merged["drivers"] = [old["drivers"][0], new["drivers"][0]]   # keep driver A, swap driver B
                else:
                    merged["drivers"] = new["drivers"]
            if new["constructors"]:
                merged["constructors"] = new["constructors"]

        for k in ("circuit", "country"):
            if new[k]:
                merged[k] = new[k]
        if new["race"]:
            merged["race"] = new["race"]
        if any(new[k] is not None for k in YEAR_KEYS):
            for k in YEAR_KEYS:
                merged[k] = new[k]
            if not new["race"] and new["season"] is not None and merged.get("race"):
                self._move_race_to_year(merged, new["season"])
        merged["years"] = new["years"] or merged.get("years", [])
        merged["top_n"] = new["top_n"] or merged.get("top_n")
        return merged

    # ------------------------------------------------------------------ clarification replies
    def _pick_option(self, msg: str, options: list[dict]):
        """Resolve a reply to 'Did you mean A, B or C?' -> one option, or None."""
        t = normalize(msg)
        words = t.split()
        for w in words:
            if w in ORDINALS and len(words) <= 4:
                i = ORDINALS[w]
                if -len(options) <= i < len(options):
                    return options[i]
        hits = [o for o in options if normalize(o["name"]) in t]
        if len(hits) == 1:
            return hits[0]
        # a distinguishing word of the name ("Michael", "Mick") or a year inside the option's career
        scored = []
        for o in options:
            name_words = set(normalize(o["name"]).split())
            others = set().union(*(set(normalize(p["name"]).split()) for p in options if p is not o))
            score = len((name_words - others) & set(words))
            years = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-4]\d)\b", t)]
            span = re.findall(r"\d{4}", o.get("detail") or "")
            if years and len(span) == 2 and all(int(span[0]) <= y <= int(span[1]) for y in years):
                score += 1
            scored.append((score, o))
        best = max(s for s, _ in scored)
        winners = [o for s, o in scored if s == best]
        return winners[0] if best > 0 and len(winners) == 1 else None

    def _apply_option(self, slot: str, option: dict):
        lx = load_lexicon()
        ents = self.entities or empty_entities()
        if slot == "driver":
            ents["drivers"] = ents["drivers"] + [{"driver_id": option["id"], "name": lx.drivers[option["id"]]["name"]}]
        elif slot == "constructor":
            ents["constructors"] = ents["constructors"] + [
                {"constructor_id": option["id"], "name": lx.constructors[option["id"]]["name"]}]
        elif slot == "circuit":
            ents["circuit"] = {"circuit_id": option["id"], "name": lx.circuits[option["id"]]["name"]}
        self.entities = ents

    # ------------------------------------------------------------------ one turn
    def _turn(self, msg, **kw) -> dict:
        t = {"message": msg, "kind": None, "label": None, "intent": None, "classifier_reason": "",
             "question": None, "text": None, "retrieval": None, "query_message": None,
             "entities": None, "params": None, "resolved_from": None}
        t.update(kw)
        return t

    def _finish(self, t: dict) -> dict:
        t["cache"] = self.cache_view()
        return t

    def handle(self, msg: str) -> dict:
        msg = (msg or "").strip()
        if not msg:
            return self._finish(self._turn(msg, kind="rephrase", text=REPHRASE))

        ir = self.classify_fn(msg)
        label, reason = ir.label, getattr(ir, "reason", "")
        pending = self.pending

        # 1. a reply to an open clarifying question fills the slot. Short replies ("Michael", "the first one")
        #    often look out of scope to the classifier, so only a clear non-F1 / unanswerable request skips this.
        if pending and not (label == "out_of_scope" and (unanswerable(msg) or NON_F1.search(normalize(msg)))):
            filled = self._try_fill(msg, label, pending)
            if filled is not None:
                return filled

        # 2. refusal / rephrase: no query, the cache (and an open question) stay as they are
        if label == "out_of_scope":
            return self._finish(self._turn(msg, kind="refuse", label=label, classifier_reason=reason, text=REFUSAL))
        if label == "unclear":
            return self._finish(self._turn(msg, kind="rephrase", label=label, classifier_reason=reason, text=REPHRASE))

        follow = label == "follow_up"
        intent = self.intent if follow else label
        if intent is None:
            return self._finish(self._turn(msg, kind="clarify", label=label, classifier_reason=reason,
                                           question=NO_CONTEXT, text=NO_CONTEXT))
        self.pending = None
        ex = nlu.extract(msg, intent)
        ents = self._merge(ex, "follow" if follow else "new", intent)
        return self._resolve(msg, label, reason, intent, ents, ex, follow)

    def _try_fill(self, msg, label, pending):
        """The reply to a clarifying question. Returns a finished turn, or None to treat msg as a new question."""
        intent = pending["intent"]
        if pending.get("options"):
            option = self._pick_option(msg, pending["options"])
            if option is not None:
                self._apply_option(pending["slot"], option)
                self.pending = None
                ex = nlu.extract(msg, intent)
                ents = self._merge(ex, "fill", intent)
                return self._resolve(msg, label, "clarification reply: picked " + option["name"], intent, ents, ex,
                                     follow=True, resolved_from=pending["question"])
            if label not in ("follow_up", "unclear", "out_of_scope"):
                return None
            return self._finish(self._turn(msg, kind="clarify", label=label, intent=intent,
                                           question=pending["question"], text=pending["question"]))

        # a missing slot: anything the reply names is added; a full new question (own intent, other topic) starts over
        ex = nlu.extract(msg, intent)
        named = (ex.entities["drivers"] or ex.entities["constructors"] or ex.entities["circuit"]
                 or ex.entities["race"] or ex.entities["years"] or ex.entities["country"] or ex.ambiguous)
        if not named:
            return None
        if label not in ("follow_up", "unclear", intent) and len(normalize(msg).split()) > 6:
            return None
        self.pending = None
        ents = self._merge(ex, "fill", intent)
        return self._resolve(msg, label, "clarification reply: fills " + pending["slot"], intent, ents, ex,
                             follow=True, resolved_from=pending["question"])

    def _resolve(self, msg, label, reason, intent, ents, ex, follow, resolved_from=None):
        nlu.complete(ents)
        self.intent, self.entities = intent, ents
        if not follow:
            self.last_full_message = msg
            self.last_full_entities = _entity_summary(ents)
        t = self._turn(msg, label=label, intent=intent, classifier_reason=reason,
                       entities=_entity_summary(ents), resolved_from=resolved_from)

        amb = ex.question()
        if amb:
            a = ex.ambiguous[0]
            self.pending = {"intent": intent, "slot": a["slot"], "question": amb, "options": a["options"]}
            t.update(kind="clarify", question=amb, text=amb)
            return self._finish(t)
        q = nlu.missing_question(intent, ents)
        if q:
            missing = nlu.missing_slots(intent, ents)
            self.pending = {"intent": intent, "slot": missing[0] if missing else "?", "question": q}
            t.update(kind="clarify", question=q, text=q)
            return self._finish(t)

        params = nlu.to_params(ents)
        t["params"] = params
        if intent == "predict_podium":
            said = msg if not follow or not self.last_full_message else f"{self.last_full_message} {msg}"
            t.update(kind="predict", prefill=prefill_from_message(said, ents))
            return self._finish(t)

        if follow and self.last_full_message and self.last_full_message != msg:
            text = self.last_full_message if self.followup_message == "cached" else f"{self.last_full_message} {msg}"
            t["followup_of"] = self.last_full_message
            t["followup_entities"] = getattr(self, "last_full_entities", {})
        else:
            text = msg
        t["query_message"] = text            # for choosing the template only; the LLM gets llm_question()
        if self.retrieve_fn is None:
            t.update(kind="error", text="No knowledge-graph connection is configured.")
            return self._finish(t)
        out = self.retrieve_fn(intent, params, text)
        t["retrieval"] = out
        kind = {"ok": "answer", "empty": "no_data", "missing_entities": "clarify"}.get(out.get("status"), "error")
        t["kind"] = kind
        if kind == "clarify":
            t["question"] = t["text"] = out.get("message")
        elif kind == "error":
            t["text"] = "The knowledge graph could not be queried, so there is no answer for this turn."
        return self._finish(t)


def _year_of(e: dict):
    return e.get("season") if e.get("season") is not None else (e.get("race") or {}).get("year")


def _restate(prev: str, old: dict, new: dict) -> str | None:
    """The earlier question with its changed names and years swapped for the current ones, or None if a changed
    entity cannot be found in its wording (then llm_question falls back to a descriptive form)."""
    q, todo = prev, 0
    for key in ("drivers", "constructors"):
        olds, news = old.get(key, []), new.get(key, [])
        repl = [n for n in news if n not in olds]
        for o in olds:
            if o in news or not repl:
                continue
            todo += 1
            n = repl.pop(0)
            for form in [o] + sorted(o.split(), key=len, reverse=True):
                pat = re.compile(rf"\b{re.escape(form)}\b", re.I)
                if len(form) > 2 and pat.search(q):
                    q, todo = pat.sub(n, q, count=1), todo - 1
                    break
    oy, ny = _year_of(old), _year_of(new)
    if ny is not None and ny != oy:
        todo += 1
        if oy is not None and re.search(rf"\b{oy}\b", q):
            q, todo = re.sub(rf"\b{oy}\b", str(ny), q), todo - 1
    for k in ("year_from", "year_to"):
        if new.get(k) is not None and new.get(k) != old.get(k):
            todo += 1
            if old.get(k) is not None and re.search(rf"\b{old[k]}\b", q):
                q, todo = re.sub(rf"\b{old[k]}\b", str(new[k]), q), todo - 1
    return q if todo == 0 and q != prev else None


def llm_question(turn: dict) -> str:
    """The question the LLM answers. A follow-up ("And in 2020?") becomes one standalone question: the earlier
    question rewritten for the entities now in the cache, so the model never sees (and answers) the old ones."""
    prev = turn.get("followup_of")
    if not prev:
        return turn["message"]
    e = turn.get("entities") or {}
    restated = _restate(prev, turn.get("followup_entities") or {}, e)
    if restated:
        return restated
    parts = []
    if e.get("drivers"):
        parts.append(" vs ".join(e["drivers"]))
    if e.get("constructors"):
        parts.append(", ".join(e["constructors"]))
    if e.get("race"):
        parts.append(f'the {e["race"].get("year")} {e["race"].get("name")}')
    elif e.get("circuit"):
        parts.append(e["circuit"])
    if e.get("season") is not None and not e.get("race"):
        parts.append(f'season {e["season"]}')
    elif e.get("year_from") or e.get("year_to"):
        parts.append(f'{e.get("year_from") or "the start"} to {e.get("year_to") or "the end"}')
    return (f'Follow-up "{turn["message"]}" to an earlier {turn.get("intent")} question, now about: '
            f'{"; ".join(parts)}. Answer for these entities only.')


# ---------------------------------------------------------------------- prediction pre-fill from the chat message
_GRID = re.compile(r"\b(?:start(?:ing|s|ed)?\s+(?:from\s+|in\s+)?|from\s+|grid\s+(?:slot\s+|position\s+)?|p)"
                   r"(\d{1,2})(?:st|nd|rd|th)?\b", re.I)
_QUALI = re.compile(r"\bqualif\w*\s+(?:in\s+|at\s+)?(?:p)?(\d{1,2})(?:st|nd|rd|th)?\b", re.I)
_PIT = re.compile(r"\bpit\s*lane\s+start|\bstart\w*\s+from\s+the\s+pit", re.I)


def prefill_from_message(msg: str, ents: dict) -> dict[str, Any]:
    """What the chat message itself says about the entry (only values typed by the user)."""
    race = ents.get("race") or {}
    drivers = ents.get("drivers") or []
    out: dict[str, Any] = {"race_id": race.get("race_id"), "driver_id": drivers[0]["driver_id"] if drivers else None,
                           "constructor_id": (ents.get("constructors") or [{}])[0].get("constructor_id")}
    if _PIT.search(msg):
        out["grid"] = 0
    else:
        m = _GRID.search(msg)
        if m:
            out["grid"] = int(m.group(1))
    m = _QUALI.search(msg)
    if m:
        out["quali_pos"] = int(m.group(1))
    return {k: v for k, v in out.items() if v is not None}
