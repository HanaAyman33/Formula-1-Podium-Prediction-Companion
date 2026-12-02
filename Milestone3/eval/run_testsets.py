"""
Milestone 3 - Task E: run the QA test set and the prediction cases.

    python eval/run_testsets.py                    # QA set + prediction cases (needs Neo4j and the saved model)
    python eval/run_testsets.py --validate         # check both JSON files only: no database, no model
    python eval/run_testsets.py --qa-only | --pred-only
    python eval/run_testsets.py --category ambiguous --only QA-040,QA-041
    python eval/run_testsets.py --classifier rules          # rules | embedding | hybrid (default: nlu's own default)
    python eval/run_testsets.py --followup-message cached   # what retrieve() sees on a follow-up turn (default: current)
    python eval/run_testsets.py --llm mymodule:answer_fn    # optional, enables the rows-misread and hallucination stages
    python eval/run_testsets.py --auto-pick                 # add model-picked fillers if the cases miss a predicted podium / non-podium

Where the gold answers come from
    qa_test_set.json holds NO numbers. An item's "gold" names the correct template and its parameters (drivers, teams and
    circuits by name or ref). At run time they are resolved to ids in Neo4j, the gold template is executed, and the rows the
    pipeline returned are compared with those rows. If the data changes, the gold changes with it.

The pipeline under test is what the app does:  classify -> extract -> merge with the session cache -> missing_question ->
to_params -> retrieve.  The cache merge below is a minimal stand-in for Member 4's session class: replace Pipeline._merge
if theirs behaves differently.

Failure stages (for Task F), the first one that fails wins:
    intent          wrong label, or the question was refused / sent to "rephrase" when it should be answered
    entity          wrong or missing ids / years, or it answered where it should have asked (or asked where it should have answered)
    query           wrong template, wrong rows, or a database error
    rows_misread    (needs --llm) the answer leaves out the headline value that the rows contain
    hallucination   (needs --llm) a number in the answer is in neither the rows nor the question, or the no-data message is missing
    pipeline_error  the pipeline raised an exception (a bug, not a wrong answer)
    invalid_item    the gold itself disagrees with the item (e.g. an "empty_result" item whose gold template returns rows): fix the item

Outputs: eval/results/qa_results.json, qa_results.csv, prediction_results.json
"""
import argparse
import csv
import importlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("F1_PROJECT_ROOT", HERE.parent))
for _p in (ROOT, ROOT / "retrieval", ROOT / "prediction"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

QA_FILE, PRED_FILE, OUT_DIR = HERE / "qa_test_set.json", HERE / "prediction_cases.json", HERE / "results"
BEHAVIORS = {"answer", "no_data", "clarify", "refuse", "rephrase"}
CATEGORIES = {"standard", "empty_result", "ambiguous", "follow_up", "out_of_scope", "missing_entity"}


# ============================================================================================ helpers
def canon(v):
    """Comparable form of a value: floats rounded, whole floats as ints, containers recursed, other objects as str."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return int(v) if float(v).is_integer() else round(float(v), 6)
    if isinstance(v, (list, tuple)):
        return [canon(x) for x in v]
    if isinstance(v, dict):
        return {k: canon(x) for k, x in sorted(v.items())}
    return str(v)


def rows_key(rows):
    return sorted(json.dumps(canon(r), sort_keys=True, default=str) for r in rows or [])


def all_empty(rows):
    return not rows or all(all(v is None for v in r.values()) for r in rows)


def num(x):
    return format(float(x), "g")


def numbers_in(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(text))
    return {num(m) for m in re.findall(r"\d+(?:\.\d+)?", text)}


def _contains_grounded_name(value, answer, question):
    """Match a full returned name or an exact name alias present in both question and answer."""
    def tokens(text):
        return re.findall(r"[\w]+", str(text).casefold(), flags=re.UNICODE)

    def has_phrase(phrase, text):
        words, haystack = tokens(phrase), tokens(text)
        return bool(words) and any(haystack[i:i + len(words)] == words
                                   for i in range(len(haystack) - len(words) + 1))

    if has_phrase(value, answer):
        return True
    words = tokens(value)
    generic = {"circuit", "circuits", "track", "tracks", "grand", "prix", "autodromo", "autodrome"}
    for size in range(len(words) - 1, 0, -1):
        for start in range(len(words) - size + 1):
            alias = words[start:start + size]
            if all(word in generic for word in alias):
                continue
            phrase = " ".join(alias)
            if has_phrase(phrase, question) and has_phrase(phrase, answer):
                return True
    return False


def values_in(o):
    """Every number that appears in a nested rows structure (numbers inside strings too)."""
    if isinstance(o, bool) or o is None:
        return set()
    if isinstance(o, (int, float)):
        return {num(o)}
    if isinstance(o, str):
        return numbers_in(o)
    if isinstance(o, dict):
        return set().union(*[values_in(v) for v in o.values()]) if o else set()
    if isinstance(o, (list, tuple)):
        return set().union(*[values_in(v) for v in o]) if o else set()
    return numbers_in(str(o))


# ============================================================================================ gold resolution
LOOKUPS = {
    "driver": "MATCH (d:Driver) WHERE d.driverRef = $v OR d.forename + ' ' + d.surname = $v RETURN d.driverId AS id",
    "constructor": "MATCH (c:Constructor) WHERE c.constructorRef = $v OR c.constructor_name = $v RETURN c.constructorId AS id",
    "circuit": "MATCH (c:Circuit) WHERE c.circuitRef = $v OR c.circuit_name = $v RETURN c.circuitId AS id",
}


class GoldError(Exception):
    pass


class Resolver:
    """Turns {"driver": "Max Verstappen"} / {"circuit": "monza"} into ids by asking the graph."""

    def __init__(self, session):
        self.session, self.cache = session, {}

    def lookup(self, kind, value):
        if (kind, value) not in self.cache:
            ids = sorted({r["id"] for r in self.session.run(LOOKUPS[kind], v=value)})
            if len(ids) != 1:
                raise GoldError(f"{kind} '{value}' matches {len(ids)} nodes ({ids}); use the ref (e.g. driverRef) to be exact")
            self.cache[(kind, value)] = ids[0]
        return self.cache[(kind, value)]

    def params(self, spec):
        out = {}
        for k, v in spec.items():
            out[k] = self.lookup(*next(iter(v.items()))) if isinstance(v, dict) else v
        return out

    def race_id(self, name, year):
        ids = [r["id"] for r in self.session.run("MATCH (r:Race {name: $n, year: $y}) RETURN r.raceId AS id", n=name, y=year)]
        if len(ids) != 1:
            raise GoldError(f"race '{year} {name}' matches {len(ids)} races")
        return ids[0]


def compute_gold(item, resolver, session, TPL):
    g = item.get("gold")
    if not g:
        return None
    params = resolver.params(g["params"])
    rows = TPL.run_template(session, g["template"], params)
    return {"template": g["template"], "params": TPL.with_defaults(params), "rows": rows, "empty": all_empty(rows)}


# ============================================================================================ the pipeline under test
class Pipeline:
    """classify -> extract -> merge with cache -> missing_question -> to_params -> retrieve (one instance per conversation)."""

    def __init__(self, session, followup_message="current"):
        import nlu
        from retrieve import retrieve, NO_DATA_MESSAGE
        self.nlu, self.retrieve, self.no_data_message = nlu, retrieve, NO_DATA_MESSAGE
        self.session, self.followup_message = session, followup_message
        self.intent = self.entities = self.last_full_message = None

    def _merge(self, ex, follow):
        new = deepcopy(ex.entities)
        old = self.entities
        if not old:
            return new
        merged = deepcopy(old) if follow else new
        if follow:
            for k in ("drivers", "constructors"):
                if new[k]:
                    merged[k] = new[k]
            for k in ("circuit", "race"):
                if new[k]:
                    merged[k] = new[k]
            if any(new[k] is not None for k in ("season", "year_from", "year_to")):
                merged["season"], merged["year_from"], merged["year_to"] = new["season"], new["year_from"], new["year_to"]
            merged["years"] = new["years"] or merged["years"]
            merged["top_n"] = new["top_n"] or merged["top_n"]
        else:                                           # he / his / they resolve through the cache
            if "driver" in ex.references and not new["drivers"]:
                merged["drivers"] = old["drivers"]
            if "constructor" in ex.references and not new["constructors"]:
                merged["constructors"] = old["constructors"]
        return merged

    def ask(self, msg):
        ir = self.nlu.classify(msg)
        t = {"message": msg, "label": ir.label, "intent": None, "behavior": None, "question": None,
             "retrieval": None, "classifier_reason": getattr(ir, "reason", "")}
        if ir.label == "out_of_scope":
            t["behavior"] = "refuse"
            return t
        if ir.label == "unclear":
            t["behavior"], t["question"] = "rephrase", "Could you rephrase that?"
            return t
        follow = ir.label == "follow_up"
        intent = self.intent if follow else ir.label
        t["intent"] = intent
        if intent is None:
            t["behavior"], t["question"] = "clarify", "There is no earlier question to follow up on."
            return t
        ex = self.nlu.extract(msg, intent)
        ents = self._merge(ex, follow)
        self.nlu.complete(ents)
        self.intent, self.entities = intent, ents
        if not follow:
            self.last_full_message = msg
        q = ex.question() or self.nlu.missing_question(intent, ents)
        if q:
            t["behavior"], t["question"] = "clarify", q
            return t
        if intent == "predict_podium":
            t["behavior"] = "predict"
            return t
        if follow and self.followup_message == "cached":
            text = self.last_full_message
        elif follow and self.last_full_message:
            text = f"{self.last_full_message} {msg}"
        else:
            text = msg
        out = self.retrieve(intent, self.nlu.to_params(ents), message=text, session=self.session)
        t["retrieval"] = out
        t["behavior"] = {"ok": "answer", "empty": "no_data", "missing_entities": "clarify"}.get(out["status"], "error")
        if t["behavior"] in ("clarify", "error"):
            t["question"] = out.get("message")
        return t

    def run(self, turns):
        return [self.ask(m) for m in turns]


# ============================================================================================ scoring one QA item
def evaluate(item, turns, gold):
    """-> (stage or None, detail). The first failing stage wins."""
    exp, last = item["expected"], turns[-1]
    want, got = exp["behavior"], last["behavior"]

    if gold is not None:                                                    # the item itself must agree with the graph
        if want == "answer" and gold["empty"]:
            return "invalid_item", "gold template returned nothing, but the item expects an answer"
        if want == "no_data" and not gold["empty"]:
            return "invalid_item", "gold template returned rows, but the item expects an empty result: pick another question"

    if want == "refuse":
        ok = last["label"] == "out_of_scope"
    elif want == "rephrase":
        ok = last["label"] == "unclear"
    else:
        ok = (not exp.get("intent") or last["intent"] == exp["intent"]) and (not exp.get("label") or last["label"] == exp["label"])
    if not ok:
        return "intent", f"label={last['label']} intent={last['intent']} (expected label={exp.get('label')} intent={exp.get('intent')}); {last['classifier_reason']}"

    if want in ("refuse", "rephrase"):
        return (None, "") if last["retrieval"] is None else ("query", "a query ran for a refused question")

    if want == "clarify":
        if got != "clarify":
            return "entity", f"answered (behavior={got}) instead of asking a clarifying question"
        missing = [m for m in exp.get("must_mention", []) if m.lower() not in (last["question"] or "").lower()]
        return ("entity", f"question {last['question']!r} does not mention {missing}") if missing else (None, "")

    # want is "answer" or "no_data"
    if got == "clarify":
        return "entity", f"asked instead of answering: {last['question']}"
    if got in ("refuse", "rephrase"):
        return "intent", f"behavior={got}"
    if got == "error" or last["retrieval"] is None:
        return "query", f"retrieval error: {last['question']}"
    r = last["retrieval"]
    ap, gp = r.get("params") or {}, gold["params"]
    bad = {k: (gp[k], ap[k]) for k in gp if k in ap and canon(gp[k]) != canon(ap[k])}
    same_rows = r["template"] == gold["template"] and rows_key(r["rows"]) == rows_key(gold["rows"])
    if bad and not (set(bad) <= {"yearFrom", "yearTo"} and same_rows):      # "before 2020" -> yearFrom 1950 instead of None: same rows
        return "entity", "params differ (gold, got): " + json.dumps(bad, default=str)
    if r["template"] != gold["template"]:
        return "query", f"template {r['template']} ran, expected {gold['template']}"
    if rows_key(r["rows"]) != rows_key(gold["rows"]):
        return "query", "rows differ from the gold template's rows"
    if got != want:
        return "query", f"behavior {got}, expected {want}"
    if want == "no_data" and not (r.get("empty") and r.get("message")):
        return "query", "empty result was not flagged with the no-data message"
    return None, ""


def headline_values(template, rows, HEADLINE, question=""):
    if template == "circuit_info.location" and rows and re.search(r"\b(?:where|located|location)\b", question, re.I):
        if rows[0].get("location") is not None:
            return [rows[0]["location"]]
    if len(rows) == 1 and template in HEADLINE:
        field = HEADLINE[template]
        question = " ".join(str(question).split()).casefold()
        if template == "driver_stats.season_wins_podiums":
            if re.search(r"\bpodium", question):
                field = "podiums"
            elif re.search(r"\bwin(?:s|ning)?\b", question):
                field = "wins"
            elif re.search(r"\b(?:races? entered|races? did .* enter|races? did .* compete)\b", question):
                field = "races_entered"
        elif template == "constructor_stats.season_wins_podiums":
            if re.search(r"\bpodium", question):
                field = "podiums"
            elif re.search(r"\bwin(?:s|ning)?\b", question):
                field = "races_won" if "races_won" in rows[0] else "wins"
        if field in rows[0]:
            return [rows[0][field]]
    if rows:
        for col in ("winner", "driver", "constructor", "circuit"):
            if isinstance(rows[0].get(col), str):
                return [rows[0][col]]
    return []


def llm_stage(fn, item, last, gold, no_data_message, HEADLINE):
    """Optional: score the generated answer. fn(question, retrieval_dict) -> str."""
    r = last["retrieval"]
    ans = fn(item["turns"][-1], r)
    if r["empty"]:
        return ("hallucination", f"no-data message missing from: {ans[:120]!r}") if no_data_message.lower() not in ans.lower() else (None, ans)
    allowed = values_in(r["rows"]) | numbers_in(" ".join(item["turns"])) | {num(i) for i in range(1, len(r["rows"]) + 1)}
    stray = sorted(numbers_in(ans) - allowed)
    if stray:
        return "hallucination", f"numbers {stray} are in neither the rows nor the question"
    lost = []
    for v in headline_values(r["template"], gold["rows"], HEADLINE, " ".join(item["turns"])):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if num(v) not in numbers_in(ans):
                lost.append(v)
        elif isinstance(v, str) and not _contains_grounded_name(v, ans, " ".join(item["turns"])):
            lost.append(v)
    return ("rows_misread", f"answer lacks {lost}") if lost else (None, ans)


# ============================================================================================ QA run
def validate_sets(qa, pred, TEMPLATES):
    errs = []
    ids = [i["id"] for i in qa["items"]]
    if len(ids) != len(set(ids)):
        errs.append("duplicate QA ids")
    if len(ids) < 30:
        errs.append(f"only {len(ids)} QA items (need >= 30)")
    cats = Counter(i["category"] for i in qa["items"])
    for need in ("ambiguous", "follow_up", "out_of_scope", "empty_result"):
        if cats[need] == 0:
            errs.append(f"no '{need}' items")
    for i in qa["items"]:
        e = i["expected"]
        if i["category"] not in CATEGORIES:
            errs.append(f"{i['id']}: unknown category {i['category']}")
        if e["behavior"] not in BEHAVIORS:
            errs.append(f"{i['id']}: unknown behavior {e['behavior']}")
        if e["behavior"] in ("answer", "no_data"):
            g = i.get("gold")
            if not g:
                errs.append(f"{i['id']}: expects {e['behavior']} but has no gold")
                continue
            if g["template"] not in TEMPLATES:
                errs.append(f"{i['id']}: unknown template {g['template']}")
                continue
            used = set(re.findall(r"\$(\w+)", TEMPLATES[g["template"]]["cypher"]))
            lacking = sorted(used - set(g["params"]) - {"yearFrom", "yearTo", "constructorId"})
            if lacking:
                errs.append(f"{i['id']}: gold params lack {lacking}")
            if e.get("intent") != TEMPLATES[g["template"]]["intent"]:
                errs.append(f"{i['id']}: expected intent {e.get('intent')} but the gold template belongs to {TEMPLATES[g['template']]['intent']}")
    cases = pred["cases"]
    if len(cases) < 5:
        errs.append(f"only {len(cases)} prediction cases (need >= 5)")
    exp = {c.get("expect_class") for c in cases}
    if not {"podium", "not podium"} <= exp:
        errs.append("prediction cases lack a podium and a non-podium expectation")
    return errs, cats


def run_qa(session, qa, args, TPL, HEADLINE):
    resolver = Resolver(session)
    try:                                              # a missing package is an environment problem, not 69 failed questions
        Pipeline(session, args.followup_message)
    except ImportError as exc:
        sys.exit(f"\nCannot import the pipeline under test: {exc}\n"
                 "Install the NLU requirements in this venv (e.g. pip install rapidfuzz sentence-transformers, "
                 "or pip install -r requirements.txt) and run again.")
    llm = None
    if args.llm:
        mod, fn = args.llm.split(":")
        llm = getattr(importlib.import_module(mod), fn)
    items = [i for i in qa["items"]
             if (not args.only or i["id"] in args.only.split(",")) and (not args.category or i["category"] == args.category)]
    results = []
    for it in items:
        rec = {"id": it["id"], "category": it["category"], "turns": it["turns"], "expected": it["expected"], "probe": it.get("probe")}
        try:
            gold = compute_gold(it, resolver, session, TPL)
        except Exception as exc:                                              # unresolved name, DB error in the gold query
            rec.update(stage="invalid_item", detail=f"gold could not be computed: {exc}", passed=False)
            results.append(rec)
            continue
        t0 = time.time()
        try:
            turns = Pipeline(session, args.followup_message).run(it["turns"])
        except Exception as exc:
            rec.update(stage="pipeline_error", detail=f"pipeline raised {type(exc).__name__}: {exc}", passed=False)
            results.append(rec)
            continue
        stage, detail = evaluate(it, turns, gold)
        last = turns[-1]
        if stage is None and llm and last["retrieval"] and last["retrieval"]["status"] in ("ok", "empty"):
            stage, detail = llm_stage(llm, it, last, gold, args.no_data_message, HEADLINE)
        rec.update(passed=stage is None, stage=stage, detail=detail, seconds=round(time.time() - t0, 2),
                   got={"label": last["label"], "intent": last["intent"], "behavior": last["behavior"], "question": last["question"],
                        "template": (last["retrieval"] or {}).get("template"), "params": (last["retrieval"] or {}).get("params"),
                        "rows": (last["retrieval"] or {}).get("rows"), "cypher": (last["retrieval"] or {}).get("cypher")},
                   gold=None if gold is None else {"template": gold["template"], "params": gold["params"], "rows": gold["rows"]})
        results.append(rec)
    return results


def summarize_qa(results):
    print(f"\n=== QA set: {sum(r['passed'] for r in results)}/{len(results)} passed ===")
    by = defaultdict(lambda: [0, 0])
    for r in results:
        by[r["category"]][1] += 1
        by[r["category"]][0] += r["passed"]
    for c, (p, n) in sorted(by.items()):
        print(f"  {c:15s} {p:3d}/{n:<3d}")
    stages = Counter(r["stage"] for r in results if not r["passed"])
    if stages:
        print("\nfailures by stage:", dict(stages))
        shown = set()
        for r in results:
            if not r["passed"] and r["stage"] not in shown:
                shown.add(r["stage"])
                print(f"  e.g. [{r['stage']}] {r['id']} {r['turns'][-1]!r}\n       {r['detail']}")
    print("\nfailed items:")
    for r in results:
        if not r["passed"]:
            tag = "  (probe)" if r.get("probe") else ""
            print(f"  {r['id']} [{r['stage']}] {r['turns'][-1]!r}{tag}")


# ============================================================================================ prediction run
def auto_fillers(pred, have_podium, have_non):
    """Fallback: score the last race's starters with the saved model and add the clearest missing class."""
    t = pred._tables()
    last = int(t["races"].sort_values(["year", "round"])["raceId"].iloc[-1])
    res = t["results"]
    res = res[(res["raceId"].astype(int) == last) & (res["grid"] > 0)]
    scored = []
    for _, e in res.iterrows():
        x = pred.prerace_features(last, int(e["driverId"]), int(e["constructorId"]), int(e["grid"]))
        scored.append((float(pred._proba(x.to_numpy(float).reshape(1, -1))[0]), int(e["driverId"]), int(e["constructorId"])))
    scored.sort()
    out = []
    if not have_podium:
        p, d, c = scored[-1]
        out.append({"id": "PR-AUTO-TOP", "mode": "stored", "driver_id": d, "constructor_id": c, "race_id": last,
                    "expect_class": "podium", "strength": "strong", "why": "coverage filler: highest model score in the latest race"})
    if not have_non:
        p, d, c = scored[0]
        out.append({"id": "PR-AUTO-BOTTOM", "mode": "stored", "driver_id": d, "constructor_id": c, "race_id": last,
                    "expect_class": "not podium", "strength": "strong", "why": "coverage filler: lowest model score in the latest race"})
    return out


def run_prediction(session, pred_spec, args):
    import predict as pred
    from prerace_facts import prerace_facts
    resolver = Resolver(session)
    report = {"model_guard": None, "cases": [], "coverage": None}
    try:
        report["model_guard"] = {"ok": True, "max_diff_vs_saved_predictions": pred.verify_model()}
    except Exception as exc:
        report["model_guard"] = {"ok": False, "error": str(exc)}
    print(f"\nmodel guard (saved model reproduces its saved predictions): {'OK' if report['model_guard']['ok'] else 'FAILED'}")

    def one(c, probs):
        r = {"id": c["id"], "mode": c["mode"], "why": c.get("why"), "checks": {}, "errors": [], "ok": True}
        try:
            did = c.get("driver_id") or resolver.lookup("driver", c["driver"])
            cid = c.get("constructor_id") or resolver.lookup("constructor", c["constructor"])
            rid = c.get("race_id") or resolver.race_id(**c["race"])
        except GoldError as exc:
            r.update(ok=False, errors=[f"unresolved: {exc}"])
            return r
        r.update(driver_id=did, constructor_id=cid, race_id=rid)
        if c["mode"] == "invalid_race":
            try:
                pred.prerace_features(rid, did, cid, 1)
                r["checks"]["raises_on_unknown_race"] = False
            except Exception as exc:
                r["checks"]["raises_on_unknown_race"] = type(exc).__name__ == c.get("expect_error", "ValueError")
            r["ok"] = all(r["checks"].values())
            return r
        try:
            if c["mode"] == "what_if":
                w = c["what_if"]
                out = pred.predict(pred.prerace_features(rid, did, cid, w["grid"], w.get("quali_pos")), rid, did, lime=args.lime)
            else:
                out = pred.predict_known(rid, did, lime=args.lime)
        except Exception as exc:
            r.update(ok=False, errors=[f"predict raised {type(exc).__name__}: {exc}"])
            r["checks"]["shap_adds_up"] = False if "SHAP" in str(exc) else None
            return r
        p = out["probability"]
        probs[c["id"]] = p
        graph = [x["pos"] for x in session.run(
            "MATCH (res:Result)-[:FOR_RACE]->(r:Race {raceId: $r}), (res)-[:BY_DRIVER]->(d:Driver {driverId: $d}) "
            "RETURN res.positionOrder AS pos LIMIT 1", r=rid, d=did)]
        r.update(probability=round(p, 4), threshold=out["threshold"], predicted_class=out["class"], actual_finish=out["actual_finish"],
                 top_positive=[s["feature"] for s in out["shap"]["top_positive"]],
                 top_negative=[s["feature"] for s in out["shap"]["top_negative"]], missing_features=out["missing_features"])
        k = r["checks"]
        k["probability_in_0_1"] = 0.0 <= p <= 1.0
        k["class_follows_threshold"] = out["class"] == ("podium" if p >= out["threshold"] else "not podium")
        k["shap_present"] = bool(out["shap"]["top_positive"] or out["shap"]["top_negative"])
        k["actual_finish_matches_graph"] = out["actual_finish"] == (graph[0] if graph else None)
        try:                                                                   # leakage guard of Task D, re-checked here
            f = prerace_facts(session, rid, did, cid)
            cutoff = f["cutoff_date"]
            k["prerace_facts_before_race_date"] = all(q_row.get("latest_race_used") is None or q_row["latest_race_used"] < cutoff
                                                      for q in f["queries"] for q_row in q["rows"])
            k["prerace_facts_not_empty"] = bool(f["sentences"])
        except Exception as exc:
            k["prerace_facts_before_race_date"] = False
            r["errors"].append(f"prerace_facts: {type(exc).__name__}: {exc}")
        exp = c.get("expect_class")
        if exp:
            hit = out["class"] == exp
            if c.get("strength") == "strong":
                k["matches_expected_class"] = hit
            else:
                r["note"] = f"weak expectation {exp!r}: {'met' if hit else 'not met'} (reported only)"
        r["ok"] = all(v for v in k.values() if v is not None) and not r["errors"]
        return r

    cases = list(pred_spec["cases"])
    probs = {}
    for c in cases:
        report["cases"].append(one(c, probs))
    for c, r in zip(cases, report["cases"]):                                   # relations between cases
        rel = c.get("compare_to")
        if rel and c["id"] in probs and rel["case"] in probs:
            ok = probs[c["id"]] < probs[rel["case"]] if rel["relation"] == "lower" else probs[c["id"]] > probs[rel["case"]]
            r["checks"]["relation_to_" + rel["case"]] = ok
            r["ok"] = r["ok"] and ok

    classes = {r["predicted_class"] for r in report["cases"] if "predicted_class" in r}
    if args.auto_pick and not {"podium", "not podium"} <= classes:
        for c in auto_fillers(pred, "podium" in classes, "not podium" in classes):
            report["cases"].append(one(c, probs))
        classes = {r["predicted_class"] for r in report["cases"] if "predicted_class" in r}
    report["coverage"] = {"predicted_podium": "podium" in classes, "predicted_non_podium": "not podium" in classes,
                          "ok": {"podium", "not podium"} <= classes}
    return report


def summarize_pred(rep):
    print(f"\n=== prediction cases: {sum(r['ok'] for r in rep['cases'])}/{len(rep['cases'])} ok ===")
    for r in rep["cases"]:
        shown = f"p={r['probability']} -> {r['predicted_class']}, actual P{r['actual_finish']}" if "probability" in r else ""
        bad = [k for k, v in r["checks"].items() if v is False]
        print(f"  {r['id']:12s} {'ok ' if r['ok'] else 'FAIL'} {shown} {('failed: ' + ', '.join(bad)) if bad else ''} {' | '.join(r['errors'])}")
        if r.get("note"):
            print(f"{'':16s}{r['note']}")
    c = rep["coverage"]
    print(f"coverage: predicted podium={c['predicted_podium']}, predicted non-podium={c['predicted_non_podium']} -> "
          f"{'OK' if c['ok'] else 'MISSING (rerun with --auto-pick or change the cases)'}")


# ============================================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--qa-only", action="store_true")
    ap.add_argument("--pred-only", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--category")
    ap.add_argument("--classifier", choices=["rules", "embedding", "hybrid"])
    ap.add_argument("--followup-message", choices=["current", "cached"], default="current")
    ap.add_argument("--llm")
    ap.add_argument("--auto-pick", action="store_true")
    ap.add_argument("--lime", action="store_true")
    args = ap.parse_args()
    if args.classifier:
        os.environ["INTENT_CLASSIFIER"] = args.classifier       # nlu reads this on import

    qa, pred_spec = json.load(open(QA_FILE, encoding="utf-8")), json.load(open(PRED_FILE, encoding="utf-8"))
    import cypher_templates as TPL
    errs, cats = validate_sets(qa, pred_spec, TPL.TEMPLATES)
    print(f"QA items: {len(qa['items'])} {dict(cats)} | prediction cases: {len(pred_spec['cases'])}")
    covered = {i["gold"]["template"] for i in qa["items"] if i.get("gold") and i["category"] == "standard"}
    print(f"templates covered by 'standard' items: {len(covered)}/{len(TPL.TEMPLATES)}")
    if errs:
        print("PROBLEMS:\n  " + "\n  ".join(errs))
    if args.validate:
        sys.exit(1 if errs else 0)
    if errs:
        sys.exit(1)

    from neo4j import GraphDatabase
    from Create_kg import read_config
    cfg = read_config()
    driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    OUT_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    code = 0
    try:
        with driver.session(database=cfg.get("DATABASE") or None) as session:
            if not args.pred_only:
                from retrieve import HEADLINE, NO_DATA_MESSAGE
                args.no_data_message = NO_DATA_MESSAGE
                res = run_qa(session, qa, args, TPL, HEADLINE)
                summarize_qa(res)
                json.dump({"run_at": stamp, "followup_message": args.followup_message, "results": res},
                          open(OUT_DIR / "qa_results.json", "w", encoding="utf-8"), indent=1, default=str, ensure_ascii=False)
                with open(OUT_DIR / "qa_results.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["id", "category", "last_message", "expected_behavior", "got_behavior", "got_template",
                                "gold_template", "passed", "stage", "detail"])
                    for r in res:
                        g, got = r.get("gold") or {}, r.get("got") or {}
                        w.writerow([r["id"], r["category"], r["turns"][-1], r["expected"]["behavior"], got.get("behavior"),
                                    got.get("template"), g.get("template"), r["passed"], r.get("stage"), r.get("detail")])
                code |= any(not r["passed"] for r in res)
            if not args.qa_only:
                rep = run_prediction(session, pred_spec, args)
                summarize_pred(rep)
                json.dump({"run_at": stamp, **rep}, open(OUT_DIR / "prediction_results.json", "w", encoding="utf-8"),
                          indent=1, default=str, ensure_ascii=False)
                code |= (not rep["coverage"]["ok"]) or any(not r["ok"] for r in rep["cases"])
    finally:
        driver.close()
    print(f"\nresults written to {OUT_DIR}")
    sys.exit(int(bool(code)))


if __name__ == "__main__":
    main()
