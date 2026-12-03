"""Member 4: session cache and clarification turns (real NLU, fake retrieval: no Neo4j needed)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "retrieval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.session import ChatSession, llm_question, prefill_from_message  # noqa: E402
from app.turn_log import chat_record, log_turn  # noqa: E402


def fake_retrieve(intent, params, message):
    fake_retrieve.calls.append((intent, params, message))
    return {"status": "ok", "empty": False, "rows": [{"value": 1}], "params": params, "template": f"{intent}.x",
            "cypher": "MATCH (n) RETURN n LIMIT 1", "graph": {"kind": "table"}, "message": None}


class SessionTests(unittest.TestCase):
    def setUp(self):
        fake_retrieve.calls = []
        self.s = ChatSession(fake_retrieve)

    def ask(self, msg):
        return self.s.handle(msg)

    def test_follow_up_replaces_season_then_driver_and_pronoun_reuses_driver(self):
        t = self.ask("How many podiums did Leclerc get in 2022?")
        self.assertEqual((t["kind"], t["intent"], t["params"]["driver_id"], t["params"]["season"]),
                         ("answer", "driver_stats", 844, 2022))
        t = self.ask("And in 2020?")
        self.assertEqual((t["intent"], t["params"]["driver_id"], t["params"]["season"]), ("driver_stats", 844, 2020))
        t = self.ask("What about Norris?")
        self.assertEqual((t["intent"], t["params"]["driver_id"], t["params"]["season"]), ("driver_stats", 846, 2020))
        t = self.ask("How many poles did he get in 2021?")
        self.assertEqual((t["intent"], t["params"]["driver_id"]), ("qualifying", 846))

    def test_out_of_domain_does_not_clear_cache_and_runs_no_query(self):
        self.ask("How many points did Ferrari score in 2018?")
        before = self.s.cache_view()
        n = len(fake_retrieve.calls)
        t = self.ask("Who won the 2022 Champions League?")
        self.assertEqual(t["kind"], "refuse")
        self.assertIsNone(t["retrieval"])
        self.assertEqual(len(fake_retrieve.calls), n)
        self.assertEqual(self.s.cache_view(), before)
        t = self.ask("And in 2019?")
        self.assertEqual((t["intent"], t["params"]["constructor_id"], t["params"]["season"]),
                         ("constructor_stats", 6, 2019))

    def test_follow_up_year_moves_cached_race(self):
        t = self.ask("Who won the 2019 German Grand Prix?")
        self.assertEqual(t["params"]["race_id"], 1020)
        t = self.ask("And in 2018?")
        self.assertEqual((t["intent"], t["params"]["race_id"]), ("race_result", 999))

    def test_ambiguous_name_is_asked_and_reply_fills_slot(self):
        t = self.ask("How many points did Schumacher score in 2005?")
        self.assertEqual(t["kind"], "clarify")
        self.assertIn("Michael Schumacher", t["question"])
        self.assertEqual(fake_retrieve.calls, [])
        t = self.ask("Michael")
        self.assertEqual((t["kind"], t["intent"], t["params"]["driver_id"], t["params"]["season"]),
                         ("answer", "driver_stats", 30, 2005))

    def test_option_by_position(self):
        self.ask("How many points did Schumacher score?")
        t = self.ask("the first one")
        self.assertEqual(t["kind"], "answer")
        self.assertEqual(len(t["entities"]["drivers"]), 1)

    def test_missing_slot_reply_and_prefill_keeps_first_message_values(self):
        t = self.ask("Predict Norris starting from 5th")
        self.assertEqual(t["kind"], "clarify")
        t = self.ask("the 2021 Italian Grand Prix")
        self.assertEqual(t["kind"], "predict")
        self.assertEqual(t["prefill"], {"race_id": 1065, "driver_id": 846, "grid": 5})

    def test_head_to_head_follow_up_swaps_second_driver(self):
        self.ask("Norris or Ricciardo at McLaren?")
        t = self.ask("What about Piastri?")
        self.assertEqual(t["entities"]["driver_ids"], [846, 857])

    def test_follow_up_without_history_asks(self):
        t = self.ask("And in 2020?")
        self.assertEqual(t["kind"], "clarify")
        self.assertEqual(fake_retrieve.calls, [])

    def test_llm_gets_standalone_follow_up_question(self):
        t = self.ask("How many podiums did Leclerc get in 2022?")
        self.assertEqual(llm_question(t), "How many podiums did Leclerc get in 2022?")
        self.assertEqual(llm_question(self.ask("And in 2020?")), "How many podiums did Leclerc get in 2020?")
        self.assertEqual(llm_question(self.ask("What about Norris?")), "How many podiums did Lando Norris get in 2020?")
        self.ask("Norris or Ricciardo at McLaren?")
        self.assertEqual(llm_question(self.ask("What about Piastri?")), "Norris or Oscar Piastri at McLaren?")

    def test_follow_up_query_message_carries_original_question(self):
        self.ask("How many podiums did Leclerc get in 2022?")
        self.ask("And in 2020?")
        self.assertIn("podiums", fake_retrieve.calls[-1][2])


class PrefillAndLogTests(unittest.TestCase):
    def test_prefill_parses_grid_and_pit_lane(self):
        ents = {"drivers": [{"driver_id": 1, "name": "x"}], "race": {"race_id": 5}}
        self.assertEqual(prefill_from_message("Alonso starting from 5th", ents)["grid"], 5)
        self.assertEqual(prefill_from_message("from the pit lane start", ents)["grid"], 0)
        self.assertNotIn("grid", prefill_from_message("Predict Norris at the 2024 Miami GP", ents))

    def test_one_json_line_per_turn_with_required_fields(self):
        s = ChatSession(fake_retrieve)
        fake_retrieve.calls = []
        turn = s.handle("How many points did Ferrari score in 2018?")
        ans = {"model": "m", "model_key": "k", "prompt": "P", "text": "A", "ui_text": "A", "error": False,
               "used_fallback": False, "latency": 0.1, "tokens": {"input": 1, "output": 2}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jsonl"
            log_turn(chat_record("sid", turn, [ans], "zero_shot"), path)
            log_turn(chat_record("sid", s.handle("Who won the 2022 Champions League?"), [], "zero_shot"), path)
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        rec = json.loads(lines[0])
        for k in ("message", "intent", "entities", "template", "cypher", "rows", "answers"):
            self.assertIn(k, rec)
        for k in ("prompt", "answer", "model", "latency", "tokens"):
            self.assertIn(k, rec["answers"][0])
        self.assertIsNone(json.loads(lines[1])["cypher"])


if __name__ == "__main__":
    unittest.main()
