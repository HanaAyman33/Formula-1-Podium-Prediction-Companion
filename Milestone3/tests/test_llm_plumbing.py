"""Unit tests for the LLM boundary; all provider calls are mocked."""
import unittest
from unittest.mock import patch

from llm import answer
from llm.config import MODELS
from llm.eval_adapter import answer_for_eval
from llm.fallback import NO_DATA_MESSAGE


class PlumbingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"driver": "Charles Leclerc", "season": 2022, "podiums": 11}]
        self.success = {"error": False, "text": "Leclerc scored 11 podiums.", "latency": 0.2,
                        "tokens": {"input": 10, "output": 6}}

    @patch("llm._client.complete")
    def test_success(self, call):
        call.return_value = self.success
        result = answer("gpt_oss_20b", "How many?", "driver_stats", {}, self.rows)
        self.assertEqual(result["text"], self.success["text"])
        self.assertEqual(result["ui_text"], result["text"])
        self.assertFalse(result["error"])
        self.assertEqual(result["tokens"]["input"], 10)

    @patch("llm._client.complete")
    def test_connection_failure_uses_fallback_and_ui_message(self, call):
        call.return_value = {"error": True, "text": "", "latency": 0.1, "tokens": {"input": 0, "output": 0}}
        result = answer("gpt_oss_20b", "How many?", "driver_stats", {}, self.rows)
        self.assertEqual(result["ui_text"], "API connection error")
        self.assertIn("11", result["text"])
        self.assertTrue(result["used_fallback"])

    @patch("llm._client.complete")
    def test_truncated_response_uses_fallback_and_preserves_diagnostics(self, call):
        call.return_value = {
            "error": True,
            "text": "partial answer that must not reach the UI",
            "latency": 1.2,
            "tokens": {"input": 100, "output": 4096},
            "finish_reason": "length",
            "raw_content_length": 0,
            "visible_content_length": 0,
        }
        result = answer("gpt_oss_20b", "How many?", "driver_stats", {}, self.rows)
        self.assertEqual(result["ui_text"], "API connection error")
        self.assertTrue(result["error"])
        self.assertTrue(result["used_fallback"])
        self.assertIn("11", result["text"])
        self.assertNotIn("partial answer", result["text"])
        self.assertEqual(result["tokens"]["output"], 4096)
        self.assertEqual(result["finish_reason"], "length")

    @patch("llm._client.complete")
    def test_missing_key_error_flag_uses_fallback(self, call):
        call.return_value = {"error": True, "text": "", "latency": 0.0, "tokens": {"input": 0, "output": 0}}
        result = answer("gpt_oss_20b", "How many?", "driver_stats", {}, self.rows)
        self.assertTrue(result["error"])
        self.assertIn("11", result["text"])

    @patch("llm._client.complete")
    def test_empty_rows_short_circuit(self, call):
        result = answer("gpt_oss_20b", "How many?", "driver_stats", {}, [])
        call.assert_not_called()
        self.assertEqual(result["text"], "The knowledge graph has no data for that question")
        self.assertEqual(result["tokens"], {"input": 0, "output": 0})

    @patch("llm.eval_adapter.answer")
    def test_eval_adapter_returns_retrieval_no_data_message_without_call(self, call):
        message = "The knowledge graph has no data for that question."
        result = answer_for_eval("No result?", {"empty": True, "message": message, "rows": []})
        self.assertEqual(result, message)
        self.assertEqual(answer_for_eval("No result?", {"empty": True, "rows": []}), NO_DATA_MESSAGE)
        call.assert_not_called()

    @patch("llm.eval_adapter.answer")
    def test_eval_adapter_passes_template_parameters_and_rows(self, call):
        call.return_value = {"text": "Grounded answer"}
        rows = [{"driver": "Lewis Hamilton", "wins": 10}]
        result = answer_for_eval("How many wins?", {"empty": False,
            "template": "driver_stats.season_wins_podiums", "params": {"driverId": 1, "year": 2015},
            "rows": rows})
        self.assertEqual(result, "Grounded answer")
        args, kwargs = call.call_args
        eval_model = next(model["key"] for model in MODELS if model.get("role") == "small")
        self.assertEqual(args[:4], (eval_model, "How many wins?", "driver_stats", {}))
        self.assertEqual(args[4], rows)
        self.assertIn("driver_stats.season_wins_podiums", kwargs["scope_note"])
        self.assertIn('"year": 2015', kwargs["scope_note"])


if __name__ == "__main__":
    unittest.main()
