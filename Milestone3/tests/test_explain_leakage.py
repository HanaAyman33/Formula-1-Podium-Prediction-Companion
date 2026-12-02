"""Ensure prediction view outcomes never enter the explanation path."""
import unittest
from unittest.mock import patch

from llm import _format_explanation, explain
from llm.fallback import explanation_reading


class LeakageTests(unittest.TestCase):
    @patch("llm._client.complete")
    def test_actual_finish_marker_never_leaks(self, call):
        marker = "ZZ_ACTUAL_FINISH_P7"
        call.return_value = {"error": False, "text": "The model score rose based on grid position.", "latency": 0.1,
                             "tokens": {"input": 10, "output": 8}}
        block = "FEATURES THAT MOVED THE SCORE FOR THIS ROW\n- grid position: raised the score by about 2.0 points.\nHOW THE MODEL WORKS"
        pkg = {"prompt_block": block, "display": {"actual_finish": marker}}
        result = explain("gpt_oss_20b", pkg)
        self.assertNotIn(marker, result["prompt"])
        self.assertNotIn(marker, result["text"])
        self.assertNotIn(marker, explanation_reading(block))
        self.assertEqual(result["prompt"].count(block), 1)
        self.assertIn("four labeled sections", result["prompt"])
        self.assertIn("distinguish starting grid from qualifying position", result["prompt"])
        self.assertIn("driver_form", result["prompt"])
        call.assert_called_once()

    @patch("llm._client.complete")
    def test_truncation_uses_prediction_fallback_with_graph_evidence(self, call):
        marker = "ZZ_ACTUAL_FINISH_P7"
        block = """PODIUM PREDICTION
- Model score 0.456 against a decision threshold of 0.321: predicted class is podium.
- The score is not a calibrated probability.
FEATURES THAT MOVED THE SCORE FOR THIS ROW
- qualifying position = missing: lowered the score by about 4.2 points.
EXACT GRAPH FACT MATCHING FOR EACH LOCAL SHAP FEATURE
- Feature: qualifying position | Model input: missing | Graph evidence: NO MATCHING FACT.
HOW THE MODEL WORKS ACROSS ALL RACES
- Grid position: 12% of the total effect, negative.
PRE-RACE FACTS FROM THE KNOWLEDGE GRAPH (only before the race)
- The driver had 7 podiums in the last 10 races before the cutoff."""
        call.return_value = {
            "error": True,
            "text": "",
            "latency": 1.0,
            "tokens": {"input": 100, "output": 4096},
            "finish_reason": "length",
            "raw_content_length": 0,
            "visible_content_length": 0,
        }
        result = explain(
            "gpt_oss_20b",
            {"prompt_block": block, "display": {"actual_finish": marker}},
        )
        self.assertTrue(result["error"])
        self.assertTrue(result["used_fallback"])
        self.assertEqual(result["ui_text"], "API connection error")
        for required in ("0.456", "0.321", "podium", "4.2", "NO MATCHING FACT", "7 podiums"):
            self.assertIn(required, result["text"])
        self.assertNotIn(marker, result["text"])
        self.assertNotIn(marker, result["prompt"])

    def test_fallback_feature_lines_are_clean_and_separate(self):
        block = """PODIUM PREDICTION
- Model score 0.456 against threshold 0.321: predicted class is podium.
FEATURES THAT MOVED THE SCORE FOR THIS ROW
- Feature A = 2: changed the score by about 3.4 points. [internal direction instruction]
- Feature B = missing: lowered the score by about 1.2 points.
SHAP INSTRUCTION: do not show signs for overlapping features.
EXACT GRAPH FACT MATCHING FOR EACH LOCAL SHAP FEATURE
- Feature: Feature A | Model input: 2 | Matching graph evidence: grid P2.
- Feature: Feature B | Model input: missing | Graph evidence: NO MATCHING FACT.
IMPORTANT: internal evidence instruction.
HOW THE MODEL WORKS ACROSS ALL RACES
  1. Recent form: 20% of the total effect, positive.
- By group: form 50%.
PRE-RACE FACTS FROM THE KNOWLEDGE GRAPH (only past races)
- The driver had 7 podiums in 10 earlier races."""
        rendered = explanation_reading(block)
        self.assertNotIn("internal direction instruction", rendered)
        self.assertNotIn("SHAP INSTRUCTION", rendered)
        self.assertNotIn("IMPORTANT:", rendered)
        self.assertIn("Feature A = 2", rendered)
        self.assertIn("3.4 points", rendered)
        self.assertIn("changed the score", rendered)
        self.assertIn("Matching graph evidence: grid P2", rendered)
        self.assertIn("NO MATCHING FACT", rendered)
        self.assertIn("7 podiums in 10 earlier races", rendered)
        self.assertIn("\n- Feature B = missing", rendered)
        self.assertIn("\n- Feature: Feature B", rendered)
        self.assertIn("\n1. Recent form", rendered)

    def test_success_response_sections_bullets_and_shared_graph_fact_are_formatted(self):
        fact = "Nikita Mazepin starts from grid position P19 and qualified P20 in the 2021 Bahrain Grand Prix."
        raw = (
            f"**Prediction** - Model score: 0.012 - Threshold: 0.671 - "
            f"Class: not podium **Local SHAP** - starting grid position = 19 → –14.9 points - "
            f"qualifying position = 20 → –3.1 points **Graph evidence** - "
            f"starting grid position: {fact} - qualifying position: {fact} "
            f"**Global context** - Grid position: 26% of effect"
        )
        formatted = _format_explanation(raw)
        self.assertTrue(formatted.startswith("Prediction\n- Model score: 0.012"))
        self.assertIn("\n- Threshold: 0.671", formatted)
        self.assertIn("\n\nLocal SHAP\n- starting grid position = 19", formatted)
        self.assertIn("\n- qualifying position = 20", formatted)
        self.assertEqual(formatted.count(fact), 1)
        self.assertIn("starting grid position and qualifying position:", formatted)
        self.assertIn("\n\nGlobal context\n- Grid position: 26%", formatted)

    def test_qualifying_evidence_uses_exact_position_not_grid_comparison(self):
        formatted = _format_explanation(
            "**Graph evidence** - Qualifying position: same fact, “qualified P20.”"
        )
        self.assertIn("- Qualifying position: qualified P20.", formatted)
        self.assertNotIn("same fact", formatted)

    @patch("llm._client.complete")
    def test_successful_explanation_keeps_authoritative_pr07_graph_evidence(self, call):
        block = """FEATURES THAT MOVED THE SCORE FOR THIS ROW
- starting grid position = 20: lowered the score by about 25.4 points.
- qualifying position = missing: lowered the score by about 3.1 points.
- the driver's podium rate over the last 10 races = 0.8: raised the score by about 7.0 points.
EXACT GRAPH FACT MATCHING FOR EACH LOCAL SHAP FEATURE
- Feature: starting grid position | Model input: 20 | Matching graph evidence: Max Verstappen starts from grid position P20 in the 2023 Bahrain Grand Prix for Red Bull.
- Feature: qualifying position | Model input: missing | Graph evidence: NO MATCHING FACT. The knowledge graph has no fact stating this feature's value.
- Feature: the driver's podium rate over the last 10 races | Model input: 0.8 | Matching graph evidence: In Max Verstappen's last 10 races before 2023-03-05: 8 podiums, average finishing order 2.1.
IMPORTANT: Internal prompt rule.
HOW THE MODEL WORKS ACROSS ALL RACES
- Starting grid position: 26% of total effect, lower score.
PRE-RACE FACTS FROM THE KNOWLEDGE GRAPH
- Prior race facts."""
        call.return_value = {
            "error": False,
            "text": "**Prediction** - Model score: 0.506 - **Graph evidence** - Max started P20. **Global context** - Grid position matters.",
            "latency": 0.9,
            "tokens": {"input": 100, "output": 50},
        }
        marker = "ZZ_ACTUAL_FINISH_P7"
        result = explain(
            "gpt_oss_20b",
            {"prompt_block": block, "display": {"actual_finish": marker}},
        )
        self.assertFalse(result["error"])
        self.assertIn("- starting grid position: Max Verstappen starts from grid position P20", result["text"])
        self.assertIn("- qualifying position: NO MATCHING FACT.", result["text"])
        self.assertIn("8 podiums, average finishing order 2.1", result["text"])
        self.assertIn("NO MATCHING FACT.\n\nGlobal context", result["text"])
        self.assertNotIn(marker, result["prompt"])
        self.assertNotIn(marker, result["text"])


if __name__ == "__main__":
    unittest.main()
