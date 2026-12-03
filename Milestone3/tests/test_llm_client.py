"""Provider response filtering tests; no real Groq network calls."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from openai import APIConnectionError, AuthenticationError, BadRequestError

from llm import client


class ClientFilteringTests(unittest.TestCase):
    def _response(self, content, reasoning=None, finish_reason="stop", output_tokens=37):
        message = SimpleNamespace(content=content, reasoning=reasoning)
        choice = SimpleNamespace(message=message, finish_reason=finish_reason)
        usage = SimpleNamespace(prompt_tokens=13, completion_tokens=output_tokens)
        return SimpleNamespace(choices=[choice], usage=usage)

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-only"})
    @patch("llm.client.OpenAI")
    def test_think_block_removed_and_usage_preserved(self, mock_openai):
        mock_openai.return_value.chat.completions.create.return_value = self._response(
            "Answer <think>private reasoning</think> grounded in rows", "separate private reasoning"
        )
        result = client.complete("openai/gpt-oss-20b", "question")
        self.assertEqual(result["text"], "Answer grounded in rows")
        self.assertNotIn("private reasoning", result["text"])
        self.assertEqual(result["tokens"], {"input": 13, "output": 37})
        self.assertFalse(result["error"])
        mock_openai.return_value.chat.completions.create.assert_called_once()
        kwargs = mock_openai.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["reasoning_effort"], "low")
        self.assertEqual(kwargs["extra_body"], {"include_reasoning": False})
        self.assertNotIn("include_reasoning", kwargs)
        self.assertEqual(result["finish_reason"], "stop")

    def test_citation_markers_removed_and_line_breaks_kept(self):
        raw = 'Scope: GP only' + chr(10) * 2 + '- 2020: **2** podiums【{"podiums": 2}】.' + chr(10) + '- done'
        want = 'Scope: GP only' + chr(10) * 2 + '- 2020: **2** podiums.' + chr(10) + '- done'
        self.assertEqual(client._visible_content(raw), want)

    @staticmethod
    def _exception(cls, message):
        exc = cls.__new__(cls)
        Exception.__init__(exc, message)
        return exc

    @patch("llm.client.load_dotenv")
    @patch.dict(os.environ, {}, clear=True)
    @patch("llm.client.OpenAI")
    def test_missing_key_logs_safe_category_without_request(self, mock_openai, _dotenv):
        result = client.complete("openai/gpt-oss-20b", "question")
        self.assertTrue(result["error"])
        self.assertEqual(result["error_category"], "missing_key")
        self.assertEqual(result["tokens"], {"input": 0, "output": 0})
        mock_openai.assert_not_called()

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-key-never-log"})
    @patch("llm.client.OpenAI")
    def test_authentication_failure_is_safely_classified(self, mock_openai):
        mock_openai.return_value.chat.completions.create.side_effect = self._exception(
            AuthenticationError, "invalid credential test-key-never-log"
        )
        with self.assertLogs("llm.client", level="ERROR") as logged:
            result = client.complete("openai/gpt-oss-20b", "question")
        self.assertTrue(result["error"])
        self.assertEqual(result["error_category"], "authentication")
        self.assertEqual(result["tokens"], {"input": 0, "output": 0})
        log_text = "\n".join(logged.output)
        self.assertIn("category=authentication", log_text)
        self.assertNotIn("test-key-never-log", log_text)

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-only"})
    @patch("llm.client.OpenAI")
    def test_request_validation_failure_is_safely_classified(self, mock_openai):
        mock_openai.return_value.chat.completions.create.side_effect = self._exception(
            BadRequestError, "invalid request field"
        )
        with self.assertLogs("llm.client", level="ERROR") as logged:
            result = client.complete("openai/gpt-oss-20b", "question")
        self.assertTrue(result["error"])
        self.assertEqual(result["error_category"], "request_validation")
        self.assertEqual(result["tokens"], {"input": 0, "output": 0})
        self.assertIn("BadRequestError", "\n".join(logged.output))

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-only"})
    @patch("llm.client.OpenAI")
    def test_connection_failure_logs_category_and_sanitized_cause(self, mock_openai):
        exc = self._exception(APIConnectionError, "Connection error.")
        exc.__cause__ = OSError("network route unavailable")
        mock_openai.return_value.chat.completions.create.side_effect = exc
        with self.assertLogs("llm.client", level="ERROR") as logged:
            result = client.complete("openai/gpt-oss-20b", "question")
        self.assertTrue(result["error"])
        self.assertEqual(result["error_category"], "connection")
        self.assertEqual(result["tokens"], {"input": 0, "output": 0})
        self.assertIn("category=connection", "\n".join(logged.output))
        self.assertIn("network route unavailable", "\n".join(logged.output))

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-only"})
    @patch("llm.client.OpenAI")
    def test_length_finish_is_error_even_with_partial_content(self, mock_openai):
        mock_openai.return_value.chat.completions.create.return_value = self._response(
            "This is only a partial explanation", "hidden reasoning", finish_reason="length"
        )
        result = client.complete("openai/gpt-oss-20b", "question")
        self.assertTrue(result["error"])
        self.assertEqual(result["text"], "")
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["raw_content_length"], len("This is only a partial explanation"))
        self.assertEqual(result["visible_content_length"], len("This is only a partial explanation"))
        self.assertEqual(result["tokens"], {"input": 13, "output": 37})

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-only"})
    @patch("llm.client.OpenAI")
    def test_length_finish_with_empty_content_preserves_4096_token_diagnostics(self, mock_openai):
        mock_openai.return_value.chat.completions.create.return_value = self._response(
            "", "hidden reasoning", finish_reason="length", output_tokens=4096
        )
        result = client.complete("openai/gpt-oss-20b", "question")
        self.assertTrue(result["error"])
        self.assertEqual(result["text"], "")
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["raw_content_length"], 0)
        self.assertEqual(result["visible_content_length"], 0)
        self.assertEqual(result["tokens"]["output"], 4096)

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-only"})
    @patch("llm.client.OpenAI")
    def test_empty_after_reasoning_strip_is_error(self, mock_openai):
        mock_openai.return_value.chat.completions.create.return_value = self._response(
            "<think>reasoning only</think>", "reasoning field"
        )
        result = client.complete("openai/gpt-oss-20b", "question")
        self.assertTrue(result["error"])
        self.assertEqual(result["text"], "")
        self.assertEqual(result["tokens"], {"input": 13, "output": 37})


if __name__ == "__main__":
    unittest.main()
