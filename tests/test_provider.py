import io
import json
import os
import subprocess
import unittest
from unittest.mock import patch

from factorlab.formula import compile_formula
from factorlab.provider import ProviderError, create_provider


class ProviderTests(unittest.TestCase):
    def test_demo_is_reproducible_and_explicit(self):
        demo = create_provider("demo")
        self.assertFalse(demo.metadata["is_llm"])
        proposals = demo.propose_batch("first round", 3)
        self.assertEqual(proposals, create_provider("demo").propose_batch("first round", 3))
        self.assertTrue(all(compile_formula(formula) for formula in proposals))
        self.assertIn('offline demo', demo.review('observations'))
        with self.assertRaises(ValueError):
            demo.propose_batch("first round", 0)

    def test_openai_compatible_batch_is_one_request_and_records_usage(self):
        formula = {"kind": "reversal", "window": 12}
        body = {
            "choices": [{"message": {"content": json.dumps({"formulas": [formula, formula]})}}],
            "usage": {"prompt_tokens": 55, "completion_tokens": 25},
        }
        env = {"OPENAI_BASE_URL": "http://127.0.0.1:11434/v1"}
        with patch.dict(os.environ, env, clear=True):
            provider = create_provider("openai", "local-test")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(body).encode())) as call:
            self.assertEqual(provider.propose_batch("feedback", 2), [formula, formula])
        call.assert_called_once()
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/v1/chat/completions")
        self.assertEqual(json.loads(request.data)["model"], "local-test")
        self.assertEqual(provider.last_usage, body["usage"])

    def test_incomplete_batch_is_rejected(self):
        body = {"choices": [{"message": {"content": '{"formulas": []}'}}]}
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://localhost/v1"}, clear=True):
            provider = create_provider("openai", "local-test")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(body).encode())):
            with self.assertRaisesRegex(ValueError, "exactly 2"):
                provider.propose_batch("feedback", 2)

    def test_review_passes_only_the_supplied_observations_to_its_own_role(self):
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://localhost/v1"}, clear=True):
            provider = create_provider("openai", "local-test")
        body = {"choices": [{"message": {"content": "Try a longer window."}}]}
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(body).encode())) as call:
            self.assertEqual(provider.review("visible observations"), "Try a longer window.")
        message = json.loads(call.call_args.args[0].data)["messages"][0]["content"]
        self.assertIn("experiment reviewer", message)
        self.assertIn("visible observations", message)
        self.assertNotIn("Return exactly", message)

    def test_codex_rejects_non_text_actions(self):
        events = [
            {"type": "item.completed", "item": {"type": "command_execution"}},
            {"type": "item.completed", "item": {"type": "agent_message",
                "text": '{"formulas":[{"kind":"momentum","window":5}]}' }},
        ]
        completed = subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, events)), "")
        with patch("shutil.which", return_value="/bin/codex"):
            provider = create_provider("codex", "test-model")
        with patch("subprocess.run", return_value=completed) as call:
            with self.assertRaisesRegex(ProviderError, "non-text action"):
                provider.propose("feedback")
        self.assertIn("read-only", call.call_args.args[0])
        self.assertNotEqual(call.call_args.kwargs["cwd"], os.getcwd())


if __name__ == "__main__":
    unittest.main()
