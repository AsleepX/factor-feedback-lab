import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from factorlab.provider import ProviderError
from factorlab.v3.journal import Journal
from factorlab.v3.provider import OpenAICompatibleJsonProvider, TransientError, create_provider


class JournalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "experiment"
        self.backend = Mock(metadata={"provider": "test", "is_llm": True, "model": "test"})

    @staticmethod
    def ask(journal, **kwargs):
        return journal.ask("case", "REVIEWER", {"seen": 5}, "ok must be true",
                           lambda r: r.get("ok") is True, **kwargs)

    @patch("factorlab.v3.journal.time.sleep")
    def test_retries_and_repairs_then_replays_without_model(self, sleep):
        self.backend.request.side_effect = [
            TransientError("network"), ('{"ok":1,"ok":2}', {"input_tokens": 1}),
            ('{"ok":false}', {"prompt_tokens": 3}), ('{"ok":true}', {"completion_tokens": 4}),
        ]
        journal = Journal(self.out, self.backend)
        result = self.ask(journal, demo=lambda _: self.fail("real provider invoked demo"))
        self.assertEqual(result, {"ok": True})
        self.assertEqual(sleep.call_args.args, (1,))
        summary = journal.finish()
        self.assertEqual(summary, {"attempts": 4, "input_tokens": 4, "output_tokens": 4,
                                   "parse_errors": 1, "validation_errors": 1, "transport_errors": 1})
        calls = self.backend.request.call_args_list
        self.assertIn("duplicate JSON field", calls[2].args[0])
        self.assertIn('{"ok":false}', calls[3].args[0])
        replay = Journal(self.root / "replay", evidence=self.out)
        self.assertEqual(self.ask(replay, demo=lambda _: self.fail("replay invoked demo")), result)
        self.assertEqual(replay.finish(), summary)
        self.assertEqual(self.ask(Journal(self.out, self.backend)), result)
        self.assertEqual(self.backend.request.call_count, 4)

    def test_hard_errors_not_retried_and_excess_records_detected(self):
        self.backend.request.side_effect = ProviderError("HTTP 401")
        with self.assertRaisesRegex(ProviderError, "401"):
            self.ask(Journal(self.out, self.backend))
        self.assertEqual(self.backend.request.call_count, 1)
        self.assertEqual(len(list((self.out / "journal").glob("*.json"))), 1)
        with self.assertRaisesRegex(ValueError, "unused"):
            Journal(self.root / "replay", evidence=self.out).finish()

    def test_explicit_demo_payload_isolated_and_tampering_rejected(self):
        journal = Journal(self.out, create_provider("demo"))
        self.assertEqual(self.ask(journal, demo=lambda payload: {"ok": payload["seen"] == 5}), {"ok": True})
        record_path = next((self.out / "journal").glob("*.json"))
        record = json.loads(record_path.read_text())
        record["response"]["ok"] = False
        record_path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "archived response"):
            self.ask(Journal(self.root / "replay", evidence=self.out))
        with self.assertRaisesRegex(ValueError, "input or provider"):
            journal.ask("case", "REVIEWER", {"seen": 6}, "ok must be true", lambda _: True)

    def test_three_invalid_responses_are_all_recorded(self):
        self.backend.request.return_value = ('{"ok":Infinity}', {})
        with self.assertRaisesRegex(ValueError, "three rejected"):
            self.ask(Journal(self.out, self.backend))
        self.assertEqual(len(list((self.out / "journal").glob("*.json"))), 3)

    @patch("factorlab.v3.provider.subprocess.run")
    @patch("factorlab.v3.provider.shutil.which", return_value="/cli/codex")
    def test_codex_is_stateless_and_rejects_nontext_actions(self, which, run):
        del which
        events = [{"type": "item.completed", "item": {"type": "error", "message": "informational"}},
                  {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
                  {"type": "turn.completed", "usage": {"input_tokens": 7}}]

        def execute(cmd, **kwargs):
            self.assertEqual(list(Path(kwargs["cwd"]).iterdir()), [])
            self.assertIn('model_reasoning_effort="high"', cmd)
            self.assertIn("--ignore-user-config", cmd)
            self.assertIn("--ephemeral", cmd)
            return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, events)), "")

        run.side_effect = execute
        backend = create_provider("codex", "my-model", "high")
        self.assertEqual(backend.request("question"), ("{}", {"input_tokens": 7}))
        events.insert(0, {"type": "item.started", "item": {"type": "command_execution"}})
        with self.assertRaisesRegex(ProviderError, "non-text"):
            backend.request("question")

    def test_openai_json_mode_effort_and_status_classification(self):
        provider = OpenAICompatibleJsonProvider("example", "https://example.org/v1", "dummy",
                                                "medium", False, 0)
        with patch("urllib.request.urlopen") as call:
            call.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 3}}).encode()
            self.assertEqual(provider.request("question"), ("{}", {"prompt_tokens": 3}))
            req = call.call_args.args[0]
            self.assertEqual(req.full_url, "https://example.org/v1/chat/completions")
            self.assertEqual(json.loads(req.data), {"model": "example", "reasoning_effort": "medium",
                             "temperature": 0, "messages": [{"role": "user", "content": "question"}]})
            for code in (401, 429, 500):
                call.side_effect = HTTPError(req.full_url, code, "test", {}, None)
                with self.assertRaises(ProviderError) as error:
                    provider.request("a")
                self.assertEqual(isinstance(error.exception, TransientError), code != 401)


if __name__ == "__main__":
    unittest.main()
