import unittest
from unittest.mock import Mock, patch

from factorlab.autoresearch_provider import JsonProvider, create_json_provider
from factorlab.provider import ProviderError


class JsonProviderTests(unittest.TestCase):
    def setUp(self):
        self.backend = Mock()
        self.backend.metadata = {"provider": "codex", "model": "test", "is_llm": True}
        self.backend.last_usage = {"input_tokens": 15, "output_tokens": 12}
        self.provider = JsonProvider(self.backend)

    def test_structured_roles_only_receive_their_own_inputs(self):
        self.backend._request.side_effect = [
            '{"hypothesis":"persistent reversal","program":{"op":"neg","args":["x"]}}',
            '{"approve":true,"reason":"within limit"}',
        ]
        self.assertEqual(self.provider.ask("initial factor request")["program"]["op"], "neg")
        self.assertTrue(self.provider.ask("portfolio decision request")["approve"])
        self.assertEqual(self.backend._request.call_count, 2)
        second = self.backend._request.call_args_list[1].args[0]
        self.assertIn("portfolio decision request", second)
        self.assertNotIn("initial factor request", second)
        self.assertNotIn("persistent reversal", second)
        self.assertEqual(self.provider.metadata["model"], "test")
        self.assertEqual(self.provider.last_usage["output_tokens"], 12)

    def test_accepts_only_a_single_unambiguous_json_object(self):
        invalid = [
            None, '[]', '{"op":"x"} extra', '```json\n{}\n```', '{"x":{"a":1,"a":2}}',
            '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}',
        ]
        for answer in invalid:
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                self.backend._request.return_value = answer
                self.provider.ask("evaluate candidate")

    def test_transport_failures_propagate_without_fallback(self):
        self.backend._request.side_effect = ProviderError("unavailable")
        with self.assertRaisesRegex(ProviderError, "unavailable"):
            self.provider.ask("review the evidence")
        self.backend._request.assert_called_once()

    def test_factory_accepts_both_real_backends(self):
        with patch("factorlab.autoresearch_provider.create_provider", return_value=self.backend) as factory:
            for name in ("codex", "openai"):
                self.assertIsInstance(create_json_provider(name, "my-model"), JsonProvider)
                factory.assert_called_with(name, "my-model")
            with self.assertRaises(ValueError):
                create_json_provider("demo")
            self.assertEqual(factory.call_count, 2)


if __name__ == "__main__":
    unittest.main()
