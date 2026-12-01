import tempfile
import unittest
from pathlib import Path

from factorlab.report import write_report


class ReportTests(unittest.TestCase):
    def test_demo_replay_keeps_true_and_delivered_results_separate(self):
        first = {"kind": "reversal", "window": 5}
        second = {"kind": "momentum", "window": 10}
        rows = [
            {"arm": "shuffled", "round": 1, "slot": 1, "formula": first,
             "status": "ok", "metrics": {"rank_ic": 0.019, "turnover": 0.1}},
            {"arm": "shuffled", "round": 2, "slot": 1, "formula": second,
             "status": "ok", "metrics": {"rank_ic": -0.02},
             "review": "Test a longer window.",
             "delivered_feedback": [{"round": 1, "formula": first, "metrics": {"rank_ic": -0.075}}]},
        ]
        summary = {"provider": {"is_llm": False, "model": "demo"},
                   "config": {"data_dir": "/private/data"},
                   "results": {"shuffled": {"formula": second, "test": {"annual_return": -0.0432}}}}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_report(output, summary, rows)
            text = (output / "README.md").read_text()
            self.assertIn("未调用大语言模型", text)
            self.assertIn("开发期 RankIC 0.0190", text)
            self.assertIn('"rank_ic": -0.075', text)
            self.assertIn("> Test a longer window.", text)
            self.assertIn("-4.32%", text)
            self.assertNotIn("/private/data", text)
            self.assertNotIn("nav.png", text)

    def test_usage_handles_both_provider_formats_and_missing_counts(self):
        summary = {"provider": {"is_llm": True}, "usage": {
            "feedback": [{}, {"review": {"input_tokens": 4, "output_tokens": 2},
                              "propose": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}}],
            "blind": [{"review": {}, "propose": {"total_tokens": 10}}],
        }}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_report(output, summary, [])
            text = (output / "README.md").read_text()
            self.assertIn("| 真实反馈 | 1 | 1 | 15 | 7 | 22 | 2/2 |", text)
            self.assertIn("| 无指标反馈 | 1 | 1 | — | — | — | 1/2 |", text)

    def test_net_value_plot_works_without_display_and_links_relative_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            nav = output / "nav"
            nav.mkdir()
            (nav / "seed.csv").write_text("date,nav\n2020-01-02,1\n2020-01-03,0.99\n")
            write_report(output, {"results": {"seed": {"nav_file": "nav/seed.csv"}}}, [])
            self.assertEqual((output / "nav.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertIn("](nav.png)", (output / "README.md").read_text())
