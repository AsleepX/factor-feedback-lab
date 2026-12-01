import re
import tempfile
import unittest
from pathlib import Path

from factorlab.autoresearch_report import write_report


class AutoresearchReportTests(unittest.TestCase):
    def test_report_uses_recorded_decisions_fills_cash_diagnostics_and_existing_links(self):
        metrics = {"sharpe": -0.75, "rank_ic": 0.021, "period_return": -0.015}
        research = {
            "versions": [
                {"id": "v1", "program": {"field": "close"}, "hypothesis": "测试原始假设",
                 "diagnostics": {"observations": {"decay.rank_ic_5d": -0.031}}},
                {"id": "v2", "parent": "v1", "evidence_key": "decay.rank_ic_5d",
                 "program": {"op": "neg", "arg": {"field": "close"}},
                 "change": "调整因子方向", "diff": "-close\n+neg(close)"}],
            "freeze": {"winner": "v2", "validation": {"v2": metrics}},
            "factor_test": {"winner": metrics, "seed": {"sharpe": -0.5}},
        }
        decision = {"signal_date": "2014-02-07", "rationale": "降低集中度",
                    "orders": [{"instrument": "X", "side": "sell", "quantity_lots": 2, "reason": "由第2名降至第8名"}]}
        fill = {"instrument": "X", "side": "sell", "quantity_lots": 2, "filled_shares": 100,
                "fill_price_cny": 12.34, "trade_value_cny": 1234, "fee_cny": 5, "status": "partial"}
        case = {"signal_date": decision["signal_date"], "execution_date": "2014-02-10",
                "input": {"candidate": {"rank": 8, "previous_rank": 2, "held_shares": 200}},
                "decision": decision, "fill": fill,
                "position": {"instrument": "X", "shares_before": 200, "filled_share_delta": -100,
                             "shares_after": 100, "expected_shares_after": 100, "difference_shares": 0},
                "reconciliation": {"cash_before_cny": 2000, "sales_cny": 1234, "purchases_cny": 0,
                                   "fees_cny": 5, "calculated_cash_after_cny": 3229,
                                   "reported_cash_after_cny": 3229, "difference_cny": 0}}
        portfolios = {"case": case, "agent": {"metrics": metrics, "daily_nav": [
            {"date": "2014-02-07", "nav": 1.0}, {"date": "2014-02-10", "nav": 0.985}]}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "journal").mkdir()
            for name in ("journal/portfolio-2014-02-07-1.json", "journal/v2-author-1.json",
                         "trade-case.json", "research.json", "portfolios.json", "frozen-program.json"):
                (root / name).write_text("{}")
            write_report(root, research, portfolios)
            report = (root / "README.md").read_text()
            for expected in ("降低集中度", "由第2名降至第8名", "12.3400", "1,234.00", "3,229.00",
                             "100.00", "partial", "2014-02-10", "-0.250", "neg(close)",
                             "`decay.rank_ic_5d` = `-0.031`", "portfolio-2014-02-07-1"):
                self.assertIn(expected, report)
            self.assertEqual((root / "nav.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertNotIn("verification.json", report)
            for target in re.findall(r"\]\(([^)]+)\)", report):
                self.assertTrue((root / target).is_file(), target)

    def test_no_fill_is_reported_without_synthesizing_an_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_report(root, {}, {"case": {"status": "no_positive_fill"}})
            text = (root / "README.md").read_text()
            self.assertIn("no_positive_fill", text)
            self.assertNotIn("成交金额", text)
            self.assertNotIn("](nav.png)", text)
