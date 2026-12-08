from pathlib import Path
import tempfile
import unittest

from factorlab.v3.agent_team import audit_citations, bind_risk, risk_interventions, run_trading
from factorlab.v3.journal import Journal
from factorlab.v3.market_v3 import MarketV3
from factorlab.v3.provider import create_provider
from test_v3_execution import quotes


class TeamTests(unittest.TestCase):
    def test_grounding_audits_wrong_rank_unknown_code_and_missing_field(self):
        evidence = {"candidates": [{"instrument": "A", "rank": 2}]}
        facts = [{"instrument": code, "field": field, "claimed_value": val} for code, field, val in
                 [("A", "rank", 2), ("A", "rank", 1), ("B", "rank", 0), ("A", "unknown", 1)]]
        audit = audit_citations(evidence, facts)
        self.assertEqual(audit["hallucination_rate"], .75)
        self.assertIsNone(audit_citations(evidence, [])["grounding_score"])

    def test_binding_veto_scale_and_exposure_cap(self):
        candidates = [{"instrument": c, "rank": i + 1, "close_cny": 10,
                       "max_buy_lots": 9, "max_sell_lots": 0} for i, c in enumerate("ABC")]
        snap = {"candidates": candidates, "cash_cny": 10000, "equity_cny": 10000, "max_orders": 3,
                "signal_date": "2018-01-02", "fees": {"open_cost": .0005, "close_cost": .0015, "min_cost": 5}}
        draft = {"orders": [{"instrument": c, "side": "buy", "quantity_lots": 3} for c in "ABC"]}
        risk = {"portfolio_equity_cap": .31, "overall_risk_note": "retain cash", "order_verdicts": [
            {"instrument": "A", "approved_lots": 0, "action": "VETO"},
            {"instrument": "B", "approved_lots": 2, "action": "SCALE_DOWN"},
            {"instrument": "C", "approved_lots": 3, "action": "APPROVE"}]}
        decision = bind_risk(snap, draft, risk)
        self.assertEqual([(o["instrument"], o["quantity_lots"]) for o in decision["orders"]],
                         [("B", 2), ("C", 1)])

    def test_complete_team_debate_and_all_account_reconciliation(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            scores = quotes(root)
            market = MarketV3(root)
            cfg = {"periods": {"test": ["2018-01-02", "2018-03-02"]}, "trading": {
                "frequency": "first_session_each_month", "max_orders": 12, "shortlist_size": 8,
                "max_position_weight": .3, "target_names": 4, "max_turnover": 1.80,
                "fixed_exposure": .95, "initial_cash": 1_000_000.}}
            out = root / "run"
            journal = Journal(out, create_provider("demo"))
            accounts = run_trading(out, market, scores, cfg, journal)
            journal.finish()
            self.assertEqual(len(accounts), 5)
            full = accounts["Full_Agent_Team"]
            for a in accounts.values():
                for key, value in a.get("reconciliation", {}).items():
                    self.assertLess(value, .005 if "share" in key else .01)
            for actual, control in zip(full["sessions"], accounts["Exposure_Matched_Rule"]["sessions"]):
                dec = actual["decision"]
                self.assertEqual([r["role"] for r in dec["trace"]["debate"]["rounds"]],
                                 ["BULL", "BEAR", "BULL", "BEAR"])
                self.assertEqual(dec["audit"]["grounding_score"], 1.)
                self.assertIn("risk", dec["trace"])
                self.assertIn("regime_memo", dec["trace"])
                self.assertIn("signal", dec["trace"])
                self.assertEqual(dec["target_exposure"], control["decision"]["team_target_exposure"])
                after, matched = actual["account_after"], control["account_after"]
                self.assertLess(abs(after["cash_cny"]/after["equity_cny"] - matched["cash_cny"]/matched["equity_cny"]), .03)
            marks = risk_interventions(market, full["sessions"], cfg["periods"]["test"])
            self.assertTrue(marks)
            self.assertTrue(all(e["markout_end"] is None or e["markout_end"] <= cfg["periods"]["test"][1] for e in marks))


if __name__ == "__main__":
    unittest.main()
