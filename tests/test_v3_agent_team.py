from pathlib import Path
import math
import tempfile
import unittest
from unittest.mock import patch

from factorlab.v3.agent_team import _risk_context, _team_decision, audit_citations, bind_risk, risk_interventions, run_trading
from factorlab.v3.journal import Journal, RejectedResponses
from factorlab.v3.market_v3 import MarketV3
from factorlab.v3.provider import create_provider
from factorlab.v3.report import _trading_quality, select_risk_case
from test_v3_execution import quotes


class TeamTests(unittest.TestCase):
    def test_grounding_audits_wrong_rank_unknown_code_and_missing_field(self):
        evidence = {"candidates": [{"instrument": "A", "rank": 2}]}
        facts = [{"instrument": code, "field": field, "claimed_value": val} for code, field, val in
                 [("A", "rank", 2), ("A", "rank", 1), ("B", "rank", 0), ("A", "unknown", 1)]]
        audit = audit_citations(evidence, facts)
        self.assertEqual(audit["hallucination_rate"], .75)
        self.assertIsNone(audit_citations(evidence, [])["grounding_score"])

    def test_failed_fourth_debate_turn_keeps_three_accepted_citations(self):
        class FailsLastTurn:
            def ask(self, key, role, payload, schema, validate, *, demo):
                if key.endswith(".BEAR.2"):
                    raise RejectedResponses("fourth turn exhausted validation attempts")
                reply = demo(payload)
                if key.endswith(".BEAR.1"):
                    reply["cited_facts"][0]["claimed_value"] = 99
                validate(reply)
                return reply

        snapshot = {"signal_date": "2020-01-02", "candidates": [{"instrument": "A", "rank": 1}],
                    "equity_cny": 1000, "cash_cny": 200, "fees": {}}
        with patch("factorlab.v3.agent_team._signal_memo", return_value={"memo": {"preferred": ["A"]}}), \
             patch("factorlab.v3.agent_team._regime_memo", return_value={}):
            result = _team_decision(FailsLastTurn(), snapshot, {}, {}, True)
        self.assertEqual(result["orders"], [])
        self.assertAlmostEqual(result["target_exposure"], .8)
        self.assertIn("decision_error", result["trace"])
        self.assertEqual([(r["role"], r["round"]) for r in result["trace"]["debate"]["rounds"]],
                         [("BULL", 1), ("BEAR", 1), ("BULL", 2)])
        stats = _trading_quality({"team": {"sessions": [{"decision": result, "orders": []}]}})["team"]
        self.assertEqual((stats["claims"], stats["incorrect_claims"]), (3, 1))
        self.assertAlmostEqual(stats["hallucination_rate"], 1 / 3)
        self.assertEqual(stats["fail_closed_sessions"], 1)
        self.assertIsNone(stats["order_flow"]["exchange_zero_fill_rate"])

    def test_binding_veto_scale_and_exposure_cap(self):
        candidates = [{"instrument": c, "rank": i + 1, "close_cny": 10,
                       "max_buy_lots": 9, "max_sell_lots": 0} for i, c in enumerate("ABC")]
        snap = {"candidates": candidates, "cash_cny": 10000, "equity_cny": 10000, "max_orders": 3,
                "signal_date": "2018-01-02", "shortlist_size": 3, "max_turnover": 1.8,
                "fees": {"open_cost": .0005, "close_cost": .0015, "min_cost": 5}}
        draft = {"orders": [{"instrument": c, "side": "buy", "quantity_lots": 3} for c in "ABC"]}
        risk = {"portfolio_equity_cap": .31, "overall_risk_note": "retain cash", "order_verdicts": [
            {"instrument": "A", "approved_lots": 0, "action": "VETO"},
            {"instrument": "B", "approved_lots": 2, "action": "SCALE_DOWN"},
            {"instrument": "C", "approved_lots": 3, "action": "APPROVE"}]}
        decision = bind_risk(snap, draft, risk)
        self.assertEqual([(o["instrument"], o["quantity_lots"]) for o in decision["orders"]],
                         [("B", 2), ("C", 1)])

    def test_binding_existing_exposure_without_draft_sales_and_infeasible_caps(self):
        s = {"candidates": [{"instrument": "A", "rank": 2, "close_cny": 10., "holding_weight": .8,
                             "max_sell_lots": 80, "max_buy_lots": 0}],
             "equity_cny": 100000., "cash_cny": 20000., "fees": {"open_cost": .0005, "close_cost": .0015, "min_cost": 5.},
             "signal_date": "2020-01-02", "max_orders": 1, "max_turnover": .9, "shortlist_size": 5, "lot_size": 100}
        review = {"portfolio_equity_cap": .55, "overall_risk_note": "reduce equity", "order_verdicts": []}
        final = bind_risk(s, {"orders": []}, review)
        self.assertEqual(final["orders"], [{"instrument": "A", "side": "sell", "quantity_lots": 26}])
        self.assertEqual(final["risk_binding"]["additional_sales"], final["orders"])
        self.assertEqual(final["risk_binding"]["signal_status"], "within_cap")
        limited = bind_risk(dict(s, max_turnover=.05), {"orders": []}, review)
        self.assertEqual(limited["orders"][0]["quantity_lots"], 5)
        self.assertIn("turnover_budget", limited["risk_binding"]["limiting_constraints"])
        self.assertGreater(limited["risk_binding"]["projected_excess"], .19)
        sale = [{"instrument": "A", "side": "sell", "quantity_lots": 50}]
        veto = dict(review, order_verdicts=[{"instrument": "A", "action": "VETO", "approved_lots": 0}])
        held = bind_risk(s, {"orders": sale}, veto)
        self.assertFalse(held["orders"])
        self.assertIn("already_reviewed_sale", held["risk_binding"]["limiting_constraints"])
        buy = [{"instrument": "A", "side": "buy", "quantity_lots": 1}]
        blocked_buy = dict(s, candidates=[dict(s["candidates"][0], max_buy_lots=1)])
        reversed_plan = bind_risk(blocked_buy, {"orders": buy}, veto)
        self.assertEqual(reversed_plan["orders"], final["orders"])

    def test_risk_estimate_uses_cash_weights_pair_correlations_and_observed_drawdown(self):
        s = {"equity_cny": 100000., "lot_size": 100, "drawdown": -.12, "signal_date": "2020-01-02",
             "fees": {"open_cost": .0005, "close_cost": .0015, "min_cost": 5.},
             "candidates": [{"instrument": c, "holding_weight": w, "close_cny": 10, "vol_20d_ann": vol}
                            for c, w, vol in [("A", .5, .2), ("B", .25, .4)]],
             "holdings_correlation": {"A": {"B": .5}, "B": {"A": .5}}}
        draft = {"orders": [{"instrument": "B", "side": "sell", "quantity_lots": 25}]}
        risk = _risk_context(s, draft, {})
        expected = math.sqrt(.03)
        self.assertAlmostEqual(risk["current"]["annualized_portfolio_vol"], expected)
        self.assertAlmostEqual(risk["drawdown_limit"], 2 * expected * math.sqrt(20/252))
        self.assertTrue(risk["drawdown_limit_breached"])
        self.assertAlmostEqual(risk["current"]["equity_sleeve_hhi"], 5 / 9)
        self.assertAlmostEqual(risk["proposed"]["annualized_portfolio_vol"], .2 * 50000 / (100000 - 37.5))
        self.assertEqual(risk["industry_concentration"]["status"], "unavailable")
        s["holdings_correlation"]["B"]["A"] = None
        missing = _risk_context(s, draft, {})
        self.assertIsNone(missing["current"]["annualized_portfolio_vol"])
        self.assertIsNone(missing["drawdown_limit_breached"])
        self.assertEqual(missing["current"]["missing_pairs"], [["B", "A"]])
        s["candidates"][1]["vol_20d_ann"] = None
        self.assertEqual(_risk_context(s, draft, {})["current"]["missing_vol"], ["B"])

    def test_high_vol_case_requires_registered_intervention(self):
        prior = {"vol_label": "HIGH_VOL_STRESS", "portfolio_equity_cap": .7, "previous_cap": .7}
        continued = dict(prior, action="APPROVE")
        veto = dict(prior, action="VETO")
        self.assertEqual(select_risk_case([continued, veto]), veto)
        self.assertIsNone(select_risk_case([continued, dict(prior, action="CAP_LIQUIDATION")]))
        lower = dict(prior, portfolio_equity_cap=.5, action="CAP_LIQUIDATION")
        self.assertEqual(select_risk_case([continued, lower, veto]), lower)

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
                self.assertEqual(dec["trace"]["portfolio_risk"]["as_of"], actual["snapshot"]["signal_date"])
                self.assertIn("risk_assessment", dec["trace"]["risk"])
                self.assertIn("execution_status", actual["risk_execution"])
                self.assertEqual(dec["target_exposure"], control["decision"]["team_target_exposure"])
                after, matched = actual["account_after"], control["account_after"]
                self.assertLess(abs(after["cash_cny"]/after["equity_cny"] - matched["cash_cny"]/matched["equity_cny"]), .03)
            marks = risk_interventions(market, full["sessions"], cfg["periods"]["test"])
            self.assertTrue(marks)
            self.assertTrue(all(e["markout_end"] is None or e["markout_end"] <= cfg["periods"]["test"][1] for e in marks))


if __name__ == "__main__":
    unittest.main()
