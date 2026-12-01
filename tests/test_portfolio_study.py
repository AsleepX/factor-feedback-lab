import json
import tempfile
import unittest
from pathlib import Path

from factorlab.market import Market
from factorlab.portfolio_study import _fixed_decision, _select_case, _validate_decision, run_portfolios
from test_market import _write_market


def _snapshot():
    return {
        "signal_date": "2014-01-02", "cash_cny": 100000, "equity_cny": 100000, "lot_size": 100,
        "max_orders": 3, "max_position_weight": 0.25,
        "fees": {"min_cost": 5.0, "open_cost": 0.0005, "close_cost": 0.0015},
        "candidates": [{"instrument": code, "rank": rank, "previous_rank": rank,
                        "close_cny": 10.0, "held_lots": 0, "max_buy_lots": 25,
                        "cash_only_max_buy_lots": 25, "max_sell_lots": 0}
                       for rank, code in enumerate(("A", "B", "C"), 1)],
    }


class PortfolioStudyTests(unittest.TestCase):
    def test_rule_spends_gross_budget_across_names(self):
        snapshot = _snapshot()
        decision = _fixed_decision(snapshot, 3, 0.32, 3)
        self.assertEqual([(r["instrument"], r["quantity_lots"]) for r in decision["orders"]],
                         [("A", 25), ("B", 7)])
        _validate_decision(snapshot, decision, 3, 0.32)

    def test_incorrect_rank_or_too_much_turnover_is_rejected(self):
        snapshot = _snapshot()
        decision = _fixed_decision(snapshot, 3, 0.60, 3)
        with self.assertRaisesRegex(ValueError, "turnover limit"):
            _validate_decision(snapshot, decision, 3, 0.26)
        decision["orders"][0]["previous_rank"] = 77
        with self.assertRaisesRegex(ValueError, "previous_rank"):
            _validate_decision(snapshot, decision, 3, 0.60)

    def test_an_explicit_hold_produces_no_fill_case(self):
        snapshot = _snapshot()
        decision = {"signal_date": snapshot["signal_date"], "rationale": "Hold cash", "orders": []}
        _validate_decision(snapshot, decision, 3, 0.60)
        self.assertEqual(_select_case([{"orders": []}])["status"], "no_positive_fill")

    def test_earlier_buy_is_selected_before_later_sale_on_a_different_day(self):
        fill = {"filled_shares": 100, "filled_adjusted_amount": 50, "instrument": "A", "execution_factor": 2, "side": "buy",
                "trade_value_cny": 1000, "fee_cny": 5}
        first_rebalance = {
            "orders": [fill], "execution_date": "2014-02-10", "decision": {"orders": []},
            "snapshot": {"signal_date": "2014-02-07", "previous_date": "2014-01-30",
                         "candidates": [{"instrument": "A"}], "cash_cny": 3000, "equity_cny": 4000},
            "account_before": {"cash_cny": 3000, "holdings": {"A": {"shares": 100, "adjusted_amount": 100}}},
            "account_after": {"cash_cny": 1995, "holdings": {"A": {"shares": 300, "adjusted_amount": 150}}},
        }
        later_sell = {"orders": [{"side": "sell", "filled_shares": 100}]}
        case = _select_case([{"orders": []}, first_rebalance, later_sell])
        self.assertEqual(case["fill"]["side"], "buy")
        self.assertEqual(case["position"]["corporate_action_delta_shares"], 100)
        self.assertEqual(case["position"]["expected_shares_after"], 300)
        self.assertEqual(case["reconciliation"]["difference_cny"], 0)

    def test_float32_share_noise_does_not_create_phantom_corporate_action_or_residual(self):
        raw_shares = 39999.9927
        fill = {"filled_shares": 40000, "filled_adjusted_amount": raw_shares, "instrument": "A",
                "execution_factor": 1.0, "side": "sell", "trade_value_cny": 400000, "fee_cny": 600}
        session = {
            "orders": [fill], "execution_date": "2014-02-10", "decision": {"orders": []},
            "snapshot": {"signal_date": "2014-02-07", "previous_date": "2014-01-30",
                         "candidates": [{"instrument": "A"}], "cash_cny": 10000, "equity_cny": 410000},
            "account_before": {"cash_cny": 10000, "holdings": {"A": {"shares": 40000, "adjusted_amount": raw_shares}}},
            "account_after": {"cash_cny": 409400, "holdings": {}},
        }
        case = _select_case([session])
        self.assertEqual(case["position"]["corporate_action_delta_shares"], 0)
        self.assertEqual(case["position"]["shares_before"], 40000)
        self.assertEqual(case["position"]["expected_shares_after"], 0)
        self.assertEqual(case["position"]["difference_shares"], 0)

    def test_a_trade_requires_its_own_reason(self):
        snapshot = _snapshot()
        decision = _fixed_decision(snapshot, 3, 0.60, 3)
        decision["orders"][0]["reason"] = ""
        with self.assertRaisesRegex(ValueError, "reason"):
            _validate_decision(snapshot, decision, 3, 0.60)

    def test_two_real_qlib_accounts_and_a_reconciled_case(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calendar, _ = _write_market(root)
            dates = [calendar[i].date().isoformat() for i in (4, 9, 14)]
            end = calendar[17].date().isoformat()
            config = {
                "periods": {"test": [dates[0], end]},
                "trading": {"signal_dates": dates, "end_date": end, "initial_cash": 200000,
                            "shortlist_size": 2, "fixed_target_names": 1},
            }
            market = Market(root, topk=1, n_drop=1)
            calls = []

            def ask(key, prompt, validate):
                facts = json.loads(prompt.split("\n", 1)[1])
                snapshot = facts["snapshot"]
                calls.append(key)
                self.assertNotIn("execution_date", snapshot)
                self.assertTrue(all("filled_shares" not in c for c in snapshot["candidates"]))
                if snapshot["signal_date"] == dates[1]:
                    held = next(c for c in snapshot["candidates"] if c["max_sell_lots"] > 0)
                    orders = [{"instrument": held["instrument"], "side": "sell", "quantity_lots": held["held_lots"],
                               "rank": held["rank"], "previous_rank": held["previous_rank"], "reason": "Rank weakened."}]
                    decision = {"signal_date": snapshot["signal_date"], "rationale": "Reduce exposure", "orders": orders}
                else:
                    decision = _fixed_decision(snapshot, 2, 0.75, 1)
                validate(decision)
                return decision

            result = run_portfolios(market, {"op": "return", "arg": {"field": "close"}, "window": 2}, config, ask)
            self.assertEqual(calls, [f"portfolio-{d}" for d in dates])
            self.assertEqual([d["date"] for d in result["agent"]["daily_nav"]],
                             [d["date"] for d in result["fixed"]["daily_nav"]])
            self.assertEqual(result["agent"]["daily_nav"][0]["cash_cny"], 200000)
            self.assertEqual(result["fixed"]["daily_nav"][0]["cash_cny"], 200000)
            self.assertEqual(result["case"]["fill"]["side"], "sell")
            self.assertEqual(result["case"]["signal_date"], dates[1])
            self.assertAlmostEqual(result["case"]["reconciliation"]["difference_cny"], 0)
            self.assertAlmostEqual(result["case"]["position"]["difference_shares"], 0)


if __name__ == "__main__":
    unittest.main()
