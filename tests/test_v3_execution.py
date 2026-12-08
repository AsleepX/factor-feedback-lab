import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.v3.agent_team import bind_risk, risk_interventions
from factorlab.v3.execution_v3 import (
    _inventory_audit, _reconcile, clip_orders, exposure_gaps, projected_exposure, rank_rule, run_account,
)
from factorlab.v3.market_v3 import MarketV3
from factorlab.v3.report import _trading_quality


def quotes(root):
    dates = pd.bdate_range("2017-11-01", "2018-03-09")
    for d in ("instruments", "calendars", "features"):
        (root / d).mkdir()
    (root / "calendars/day.txt").write_text("".join(f"{d:%Y-%m-%d}\n" for d in dates))
    codes = [f"SH60000{i}" for i in range(8)]
    (root / "instruments/csi300.txt").write_text("".join(
        f"{c}\t{dates[0]:%Y-%m-%d}\t{dates[-1]:%Y-%m-%d}\n" for c in codes))
    rng = np.random.default_rng(44)
    for code in [*codes, "SH000300"]:
        folder = root / "features" / code.lower()
        folder.mkdir()
        factor = np.full(len(dates), 2.0)
        adjusted = 10 * factor * np.exp(rng.normal(0, .002, len(dates)).cumsum())
        fields = {"close": adjusted, "open": adjusted, "volume": np.full(len(dates), 1e5),
                  "factor": factor, "change": np.r_[0., adjusted[1:] / adjusted[:-1] - 1]}
        for k, v in fields.items():
            np.r_[0., v].astype("<f4").tofile(folder / f"{k}.day.bin")
    scores = pd.DataFrame(0., index=dates, columns=codes)
    for i, day in enumerate(dates):
        scores.loc[day] = np.arange(len(codes)) * (-1 if day.month % 2 else 1)
    return scores


class ExecutionTests(unittest.TestCase):
    def test_independent_orders_generate_feasible_and_unreachable_matching_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores = quotes(root)
            market = MarketV3(root)
            cfg = {"periods": {"test": ["2018-01-02", "2018-03-02"]},
                   "trading": {"frequency": "first_session_each_month", "max_orders": 10, "shortlist_size": 8,
                               "max_position_weight": .25, "max_turnover": 1.8, "initial_cash": 1_000_000.}}
            target = {}
            def team_decide(snapshot):
                month = pd.Timestamp(snapshot["signal_date"]).month
                # Deliberately use a different set of instruments and no mechanical rank allocator.
                if month == 1:
                    orders = [{"instrument": scores.columns[6], "side": "buy", "quantity_lots": 150}]
                elif month == 2:
                    orders = [{"instrument": scores.columns[6], "side": "sell", "quantity_lots": 100}]
                else:
                    orders = [{"instrument": c, "side": "buy", "quantity_lots": 150} for c in scores.columns[:4]]
                answer = {"orders": orders}
                target[snapshot["signal_date"]] = projected_exposure(snapshot, answer)
                return answer
            team = run_account(market, scores, cfg, team_decide)
            # A one-name control can match the first two targets; the last exceeds its .25 single-name cap.
            control = run_account(market, scores, cfg, lambda s: rank_rule(s, target[s["signal_date"]], 1))
            gaps = exposure_gaps({"Full_Agent_Team": team, "Exposure_Matched_Rule": control})
            self.assertNotEqual(team["sessions"][0]["orders"][0]["instrument"], control["sessions"][0]["orders"][0]["instrument"])
            self.assertEqual(gaps["actual"]["at_or_above_threshold"], ["2018-03-01"])
            self.assertGreater(abs(gaps["decisions"][-1]["projected_gap"]), .30)
            for account in (team, control):
                self.assertLess(account["reconciliation"]["max_cash_error_cny"], .01)
                self.assertLess(account["reconciliation"]["max_share_error"], .005)

    def test_limit_down_prevents_cap_liquidation_and_markout_records_the_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores = quotes(root)
            code = scores.columns[0]
            # Qlib's exchange consumes $change when computing its daily price-limit mask.
            path = root / "features" / code.lower() / "change.day.bin"
            quote = np.fromfile(path, dtype="<f4")
            quote[1 + scores.index.get_loc("2018-02-02")] = -.10
            quote.tofile(path)
            market = MarketV3(root)
            cfg = {"periods": {"test": ["2018-01-02", "2018-03-05"]},
                   "trading": {"frequency": "first_session_each_month", "max_orders": 2, "shortlist_size": 8,
                               "max_position_weight": .4, "max_turnover": .95, "initial_cash": 1_000_000.}}
            def decide(s):
                if s["signal_date"] == "2018-01-02":
                    return {"orders": [{"instrument": code, "side": "buy", "quantity_lots": 300}]}
                draft = {"orders": []}
                review = {"portfolio_equity_cap": 0., "order_verdicts": [], "overall_risk_note": "Move to cash"}
                result = bind_risk(s, draft, review)
                result["trace"] = {"draft": draft, "risk": review, "regime_snapshot": {"vol_label": "HIGH_VOL_STRESS"}}
                return result
            account = run_account(market, scores, cfg, decide)
            blocked = account["sessions"][1]
            self.assertEqual(blocked["decision"]["risk_binding"]["signal_status"], "within_cap")
            self.assertEqual(blocked["orders"][0]["status"], "rejected")
            self.assertEqual(blocked["orders"][0]["rejection_reason"], "limit_down_sell")
            self.assertEqual(blocked["risk_execution"]["execution_status"], "above_cap")
            self.assertIn("partial_or_rejected_orders", blocked["risk_execution"]["reasons"])
            self.assertLess(account["reconciliation"]["max_cash_error_cny"], .01)
            first, tail = risk_interventions(market, account["sessions"], cfg["periods"]["test"])
            self.assertEqual(first["action"], "CAP_LIQUIDATION")
            self.assertEqual(first["observed_filled_shares"], 0.)
            self.assertEqual(first["additional_lots"], 300)
            self.assertAlmostEqual(first["hypothetical_gross_risk_effect_cny"],
                                   -first["forward_20d_return"] * blocked["snapshot"]["lot_size"] * 300
                                   * market._prices(code, "close", market.calendar.get_loc("2018-02-02"), 1)[0] / 2, places=3)
            self.assertEqual(tail["missing_reason"], "window_ends_after_test")
            self.assertIsNone(tail["hypothetical_gross_risk_effect_cny"])

    def test_market_shortfalls_and_pre_exchange_rejections_have_distinct_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores = quotes(root)
            codes = scores.columns[:4].tolist()
            loc = 1 + scores.index.get_loc("2018-01-03")
            for code, field, value in [(codes[0], "change", .1), (codes[1], "close", np.nan),
                                       (codes[2], "factor", np.nan), (codes[3], "close", 40.)]:
                path = root / "features" / code.lower() / (field + ".day.bin")
                quotes_bin = np.fromfile(path, dtype="<f4")
                quotes_bin[loc] = value
                quotes_bin.tofile(path)
            cfg = {"periods": {"test": ["2018-01-02", "2018-01-04"]},
                   "trading": {"frequency": "first_session_each_month", "max_orders": 4, "shortlist_size": 8,
                               "max_position_weight": 1., "max_turnover": 1., "initial_cash": 100000.}}
            def decide(_snapshot):
                return {"orders": [{"instrument": code, "side": "buy", "quantity_lots": lots}
                                   for code, lots in zip(codes, [1, 1, 1, 85])]}
            account = run_account(MarketV3(root), scores, cfg, decide)
            receipt = account["sessions"][0]["orders"]
            self.assertEqual([r["rejection_reason"] for r in receipt],
                             ["limit_up_buy", "qlib_suspended_missing_close", "missing_execution_adjustment",
                              "insufficient_execution_cash"])
            self.assertEqual([r["exchange_submitted"] for r in receipt], [True, True, False, True])
            flow = _trading_quality({"rule": account})["rule"]["order_flow"]
            self.assertEqual((flow["decision_order_lines"], flow["exchange_submitted"], flow["pre_exchange_rejected"]),
                             (4, 3, 1))
            self.assertEqual(flow["exchange_zero_fill_rate"], 2 / 3)
            self.assertEqual(flow["exchange_partial_fill_rate"], 1 / 3)
            self.assertEqual(flow["exchange_partial_fills_by_reason"], {"insufficient_execution_cash": 1})

    def test_qlib_near_full_sale_records_noncash_fraction_and_checks_it_on_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores = quotes(root)
            code = scores.columns[0]
            # A small change in the adjustment factor leaves a fractional share
            # when February's exchange fills the exact 379-lot sale.
            path = root / "features" / code.lower() / "factor.day.bin"
            factor = np.fromfile(path, dtype="<f4")
            factor[1 + scores.index.get_loc("2018-02-01"):] *= 1.0000032
            factor.tofile(path)
            cfg = {"periods": {"test": ["2018-01-02", "2018-02-02"]},
                   "trading": {"frequency": "first_session_each_month", "max_orders": 2,
                               "shortlist_size": 8, "max_position_weight": .8,
                               "max_turnover": .95, "initial_cash": 1_000_000.}}
            def decide(s):
                side = "buy" if s["signal_date"] == "2018-01-02" else "sell"
                return {"orders": [{"instrument": code, "side": side, "quantity_lots": 379}]}
            account = run_account(MarketV3(root), scores, cfg, decide)
            first, sale = account["sessions"]
            row, = sale["orders"]
            adj, = sale["inventory_adjustments"]
            self.assertEqual(row["filled_shares"], 37900)
            self.assertNotIn(code, sale["account_after"]["holdings"])
            self.assertGreater(-adj["signed_shares"], .10)
            self.assertLess(-adj["signed_shares"], .14)
            self.assertEqual(adj["signed_market_value_cny"], adj["signed_shares"] * row["fill_price_cny"])
            self.assertEqual(adj["cash_flow_cny"], 0.)
            self.assertAlmostEqual(sale["account_before"]["cash_cny"] + row["trade_value_cny"] - row["fee_cny"],
                                   sale["account_after"]["cash_cny"])
            self.assertEqual(account["reconciliation"]["max_share_error"], 0.)
            frame = pd.DataFrame(account["nav"]).set_index("date")
            frame.index = pd.to_datetime(frame.index)
            for patch in ([], [dict(adj, signed_shares=0.)]):
                tampered = dict(sale, inventory_adjustments=patch)
                with self.assertRaisesRegex(RuntimeError, "noncash inventory adjustments"):
                    _reconcile([first, tampered], frame)
            opening = copy.deepcopy(sale["account_before"]["holdings"])
            opening[code]["adjusted_amount"] += 100
            with self.assertRaisesRegex(RuntimeError, "outside its full-sale tolerance"):
                _inventory_audit(opening, {}, [row])
            remainder = opening[code]["adjusted_amount"] - row["filled_adjusted_amount"]
            with self.assertRaisesRegex(RuntimeError, "position change do not reconcile"):
                _inventory_audit(opening, {code: {"adjusted_amount": remainder - 1 / row["execution_factor"]}}, [row])
            with self.assertRaisesRegex(RuntimeError, "Unexplained holding change between"):
                _reconcile([first, dict(sale, account_before=dict(sale["account_before"], holdings=opening))], frame)
            with self.assertRaisesRegex(RuntimeError, "without a fill"):
                _inventory_audit(opening, {}, [])

    def test_qlib_fills_conserve_shares_cash_and_fees_under_slippage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scores = quotes(root)
            market = MarketV3(root, cost_multiplier=3., extra_slippage_bps=10)
            config = {"periods": {"test": ["2018-01-02", "2018-03-02"]},
                      "trading": {"frequency": "first_session_each_month", "max_orders": 10, "shortlist_size": 8,
                                  "max_position_weight": .30, "target_names": 4, "max_turnover": .90,
                                  "initial_cash": 1_000_000.}}
            targets = {}
            def decide(snapshot):
                day = snapshot["signal_date"]
                for code, history in snapshot["history"].items():
                    self.assertEqual(history[-1]["date"], day)
                    self.assertLessEqual(len(history), 20)
                self.assertGreaterEqual(snapshot["return_since_start"], -1.)
                decision = rank_rule(snapshot, .6, 4)
                targets[day] = projected_exposure(snapshot, decision)
                return decision
            team = run_account(market, scores, config, decide)
            matched = run_account(market, scores, config,
                                  lambda s: rank_rule(s, targets[s["signal_date"]], 4))
            self.assertEqual(team["nav"][0]["net_return"], 0)
            self.assertEqual(len(team["sessions"]), 3)
            coverage = exposure_gaps({"Full_Agent_Team": team, "Exposure_Matched_Rule": matched})
            self.assertEqual(coverage["actual"]["within_threshold_fraction"], 1.)
            self.assertEqual(len(coverage["decisions"]), 3)
            for actual, control in zip(team["sessions"], matched["sessions"]):
                self.assertGreater(actual["execution_date"], actual["snapshot"]["signal_date"])
                after = actual["account_after"]
                self.assertLess(abs(after["cash_cny"]/after["equity_cny"] -
                                    control["account_after"]["cash_cny"]/control["account_after"]["equity_cny"]), .03)
                for row in actual["orders"]:
                    self.assertEqual(row["filled_shares"], row["quantity_lots"] * 100)
                self.assertNotIn("history", actual["snapshot"])
            for key, value in team["reconciliation"].items():
                self.assertLess(value, .005 if "share" in key else .01)
            self.assertTrue({"sell", "buy"} <= {r["side"] for r in team["sessions"][1]["orders"]})

    def test_clipping_recomputes_turnover_and_maintains_cash_and_universe(self):
        snap = {"candidates": [{"instrument": "A", "rank": 1, "close_cny": 10., "max_buy_lots": 10,
                               "max_sell_lots": 0}, {"instrument": "H", "rank": None, "close_cny": 10.,
                                                     "max_buy_lots": 0, "max_sell_lots": 3}],
                "cash_cny": 500., "equity_cny": 5500., "fees": {"min_cost": 5., "open_cost": .001, "close_cost": .002},
                "max_orders": 3, "max_turnover": .95, "lot_size": 100, "shortlist_size": 3}
        proposed = [{"instrument": "A", "side": "buy", "quantity_lots": 10},
                    {"instrument": "H", "side": "sell", "quantity_lots": 8}]
        clipped = clip_orders(snap, proposed)
        self.assertEqual([(r["side"], r["quantity_lots"]) for r in clipped], [("sell", 3), ("buy", 2)])
