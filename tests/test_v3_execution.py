import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.v3.execution_v3 import clip_orders, exposure_gaps, projected_exposure, rank_rule, run_account
from factorlab.v3.market_v3 import MarketV3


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
