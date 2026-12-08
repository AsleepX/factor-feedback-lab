import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from factorlab.v3.stress_test import _breakeven, run_stress


class CostMarket:
    data_dir = "fixture"
    calls = []

    def __init__(self, data_dir=None, market=None, cost_multiplier=1, extra_slippage_bps=0, **kwargs):
        self.cost = cost_multiplier
        self.slip = extra_slippage_bps
        self.dates = pd.bdate_range("2018-01-02", periods=12)

    def benchmarks(self, start, end):
        return (pd.Series(0, index=self.dates),) * 2

    def compute_scores(self, tree, start, end):
        return pd.DataFrame({"A": 3, "B": 5}, index=self.dates)

    def backtest_scores(self, scores, start, end):
        self.calls.append((self.cost, self.slip, start, end))
        fee = 0.004 * self.cost + self.slip / 10000
        r = np.full(len(self.dates), 0.009 - fee)
        r[0] = 0
        return pd.DataFrame({"net_return": r, "cost": fee, "turnover": 0.5,
                             "nav": np.cumprod(1 + r)}, index=self.dates)


class StressTests(unittest.TestCase):
    def test_cost_scenarios_reexecute_and_slice_only_within_test(self):
        market = CostMarket()
        market.calls.clear()
        cfg = {"periods": {"test": ["2018-01-02", "2018-01-17"]}, "market": "csi300",
               "portfolio": {}, "allowed_fields": ["close"], "stress": {
                   "cost_scenarios": [[1, 0], [2, 0], [3, 10]],
                   "windows": {"old": ["2015-01-01", "2015-12-31"], "bear": ["2018-01-06", "2018-01-15"]},
                   "order_policy": "freeze_base_instructions_reapply_feasibility"}}
        frozen = {"trees": {"s": {"field": "close"}}, "selections": {
            "seed": {"ids": ["s"], "weights": [1], "method": "single"}}}
        with (tempfile.TemporaryDirectory() as temp,
              patch("factorlab.v3.stress_test.verify_freeze", return_value=frozen),
              patch("factorlab.v3.stress_test.unseal", return_value={"config": cfg})):
            result = run_stress(Path(temp), market, cfg, frozen)
            s = result["scenarios"]["3x"]
            self.assertTrue((Path(temp) / s["factors"]["seed"]["nav_file"]).exists())
            self.assertEqual(s["slices"]["factors/seed"]["old"], {"n_days": 0, "status": "outside_test"})
            self.assertEqual(s["slices"]["factors/seed"]["bear"]["n_days"], 6)
            self.assertLess(s["factors"]["seed"]["period_return_minus_base"], 0)
            self.assertEqual(result["breakeven"]["factors/seed"]["brackets"], [["2x", "3x"]])
            self.assertEqual(market.calls, [(i, slip, *cfg["periods"]["test"]) for i, slip in [[1, 0], [2, 0], [3, 10]]])
            with self.assertRaisesRegex(ValueError, "freeze"):
                run_stress(Path(temp), market, cfg, {"changed": True})
        self.assertEqual(_breakeven([("1x", 0.15), ("2x", 0.04)])["brackets"], [])
