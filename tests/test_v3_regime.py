import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.v3.regime import MarketRegimeAnalyzer


class MarketFixture:
    def __init__(self):
        self.calendar = pd.bdate_range("2017-01-02", periods=330)
        rng = np.random.default_rng(111)
        self.index = pd.Series(np.exp(np.cumsum(rng.normal(0.001, 0.003, len(self.calendar)))),
                               index=self.calendar)
        prices = pd.DataFrame({"A": self.index * 50, "B": self.index * 1.03, "X": self.index ** -1},
                              index=self.calendar)
        self.fields = {"close": prices, "volume": prices * 0 + 60, "change": prices.pct_change(fill_method=None)}
        self.members = prices.notna()
        self.members["X"] = False
        self.requests = []

    def load_panel(self, start, end, warmup):
        self.requests.append((start, end))
        i = self.calendar.get_loc(start)
        ix = self.calendar[max(0, i - warmup):self.calendar.get_loc(end) + 1]
        return {k: v.loc[ix] for k, v in self.fields.items()}, self.members.loc[ix], self.index.loc[ix]


class RegimeTests(unittest.TestCase):
    def test_future_shock_and_nonmembers_cannot_change_snapshot(self):
        market = MarketFixture()
        i = 300
        date = market.calendar[i]
        market.fields["change"].loc[date, ["A", "B", "X"]] = [0.1, -0.02, -0.20]
        analyzer = MarketRegimeAnalyzer(market)
        first = analyzer.snapshot(date)
        self.assertEqual(first["vol_percentile_n"], 252)
        self.assertEqual(first["limit_up_pct"], 0.5)
        self.assertEqual(first["limit_down_pct"], 0.0)
        self.assertAlmostEqual(first["index_ret_60d"], market.index.iloc[i] / market.index.iloc[i - 60] - 1)
        self.assertAlmostEqual(first["market_vol_20d_ann"],
                               market.index.pct_change().iloc[i - 19:i + 1].std() * np.sqrt(252))
        market.index.iloc[i + 1:] *= 1000
        for frame in market.fields.values():
            frame.iloc[i + 1:] = -1e6
            frame["X"] = np.arange(len(frame)) * 1e9
        self.assertEqual(first, analyzer.snapshot(date))
        self.assertTrue(all(end == date for _, end in market.requests))
        json.dumps(first, allow_nan=False)

    def test_macro_release_date_and_missing_history(self):
        market = MarketFixture()
        with tempfile.TemporaryDirectory() as temp:
            csv = Path(temp) / "macro.csv"
            csv.write_text("release_date,pmi,rate\n2017-01-02,51,1.5\n2017-01-04,52,\n2017-01-05,99,2\n")
            analyzer = MarketRegimeAnalyzer(market, csv)
            snap = analyzer.snapshot("2017-01-04")
            self.assertEqual(snap["macro_indicators"], {"pmi": 52, "rate": 1.5})
            self.assertEqual(snap["macro_release_dates"]["rate"], "2017-01-02")
            self.assertIsNone(snap["market_vol_20d_ann"])
            self.assertEqual(snap["trend_label"], "INSUFFICIENT_HISTORY")
            self.assertEqual(snap["vol_label"], "INSUFFICIENT_HISTORY")
            json.dumps(snap, allow_nan=False)
            csv.write_text("observation_date,pmi\n2017-01-02,90\n")
            with self.assertRaisesRegex(ValueError, "release_date"):
                MarketRegimeAnalyzer(market, csv)
