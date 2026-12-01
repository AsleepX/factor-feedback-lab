"""Check timing, fees, and index membership with a self-contained Qlib fixture."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.market import Market, _daily_rank_ic, _next_close_returns


def _write_market(root):
    days = pd.bdate_range("2019-01-02", periods=20)
    for subdir in ["calendars", "instruments", "features"]:
        (root / subdir).mkdir()
    with (root / "calendars" / "day.txt").open("w") as stream:
        for day in days:
            stream.write(f"{day:%Y-%m-%d}\n")
    stocks = ["SH600001", "SH600002", "SH600003"]
    bounds = [(0, 8), (0, 19), (0, 19)]
    with (root / "instruments" / "csi300.txt").open("w") as stream:
        for stock, (start, end) in zip(stocks, bounds):
            stream.write(f"{stock}\t{days[start]:%Y-%m-%d}\t{days[end]:%Y-%m-%d}\n")
    prices = {}
    for n, stock in enumerate(stocks):
        folder = root / "features" / stock.lower()
        folder.mkdir()
        # The first stock leads the ranking until it exits the index.
        close = 10 * (1 + (3 - n) / 100) ** np.arange(len(days))
        prices[stock] = close
        fields = {
            "close": close, "open": close, "factor": np.ones(len(days)),
            "volume": np.full(len(days), 1e6), "change": np.full(len(days), (3 - n) / 100),
        }
        for field, values in fields.items():
            np.r_[0, values].astype("<f4").tofile(folder / f"{field}.day.bin")
    return days, prices


class MarketTests(unittest.TestCase):
    def test_labels_respect_actual_sessions_missing_quotes_and_split_end(self):
        days = pd.bdate_range("2019-01-02", periods=5)
        close = pd.DataFrame({"A": [10, 20, 30, np.nan, 40], "B": [10, 10, 9, 8, 7]}, index=days)
        labels = _next_close_returns(close)
        self.assertAlmostEqual(labels.loc[days[0], "A"], 0.5)
        self.assertTrue(np.isnan(labels.loc[days[1], "A"]))
        self.assertTrue(labels.iloc[-2:].isna().all().all())
        scores = pd.DataFrame({"A": [1], "B": [0]}, index=days[:1])
        self.assertAlmostEqual(_daily_rank_ic(scores, labels).iloc[0], 1)

    def test_real_qlib_fills_membership_and_net_cash_reconcile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            days, prices = _write_market(root)
            market = Market(root, topk=1, n_drop=1)
            start, end = days[4], days[14]
            formula = {"kind": "momentum", "window": 2}
            metrics = market.evaluate(
                formula, start, end, nav_path=root / "nav.csv", fills_path=root / "fills.csv"
            )
            nav = pd.read_csv(root / "nav.csv", index_col="date", parse_dates=True)
            fills = pd.read_csv(root / "fills.csv", parse_dates=["signal_date", "execution_date"])
            self.assertEqual(nav.index[0], start)
            self.assertEqual(nav.index[-1], end)
            self.assertTrue(nav["rank_ic"].iloc[-2:].isna().all())
            self.assertAlmostEqual(metrics["rank_ic"], 1.0)
            self.assertEqual(fills.iloc[0]["signal_date"], start)
            self.assertEqual(fills.iloc[0]["execution_date"], days[5])
            self.assertEqual(fills.iloc[0]["instrument"], "SH600001")
            self.assertAlmostEqual(fills.iloc[0]["fill_price"], prices["SH600001"][5], places=5)
            self.assertTrue((fills["signal_date"] < fills["execution_date"]).all())
            sold = fills[(fills["instrument"] == "SH600001") & (fills["side"] == "sell")]
            self.assertEqual(sold.iloc[0]["execution_date"], days[10])
            self.assertGreater(sold.iloc[0]["trade_value"], 0)
            self.assertAlmostEqual(nav["nav"].iloc[0], 1)
            self.assertGreater(nav["cost"].sum(), 0)
            net = (1 + nav["gross_return"] - nav["cost"]).cumprod()
            np.testing.assert_allclose(nav["nav"], net)
            self.assertAlmostEqual(metrics["annual_return"], net.iloc[-1] ** (252 / len(net)) - 1)
            self.assertEqual(metrics, market.evaluate(formula, start, end))


if __name__ == "__main__":
    unittest.main()
