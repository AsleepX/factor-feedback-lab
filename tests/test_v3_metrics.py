import json
import math
import unittest
from statistics import NormalDist

import numpy as np
import pandas as pd

from factorlab.v3.metrics import (
    compute_portfolio_metrics, compute_quintile_metrics, compute_signal_metrics,
    deflated_sharpe_ratio, paired_block_bootstrap,
)


class FinancialMetricTests(unittest.TestCase):
    def test_executable_horizons_and_hac(self):
        # The sign of P[t+2]/P[t+1] is deliberately unrelated to P[t+1]/P[t].
        a = np.array([0.1, -0.1, 0.1, 0.1, -0.1, -0.1, -0.1, 0.1, -0.1, 0.1])
        days = pd.bdate_range("2018-01-02", periods=len(a) + 1)
        close = pd.DataFrame({"A": np.r_[1, np.cumprod(1 + a)], "B": 1.0}, index=days)
        scores = pd.DataFrame({"A": 1.0, "B": 0.0}, index=days)
        m = compute_signal_metrics(scores, close, horizons=(1, 3))
        expected = np.sign(a[1:])
        np.testing.assert_allclose(list(m["daily_rank_ic"].values())[:-2], expected)
        self.assertEqual(list(m["daily_rank_ic"].values())[-2:], [None, None])
        centered = expected - expected.mean()
        kernel = np.maximum(0, 1 - abs(np.subtract.outer(np.arange(len(centered)),
                                                          np.arange(len(centered)))) / 6)
        self.assertAlmostEqual(m["ic_t_stat_nw"], expected.sum() / np.sqrt(centered @ kernel @ centered))
        self.assertAlmostEqual(m["rank_icir_ann"], np.sqrt(252) * expected.mean() / expected.std(ddof=1))
        self.assertLessEqual(m["decay_curve"]["3"]["n_days"], len(days) - 4)
        split_scores = scores.iloc[:-3]
        self.assertEqual(compute_signal_metrics(split_scores, close),
                         compute_signal_metrics(split_scores, close.iloc[:-3]))
        self.assertEqual(compute_signal_metrics(scores, close * np.nan)["rank_ic"], None)
        json.dumps(m, allow_nan=False)

    def test_groups_are_formed_before_observing_returns(self):
        r = np.arange(10) * 0.0001
        scores = pd.DataFrame([np.arange(10), np.arange(10)])
        labels = pd.DataFrame([r, r, r*np.nan, r*np.nan])
        labels.iloc[1, 1] = np.nan  # Remains in Q1; Q2..Q5 stay unchanged.
        m = compute_quintile_metrics(scores, labels)
        np.testing.assert_allclose(m["q_mean_daily_returns"], [0.000025, 0.00025, 0.00045, 0.00065, 0.00085])
        self.assertEqual(m["q_nav"]["Q5"]["1"], 1)
        self.assertAlmostEqual(m["q_nav"]["Q5"]["3"], (1.00085) ** 2)
        self.assertAlmostEqual(m["q_annual_returns"][-1], 1.00085 ** 252 - 1)
        self.assertAlmostEqual(m["monotonicity_spearman"], 1.0)
        tied = compute_quintile_metrics(scores * 0, labels)
        self.assertEqual(tied["n_days"], 0)
        self.assertEqual(tied["q_annual_returns"], [None] * 5)
        json.dumps(tied, allow_nan=False)

    def test_quintile_wealth_moves_on_exit_close_across_calendar_gap(self):
        days = pd.to_datetime(["2020-01-06", "2020-01-07", "2020-01-13", "2020-01-14", "2020-01-15"])
        prices = pd.DataFrame(1., index=days, columns=list("ABCDE"))
        prices.loc[days[2]:, "E"] = 2.
        scores = pd.DataFrame([range(5)]*len(days), index=days, columns=prices.columns, dtype=float)
        scores.loc[days[1]] = np.nan  # Omit this signal without compressing the execution calendar.
        labels = prices.shift(-2).div(prices.shift(-1)) - 1
        stats = compute_quintile_metrics(scores, labels)
        self.assertEqual(stats["n_days"], 2)
        self.assertEqual(stats["q_nav"]["Q5"], {"2020-01-07":1., "2020-01-13":2., "2020-01-15":2.})
        self.assertEqual(stats["q_mean_daily_returns"][-1], .5)
        ic = compute_signal_metrics(scores, prices)["daily_rank_ic"]
        self.assertGreater(ic["2020-01-06"], 0)
        self.assertIsNone(ic["2020-01-13"])
        with self.assertRaisesRegex(ValueError, r"t\+2"):
            compute_quintile_metrics(scores.iloc[:1], labels.iloc[:1])

    def test_dual_benchmarks_fees_and_exposure(self):
        b = pd.Series([0.0, -0.02, 0.01, 0.05, -0.01, 0.01])
        r = 1.2 * b + 0.0004
        nav = pd.DataFrame({"net_return": r, "turnover": 0.3, "cost": 0.0002,
                            "cash_cny": 60.0, "equity_cny": 100.0})
        m = compute_portfolio_metrics(nav, b, -b)
        primary = m["benchmarks"]["SH000300"]
        self.assertAlmostEqual(primary["beta"], 1.2)
        self.assertAlmostEqual(primary["annual_alpha"], 252 * 0.0004)
        self.assertAlmostEqual(primary["information_ratio"], np.sqrt(252) * (r - b).mean() / (r - b).std())
        self.assertAlmostEqual(m["benchmarks"]["CSI300_EW"]["beta"], -1.2)
        self.assertAlmostEqual(primary["excess_period_return"], np.prod(1 + r) / np.prod(1 + b) - 1)
        self.assertAlmostEqual(m["sortino"], np.sqrt(252) * r.mean() / np.sqrt(np.mean(np.minimum(0, r) ** 2)))
        self.assertAlmostEqual(m["avg_exposure"], 0.4)
        self.assertAlmostEqual(m["annual_fee_drag"], 252 * 0.0002)
        missing = b.copy()
        missing.iloc[2] = np.nan
        self.assertIsNone(compute_portfolio_metrics(nav, missing)["information_ratio"])
        json.dumps(m, allow_nan=False)

    def test_dsr_matches_symmetric_distribution_closed_form(self):
        x = np.tile([-0.005, 0.015], 15)
        sr = x.mean() / x.std(ddof=1)
        normal = NormalDist()
        # Zero skew, Pearson kurtosis 1. One trial gives a zero SR threshold.
        self.assertAlmostEqual(deflated_sharpe_ratio(x, 1), normal.cdf(sr * np.sqrt(29)))
        threshold = 0.2 * ((1 - np.euler_gamma) * normal.inv_cdf(0.9)
                           + np.euler_gamma * normal.inv_cdf(1 - 0.1 / math.e))
        self.assertAlmostEqual(deflated_sharpe_ratio(x, 10, trial_sharpe_std=0.2),
                               normal.cdf((sr - threshold) * np.sqrt(29)))
        self.assertLess(deflated_sharpe_ratio(x, 10), deflated_sharpe_ratio(x, 1))
        self.assertIsNone(deflated_sharpe_ratio([1] * 5, 1))

    def test_bootstrap_paired_calendar_and_null(self):
        r = np.tile([-0.02, -0.01, 0.01, 0.03], 20)
        same = paired_block_bootstrap(r, r, 5, 250)
        for key in ["mean_diff_bps", "sharpe_diff"]:
            self.assertEqual(same[key], {"estimate": 0, "ci95": [0, 0], "p_value": 1, "n_valid": 250})
        result = paired_block_bootstrap(r + 0.001, r, 5, 250)
        np.testing.assert_allclose(result["mean_diff_bps"]["ci95"], [10, 10])
        self.assertAlmostEqual(result["mean_diff_bps"]["p_value"], 1 / 251)
        self.assertEqual(result, paired_block_bootstrap(r + 0.001, r, 5, 250))
        with self.assertRaises(ValueError):
            paired_block_bootstrap(pd.Series(r), pd.Series(r, index=np.arange(1, len(r) + 1)))
