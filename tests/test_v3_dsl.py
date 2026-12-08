import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from factorlab.v3.dsl import ast_similarity, ast_stats, canonical_expr, evaluate_frame, history_sessions, to_qlib_expr
from factorlab.v3.diagnostics import _order_restrictions
from factorlab.v3.market_v3 import MarketV3
from qlib.backtest import backtest
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
from qlib.data import D
from test_market import _write_market


class DslTests(unittest.TestCase):
    def test_nested_windows_and_ema_are_invariant_to_split_start_over_350_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            days = pd.bdate_range("2012-01-02", periods=350)
            codes = ["SH600001", "SH600002", "SH600003"]
            for directory in ("calendars", "instruments", "features"):
                (root / directory).mkdir()
            (root / "calendars/day.txt").write_text("".join(f"{d:%Y-%m-%d}\n" for d in days))
            (root / "instruments/csi300.txt").write_text("".join(
                f"{c}\t{days[130 if i == 2 else 0]:%Y-%m-%d}\t{days[-1]:%Y-%m-%d}\n" for i, c in enumerate(codes)))
            t = np.arange(len(days))
            for i, code in enumerate(codes):
                folder = root / "features" / code.lower()
                folder.mkdir()
                values = (10 + i + np.cos(t / 11 + i) + (i + 1) * 30 * (t < 145)).astype("<f4")
                values[55 + i:59 + i] = np.nan
                np.r_[0., values].astype("<f4").tofile(folder / "close.day.bin")
            market = MarketV3(root)
            earlier, start, end = days[150], days[242], days[322]
            leaf = {"field": "close"}
            def op(name, child, window=None):
                return {"op": name, "arg": child, **({"window": window} if window else {})}
            lag = op("lag", op("lag", op("lag", leaf, 60), 60), 60)
            ema = op("ema", leaf, 60)
            pair = {"op": "corr", "left": op("mean", leaf, 60), "right": op("lag", leaf, 60), "window": 60}
            self.assertEqual(history_sessions(lag), 180)
            self.assertEqual(history_sessions(pair), 119)
            self.assertIsNone(history_sessions(op("lag", ema, 60)))
            price_read = market._prices
            def causal_read(code, field, pos, size):
                self.assertLessEqual(pos + size - 1, 322)
                return price_read(code, field, pos, size)
            with patch.object(market, "_prices", side_effect=causal_read), patch.object(D, "features", wraps=D.features) as native:
                fields, membership, _ = market.load_panel(days[0], end, warmup=0)
                eligible = membership & fields["close"].notna()
                for tree in (lag, op("cs_rank", lag), ema, op("lag", ema, 60), op("cs_zscore", ema),
                             op("ema", op("cs_zscore", leaf), 60), op("cs_rank", pair)):
                    with self.subTest(tree=tree):
                        observed = market.compute_scores(tree, start, end)
                        shifted = market.compute_scores(tree, earlier, end).loc[start:end]
                        reference = evaluate_frame(tree, fields, eligible).loc[start:end]
                        self.assertTrue(observed.iloc[0].notna().all())
                        np.testing.assert_allclose(observed, shifted, rtol=1e-7, atol=1e-7, equal_nan=True)
                        np.testing.assert_allclose(observed, reference, rtol=1e-5, atol=1e-7, equal_nan=True)
                self.assertTrue(native.called)
                self.assertTrue(all(pd.Timestamp(call.args[3]) <= end for call in native.call_args_list))

    def test_topk_intentions_limits_and_missing_close_preserve_original_qlib_fills(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            days, stocks = _write_market(root)
            a, b, c = stocks
            for code, field, idx, value in [(a, "change", 2, .10), (a, "close", 3, np.nan),
                                            (b, "change", 5, -.10)]:
                path = root / "features" / code.lower() / f"{field}.day.bin"
                series = np.fromfile(path, dtype="<f4")
                series[idx + 1] = value
                series.tofile(path)
            market = MarketV3(root, topk=1, n_drop=1)
            dates = days[1:6]
            scores = pd.DataFrame({a: 3., b: 2., c: 1.}, index=dates)
            parent_generate = TopkDropoutStrategy.generate_trade_decision
            def collect_orders(ledger):
                def record(strategy, execute_result=None):
                    decision = parent_generate(strategy, execute_result)
                    ledger.append(decision.get_decision())
                    return decision
                return record
            audited_orders, plain_orders = [], []
            with patch.object(TopkDropoutStrategy, "generate_trade_decision", collect_orders(audited_orders)):
                nav = market.backtest_scores(scores, dates[0], dates[-1])
            # A's first buy meets a limit, the next encounters a missing close.
            # B is then bought and its next requested sale meets a lower limit.
            self.assertEqual(nav.at[days[2], "topk_filtered_limit_up"], 1)
            self.assertEqual(nav.at[days[3], "topk_filtered_missing_close"], 1)
            self.assertEqual(nav.at[days[4], "topk_filled_orders"], 1)
            self.assertEqual(nav.at[days[5], "topk_filtered_limit_down"], 1)
            audit = _order_restrictions(nav)
            self.assertEqual(audit["suspension_limit_rejection_rate"], 3 / 5)
            self.assertEqual(audit["order_restrictions"]["positive_order_zero_fill_rate"], 0.)
            self.assertEqual(audit["order_restrictions"]["submitted_positive"], 2)
            self.assertEqual(audit["order_restrictions"]["full_fills"], 2)
            # Direct uninstrumented Qlib must execute the same account on every date.
            fields, members, _ = market.load_panel(dates[0], dates[-1], warmup=0)
            signal = scores.where(members & fields["close"].notna()).rename_axis(index="datetime", columns="instrument").stack()
            with patch.object(TopkDropoutStrategy, "generate_trade_decision", collect_orders(plain_orders)):
                portfolio, _ = backtest(start_time=dates[1], end_time=dates[-1], account=market.account,
                    benchmark=pd.Series(0., index=dates), strategy=TopkDropoutStrategy(signal=signal, topk=1, n_drop=1),
                    executor={"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                              "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}},
                    exchange_kwargs={"exchange": market.exchange(dates[0], dates[-1])})
            def values(ledger):
                return [[(o.stock_id, o.direction, o.amount, o.deal_amount) for o in orders] for orders in ledger]
            self.assertEqual(values(audited_orders), values(plain_orders))
            original = portfolio["1day"][0]
            for audited, reference in [("equity_cny","account"), ("cash_cny","cash"), ("gross_return","return"),
                                       ("cost","cost"), ("turnover","turnover")]:
                np.testing.assert_array_equal(nav[audited].iloc[1:], original[reference])

    def test_schema_and_subtree_deduplication(self):
        close, vol = {"field": "close"}, {"field": "volume"}
        a = {"op": "corr", "left": close, "right": vol, "window": 5}
        b = dict(a, left=vol, right=close)
        self.assertEqual(canonical_expr(a), canonical_expr(b))
        self.assertEqual(ast_similarity(a, b), 1)
        self.assertEqual(ast_similarity(a, close), 1 / 3)
        self.assertEqual(ast_stats(a)["signal_family"], "volume_price")
        for invalid in (dict(a, window=True), dict(a, window=-5), dict(a, window=3), dict(a, garbage=1),
                        {"field": "vwap"}, {"op": "Ref", "arg": close, "window": -1}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                canonical_expr(invalid)
        self.assertEqual(to_qlib_expr({"field": "vwap"}, ("vwap",)), "$vwap")
        for _ in range(6):
            close = {"op": "abs", "arg": close}
        with self.assertRaises(ValueError):
            canonical_expr(close)

    def test_cross_sections_are_point_in_time(self):
        dates = pd.bdate_range("2020-01-02", periods=6)
        close = pd.DataFrame([[1, 2, 99], [3, 1, -90], [2, 2, 7], [1, 3, 1], [5, 4, 9], [9, 2, 1]],
                             index=dates, columns=list("ABC"))
        members = pd.DataFrame(True, index=dates, columns=close.columns)
        members.loc[:dates[2], "C"] = False
        for op in ("cs_rank", "cs_zscore"):
            tree = {"op": op, "arg": {"field": "close"}}
            x = evaluate_frame(tree, {"close": close}, members)
            altered = close.copy()
            altered.loc[dates[3]:] *= -100
            pd.testing.assert_frame_equal(evaluate_frame(tree, {"close": altered}, members).iloc[:3], x.iloc[:3])
            self.assertTrue(np.isnan(x.iloc[0, 2]))
            self.assertEqual(x.iloc[0, 0], -.5 if op == "cs_rank" else -1)
            self.assertEqual(x.iloc[2, 0], 0)
            self.assertEqual(x.iloc[2, 1], 0)
        tree = {"op": "lag", "window": 1, "arg": {"op": "cs_rank", "arg": {"field": "close"}}}
        self.assertTrue(np.isnan(evaluate_frame(tree, {"close": close}, members).loc[dates[3], "C"]))

    def test_qlib_native_operators_match_frame_and_warmup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            days, _ = _write_market(root)
            rng = np.random.default_rng(39)
            for directory in sorted((root / "features").iterdir()):
                # Avoid degenerate correlation cases and cover independent price paths.
                np.r_[0, rng.uniform(2, 15, len(days))].astype("<f4").tofile(directory / "open.day.bin")
            market = MarketV3(root, topk=1, n_drop=1)
            start, end = days[5], days[16]
            fields, members, _ = market.load_panel(start, end)
            close, opn = {"field": "close"}, {"field": "open"}
            trees = [close]
            trees += [{"op": o, "arg": close} for o in ("abs", "neg", "sign")]
            trees += [{"op": o, "arg": opn, "window": 5} for o in
                      ("return", "delta", "lag", "mean", "ema", "std", "ts_rank", "ts_min", "ts_max", "skew")]
            trees += [{"op": o, "left": close, "right": opn} for o in ("add", "sub", "mul", "div", "min2", "max2")]
            trees += [{"op": o, "left": close, "right": opn, "window": 5} for o in ("corr", "cov")]
            for tree in trees:
                with self.subTest(tree=tree):
                    expected = evaluate_frame(tree, fields, members).loc[start:end]
                    actual = market.compute_scores(tree, start, end)
                    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7, equal_nan=True)
            self.assertEqual(members.index[-1], end)
            for op in ("ts_argmax", "ts_argmin", "log1p_abs"):
                tree = {"op": op, "arg": opn}
                if op.startswith("ts_"):
                    tree["window"] = 5
                self.assertIsNone(to_qlib_expr(tree))
                actual = market.compute_scores(tree, start, end)
                self.assertTrue(actual.iloc[0].notna().all())
                if op.startswith("ts_"):
                    self.assertTrue(actual.stack().between(0, 1).all())

    def test_missing_index_benchmarks_audit_and_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            days, _ = _write_market(root)
            market = MarketV3(root, topk=1, n_drop=1)
            start, end = days[4], days[15]
            self.assertFalse(market.audit_split_coverage(start, end)["csi300_index_available"])
            index_ret, ew = market.benchmarks(start, end)
            self.assertIsNone(index_ret)
            self.assertEqual(ew.iloc[0], 0)
            self.assertAlmostEqual(ew.loc[days[9]], .02, places=6)
            self.assertAlmostEqual(ew.loc[days[10]], .015, places=6)
            scores = market.compute_scores({"op": "return", "arg": {"field": "close"}, "window": 3}, start, end)
            nav = market.backtest_scores(scores, start, end)
            self.assertEqual(nav.exposure.iloc[0], 0)
            self.assertGreater(nav.cost.sum(), 0)
            np.testing.assert_allclose(nav.nav, nav.equity_cny / market.account)
            self.assertTrue(nav.exposure.between(0, 1).all())
