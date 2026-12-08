"""Pin real-share execution against otherwise unrelated future adjustment-factor gaps."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from qlib.backtest.decision import Order
from qlib.backtest.exchange import Exchange

from factorlab.v3.diagnostics import _order_restrictions
from factorlab.v3.execution_v3 import run_account
from factorlab.v3.market_v3 import MarketV3
from factorlab.v3.stress_test import _stressed_account
from test_v3_end_to_end_demo import fixture


CODES = [f"SH600{i:03d}" for i in range(15)]


def change_factor(root, code, day_offset, value):
    with (root / "features" / code.lower() / "factor.day.bin").open("r+b") as stream:
        stream.seek(4 * (1 + day_offset))
        stream.write(np.asarray(value, dtype="<f4").tobytes())


def ranked(dates):
    return pd.DataFrame(np.tile(np.arange(15, 0, -1), (len(dates), 1)), index=dates, columns=CODES)


def native_exchange(market, dates):
    return Exchange(start_time=dates[0], end_time=dates[-1], codes=CODES, deal_price=market.deal_price,
                    trade_unit=100, limit_threshold=.095, **market.fees)


class PointInTimeExchange(unittest.TestCase):
    def test_unrelated_future_gap_cannot_change_lots_cash_or_nav(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = {}
            for gap in (False, True):
                root = Path(tmp) / str(gap)
                dates = fixture(root)[100:160]
                if gap:
                    change_factor(root, CODES[-1], 150, np.nan)
                market = MarketV3(root, topk=1, n_drop=1, account=10_000.)
                native = native_exchange(market, dates)
                self.assertEqual(native.trade_w_adj_price, gap)
                with patch.object(market, "exchange", return_value=native):
                    results[gap, "native"] = market.backtest_scores(ranked(dates), dates[0], dates[-1])
                self.assertFalse(market.exchange(dates[0], dates[-1]).trade_w_adj_price)
                results[gap, "v3"] = market.backtest_scores(ranked(dates), dates[0], dates[-1])
            # Document the pinned dependency's fault with a genuine order before the gap.
            clean, corrupted = results[False, "native"], results[True, "native"]
            self.assertNotEqual(clean.cash_cny.iloc[1], corrupted.cash_cny.iloc[1])
            self.assertNotEqual(clean.nav.iloc[25], corrupted.nav.iloc[25])
            # This stock is never selected, so even the entire NAV and order audit match.
            pd.testing.assert_frame_equal(clean, results[False, "v3"], check_exact=True)
            pd.testing.assert_frame_equal(clean, results[True, "v3"], check_exact=True)

    def test_only_invalid_stock_days_block_both_directions_and_can_still_be_marked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calendar = fixture(root)
            dates = calendar[145:157]
            target = CODES[-1]
            for idx, value in enumerate((np.nan, 0, -1, np.inf), 150):
                change_factor(root, target, idx, value)
            market = MarketV3(root, topk=1, n_drop=1, account=10_000.)
            exchange = market.exchange(dates[0], dates[-1])
            for idx in range(149, 155):
                day = calendar[idx]
                for side in (Order.BUY, Order.SELL):
                    self.assertEqual(exchange.is_stock_tradable(target, day, day, side), idx in (149, 154))
                    self.assertTrue(exchange.is_stock_tradable(CODES[0], day, day, side))
                self.assertGreater(exchange.get_close(target, day, day), 0)
            scores = ranked(dates)
            scores.loc[calendar[149]:, target] = 20
            nav = market.backtest_scores(scores, dates[0], dates[-1])
            blocked = nav.loc[calendar[150]:calendar[153]]
            self.assertEqual(blocked.topk_filtered_invalid_factor.tolist(), [1] * 4)
            self.assertEqual(nav.loc[calendar[154], "topk_filled_orders"], 1)
            audit = _order_restrictions(nav)
            self.assertEqual(audit["order_restrictions"]["filtered_before_submission"]["invalid_factor"], 4)
            self.assertEqual(audit["suspension_limit_rejection_rate"], 0.)
            quality = market.audit_split_coverage(dates[0], dates[-1])["execution_adjustment_coverage"]
            self.assertEqual(quality, {"exchange_observed_closes": 180, "member_observed_closes": 180,
                                       "exchange_invalid_factor_on_observed_close": 4,
                                       "member_invalid_factor_on_observed_close": 4})

    def test_monthly_orders_and_frozen_stress_preserve_prefix_and_reject_invalid_fill(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = {}
            for gap in (False, True):
                root = Path(tmp) / str(gap)
                calendar = fixture(root)
                dates = calendar[100:160]
                signals = dates[:-1][~dates[:-1].to_period("M").duplicated()]
                gap_idx = calendar.get_loc(signals[1]) + 1
                if gap:
                    change_factor(root, CODES[1], gap_idx, np.nan)
                cfg = {"periods": {"test": list(dates[[0, -1]].strftime("%Y-%m-%d"))},
                       "trading": {"frequency": "first_session_each_month", "max_orders": 2, "shortlist_size": 15,
                                   "max_position_weight": .5, "max_turnover": 1., "initial_cash": 100_000.}}

                def decide(snapshot):
                    day = pd.Timestamp(snapshot["signal_date"])
                    orders = []
                    if day == signals[0]:
                        orders = [{"instrument": CODES[1], "side": "buy", "quantity_lots": 2}]
                    elif day == signals[1]:
                        orders = [{"instrument": CODES[0], "side": "buy", "quantity_lots": 2},
                                  {"instrument": CODES[1], "side": "sell", "quantity_lots": 1}]
                    return {"orders": orders}

                scores = ranked(dates)
                market = MarketV3(root)
                if not gap:
                    with patch.object(market, "exchange", return_value=native_exchange(market, dates)):
                        native = run_account(market, scores, cfg, decide)
                base = run_account(market, scores, cfg, decide)
                results[gap, "base"] = base
                high_fees = MarketV3(root, cost_multiplier=3., extra_slippage_bps=10.)
                if not gap:
                    with patch.object(high_fees, "exchange", return_value=native_exchange(high_fees, dates)):
                        native_stress, _ = _stressed_account(high_fees, scores, cfg, base)
                stressed, _ = _stressed_account(high_fees, scores, cfg, base)
                results[gap, "stress"] = stressed
            for name, reference in (("base", native), ("stress", native_stress)):
                clean, gap = results[False, name], results[True, name]
                self.assertEqual(clean, reference)
                prefix = dates.get_loc(calendar[gap_idx])
                self.assertEqual(clean["nav"][:prefix], gap["nav"][:prefix])
                self.assertEqual(clean["sessions"][0], gap["sessions"][0])
                self.assertEqual(clean["sessions"][1]["decision"], gap["sessions"][1]["decision"])
                clean_orders, gap_orders = [{o["instrument"]: o for o in v["sessions"][1]["orders"]}
                                            for v in (clean, gap)]
                self.assertEqual(set(clean_orders), set(CODES[:2]))
                self.assertTrue(all(o["status"] == "filled" for o in clean_orders.values()))
                self.assertEqual(gap_orders[CODES[0]], clean_orders[CODES[0]])
                self.assertEqual(gap_orders[CODES[1]]["status"], "rejected")
                self.assertEqual(gap_orders[CODES[1]]["rejection_reason"], "missing_execution_adjustment")
                holding = gap["sessions"][1]["account_after"]["holdings"][CODES[1]]
                self.assertIsNone(holding["shares"])
                self.assertEqual(holding["adjusted_amount"], 200.)
                self.assertGreater(holding["value_cny"], 0.)
                self.assertEqual(gap["reconciliation"]["max_share_error"], 0.)
