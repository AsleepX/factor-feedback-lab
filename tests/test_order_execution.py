import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.market import Market
from factorlab.order_execution import real_shares, run_order_case, validate_orders


def make_quotes(root, *, next_price_multiplier=1.0, later_factor=None):
    """Use non-unit adjustment factors to expose raw-vs-adjusted lot errors."""
    days = pd.bdate_range("2018-01-02", periods=20)
    codes = [f"SH60000{i}" for i in range(1, 7)]
    for name in ("calendars", "instruments", "features"):
        (root / name).mkdir()
    (root / "calendars/day.txt").write_text("".join(f"{d:%Y-%m-%d}\n" for d in days))
    (root / "instruments/csi300.txt").write_text(
        "".join(f"{c}\t{days[0]:%Y-%m-%d}\t{days[-1]:%Y-%m-%d}\n" for c in codes)
    )
    for i, code in enumerate(codes):
        step = 1 + i / 1000
        raw = 10 * step ** np.arange(len(days))
        # Change only the fill day and later, with one separate limit-up stock.
        if i == 0:
            raw[5:] *= next_price_multiplier
        if i == 5:
            raw[5:] *= 1.12
        factor = np.ones(len(days)) * (2 if i % 2 == 0 else 1)
        if i == 0 and later_factor is not None:
            factor[8:] = later_factor
        fields = {"close": raw * factor, "open": raw * factor, "factor": factor,
                  "change": np.r_[0, raw[1:] / raw[:-1] - 1], "volume": np.full(len(days), 1e7)}
        folder = root / "features" / code.lower()
        folder.mkdir()
        for field, arr in fields.items():
            np.r_[0, arr].astype("<f4").tofile(folder / f"{field}.day.bin")
    return days, codes


class ExplicitOrderTests(unittest.TestCase):
    def test_explicit_order_controls_and_fills_are_chronological(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            days, codes = make_quotes(root)
            market = Market(root)
            def decide(snapshot):
                by_code = {c["instrument"]: c for c in snapshot["candidates"]}
                if snapshot["signal_date"] == days[4].date().isoformat():
                    self.assertEqual(snapshot["previous_date"], days[3].date().isoformat())
                    self.assertEqual(by_code[codes[0]]["rank"], 6)
                    return {"orders": [
                        {"instrument": codes[0], "side": "buy", "quantity_lots": 2, "reason": "select rank six"},
                        {"instrument": codes[5], "side": "buy", "quantity_lots": 2},
                        {"instrument": "OUTSIDE", "side": "buy", "quantity_lots": 1},
                        {"instrument": codes[1], "side": "buy", "quantity_lots": 99_999},
                    ]}
                self.assertAlmostEqual(by_code[codes[0]]["held_shares"], 200)
                return {"orders": [{"instrument": codes[0], "side": "sell", "quantity_lots": 1}]}
            result = run_order_case(market, {"kind": "momentum", "window": 2}, days[[4, 9]], decide,
                                    end_date=days[15], initial_cash=100_000, shortlist_size=6)
            opened, closed = result["sessions"]
            fills = opened["orders"]
            self.assertEqual([r["status"] for r in fills], ["filled", "rejected", "rejected", "rejected"])
            self.assertEqual(fills[0]["reason"], "select rank six")
            self.assertAlmostEqual(fills[0]["filled_shares"], 200)
            self.assertAlmostEqual(fills[0]["filled_adjusted_amount"], 100)
            self.assertAlmostEqual(fills[0]["execution_factor"], 2)
            self.assertAlmostEqual(fills[0]["fill_price_cny"], 10)
            self.assertEqual(fills[2]["rejection_reason"], "outside_snapshot")
            self.assertEqual(fills[3]["rejection_reason"], "exceeds_signal_date_lot_limit")
            self.assertAlmostEqual(opened["account_after"]["cash_cny"], 100_000 - 2_000 - 5)
            self.assertEqual(opened["execution_date"], days[5].date().isoformat())
            self.assertEqual(closed["execution_date"], days[10].date().isoformat())
            self.assertAlmostEqual(closed["account_after"]["holdings"][codes[0]]["shares"], 100)
            self.assertAlmostEqual(result["metrics"]["fees_cny"], 10)
            self.assertEqual(len(result["nav"]), 12)
            self.assertAlmostEqual(result["nav"][-1]["equity_cny"], 99_990)
            json.dumps(result, allow_nan=False)

    def test_next_day_price_cannot_enter_snapshot_or_initial_order(self):
        snapshots, ledgers = [], []
        for multiplier in (1, 1.09):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                days, codes = make_quotes(root, next_price_multiplier=multiplier)
                def decide(snapshot):
                    snapshots.append(snapshot)
                    item = next(c for c in snapshot["candidates"] if c["instrument"] == codes[0])
                    return {"orders": [{"instrument": item["instrument"], "side": "buy",
                                        "quantity_lots": item["cash_only_max_buy_lots"]}]}
                result = run_order_case(Market(root), {"field": "close"}, [days[4]], decide,
                                        shortlist_size=6, initial_cash=100_000, max_position_weight=1)
                ledgers.append(result["sessions"][0]["orders"][0])
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(ledgers[0]["quantity_lots"], ledgers[1]["quantity_lots"])
        self.assertEqual(ledgers[0]["status"], "filled")
        self.assertEqual(ledgers[1]["status"], "partial")
        self.assertLess(ledgers[1]["filled_shares"], ledgers[0]["filled_shares"])

    def test_lot_conversion_preserves_fractional_entitlements_and_tiny_positions(self):
        self.assertEqual(real_shares(39_999.9927015, 1), 40_000)
        self.assertEqual(real_shares(109_999.9933386, 1), 110_000)
        self.assertEqual(real_shares(39_999, 1), 39_999)
        self.assertEqual(real_shares(39_999.98, 1), 39_999.98)
        self.assertEqual(real_shares(99.999, 1), 99.999)
        self.assertEqual(real_shares(100, 1.09375), 109.375)
        self.assertEqual(real_shares(1_000_000.125, 1), 1_000_000.125)

    def test_full_exit_survives_float32_adjustment_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            days, codes = make_quotes(root, later_factor=1.999999642)
            market = Market(root)
            def decide(snapshot):
                item = next(c for c in snapshot["candidates"] if c["instrument"] == codes[0])
                if snapshot["signal_date"] == days[4].date().isoformat():
                    return {"orders": [{"instrument": codes[0], "side": "buy", "quantity_lots": 400}]}
                self.assertEqual(item["held_shares"], 40_000)
                self.assertEqual(item["max_sell_lots"], 400)
                return {"orders": [{"instrument": codes[0], "side": "sell", "quantity_lots": 400}]}
            result = run_order_case(market, {"kind": "momentum", "window": 2}, days[[4, 9]],
                                    decide, initial_cash=2_000_000, shortlist_size=6)
            last = result["sessions"][-1]
            self.assertEqual(last["orders"][0]["filled_shares"], 40_000)
            self.assertNotIn(codes[0], last["account_after"]["holdings"])

    def test_collective_cash_minimum_fee_and_line_budget(self):
        snapshot = {
            "cash_cny": 2_005, "fees": {"min_cost": 5, "open_cost": 0.0005, "close_cost": 0.0015},
            "max_orders": 2, "candidates": [
                {"instrument": c, "close_cny": 10, "max_buy_lots": 2, "max_sell_lots": 1}
                for c in ("A", "B", "C")
            ],
        }
        def order(code, side="buy"):
            return {"instrument": code, "side": side, "quantity_lots": 1}
        with self.assertRaisesRegex(ValueError, "aggregate_signal_date_cash_limit"):
            validate_orders(snapshot, {"orders": [order("A"), order("B")]})
        with self.assertRaisesRegex(ValueError, "order_count_limit"):
            validate_orders(snapshot, {"orders": [order("A"), order("B", "sell"), order("C")]})
        with self.assertRaisesRegex(ValueError, "duplicate_instrument"):
            validate_orders(snapshot, {"orders": [order("A"), order("A")]})
        validate_orders(snapshot, {"orders": [order("A"), order("B", "sell")]})
        validate_orders(snapshot, {"orders": []})


if __name__ == "__main__":
    unittest.main()
