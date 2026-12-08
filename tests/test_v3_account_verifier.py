"""Independent accounting must distinguish a Qlib inventory write-off from a trade."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.verify_v3_accounts import Quotes, fills, verify_markouts


class VerifyAccountFill(unittest.TestCase):
    def test_sell_closes_fractional_inventory_without_changing_proceeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "calendars").mkdir()
            (root / "calendars/day.txt").write_text("2020-01-02\n2020-01-03\n")
            stock = root / "features/sh601857"
            stock.mkdir(parents=True)
            # The first element is the recorded calendar offset, followed by Jan 3's price.
            np.array([1, 10.], dtype="<f4").tofile(stock / "close.day.bin")
            np.array([1, .25], dtype="<f4").tofile(stock / "factor.day.bin")
            quotes = Quotes(root, ("2020-01-02", "2020-01-03"))
            order = {"instrument": "SH601857", "side": "sell", "quantity_lots": 10,
                     "filled_shares": 1000., "filled_adjusted_amount": 4000., "trade_value_cny": 40000.,
                     "fill_price_cny": 40., "execution_factor": .25, "fee_cny": 60.}
            receipt = {"instrument": "SH601857", "reason": "qlib_near_full_sale", "opening_adjusted_amount": 4000.003,
                       "filled_adjusted_amount": 4000., "signed_adjusted_amount": -.003, "signed_shares": -.00075,
                       "signed_market_value_cny": -.03, "fill_price_cny": 40., "execution_factor": .25,
                       "cash_flow_cny": 0.}
            fees = {"open_cost": .0005, "close_cost": .0015, "min_cost": 5.}
            session = {"orders": [order], "inventory_adjustments": [receipt]}
            for field, wrong in (("cash_flow_cny", -.03), ("signed_shares", .00075), ("signed_market_value_cny", .03)):
                altered = {**session, "inventory_adjustments": [{**receipt, field: wrong}]}
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    fills(altered, "2020-01-03", {"SH601857": 4000.003}, quotes, fees, 1, 0, "audit")
            holdings = {"SH601857": 4000.003}
            self.assertEqual(fills(session, "2020-01-03", holdings, quotes, fees, 1, 0, "audit"),
                             (39940., 60., 40000., 1))
            self.assertEqual(holdings, {})
            with self.assertRaisesRegex(ValueError, "adjusted instruments"):
                fills({"orders": [order]}, "2020-01-03", {"SH601857": 4000.003}, quotes, fees, 1, 0, "audit")


class VerifyRiskMarkout(unittest.TestCase):
    def test_cap_sale_tracks_20_sessions_and_uses_opposite_sign_to_stock_return(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            days = np.busday_offset("2020-01-02", np.arange(22)).astype(str).tolist()
            (root / "calendars").mkdir()
            (root / "calendars/day.txt").write_text("\n".join(days))
            for code, last in (("RISE", 15.), ("FALL", 9.)):
                folder = root / "features" / code.lower()
                folder.mkdir(parents=True)
                np.array([0] + [12.] * 21 + [last], dtype="<f4").tofile(folder / "close.day.bin")
                np.array([0] + [2.] * 22, dtype="<f4").tofile(folder / "factor.day.bin")
            quotes = Quotes(root, (days[0], days[-1]))
            sales = [{"instrument": code, "side": "sell", "quantity_lots": 2} for code in ("RISE", "FALL")]
            draft = [{"instrument": "RISE", "side": "buy", "quantity_lots": 3}]
            risk = {"portfolio_equity_cap": .5, "order_verdicts": [
                {"instrument": "RISE", "action": "APPROVE", "approved_lots": 3}]}
            session = {"snapshot": {"signal_date": days[0]}, "execution_date": days[1],
                       "orders": [{**order, "filled_shares": 100.} for order in sales],
                       "decision": {"orders": sales, "risk_binding": {"additional_sales": sales},
                                    "trace": {"risk": risk, "draft": {"orders": draft}}}}
            dates = {"decision_date": days[0], "execution_date": days[1], "markout_end": days[-1]}
            # A 6 CNY raw entry price and ±25% forward return give ∓300 CNY on each 200-share instruction.
            # The independent PM buy that was blocked on RISE adds another -450 CNY in its own record.
            records = [{**dates, "kind": "order", "instrument": "RISE", "side": "buy", "draft_lots": 3,
                        "final_lots": 0, "withheld_lots": 3, "action": "APPROVE", "risk_approved_lots": 3,
                        "forward_20d_return": .25,
                        "hypothetical_gross_risk_effect_cny": -450.}]
            for code, ret, pnl in (("RISE", .25, -300.), ("FALL", -.25, 300.)):
                records.append({**dates, "kind": "cap_liquidation", "action": "CAP_LIQUIDATION",
                                "instrument": code, "side": "sell", "draft_lots": 0, "final_lots": 2,
                                "additional_lots": 2, "withheld_lots": 0, "observed_filled_shares": 100.,
                                "forward_20d_return": ret, "hypothetical_gross_risk_effect_cny": pnl})
            verify_markouts([session], records, quotes)
            for field, wrong in (("hypothetical_gross_risk_effect_cny", -300.), ("observed_filled_shares", 200.)):
                altered = [*records[:-1], {**records[-1], field: wrong}]
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    verify_markouts([session], altered, quotes)

            veto_bypass = deepcopy(session)
            decision = veto_bypass["decision"]
            decision["orders"] = draft
            decision["risk_binding"]["additional_sales"] = []
            decision["trace"]["risk"]["order_verdicts"][0].update(action="VETO", approved_lots=0)
            with self.assertRaisesRegex(ValueError, "exceeds risk approval 0"):
                verify_markouts([veto_bypass], [], quotes)
