"""Verify v3 trading accounts against raw Qlib daily prices, without running an agent.

Pass --trading for a completed trade or run archive, --data for Qlib's cn_data
directory, and optionally --research for the original frozen research archive.
The JSON report goes to stdout. A mismatch exits nonzero.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.experiment import read
from factorlab.order_execution import LOT_SIZE, real_shares
from factorlab.v3.config import unseal, verify_data, verify_freeze
from factorlab.v3.replay import inventory


INDEX = "CSI300_BH"
TEAM = "Full_Agent_Team"
MATCHED = "Exposure_Matched_Rule"
FIXED = "Fixed_Rank_Rule"
ACCOUNTS = {INDEX, TEAM, MATCHED, FIXED, "Single_Agent_PM"}


def equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def near(actual, expected, label, tolerance=1e-8):
    if expected is None or actual is None:
        equal(actual, expected, label)
    elif not math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0.):
        raise ValueError(f"{label}: got {actual:.12g}, expected {expected:.12g} (tolerance {tolerance:g})")


class Quotes:
    """Qlib float32 daily binaries begin with the stock's first calendar offset."""

    def __init__(self, data, bounds):
        self.data_dir = data
        self.features = {}
        self.calendar = (data / "calendars/day.txt").read_text().splitlines()
        self.offset = {day: i for i, day in enumerate(self.calendar)}
        self.days = [day for day in self.calendar if bounds[0] <= day <= bounds[1]]
        if len(self.days) < 2:
            raise ValueError(f"no usable execution calendar within {bounds}")
        self.executions = {day: self.days[i+1] for i, day in enumerate(self.days[:-1])
                           if i == 0 or day[:7] != self.days[i-1][:7]}

    def value(self, code, field, day):
        key = (code, field)
        if key not in self.features:
            path = self.data_dir / "features" / code.lower() / f"{field}.day.bin"
            self.features[key] = np.fromfile(path, dtype="<f4") if path.is_file() else ()
        values = self.features[key]
        if not len(values):
            return None
        i = self.offset[day] - int(values[0]) + 1
        if 1 <= i < len(values) and np.isfinite(values[i]) and values[i] > 0:
            return float(values[i])
        return None


def verify_receipt(root):
    files = inventory(root)
    files.pop("artifacts.json", None)
    sealed = unseal(root / "artifacts.json")
    for name in sorted(files.keys() | sealed.keys()):
        equal(files.get(name), sealed.get(name), f"{root.name}/{name} SHA-256")


def verify_adjustments(records, expected, label):
    by_code = {r["instrument"]: r for r in records}
    equal(len(records), len(by_code), f"{label} duplicate inventory adjustments")
    equal(set(by_code), set(expected), f"{label} adjusted instruments")
    for code, fields in expected.items():
        record = by_code[code]
        where = f"{label}/{code}"
        equal(record["reason"], "qlib_near_full_sale", where)
        for key, value in fields.items():
            near(record[key], value, f"{where}/{key}")


def fills(session, day, holdings, quotes, fees, multiple, slippage, label):
    """Replay receipts at the registered fill price; broker dust generates zero cash flow."""
    cash_flow = cost = traded = 0.
    expected = {}
    for order in session["orders"]:
        code = order["instrument"]
        where = f"{label}/{code}"
        qty = order["filled_adjusted_amount"]
        notional = order["trade_value_cny"]
        if notional == 0:
            for key in ("filled_adjusted_amount", "filled_shares", "fee_cny"):
                near(order[key], 0., f"{where}/{key}")
            continue
        side = {"buy": 1, "sell": -1}[order["side"]]
        raw = quotes.value(code, "close", day)
        factor = quotes.value(code, "factor", day)
        if raw is None or factor is None or qty <= 0 or notional <= 0:
            raise ValueError(f"{where}: positive fill requires quantity, price and adjustment factor")
        # The exchange's $close*(1±slippage) Qlib feature is evaluated in float32.
        price = float(np.float32(raw) * np.float32(1 + side * slippage / 10000))
        actual_shares = real_shares(qty, factor)
        near(order["filled_shares"], actual_shares, f"{where}/filled shares")
        if actual_shares > order["quantity_lots"] * LOT_SIZE + 1e-4:
            raise ValueError(f"{where}: fill exceeds the requested real shares")
        near(order["execution_factor"], factor, f"{where}/factor")
        near(order["fill_price_cny"], price / factor, f"{where}/execution price")
        near(notional, qty * price, f"{where}/notional", .00001)
        rate = fees["open_cost"] if side == 1 else fees["close_cost"]
        fee = multiple * max(fees["min_cost"], rate * notional)
        near(order["fee_cny"], fee, f"{where}/fees", .00001)
        cash_flow -= side * notional + fee
        cost += fee
        traded += notional

        opening = holdings.get(code, 0.)
        booked_qty = notional / price
        # Qlib 0.9.7 Position._sell_stock removes the key on this exact predicate.
        if side == -1 and np.isclose(opening, booked_qty):
            holdings.pop(code, None)
            diff = qty - opening
            if diff:
                expected[code] = {"opening_adjusted_amount": opening, "filled_adjusted_amount": qty,
                                  "signed_adjusted_amount": diff, "signed_shares": diff * factor,
                                  "fill_price_cny": price / factor, "execution_factor": factor,
                                  "signed_market_value_cny": diff * price, "cash_flow_cny": 0.}
        else:
            holdings[code] = opening + side * booked_qty
            if holdings[code] < 0:
                raise ValueError(f"{where}: sell exceeded the available position")
    verify_adjustments(session.get("inventory_adjustments", []), expected, label)
    return cash_flow, cost, traded, len(expected)


def check_balance(balance, cash, holdings, label):
    near(balance["cash_cny"], cash, f"{label}/cash", .01)
    equal(set(balance["holdings"]), set(holdings), f"{label}/holdings")
    for code, amount in holdings.items():
        near(balance["holdings"][code]["adjusted_amount"], amount, f"{label}/{code}/amount")


def check_curve(label, account, nav, sessions, cfg, quotes, multiple, slippage):
    equal([r["date"] for r in nav], quotes.days, f"{label}/NAV dates")
    initial = cfg["trading"]["initial_cash"]
    cash = previous = initial
    holdings, marks = {}, {}
    total_fees = 0.
    count = 0
    by_day = {}
    signals = [s["snapshot"]["signal_date"] if "snapshot" in s else s["signal_date"] for s in sessions]
    equal(signals, [] if account == INDEX else list(quotes.executions), f"{label}/monthly signals")
    for day, session in zip(signals, sessions):
        execution = quotes.executions[day]
        equal(session.get("execution_date", execution), execution, f"{label}/{day}/execution date")
        decision = session["decision"]["orders"] if "decision" in session else session["decision_orders"]
        for key in ("instrument", "side", "quantity_lots"):
            equal([r[key] for r in session["orders"]], [r[key] for r in decision],
                  f"{label}/{day}/decision vs executed ledger/{key}")
        by_day[execution] = session
    for row in nav:
        day = row["date"]
        where = f"{label}/{day}"
        cost = traded = 0.
        if account == INDEX:
            cash = 0.
            equity = initial * quotes.value("SH000300", "close", day) / quotes.value("SH000300", "close", quotes.days[0])
        else:
            if day in by_day:
                s = by_day[day]
                if "account_before" in s:
                    equal(s["snapshot"]["lot_size"], LOT_SIZE, where + "/lot size")
                    check_balance(s["account_before"], cash, holdings, where + "/before")
                flow, cost, traded, n = fills(s, day, holdings, quotes, cfg["portfolio"], multiple, slippage, where)
                cash += flow
                count += n
                if "account_after" in s:
                    check_balance(s["account_after"], cash, holdings, where + "/after")
            equity = cash
            for code, qty in holdings.items():
                quote = quotes.value(code, "close", day)
                if quote is not None:
                    marks[code] = quote
                equity += qty * marks[code]  # A suspended holding carries the previous close.
        for key, value in (("equity_cny", equity), ("cash_cny", cash), ("fees_cny", cost), ("traded_cny", traded)):
            near(row[key], value, f"{where}/{key}", .01)
        near(row["net_return"], equity / previous - 1, f"{where}/net_return")
        near(row["nav"], equity / initial, f"{where}/nav")
        near(row["exposure"], 1 - cash / equity, f"{where}/exposure")
        previous = equity
        total_fees += cost
    return {"final_equity_cny": equity, "period_return": equity / initial - 1,
            "fees_cny": total_fees, "inventory_adjustments": count}


def forward_return(start, end):
    # The archived markout uses Qlib's float32 daily close series.
    if start and end:
        return float(np.float32(end) / np.float32(start) - np.float32(1))
    return None


def stock_markout(quotes, code, day, end, signed_lots):
    opening = quotes.value(code, "close", day)
    terminal = quotes.value(code, "close", end) if end else None
    factor = quotes.value(code, "factor", day)
    ret = forward_return(opening, terminal)
    effect = None
    if ret is not None and factor:
        raw_price = float(np.float32(opening) / np.float32(factor))
        effect = signed_lots * LOT_SIZE * raw_price * ret
    return {"forward_20d_return": ret, "hypothetical_gross_risk_effect_cny": effect}


def verify_markouts(sessions, events, quotes):
    """Reconstruct the team's signed inventory differences against the pre-risk PM draft."""
    expected = []
    prior_cap = 1.
    for session in sessions:
        decision = session["decision"]
        trace = decision.get("trace", {})
        if not trace.get("risk"):
            continue
        day = session["execution_date"]
        pos = quotes.days.index(day) + 20
        end = quotes.days[pos] if pos < len(quotes.days) else None
        date_fields = {"decision_date": session["snapshot"]["signal_date"], "execution_date": day, "markout_end": end}
        draft = trace["draft"]["orders"]
        final = {(o["instrument"], o["side"]): o["quantity_lots"] for o in decision["orders"]}
        verdicts = trace["risk"]["order_verdicts"]
        approvals = {v["instrument"]: v for v in verdicts}
        equal(len(approvals), len(verdicts), f"{day}/duplicate risk verdict")
        equal(set(approvals), {o["instrument"] for o in draft}, f"{day}/reviewed instruments")
        drafted_buys = {o["instrument"] for o in draft if o["side"] == "buy"}
        extra_buys = {code for code, side in final if side == "buy"} - drafted_buys
        equal(extra_buys, set(), f"{day}/unreviewed final buys")
        session_events = []
        for order in draft:
            code, side, proposed = order["instrument"], order["side"], order["quantity_lots"]
            verdict = approvals[code]
            approved_limit = verdict["approved_lots"]
            if type(approved_limit) is not int or not 0 <= approved_limit <= proposed:
                raise ValueError(f"{day}/{code}: invalid risk-approved lots {approved_limit}")
            action = "APPROVE" if approved_limit == proposed else "VETO" if approved_limit == 0 else "SCALE_DOWN"
            equal(verdict["action"], action, f"{day}/{code}/risk verdict action")
            approved = final.get((code, side), 0)
            if not 0 <= approved <= approved_limit:
                raise ValueError(f"{day}/{code}: final {side} of {approved} lots exceeds risk approval {approved_limit}")
            cut = proposed - approved
            if cut > 0:
                session_events.append({"kind": "order", "instrument": code, "side": side,
                                       "draft_lots": proposed, "final_lots": approved, "withheld_lots": cut,
                                       "action": action, "risk_approved_lots": approved_limit,
                                       **stock_markout(quotes, code, day, end, -cut if side == "buy" else cut)})

        # Risk cannot enlarge a reviewed PM sale. A new sale can coexist with a blocked PM buy.
        draft_sales = {o["instrument"] for o in draft if o["side"] == "sell"}
        extra = [o for o in decision["orders"] if o["side"] == "sell" and o["instrument"] not in draft_sales]
        equal(decision.get("risk_binding", {}).get("additional_sales", []), extra, f"{day}/additional sales")
        for order in extra:
            code, lots = order["instrument"], order["quantity_lots"]
            fills_for_sale = [r for r in session["orders"] if (r["instrument"], r["side"]) == (code, "sell")]
            equal(len(fills_for_sale), 1, f"{day}/{code}/liquidation ledger rows")
            session_events.append({"kind": "cap_liquidation", "action": "CAP_LIQUIDATION", "instrument": code,
                                   "side": "sell", "draft_lots": 0, "final_lots": lots, "additional_lots": lots,
                                   "withheld_lots": 0, "observed_filled_shares": fills_for_sale[0]["filled_shares"],
                                   **stock_markout(quotes, code, day, end, -lots)})

        cap = trace["risk"]["portfolio_equity_cap"]
        if not session_events and cap < prior_cap:
            index_start = quotes.value("SH000300", "close", day)
            index_end = quotes.value("SH000300", "close", end) if end else None
            session_events.append({"kind": "cap_only", "instrument": None, "side": None, "withheld_lots": 0,
                                   "forward_20d_return": None, "hypothetical_gross_risk_effect_cny": None,
                                   "index_forward_20d_return": forward_return(index_start, index_end)})
        expected.extend({**date_fields, **event} for event in session_events)
        prior_cap = cap

    equal(len(events), len(expected), "risk intervention count")
    for row, reference in zip(events, expected):
        for key, value in reference.items():
            label = f"risk/{reference['execution_date']}/{reference['instrument']}/{key}"
            if key == "hypothetical_gross_risk_effect_cny":
                near(row[key], value, label, .01)
            elif key in {"forward_20d_return", "index_forward_20d_return"}:
                near(row[key], value, label, 2e-7)
            else:
                equal(row[key], value, label)


def verify(trading, research, data):
    verify_receipt(trading)
    archived = trading / "source-freeze"
    if not archived.exists():
        archived = trading
    frozen = verify_freeze(archived)
    if research:
        equal(verify_freeze(research), frozen, "original research freeze")
    cfg = unseal(trading / "manifest.json")["config"]
    equal(unseal(archived / "manifest.json")["config"], cfg, "frozen research config")
    quotes = Quotes(data, cfg["periods"]["test"])
    audit = read(trading / "data-audit.json")
    for key, value in verify_data(cfg, quotes).items():
        equal(audit[key], value, key)

    books = read(trading / "accounts.json")
    equal(set(books), ACCOUNTS, "account set")
    has_index = all(quotes.value("SH000300", "close", day) is not None for day in quotes.days)
    base, costs = {}, {}
    for account, book in books.items():
        if account == INDEX and not has_index:
            equal(book, {"status": "unavailable_index", "sessions": [], "nav": [], "metrics": {}}, INDEX)
            base[account] = {"status": "index_unavailable"}
            continue
        base[account] = check_curve(account, account, book["nav"], book["sessions"], cfg, quotes, 1., 0.)
        near(book["metrics"]["period_return"], base[account]["period_return"], account + "/period return")
    scenarios = read(trading / "stress.json")["scenarios"]
    registered = cfg["stress"]["cost_scenarios"]
    equal(set(scenarios), {f"{m:g}x" for m, _ in registered}, "registered costs")
    for multiple, slip in registered:
        label = f"{multiple:g}x"
        scenario = scenarios[label]
        equal([scenario["cost_multiplier"], scenario["slippage_bps"]], [multiple, slip], label + "/costs")
        equal(set(scenario["accounts"]), ACCOUNTS, label + "/accounts")
        costs[label] = {}
        for account, metrics in scenario["accounts"].items():
            if account == INDEX and not has_index:
                equal(metrics, base[account], f"{label}/{account}")
                costs[label][account] = metrics
                continue
            nav = pd.read_csv(trading / metrics["nav_file"]).to_dict("records")
            sessions = read(trading / metrics["ledger_file"])["sessions"] if account != INDEX else []
            result = check_curve(label + "/" + account, account, nav, sessions, cfg, quotes, multiple, slip)
            near(metrics["period_return"], result["period_return"], f"{label}/{account}/period return")
            if multiple == 1 and slip == 0:
                equal(result, base[account], f"{account}/base vs 1x")
            costs[label][account] = result

    attribution = read(trading / "attribution.json")
    for key, left, right in (("total", TEAM, FIXED), ("exposure", MATCHED, FIXED), ("selection_execution", TEAM, MATCHED)):
        near(attribution[key], base[left]["period_return"] - base[right]["period_return"], f"attribution/{key}")
    events = read(trading / "risk-interventions.json")
    verify_markouts(books[TEAM]["sessions"], events, quotes)
    return {"matched": True, "trading_days": len(quotes.days), "risk_interventions": len(events),
            "accounts": base, "cost_scenarios": costs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trading", required=True, type=Path, help="completed v3 trading or combined run archive")
    parser.add_argument("--research", type=Path, help="optional original parent research archive")
    parser.add_argument("--data", required=True, type=Path, help="Qlib cn_data directory")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.trading, args.research, args.data), indent=2, allow_nan=False))
    except (OSError, KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as exc:
        parser.exit(1, f"account verification failed: {exc}\n")


if __name__ == "__main__":
    main()
