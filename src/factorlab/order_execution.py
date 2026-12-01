"""Execute the portfolio manager's explicit real-share lot instructions in Qlib."""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
from qlib.backtest import backtest, get_exchange
from qlib.backtest.decision import Order, TradeDecisionWO
from qlib.data import D
from qlib.strategy.base import BaseStrategy

from .alpha_program import compile_program
from .formula import compile_formula


LOT_SIZE = 100


def _number(x):
    return float(x) if x is not None and pd.notna(x) and math.isfinite(float(x)) else None


def real_shares(adjusted_amount, factor):
    """Convert Qlib units, removing only near-integer float32 quote noise.

    Qlib's daily adjustment factors and deal prices are float32. A position
    carried at two rounded prices/factors can therefore land just below an
    actual whole share. Keep fractional entitlements outside two float32 ULPs
    and bound the correction to at most five hundredths of a share.
    """
    raw = float(adjusted_amount) * float(factor)
    nearest = round(raw)
    tolerance = min(0.05, 2 * abs(float(np.spacing(np.float32(nearest)))))
    return float(nearest) if abs(raw - nearest) <= tolerance else raw


def _iso(day):
    return day.date().isoformat()


def _buy_cost(value, fees):
    return value + max(value * fees["open_cost"], fees["min_cost"])


def _cash_lots(price, cash, fees):
    available = min(cash - fees["min_cost"], cash / (1 + fees["open_cost"]))
    return max(0, math.floor(available / (price * LOT_SIZE)))


def _plan(decision, snapshot):
    if not isinstance(decision, dict) or not isinstance(decision.get("orders"), list):
        raise ValueError("The portfolio decision must contain an orders list")
    candidates = {c["instrument"]: c for c in snapshot["candidates"]}
    seen = set()
    ledger = []
    for i, instruction in enumerate(decision["orders"]):
        row = dict(instruction) if isinstance(instruction, dict) else {}
        code, side, lots = row.get("instrument"), row.get("side"), row.get("quantity_lots")
        row.update(status="rejected", filled_shares=0.0, filled_adjusted_amount=0.0, execution_factor=None,
                   fill_price_cny=None, trade_value_cny=0.0, fee_cny=0.0)
        ledger.append(row)
        if i >= snapshot["max_orders"]:
            error = "order_count_limit"
        elif not isinstance(code, str) or code not in candidates:
            error = "outside_snapshot"
        elif code in seen:
            error = "duplicate_instrument"
        elif side not in ("buy", "sell") or type(lots) is not int or lots <= 0:
            error = "invalid_side_or_lot_quantity"
        elif lots > candidates[code][f"max_{side}_lots"]:
            error = "exceeds_signal_date_lot_limit"
        else:
            seen.add(code)
            row.update(status="approved", rejection_reason=None)
            continue
        row["rejection_reason"] = error
    # Sell first, then retain the original buy priority; projected proceeds
    # use only signal-day prices. Qlib clips actual orders to cash at fill.
    indices = sorted(range(len(ledger)), key=lambda i: ledger[i].get("side") != "sell")
    cash = snapshot["cash_cny"]
    accepted = []
    for i in indices:
        row = ledger[i]
        if row["status"] != "approved":
            continue
        value = row["quantity_lots"] * LOT_SIZE * candidates[row["instrument"]]["close_cny"]
        if row["side"] == "sell":
            cash += value - max(snapshot["fees"]["min_cost"], value * snapshot["fees"]["close_cost"])
        elif _buy_cost(value, snapshot["fees"]) <= cash:
            cash -= _buy_cost(value, snapshot["fees"])
        else:
            row.update(status="rejected", rejection_reason="aggregate_signal_date_cash_limit")
            continue
        accepted.append(i)
    return ledger, accepted

def validate_orders(snapshot, decision):
    """Verify the entire decision against the signal-day constraints before execution."""
    ledger, _ = _plan(decision, snapshot)
    errors = [f"line {i + 1}: {r['rejection_reason']}" for i, r in enumerate(ledger) if r["status"] == "rejected"]
    if errors:
        raise ValueError(", ".join(errors))


class _ExplicitOrders(BaseStrategy):
    def __init__(self, scores, dates, decide, *, fees, shortlist_size, max_orders, cap):
        super().__init__()
        self.scores = scores
        self.dates = dates
        self.decide = decide
        self.fees = fees
        self.shortlist_size = shortlist_size
        self.max_orders = max_orders
        self.cap = cap
        self.sessions = []
        self.active = None

    def _quotes(self, day):
        table = self.trade_exchange.quote_df
        return table.xs(day, level="datetime")

    def _balance(self, day):
        p = self.trade_position
        quotes = self._quotes(day)
        holdings = {}
        for code, amount in sorted(p.get_stock_amount_dict().items()):
            factor = _number(quotes.at[code, "$factor"]) if code in quotes.index else None
            holdings[code] = {
                "shares": real_shares(amount, factor) if factor and factor > 0 else None,
                "adjusted_amount": float(amount),
                "value_cny": float(amount * p.get_stock_price(code)),
            }
        cash = float(p.get_cash())
        value = float(p.calculate_value())
        if not math.isclose(cash + sum(h["value_cny"] for h in holdings.values()), value, abs_tol=0.01):
            raise RuntimeError("Holdings and cash do not reconcile to Qlib equity")
        return {"cash_cny": cash, "equity_cny": value, "holdings": holdings}

    def _snapshot(self, day):
        prior = self.dates[day]
        balance = self._balance(day)
        cash, equity, holdings = balance["cash_cny"], balance["equity_cny"], balance["holdings"]
        current = self.scores.get(day, {})
        previous = self.scores.get(prior, {})
        quotes = self._quotes(day)
        # D.features enforces historical membership. Keep positions that have
        # since left the universe so an agent can exit but cannot add to them.
        ranked = list(current)[: self.shortlist_size]
        candidates = []
        for code in dict.fromkeys([*ranked, *holdings]):
            rank, score = current.get(code, (None, None))
            prev_rank, prev_score = previous.get(code, (None, None))
            quote = quotes.loc[code] if code in quotes.index else {}
            factor = _number(quote.get("$factor"))
            adjusted = _number(quote.get("$close"))
            price = adjusted / factor if adjusted and factor and factor > 0 else None
            hold = holdings.get(code, {})
            shares = hold.get("shares") if hold else 0.0
            lots = max(0, math.floor(shares / LOT_SIZE)) if shares is not None else 0
            held_value = hold.get("value_cny", 0.0)
            max_buy = 0
            if price and price > 0 and rank is not None:
                max_buy = max(0, math.floor((equity * self.cap - held_value) / (price * LOT_SIZE)))
            candidates.append({
                "instrument": code, "rank": rank, "previous_rank": prev_rank, "score": score,
                "previous_score": prev_score, "close_cny": price, "held_shares": shares,
                "held_lots": lots, "holding_weight": held_value / equity,
                "max_buy_lots": max_buy,
                "cash_only_max_buy_lots": min(max_buy, _cash_lots(price, cash, self.fees)) if max_buy else 0,
                "max_sell_lots": lots if price and price > 0 else 0,
            })
        candidates.sort(key=lambda c: (c["rank"] or float("inf"), c["instrument"]))
        return {
            "signal_date": _iso(day), "previous_date": _iso(prior), "cash_cny": cash, "equity_cny": equity, "lot_size": LOT_SIZE,
            "fees": self.fees.copy(), "max_orders": self.max_orders, "max_position_weight": self.cap,
            "candidates": candidates,
        }, balance

    def generate_trade_decision(self, execute_result=None):
        start, end = self.trade_calendar.get_step_time()
        signal = self.trade_calendar.get_step_time(shift=1)[0]
        self.active = None
        if signal not in self.dates:
            return TradeDecisionWO([], self)
        snapshot, balance = self._snapshot(signal)
        decision = self.decide(copy.deepcopy(snapshot))
        ledger, indices = _plan(decision, snapshot)
        self.active = {
            "snapshot": snapshot, "decision": copy.deepcopy(decision), "orders": ledger,
            "execution_date": _iso(start), "account_before": balance,
        }
        self.sessions.append(self.active)
        self._submitted = []
        orders = []
        for i in indices:
            row = ledger[i]
            code = row["instrument"]
            # Only the execution adapter reads the execution-day adjustment
            # factor, after the callback has committed the real-share quantity.
            factor = _number(self.trade_exchange.get_factor(code, start, end))
            if factor is None or factor <= 0:
                row.update(status="rejected", rejection_reason="missing_execution_adjustment")
                continue
            adjusted_quantity = row["quantity_lots"] * LOT_SIZE / factor
            orders.append(Order(code, adjusted_quantity, Order.BUY if row["side"] == "buy" else Order.SELL, start, end))
            self._submitted.append(i)
        return TradeDecisionWO(orders, self)

    def post_exe_step(self, execute_result):
        if self.active is None:
            return
        session = self.active
        if len(self._submitted) != len(execute_result):
            raise RuntimeError("Qlib returned a different number of order results")
        before = session["account_before"]
        changes = {}
        cash = before["cash_cny"]
        for i, (order, value, fee, adjusted_price) in zip(self._submitted, execute_result):
            row = session["orders"][i]
            if order.stock_id != row["instrument"]:
                raise RuntimeError("Qlib reordered submitted instructions")
            factor = _number(order.factor)
            filled = real_shares(order.deal_amount, factor) if factor is not None else 0.0
            requested = row["quantity_lots"] * LOT_SIZE
            if filled > requested + 1e-4:
                raise RuntimeError("A Qlib fill exceeds the requested real shares")
            full = math.isclose(filled, requested, rel_tol=1e-7, abs_tol=1e-5)
            row.update(
                status="filled" if full else ("partial" if filled > 0 else "rejected"),
                rejection_reason=None if full else "exchange_cash_holdings_or_tradability_constraint",
                filled_shares=filled, execution_factor=factor, filled_adjusted_amount=float(order.deal_amount),
                fill_price_cny=float(adjusted_price / factor) if filled else None,
                trade_value_cny=float(value), fee_cny=float(fee),
            )
            sign = 1 if row["side"] == "buy" else -1
            cash -= sign * value + fee
            changes[order.stock_id] = changes.get(order.stock_id, 0.0) + sign * float(order.deal_amount)
        after = self._balance(pd.Timestamp(session["execution_date"]))
        if not math.isclose(cash, after["cash_cny"], abs_tol=0.01):
            raise RuntimeError("Broker fills and cash fees do not reconcile")
        for code in before["holdings"].keys() | after["holdings"].keys() | changes.keys():
            actual = after["holdings"].get(code, {}).get("adjusted_amount", 0)
            opening = before["holdings"].get(code, {}).get("adjusted_amount", 0)
            if not math.isclose(actual - opening, changes.get(code, 0), rel_tol=1e-6, abs_tol=1e-5):
                raise RuntimeError(f"Broker fills and position change do not reconcile for {code}")
        session["account_after"] = after


def run_order_case(
    market, formula, signal_dates, decide, *, end_date=None, initial_cash=1_000_000.0,
    shortlist_size=8, max_orders=6, max_position_weight=0.25,
):
    """Run predeclared close-to-next-close order sessions, then mark to end_date."""
    calendar = market.calendar
    signals = pd.DatetimeIndex(pd.to_datetime(list(signal_dates)))
    if signals.empty or not signals.is_unique or not signals.is_monotonic_increasing:
        raise ValueError("Specify unique, increasing signal dates")
    ix = calendar.get_indexer(signals)
    if min(ix) < 1 or max(ix) + 1 >= len(calendar):
        raise ValueError("Each signal must be a session with a previous and a next trading day")
    if not (0 < max_position_weight <= 1 and initial_cash > 0 and shortlist_size >= 1 and max_orders >= 1):
        raise ValueError("Invalid cash, shortlist size, order count or position limit")
    last = pd.Timestamp(end_date) if end_date is not None else calendar[max(ix) + 1]
    if last not in calendar or last < calendar[max(ix) + 1] or last >= D.calendar(freq="day", future=True)[-1]:
        raise ValueError("end_date must include the final fill and have a later Qlib calendar entry")
    days = calendar[(calendar >= signals[0]) & (calendar <= last)]
    start = calendar[ix[0] - 1]
    expr = compile_formula(formula) if isinstance(formula, dict) and "kind" in formula else compile_program(formula)
    scores = D.features(market.universe, list(dict.fromkeys([expr, "$close", "$factor"])), start, signals[-1])
    scores = scores.replace([np.inf, -np.inf], np.nan).dropna()
    scores = scores[(scores["$close"] > 0) & (scores["$factor"] > 0)]
    by_day = {}
    for day, group in scores[expr].groupby(level="datetime"):
        ordered = group.droplevel("datetime").sort_index().sort_values(ascending=False, kind="stable")
        by_day[day] = {code: (n, float(v)) for n, (code, v) in enumerate(ordered.items(), 1)}
    codes = D.list_instruments(market.universe, start, last, as_list=True)
    exchange = get_exchange(start_time=start, end_time=last, codes=codes, deal_price="close",
                            limit_threshold=0.095, **market.fees)
    strategy = _ExplicitOrders(by_day, dict(zip(signals, calendar[ix - 1])), decide, fees=market.fees,
                               shortlist_size=shortlist_size, max_orders=max_orders, cap=max_position_weight)
    executor = {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}
    portfolio, _ = backtest(start_time=days[1], end_time=last, strategy=strategy, executor=executor,
                            benchmark=pd.Series(0.0, index=days), account=initial_cash,
                            exchange_kwargs={"exchange": exchange})
    raw = portfolio["1day"][0]
    if not pd.DatetimeIndex(raw.index).equals(days[1:]):
        raise RuntimeError("Qlib returned an incomplete portfolio calendar")
    frame = raw[["account", "cash", "return", "turnover", "cost", "total_cost", "total_turnover"]].copy()
    frame.columns = ["equity_cny", "cash_cny", "gross_return", "turnover", "cost", "cum_cost", "cum_turnover"]
    frame = frame.reindex(days)
    frame.iloc[0] = [initial_cash, initial_cash, 0, 0, 0, 0, 0]
    frame["fees_cny"] = frame.pop("cum_cost").diff().fillna(0)
    frame["traded_cny"] = frame.pop("cum_turnover").diff().fillna(0)
    frame["net_return"] = frame["gross_return"] - frame["cost"]
    frame["nav"] = frame["equity_cny"] / initial_cash
    if not np.allclose((1 + frame["net_return"]).cumprod(), frame["nav"], rtol=1e-8):
        raise RuntimeError("Reported net returns do not reconcile to Qlib equity")
    total_fees = sum(r["fee_cny"] for s in strategy.sessions for r in s["orders"])
    if not math.isclose(total_fees, frame["fees_cny"].sum(), abs_tol=0.01):
        raise RuntimeError("Order ledger fees do not reconcile to daily fees")
    frame.insert(0, "date", [_iso(d) for d in days])
    nav = frame["nav"]
    returns = frame["net_return"]
    vol = returns.std()
    metrics = {
        "period_return": float(nav.iloc[-1] - 1), "annual_return": float(nav.iloc[-1] ** (252 / len(nav)) - 1),
        "sharpe": float(np.sqrt(252) * returns.mean() / vol) if vol > 0 else 0.0,
        "max_drawdown": float((nav / nav.cummax() - 1).min()), "turnover": float(frame["turnover"].mean()),
        "fees_cny": float(total_fees),
    }
    return {"sessions": strategy.sessions, "nav": frame.to_dict("records"), "metrics": metrics}
