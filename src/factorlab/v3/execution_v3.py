"""Lot-constrained monthly decisions and audited Qlib execution on a frozen score panel."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from qlib.backtest import backtest

from factorlab.order_execution import LOT_SIZE, _ExplicitOrders, _cash_lots, _number, real_shares, validate_orders
from .metrics import compute_portfolio_metrics


def _notional(order, candidates):
    return order["quantity_lots"] * LOT_SIZE * candidates[order["instrument"]]["close_cny"]


def projected_exposure(snapshot, decision):
    """Signal-close stock weight after intended orders, estimated fees and before next-close price moves."""
    candidates = {c["instrument"]: c for c in snapshot["candidates"]}
    equity = snapshot["equity_cny"]
    invested = equity - snapshot["cash_cny"]
    fees = snapshot["fees"]
    for order in decision["orders"]:
        value = _notional(order, candidates)
        buy = order["side"] == "buy"
        invested += value if buy else -value
        equity -= max(fees["min_cost"], fees["open_cost" if buy else "close_cost"] * value)
    return float(np.clip(invested / equity, 0, 1))


def validate_decision(snapshot, decision):
    """Validate v2 cash/lot limits plus the common ranked universe and two-sided turnover budget."""
    validate_orders(snapshot, decision)
    candidates = {c["instrument"]: c for c in snapshot["candidates"]}
    value = 0
    for order in decision["orders"]:
        c = candidates[order["instrument"]]
        if order["side"] == "buy" and (c["rank"] is None or c["rank"] > snapshot["shortlist_size"]):
            raise ValueError("buy outside the ranked shortlist")
        value += _notional(order, candidates)
    if value > snapshot["max_turnover"] * snapshot["equity_cny"] + 1e-6:
        raise ValueError("estimated two-sided turnover exceeds budget")


def clip_orders(snapshot, orders):
    """Preserve archived priority within each side; clip lots to this account's current hard limits."""
    candidates = {c["instrument"]: c for c in snapshot["candidates"]}
    cash, fees = snapshot["cash_cny"], snapshot["fees"]
    budget = snapshot["max_turnover"] * snapshot["equity_cny"]
    accepted, used = [], set()
    for row in sorted(orders, key=lambda r: r["side"] != "sell"):
        code, side, requested = row["instrument"], row["side"], row["quantity_lots"]
        if code in used or code not in candidates or len(accepted) >= snapshot["max_orders"]:
            continue
        if side not in ("buy", "sell") or type(requested) is not int or requested <= 0:
            raise ValueError("invalid archived lot instruction")
        c = candidates[code]
        price = c["close_cny"]
        if not price or price <= 0:
            continue
        if side == "buy" and (c["rank"] is None or c["rank"] > snapshot["shortlist_size"]):
            continue
        lot = LOT_SIZE * price
        lots = min(requested, c[f"max_{side}_lots"], math.floor(budget / lot))
        if side == "buy":
            lots = min(lots, _cash_lots(price, cash, fees))
        if lots <= 0:
            continue
        value = lot * lots
        cash += (-value if side == "buy" else value) - max(fees["min_cost"], value * fees[
            "open_cost" if side == "buy" else "close_cost"])
        budget -= value
        accepted.append(dict(row, quantity_lots=int(lots)))
        used.add(code)
    validate_decision(snapshot, {"orders": accepted})
    return accepted


def rank_rule(snapshot, target_exposure, target_names):
    """Build equal-weight Top-K targets, reserving turnover on both sides for the requested exposure.

    With target dollar change D and two-sided budget T, sales of at most (T-D)/2 retain
    enough capacity for the purchases needed to reach the requested aggregate exposure.
    """
    if not 0 <= target_exposure <= 1 or type(target_names) is not int or target_names < 1:
        raise ValueError("invalid rank-rule targets")
    equity, cash = snapshot["equity_cny"], snapshot["cash_cny"]
    names = [c for c in snapshot["candidates"] if c["rank"] is not None
             and c["rank"] <= snapshot["shortlist_size"] and c["close_cny"]]
    names.sort(key=lambda c: (c["rank"], c["instrument"]))
    names = names[:target_names]
    target_value = equity * target_exposure
    per_name = min(target_value / max(len(names), 1), equity * snapshot["max_position_weight"])
    desired = {c["instrument"]: per_name for c in names}
    gross_budget = equity * snapshot["max_turnover"]
    delta = target_value - (equity - cash)
    sell_budget = min(gross_budget, max(0., (gross_budget - delta) / 2))
    exits = sorted(snapshot["candidates"], key=lambda c: (c["instrument"] in desired, -(c["rank"] or 1e9)))
    orders, sold = [], 0.
    for c in exits:
        if not c["close_cny"] or not c["max_sell_lots"]:
            continue
        lot = c["close_cny"] * LOT_SIZE
        excess = equity * c["holding_weight"] - desired.get(c["instrument"], 0.)
        lots = min(c["max_sell_lots"], math.floor(min(excess, sell_budget - sold) / lot))
        if lots > 0 and len(orders) < snapshot["max_orders"]:
            orders.append({"instrument": c["instrument"], "side": "sell", "quantity_lots": lots})
            sold += lots * lot
    # Equal-weight lot floors can leave material cash with expensive names. Allocate residual
    # lots by largest relative underweight, while the aggregate exposure and name cap permit.
    buy_budget = min(gross_budget - sold, max(0., delta + sold))
    sold_codes = {o["instrument"] for o in orders}
    buys = [c for c in names if c["instrument"] not in sold_codes and c["max_buy_lots"] > 0]
    buy_lots = {c["instrument"]: 0 for c in buys}
    buy_lines = snapshot["max_orders"] - len(orders)
    for c in buys:
        code, lot = c["instrument"], LOT_SIZE * c["close_cny"]
        floor_lots = math.floor(max(0., per_name - equity * c["holding_weight"]) / lot)
        qty = min(c["max_buy_lots"], floor_lots, math.floor(buy_budget / lot))
        if qty > 0 and buy_lines > 0:
            buy_lots[code] = qty
            buy_budget -= qty * lot
            buy_lines -= 1
    while True:
        feasible = [c for c in buys if (buy_lines or buy_lots[c["instrument"]])
                    and buy_lots[c["instrument"]] < c["max_buy_lots"] and LOT_SIZE*c["close_cny"] <= buy_budget]
        if not feasible:
            break
        c = min(feasible, key=lambda c: equity*c["holding_weight"]
                + (buy_lots[c["instrument"]] + 1)*LOT_SIZE*c["close_cny"])
        code = c["instrument"]
        if buy_lots[code] == 0:
            buy_lines -= 1
        buy_lots[code] += 1
        buy_budget -= LOT_SIZE * c["close_cny"]
    orders.extend({"instrument": code, "side": "buy", "quantity_lots": qty}
                  for code, qty in buy_lots.items() if qty)
    return {"target_exposure": target_exposure, "orders": clip_orders(snapshot, orders)}


def _inventory_audit(before, after, orders):
    """Reconstruct changes in adjusted units, with physical shares valued on the fill date."""
    rows = {r["instrument"]: r for r in orders}
    adjustments = []
    max_share_error = 0.
    for code in sorted(before.keys() | after.keys() | rows.keys()):
        opening = before.get(code, {}).get("adjusted_amount", 0.)
        closing = after.get(code, {}).get("adjusted_amount", 0.)
        row = rows.get(code)
        if not row or not row["filled_adjusted_amount"]:
            if opening != closing:
                raise RuntimeError(f"Unexplained holding change without a fill for {code}")
            continue
        qty = row["filled_adjusted_amount"]
        factor, price = row["execution_factor"], row["fill_price_cny"]
        if not (factor and factor > 0 and price and price > 0 and qty > 0):
            raise RuntimeError(f"Invalid execution quantity, price or factor for {code}")
        broker_qty = row["trade_value_cny"] / (price * factor)
        if not math.isclose(broker_qty, qty, rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError(f"Execution quantity and notional disagree for {code}")
        bought = row["side"] == "buy"
        change = qty if bought else -qty
        adjustment = 0.
        # Qlib 0.9.7 Position._sell_stock deletes the entire key when
        # np.isclose(opening, trade_value / adjusted_price). The exchange still
        # pays for exactly the fill. Reproduce that predicate only on a real exit.
        if not bought and code in before and code not in after and np.isclose(opening, broker_qty):
            adjustment = qty - opening
            if adjustment:
                adjustments.append({
                    "instrument": code, "reason": "qlib_near_full_sale",
                    "opening_adjusted_amount": opening, "filled_adjusted_amount": qty,
                    "execution_factor": factor, "fill_price_cny": price,
                    "signed_adjusted_amount": adjustment, "signed_shares": adjustment * factor,
                    "signed_market_value_cny": adjustment * factor * price, "cash_flow_cny": 0.,
                })
        elif not bought and code in before and code not in after:
            raise RuntimeError(f"Qlib removed a holding outside its full-sale tolerance for {code}")
        error = abs((closing - opening - change) - adjustment) * factor
        if error >= .005:
            raise RuntimeError(f"Broker fills and position change do not reconcile for {code}: {error} shares")
        max_share_error = max(max_share_error, error)
    return adjustments, max_share_error


def _exchange_shortfall(exchange, order, side, price, cash, held):
    """Attribute a short fill to the exchange condition observed before processing this line."""
    args = order.stock_id, order.start_time, order.end_time
    if exchange.check_stock_suspended(*args):
        # Qlib treats an absent close as suspended. The data contain no separate suspension flag.
        return "qlib_suspended_missing_close"
    if exchange.check_stock_limit(*args, order.direction):
        return "limit_up_buy" if side == "buy" else "limit_down_sell"
    if not _number(price) or price <= 0:
        return "missing_execution_price"
    value = order.amount * price
    if side == "buy":
        if cash < value + max(exchange.min_cost, value * exchange.open_cost):
            return "insufficient_execution_cash"
    else:
        if order.amount > held and not np.isclose(order.amount, held):
            return "insufficient_execution_holdings"
        if cash + value < max(exchange.min_cost, value * exchange.close_cost):
            return "insufficient_execution_cash"
    if exchange.round_amount_by_trade_unit(order.amount, order.factor) < order.amount - 1e-8:
        return "execution_lot_rounding"
    return "unclassified_exchange_constraint"


class _TeamOrders(_ExplicitOrders):
    """Keep v2's adjustment-factor rounding and broker-to-ledger checks on every executed batch."""

    def __init__(self, *args, close, volume, score_panel, config, **kwargs):
        super().__init__(*args, **kwargs)
        self.close, self.volume = close, volume
        self.rank_panel = score_panel.rank(axis=1, ascending=False, method="first")
        self.score_panel = score_panel
        self.cfg = config
        self.equities = [config["initial_cash"]]
        self.adjusted_entry = {}

    def generate_trade_decision(self, execute_result=None):
        orders = super().generate_trade_decision(execute_result)
        if self.active is not None:
            submitted = set(self._submitted)
            for i, row in enumerate(self.active["orders"]):
                row["exchange_submitted"] = i in submitted
            # Selected tool outputs are in the journal. The remaining source windows can
            # be regenerated from frozen scores and input quotes during offline replay.
            self.active["snapshot"].pop("history")
            self.active["snapshot"].pop("holdings_correlation")
        return orders

    def _snapshot(self, day):
        snapshot, balance = super()._snapshot(day)
        equity = balance["equity_cny"]
        snapshot.update(shortlist_size=self.shortlist_size, max_turnover=self.cfg["max_turnover"],
                        drawdown=equity / max(self.equities) - 1, return_since_start=equity / self.equities[0] - 1,
                        recent_return_20d=equity / self.equities[max(0, len(self.equities) - 21)] - 1,
                        initial_cash=self.equities[0], equity_exposure=1 - balance["cash_cny"] / equity)
        codes = [c["instrument"] for c in snapshot["candidates"]]
        prices = self.close.loc[:day, codes].tail(61).astype(float)
        volume = self.volume.reindex(index=prices.index, columns=codes)
        rank = self.rank_panel.reindex(index=prices.index, columns=codes)
        scores = self.score_panel.reindex(index=prices.index, columns=codes)
        ret = prices.pct_change(fill_method=None)
        observations = ret.tail(20).count()
        vol = (ret.tail(20).std() * math.sqrt(252)).where(observations >= 10)
        correlation = ret.tail(60).corr(min_periods=10)
        snapshot["holdings_correlation"] = {c: {k: _number(v) for k, v in correlation[c].items()} for c in codes}
        snapshot["history"] = {}
        for c in snapshot["candidates"]:
            code = c["instrument"]
            basis = self.adjusted_entry.get(code)
            c.update(rank_5d_ago=_number(rank[code].iloc[-6]) if len(rank) >= 6 else None,
                     vol_20d_ann=_number(vol[code]), vol_20d_n=int(observations[code]),
                     ret_5d=_number(prices[code].pct_change(5, fill_method=None).iloc[-1]),
                     holding_pnl_return=_number(prices[code].iloc[-1] / basis - 1) if basis else None)
            snapshot["history"][code] = [
                {"date": str(d.date()), "rank": _number(rank.at[d, code]), "score": _number(scores.at[d, code]),
                 "close": _number(prices.at[d, code]), "volume": _number(volume.at[d, code])}
                for d in prices.index[-20:]]
        return snapshot, balance

    def post_exe_step(self, execute_result):
        self.equities.append(float(self.trade_position.calculate_value()))
        if self.active is None:
            return
        s = self.active
        if len(self._submitted) != len(execute_result):
            raise RuntimeError("Qlib returned a different number of order results")
        cash = s["account_before"]["cash_cny"]
        for index, (order, value, fee, adjusted_price) in zip(self._submitted, execute_result):
            row = s["orders"][index]
            if order.stock_id != row["instrument"]:
                raise RuntimeError("Qlib reordered submitted instructions")
            factor = _number(order.factor)
            filled = real_shares(order.deal_amount, factor) if factor is not None else 0.
            requested = row["quantity_lots"] * LOT_SIZE
            if filled > requested + 1e-4:
                raise RuntimeError("A Qlib fill exceeds the requested real shares")
            full = math.isclose(filled, requested, rel_tol=1e-7, abs_tol=1e-5)
            reason = None
            if not full:
                held = s["account_before"]["holdings"].get(order.stock_id, {}).get("adjusted_amount", 0.)
                reason = _exchange_shortfall(self.trade_exchange, order, row["side"], adjusted_price, cash, held)
            row.update(status="filled" if full else ("partial" if filled > 0 else "rejected"),
                       rejection_reason=reason,
                       filled_shares=filled, execution_factor=factor, filled_adjusted_amount=float(order.deal_amount),
                       fill_price_cny=float(adjusted_price / factor) if filled else None,
                       trade_value_cny=float(value), fee_cny=float(fee))
            cash += (-value if row["side"] == "buy" else value) - fee
        after = self._balance(pd.Timestamp(s["execution_date"]))
        if not math.isclose(cash, after["cash_cny"], rel_tol=0., abs_tol=.01):
            raise RuntimeError("Broker fills and cash fees do not reconcile")
        s["account_after"] = after
        binding = s["decision"].get("risk_binding")
        if binding:
            actual = 1 - after["cash_cny"] / after["equity_cny"]
            excess = max(0., actual - binding["cap"])
            reasons = []
            if excess > 1e-9:
                if binding["signal_status"] == "constrained":
                    reasons.append("signal_date_constraints")
                if any(r["status"] != "filled" for r in s["orders"]):
                    reasons.append("partial_or_rejected_orders")
                if actual > binding["projected_exposure"]:
                    reasons.append("fill_day_valuation_or_execution")
            s["risk_execution"] = {"cap": binding["cap"], "actual_exposure": actual, "actual_excess": excess,
                                   "execution_status": "above_cap" if excess > 1e-9 else "within_cap",
                                   "reasons": reasons}
        adjustments, _ = _inventory_audit(s["account_before"]["holdings"], after["holdings"], s["orders"])
        if adjustments:
            s["inventory_adjustments"] = adjustments
        for row in s["orders"]:
            qty = row["filled_adjusted_amount"]
            if qty <= 0:
                continue
            code = row["instrument"]
            if row["side"] == "buy":
                prior = s["account_before"]["holdings"].get(code, {}).get("adjusted_amount", 0.)
                self.adjusted_entry[code] = ((self.adjusted_entry.get(code, 0.) * prior + row["trade_value_cny"]
                                              + row["fee_cny"]) / (prior + qty))
            elif code not in s["account_after"]["holdings"]:
                self.adjusted_entry.pop(code, None)


def _reconcile(sessions, frame):
    """Enforce daily cash/fee/turnover identities and execution-basis share changes."""
    largest_share_error = 0.
    cash = frame.cash_cny.iloc[0]
    flows = pd.DataFrame(0., index=frame.index, columns=["cash_flow", "fee", "traded"])
    carried = {}
    for session in sessions:
        day = pd.Timestamp(session["execution_date"])
        before, after = session["account_before"], session["account_after"]
        if carried != {code: h["adjusted_amount"] for code, h in before["holdings"].items()}:
            raise RuntimeError("Unexplained holding change between execution sessions")
        carried = {code: h["adjusted_amount"] for code, h in after["holdings"].items()}
        adjustments, error = _inventory_audit(before["holdings"], after["holdings"], session["orders"])
        if adjustments != session.get("inventory_adjustments", []):
            raise RuntimeError("Recorded noncash inventory adjustments do not reconcile")
        largest_share_error = max(largest_share_error, error)
        for row in session["orders"]:
            sign = 1 if row["side"] == "buy" else -1
            flows.loc[day] += [-sign * row["trade_value_cny"] - row["fee_cny"], row["fee_cny"], row["trade_value_cny"]]
    errors = {"max_cash_error_cny": float((cash + flows.cash_flow.cumsum() - frame.cash_cny).abs().max()),
              "max_daily_fee_error_cny": float((flows.fee - frame.fees_cny).abs().max()),
              "max_daily_notional_error_cny": float((flows.traded - frame.traded_cny).abs().max()),
              "max_share_error": float(largest_share_error)}
    if any(errors[k] >= .01 for k in errors if k.endswith("_cny")) or largest_share_error >= .005:
        raise RuntimeError(f"explicit Qlib account failed reconciliation: {errors}")
    return errors


def run_account(market, scores, config, decide):
    """Return sessions (with order ledger), NAV records, portfolio metrics and reconciliation errors.

    Scores must come from the frozen Test signal. Each monthly signal is evaluated at its
    close and executed at the next close. The callback only sees its as-of snapshot.
    """
    cfg = config["trading"]
    start, end = config["periods"]["test"]
    fields, members, _ = market.load_panel(start, end)
    days = market._dates(start, end)
    if len(days) < 2 or cfg["frequency"] != "first_session_each_month":
        raise ValueError("monthly strategy needs at least two sessions and a registered monthly calendar")
    eligible = members & fields["close"].gt(0)
    panel = scores.reindex(columns=members.columns).where(eligible).sort_index(axis=1)
    panel = panel.replace([np.inf, -np.inf], np.nan)
    if not days.isin(panel.index).all():
        raise ValueError("frozen score panel does not cover the execution calendar")
    signals = days[:-1][~days[:-1].to_period("M").duplicated()]
    locations = market.calendar.get_indexer(signals)
    if min(locations) < 1:
        raise ValueError("each signal requires a preceding calendar session")
    previous = market.calendar[locations - 1]
    by_day = {}
    for day in signals.union(previous):
        values = panel.loc[day].dropna().sort_values(ascending=False, kind="stable") if day in panel.index else {}
        by_day[day] = {code: (i, float(v)) for i, (code, v) in enumerate(values.items(), 1)}

    def checked(snapshot):
        answer = decide(snapshot)
        validate_decision(snapshot, answer)
        return answer

    strategy = _TeamOrders(by_day, dict(zip(signals, previous)), checked, fees=market.fees,
                           shortlist_size=cfg["shortlist_size"], max_orders=cfg["max_orders"],
                           cap=cfg["max_position_weight"], close=fields["close"], volume=fields["volume"],
                           score_panel=panel, config=cfg)
    executor = {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}
    portfolio, _ = backtest(start_time=days[1], end_time=days[-1], strategy=strategy, executor=executor,
                            benchmark=pd.Series(0., index=days), account=cfg["initial_cash"],
                            exchange_kwargs={"exchange": market.exchange(start, end)})
    raw = portfolio["1day"][0]
    if not raw.index.equals(days[1:]) or len(strategy.sessions) != len(signals):
        raise RuntimeError("incomplete monthly account or missing signal")
    frame = raw[["account", "cash", "return", "turnover", "cost", "total_cost", "total_turnover"]].rename(columns={
        "account": "equity_cny", "cash": "cash_cny", "return": "gross_return"}).reindex(days)
    frame.iloc[0] = [cfg["initial_cash"], cfg["initial_cash"], 0., 0., 0., 0., 0.]
    frame["fees_cny"] = frame.pop("total_cost").diff().fillna(0.)
    frame["traded_cny"] = frame.pop("total_turnover").diff().fillna(0.)
    frame["net_return"] = frame.gross_return - frame.cost
    frame["exposure"] = 1. - frame.cash_cny / frame.equity_cny
    frame["nav"] = frame.equity_cny / cfg["initial_cash"]
    if not np.allclose((1 + frame.net_return).cumprod(), frame.nav, rtol=1e-8, atol=1e-12):
        raise RuntimeError("daily returns do not reconcile to the Qlib account")
    errors = _reconcile(strategy.sessions, frame)
    metrics = compute_portfolio_metrics(frame, *market.benchmarks(start, end))
    rows = frame.assign(date=days.strftime("%Y-%m-%d")).to_dict("records")
    return {"sessions": strategy.sessions, "nav": rows, "metrics": metrics, "reconciliation": errors}


def exposure_gaps(accounts):
    """Compare the team's signal-date target and actual fill-day exposure with the matched account.

    Report signed gaps (matched minus team) and coverage against the predeclared 3 percentage
    point threshold. Period-end attribution can reflect residual exposure when this gate fails.
    """
    team = accounts["Full_Agent_Team"]["sessions"]
    matched = {s["snapshot"]["signal_date"]: s for s in accounts["Exposure_Matched_Rule"]["sessions"]}
    if len(matched) != len(team):
        raise ValueError("team and matched decision calendars differ")
    days = []
    for session in team:
        date = session["snapshot"]["signal_date"]
        control = matched.get(date)
        if control is None or control["execution_date"] != session["execution_date"]:
            raise ValueError("team and matched execution dates differ")
        row = {"signal_date": date, "execution_date": session["execution_date"]}
        for name, account in (("team", session), ("matched", control)):
            row[name + "_projected"] = projected_exposure(account["snapshot"], account["decision"])
            after = account["account_after"]
            row[name + "_actual"] = 1 - after["cash_cny"] / after["equity_cny"]
            row[name + "_unfilled_orders"] = sum(r["status"] != "filled" for r in account["orders"])
        row["projected_gap"] = row["matched_projected"] - row["team_projected"]
        row["actual_gap"] = row["matched_actual"] - row["team_actual"]
        row["fill_day_change_in_gap"] = row["actual_gap"] - row["projected_gap"]
        days.append(row)
    result = {"unit": "weight_fraction", "threshold": .03, "decision_count": len(days), "decisions": days}
    for basis in ("projected", "actual"):
        gaps = [abs(r[basis + "_gap"]) for r in days]
        excess = [r["signal_date"] for r, gap in zip(days, gaps) if gap >= .03]
        result[basis] = {"mean_abs_gap": float(np.mean(gaps)) if gaps else None,
                         "max_abs_gap": max(gaps, default=None), "at_or_above_threshold": excess,
                         "within_threshold_fraction": (len(gaps) - len(excess)) / len(gaps) if gaps else None}
    return result
