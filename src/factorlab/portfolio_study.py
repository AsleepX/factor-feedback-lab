"""Compare model-issued monthly orders with a rank-based rule in the same Qlib market."""
from __future__ import annotations

import json
import math
from datetime import date

from .order_execution import real_shares, run_order_case, validate_orders


def _validate_decision(snapshot, decision, shortlist, max_turnover):
    if not isinstance(decision, dict) or set(decision) != {"signal_date", "rationale", "orders"}:
        raise ValueError("decision must contain exactly signal_date, rationale and orders")
    if decision["signal_date"] != snapshot["signal_date"]:
        raise ValueError("decision date must match the supplied signal date")
    if not isinstance(decision["rationale"], str) or not decision["rationale"].strip():
        raise ValueError("give a rationale for this month's decision, including a hold")
    validate_orders(snapshot, decision)
    candidates = {c["instrument"]: c for c in snapshot["candidates"]}
    notional = 0.0
    for order in decision["orders"]:
        if set(order) != {"instrument", "side", "quantity_lots", "rank", "previous_rank", "reason"}:
            raise ValueError("each order must have exactly instrument, side, quantity_lots, rank, previous_rank and reason")
        if not isinstance(order["reason"], str) or not order["reason"].strip():
            raise ValueError("give a reason for each order")
        candidate = candidates[order["instrument"]]
        for key in ("rank", "previous_rank"):
            if key not in order or order[key] != candidate[key] or type(order[key]) is bool:
                raise ValueError(f"copy the observed {key} for {order['instrument']}")
        if order["side"] == "buy" and (candidate["rank"] is None or candidate["rank"] > shortlist):
            raise ValueError("buys must be among the signal-date top shortlist")
        notional += order["quantity_lots"] * snapshot["lot_size"] * candidate["close_cny"]
    if notional > snapshot["equity_cny"] * max_turnover + 1e-6:
        raise ValueError("estimated gross order notional exceeds the per-session turnover limit")


def _fixed_decision(snapshot, shortlist, max_turnover, held_names):
    candidates = snapshot["candidates"]
    ranked = sorted((c for c in candidates if c["rank"] is not None and c["rank"] <= shortlist),
                    key=lambda c: (c["rank"], c["instrument"]))
    targets = {c["instrument"] for c in ranked[:held_names]}
    exits = sorted((c for c in candidates if c["held_lots"] > 0 and c["instrument"] not in targets),
                   key=lambda c: (-(c["rank"] or 10**9), c["instrument"]))
    cash = snapshot["cash_cny"]
    turnover_remaining = snapshot["equity_cny"] * max_turnover
    fees = snapshot["fees"]
    orders = []
    for side, candidates_on_side in (("sell", exits), ("buy", ranked[:held_names])):
        for candidate in candidates_on_side:
            if len(orders) >= snapshot["max_orders"]:
                break
            price = candidate["close_cny"]
            if not price or price <= 0:
                continue
            lot_cost = price * snapshot["lot_size"]
            limit = candidate["max_sell_lots"] if side == "sell" else candidate["max_buy_lots"]
            lots = min(limit, math.floor(turnover_remaining / lot_cost))
            if side == "buy":
                # A cash cap for both percentage and minimum-fee regimes.
                lots = min(lots, math.floor(min(cash / (1 + fees["open_cost"]), cash - fees["min_cost"]) / lot_cost))
            if lots <= 0:
                continue
            value = lots * lot_cost
            cost = max(fees["min_cost"], value * fees["close_cost" if side == "sell" else "open_cost"])
            cash += (value if side == "sell" else -value) - cost
            turnover_remaining -= value
            orders.append({
                "instrument": candidate["instrument"], "side": side, "quantity_lots": int(lots),
                "rank": candidate["rank"], "previous_rank": candidate["previous_rank"],
                "reason": (f"Sell a held name outside the top {held_names}." if side == "sell" else
                           f"Buy rank {candidate['rank']} within the top {held_names} under the common caps."),
            })
    reason = f"Retain the top {held_names}. Sell eligible exits before topping up leaders, within shared limits."
    return {"signal_date": snapshot["signal_date"], "rationale": reason, "orders": orders}


def _prompt(snapshot, program, shortlist, max_turnover):
    return (
        "Act as the portfolio manager placing orders for the next Qlib close. "
        "Propose exact buy and sell quantities or explicitly hold by returning an empty orders list. "
        "Use only the attached as-of factor ranks/scores, historical rank changes, positions and fees. "
        "Higher factor scores rank better. Seek net returns while accounting for cost and turnover; "
        "cash is allowed. Prefer Chinese for the rationale and per-order reasons. "
        "Output one object with exactly signal_date, rationale, and orders. Every order MUST have "
        "instrument, side (buy or sell), quantity_lots (positive integer), rank and previous_rank "
        "(copy the observed numbers or null), and reason citing the evidence. Use each instrument once. "
        "Send sells before buys. Use at most max_orders. Each lot is lot_size actual shares. "
        "previous_rank and previous_score refer to the prior trading session, not the last monthly decision. "
        "Buy only from the ranked shortlist. Each quantity is bounded by max_sell_lots or max_buy_lots. "
        "Use cash_only_max_buy_lots if there are no sales to fund buys, and track aggregate cash across "
        "all orders including fees. Avoid spending the entire balance to allow for price moves. "
        "Sum buys AND sells at the as-of close for the per-session gross turnover cap. "
        "Actual execution prices and any fills become available after this decision.\n"
        + json.dumps({"frozen_factor_program": program, "shortlist_size": shortlist,
                      "max_gross_turnover_fraction": max_turnover,
                      "max_gross_order_notional_cny": snapshot["equity_cny"] * max_turnover,
                      "snapshot": snapshot}, ensure_ascii=False, allow_nan=False)
    )


def _select_case(sessions):
    rule = ("First post-initial session with a positive fill, preferring a sale within that session. "
            "If only the initial session has fills, use it. Ties use Qlib execution order.")
    for session in [*sessions[1:], *sessions[:1]]:
        fills = [row for row in session["orders"] if row["filled_shares"] > 0]
        if fills:
            fill = next((row for row in fills if row["side"] == "sell"), fills[0])
            break
    else:
        return {"selector": rule, "status": "no_positive_fill"}
    snapshot = session["snapshot"]
    candidate = next(c for c in snapshot["candidates"] if c["instrument"] == fill["instrument"])
    before = session["account_before"]
    after = session["account_after"]
    sales = sum(r["trade_value_cny"] for r in session["orders"] if r["side"] == "sell")
    purchases = sum(r["trade_value_cny"] for r in session["orders"] if r["side"] == "buy")
    fees = sum(r["fee_cny"] for r in session["orders"])
    cash_after = before["cash_cny"] + sales - purchases - fees
    code = fill["instrument"]
    before_holding = before["holdings"].get(code, {})
    # Express the opening position using the execution-day share basis in case
    # an adjustment occurred between the signal and the next close.
    factor = fill["execution_factor"]
    adjusted_before = before_holding.get("adjusted_amount", 0.0)
    after_holding = after["holdings"].get(code, {})
    shares_before = real_shares(adjusted_before, factor)
    signal_date_shares = before_holding.get("shares", 0.0)
    shares_after = after_holding.get("shares", 0.0)
    sign = 1 if fill["side"] == "buy" else -1
    signed_fill = sign * fill["filled_shares"]
    expected_shares = shares_before + signed_fill
    # Each reported physical quantity is independently normalized to whole shares
    # when the float32 feed is close enough. Allow only its measured rounding
    # difference when reconciling the sum across a corporate action.
    adjusted_legs = (adjusted_before, fill["filled_adjusted_amount"], after_holding.get("adjusted_amount", 0.0))
    rounding_allowance = sum(abs(real_shares(qty, factor) - qty * factor) for qty in adjusted_legs)
    if not math.isclose(shares_after, expected_shares, rel_tol=1e-8, abs_tol=1e-3 + rounding_allowance):
        raise ValueError("selected trade case does not reconcile to the executed holding")
    if not math.isclose(cash_after, after["cash_cny"], rel_tol=1e-9, abs_tol=0.01):
        raise ValueError("selected trade case does not reconcile to the executed account cash")
    return {
        "selector": rule, "status": "filled", "signal_date": snapshot["signal_date"],
        "execution_date": session["execution_date"],
        "input": {"candidate": candidate, "previous_date": snapshot["previous_date"],
                  "cash_cny": snapshot["cash_cny"], "equity_cny": snapshot["equity_cny"]},
        "position": {"instrument": code, "signal_date_shares": signal_date_shares,
                     "corporate_action_delta_shares": shares_before - signal_date_shares if signal_date_shares is not None else None,
                     "shares_before": shares_before, "filled_share_delta": signed_fill,
                     "expected_shares_after": expected_shares, "shares_after": shares_after,
                     "difference_shares": shares_after - expected_shares},
        "decision": session["decision"], "fill": fill, "account_before": before, "account_after": after,
        "reconciliation": {"cash_before_cny": before["cash_cny"], "sales_cny": sales,
                           "purchases_cny": purchases, "fees_cny": fees, "calculated_cash_after_cny": cash_after,
                           "reported_cash_after_cny": after["cash_cny"], "difference_cny": cash_after - after["cash_cny"]},
    }


def run_portfolios(market, program, config, ask) -> dict:
    """Run two independent cash accounts from the same date with identical execution constraints."""
    trading = config["trading"]
    dates = trading["signal_dates"]
    start, end = map(date.fromisoformat, config["periods"]["test"])
    if not dates or dates != sorted(set(dates)):
        raise ValueError("trading.signal_dates must be unique and in chronological order")
    if not (start <= date.fromisoformat(dates[0]) <= date.fromisoformat(dates[-1])
            < date.fromisoformat(trading["end_date"]) <= end):
        raise ValueError("signal and execution dates must lie within the test interval")
    shortlist = trading["shortlist_size"]
    max_turnover = trading.get("max_turnover", 0.75)
    target_names = trading.get("fixed_target_names", min(3, shortlist))
    if not 0 < max_turnover <= 2 or not 1 <= target_names <= shortlist:
        raise ValueError("invalid turnover limit or fixed target count")

    def validate(snapshot, decision):
        _validate_decision(snapshot, decision, shortlist, max_turnover)

    def agent_decide(snapshot):
        def check(decision):
            validate(snapshot, decision)
        decision = ask(f"portfolio-{snapshot['signal_date']}", _prompt(snapshot, program, shortlist, max_turnover), check)
        check(decision)
        return decision

    def fixed_decide(snapshot):
        decision = _fixed_decision(snapshot, shortlist, max_turnover, target_names)
        validate(snapshot, decision)
        return decision

    output = {
        "limits": {"shortlist_size": shortlist, "max_turnover": max_turnover, "fixed_target_names": target_names,
                   "max_orders": trading.get("max_orders", 6), "max_position_weight": trading.get("max_position_weight", 0.25)}
    }
    for name, decide in (("agent", agent_decide), ("fixed", fixed_decide)):
        result = run_order_case(
            market, program, dates, decide, end_date=trading["end_date"], initial_cash=trading["initial_cash"],
            shortlist_size=shortlist, max_orders=output["limits"]["max_orders"],
            max_position_weight=output["limits"]["max_position_weight"],
        )
        output[name] = {"sessions": result["sessions"], "daily_nav": result["nav"], "metrics": result["metrics"]}
    output["case"] = _select_case(output["agent"]["sessions"])
    return output
