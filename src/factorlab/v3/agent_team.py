"""Decision-time team protocols, binding risk review and exposure-matched trading controls."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from factorlab.experiment import dump
from factorlab.order_execution import validate_orders
from .execution_v3 import projected_exposure, rank_rule, run_account, validate_decision
from .journal import RejectedResponses
from .metrics import compute_portfolio_metrics
from .regime import MarketRegimeAnalyzer


def _short(snapshot):
    return {k: v for k, v in snapshot.items() if k not in {"history", "holdings_correlation"}}


def _grounded_example(snapshot):
    for c in snapshot["candidates"]:
        if c["rank"] is not None:
            return [{"instrument": c["instrument"], "field": "rank", "claimed_value": c["rank"]}]
    return []


def _facts_schema(facts):
    if not isinstance(facts, list) or len(facts) > 20:
        raise ValueError("cited_facts must contain at most 20 structured claims")
    for fact in facts:
        if (not isinstance(fact, dict) or fact.keys() != {"instrument", "field", "claimed_value"}
                or not all(isinstance(fact[k], str) for k in ("instrument", "field"))
                or type(fact["claimed_value"]) not in (float, int)
                or not math.isfinite(fact["claimed_value"])):
            raise ValueError("each fact needs instrument, field and finite numeric claimed_value")


def audit_citations(snapshot, facts):
    """Audit all submitted numeric citations, including invented instruments and missing fields."""
    candidates = {c["instrument"]: c for c in snapshot["candidates"]}
    checks = []
    for claim in facts:
        value = candidates.get(claim["instrument"], {}).get(claim["field"])
        actual, stated = value, claim["claimed_value"]
        match = (type(actual) in (float, int) and type(stated) in (float, int)
                 and math.isfinite(stated) and math.isclose(stated, actual, rel_tol=1e-6, abs_tol=1e-4))
        checks.append({**claim, "observed": actual, "matched": match})
    wrong = sum(not c["matched"] for c in checks)
    return {"n_claims": len(checks), "n_errors": wrong, "checks": checks,
            "hallucination_rate": wrong / len(checks) if checks else None,
            "grounding_score": 1 - wrong / len(checks) if checks else None}


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _names(obj, key, codes):
    names = obj.get(key)
    if not isinstance(names, list) or any(not isinstance(x, str) or x not in codes for x in names):
        raise ValueError(f"{key} must contain observed instrument IDs")


def _signal_memo(journal, key, snapshot):
    short = _short(snapshot)
    observations = []
    codes = {c["instrument"] for c in short["candidates"]}
    for step in range(3):
        payload = {"snapshot": short, "observations": observations, "remaining_tool_calls": 2 - step}
        schema = ("Return {action:'inspect_stock_history',instrument:<candidate>} for 20 sessions or "
                  "{action:'holdings_correlation'} for the correlation matrix, up to two calls. "
                  "Then return {action:'finish',preferred:[instrument],watch:[instrument],summary:string}.")
        def validate(r):
            action = r.get("action")
            if action == "finish":
                _names(r, "preferred", codes)
                _names(r, "watch", codes)
                if not _text(r.get("summary")):
                    raise ValueError("missing signal summary")
            elif step == 2 or action not in {"inspect_stock_history", "holdings_correlation"}:
                raise ValueError("finish the memo or select an available tool")
            elif action == "inspect_stock_history" and r.get("instrument") not in codes:
                raise ValueError("inspect an observed instrument")

        def demo(p):
            names = [c["instrument"] for c in p["snapshot"]["candidates"] if c["rank"] is not None]
            if names and not p["observations"]:
                return {"action": "inspect_stock_history", "instrument": names[0]}
            return {"action": "finish", "preferred": names[:3], "watch": [],
                    "summary": "Prioritize current ranks and review the recent trajectory."}

        result = journal.ask(f"{key}.signal.{step}", "SIGNAL_ANALYST", payload, schema, validate, demo=demo)
        action = result["action"]
        if action == "finish":
            return {"memo": result, "observations": observations}
        value = (snapshot["history"].get(result["instrument"], []) if action == "inspect_stock_history"
                 else snapshot["holdings_correlation"])
        observations.append({"request": result, "observation": value})


def _regime_memo(journal, key, snapshot, regime):
    payload = {"regime": regime, "drawdown": snapshot["drawdown"], "recent_return_20d": snapshot["recent_return_20d"],
               "current_exposure": snapshot["equity_exposure"]}
    def validate(r):
        band = r.get("recommended_equity_band")
        if (not _text(r.get("regime_assessment")) or type(r.get("defensive_bias")) is not bool
                or not isinstance(band, list) or len(band) != 2
                or any(type(x) not in (int, float) for x in band) or not 0 <= band[0] <= band[1] <= 1):
            raise ValueError("expected a regime assessment, defensive_bias boolean and ordered [0,1] equity band")
    def demo(p):
        stress = p["regime"]["vol_label"] == "HIGH_VOL_STRESS" or p["drawdown"] < -.12
        return {"regime_assessment": p["regime"]["trend_label"], "defensive_bias": stress,
                "recommended_equity_band": [.35, .60] if stress else [.65, .90]}
    return journal.ask(key + ".macro", "MACRO_ANALYST", payload,
                       "Return {regime_assessment:string,recommended_equity_band:[lower,upper],defensive_bias:bool}.",
                       validate, demo=demo)


def _debate(journal, key, snapshot, signal, macro, rounds):
    codes = {c["instrument"] for c in snapshot["candidates"]}
    schema = ("Return {argument:concise thesis, high_conviction:[instrument], contested:[instrument], "
              "recommended_exits:[instrument], cited_facts:[{instrument,field,claimed_value}]}. Cite observed "
              "numeric stock facts. Discuss counterarguments visible from prior speakers. Return only observed IDs "
              "in the three stance lists.")
    for idx in (1, 2):
        for role in ("BULL", "BEAR"):
            payload = {"round": idx, "side": role, "prior_arguments": rounds.copy(),
                       "signal": signal["memo"], "macro": macro, "snapshot": _short(snapshot)}
            def validate(r):
                if not _text(r.get("argument")):
                    raise ValueError("missing argument")
                for field in ("high_conviction", "contested", "recommended_exits"):
                    _names(r, field, codes)
                _facts_schema(r.get("cited_facts"))

            def demo(p):
                names = p["signal"]["preferred"]
                bull = p["side"] == "BULL"
                return {"argument": ("Ranks support a measured allocation to leaders." if bull else
                                     "Concentrated positions and execution gaps can erode the ranking edge."),
                        "high_conviction": names[:2] if bull else [], "contested": [] if bull else names[:1],
                        "recommended_exits": [], "cited_facts": _grounded_example(p["snapshot"])}

            reply = journal.ask(f"{key}.{role}.{idx}", role, payload, schema, validate, demo=demo)
            rounds.append({"round": idx, "role": role, **reply, "audit": audit_citations(snapshot, reply["cited_facts"])})
    return {"high_conviction": rounds[-2]["high_conviction"],
            "contested": rounds[-1]["contested"], "recommended_exits": rounds[-1]["recommended_exits"]}


def _draft(journal, key, snapshot, context, config):
    target = (sum(context["regime_memo"]["recommended_equity_band"]) / 2
              if "regime_memo" in context else config["fixed_exposure"])
    template = rank_rule(snapshot, target, config["target_names"])
    short = _short(snapshot)
    payload = {"snapshot": short, **context, "feasible_reference_orders": template["orders"],
               "max_gross_turnover": config["max_turnover"]}
    schema = ("Propose next-close orders. The reference is optional. Return "
              "{rationale:string,orders:[{instrument,side:'buy'|'sell',quantity_lots:positive integer}],"
              "cited_facts:[{instrument,field,claimed_value:number}]}. Sells before buys. An empty orders list "
              "means hold. Respect all signal-day lot, single-name, cash and gross turnover limits.")
    rows = {c["instrument"]: c for c in snapshot["candidates"]}

    def validate(r):
        if not _text(r.get("rationale")) or not isinstance(r.get("orders"), list):
            raise ValueError("expected rationale and orders")
        _facts_schema(r.get("cited_facts"))
        validate_orders(snapshot, r)
        gross = 0.
        buying = False
        for order in r["orders"]:
            row = rows[order["instrument"]]
            if order["side"] == "buy":
                buying = True
                if row["rank"] is None or row["rank"] > config["shortlist_size"]:
                    raise ValueError("buy outside shortlist")
            elif buying:
                raise ValueError("sells must precede buys")
            gross += row["close_cny"] * snapshot["lot_size"] * order["quantity_lots"]
        if gross > snapshot["equity_cny"] * config["max_turnover"] + 1e-6:
            raise ValueError("gross turnover exceeds limit")

    def demo(p):
        return {"orders": [{k: o[k] for k in ("instrument", "side", "quantity_lots")}
                           for o in p["feasible_reference_orders"]],
                "rationale": "Use the observed ranks and feasible lots within the allocation band.",
                "cited_facts": _grounded_example(p["snapshot"])}

    reply = journal.ask(key + ".pm", "PORTFOLIO_MANAGER", payload, schema, validate, demo=demo)
    return {"signal_date": snapshot["signal_date"], "orders": [
        {k: o[k] for k in ("instrument", "side", "quantity_lots")} for o in reply["orders"]],
        "rationale": reply["rationale"], "cited_facts": reply["cited_facts"],
        "audit": audit_citations(snapshot, reply["cited_facts"])}


def _portfolio_risk(snapshot, orders):
    """Estimate next-close intended weights at today's prices, keeping cash at zero volatility."""
    stocks = {c["instrument"]: c for c in snapshot["candidates"]}
    equity = snapshot["equity_cny"]
    values = {c: row["holding_weight"] * equity for c, row in stocks.items()}
    for order in orders:
        c = order["instrument"]
        value = order["quantity_lots"] * snapshot["lot_size"] * stocks[c]["close_cny"]
        buy = order["side"] == "buy"
        values[c] += value if buy else -value
        fees = snapshot["fees"]
        equity -= max(fees["min_cost"], value * fees["open_cost" if buy else "close_cost"])
    weights = {c: v / equity for c, v in values.items() if v > 1e-8}
    gross = sum(weights.values())
    missing_vol = [c for c in weights if stocks[c]["vol_20d_ann"] is None]
    variance = sum((w * stocks[c]["vol_20d_ann"]) ** 2 for c, w in weights.items() if c not in missing_vol)
    correlations = snapshot["holdings_correlation"]
    pair_mass, pair_abs, missing_pairs = 0., 0., []
    codes = list(weights)
    for i, c in enumerate(codes):
        for other in codes[:i]:
            rho = correlations[c][other]
            if rho is None:
                missing_pairs.append([c, other])
                continue
            mass = weights[c] * weights[other]
            pair_abs += mass * abs(rho)
            pair_mass += mass
            if c not in missing_vol and other not in missing_vol:
                variance += 2 * mass * rho * stocks[c]["vol_20d_ann"] * stocks[other]["vol_20d_ann"]
    volatility = None
    if not missing_vol and not missing_pairs and variance >= -1e-14:
        volatility = math.sqrt(max(0., variance))
    return {"equity_exposure": gross, "weights": weights,
            "annualized_portfolio_vol": volatility, "missing_vol": missing_vol, "missing_pairs": missing_pairs,
            "volatility_status": "estimated" if volatility is not None else
                                 ("incomplete_data" if missing_vol or missing_pairs else "invalid_covariance"),
            "largest_name_weight": max(weights.values(), default=0.),
            "equity_sleeve_hhi": sum((w / gross) ** 2 for w in weights.values()) if gross else None,
            "weighted_mean_abs_correlation": pair_abs / pair_mass if pair_mass and not missing_pairs else None}


def _risk_context(snapshot, draft, config):
    current = _portfolio_risk(snapshot, [])
    proposed = _portfolio_risk(snapshot, draft["orders"])
    multiple = config.get("drawdown_vol_multiple", 2.)
    horizon = config.get("drawdown_horizon_sessions", 20)
    floor = config.get("drawdown_limit_floor", .05)
    ceiling = config.get("drawdown_limit_ceiling", .20)
    vol = current["annualized_portfolio_vol"]
    threshold = min(ceiling, max(floor, multiple * vol * math.sqrt(horizon / 252))) if vol is not None else None
    return {"as_of": snapshot["signal_date"], "current": current, "proposed": proposed,
            "volatility_model": "20-session annualized volatilities and 60-session return correlations, each with at least 10 observations",
            "industry_concentration": {"status": "unavailable", "reason": "no point-in-time industry classifications"},
            "drawdown": snapshot["drawdown"], "drawdown_limit": threshold,
            "drawdown_limit_breached": -snapshot["drawdown"] > threshold if threshold is not None else None,
            "drawdown_rule": {"horizon_sessions": horizon, "vol_multiple": multiple, "floor": floor, "ceiling": ceiling}}


def _risk(journal, key, snapshot, draft, macro, debate, risk_context):
    payload = {"snapshot": _short(snapshot), "draft": draft, "regime_memo": macro,
               "debate_summary": {k: v for k, v in debate.items() if k != "rounds"},
               "return_correlations_60d": snapshot["holdings_correlation"], "portfolio_risk": risk_context}
    schema = ("Return {portfolio_equity_cap: number in [0,1], drawdown_regime_action: NORMAL|TRIM_RISK|DEFENSIVE, "
              "order_verdicts:[{instrument,action: APPROVE|SCALE_DOWN|VETO,approved_lots:integer,risk_reason:string}],"
              "risk_assessment:{volatility:string, concentration:string, drawdown:string}, overall_risk_note:string}. "
              "Assess current and proposed portfolio risk, missing measures and the observed drawdown threshold. "
              "Assess every drafted order once. Approve its drafted lots, strictly reduce under SCALE_DOWN, or "
              "set to zero under VETO. A cap below the exposure left after approved sales authorizes additional "
              "whole-lot sales of other holdings; explicit sale verdicts remain binding for each reviewed name.")
    original = {o["instrument"]: o["quantity_lots"] for o in draft["orders"]}

    def validate(r):
        cap = r.get("portfolio_equity_cap")
        if (type(cap) not in (float, int) or not 0 <= cap <= 1
                or r.get("drawdown_regime_action") not in ("NORMAL", "TRIM_RISK", "DEFENSIVE")
                or not isinstance(r.get("order_verdicts"), list) or not _text(r.get("overall_risk_note"))
                or not isinstance(r.get("risk_assessment"), dict)
                or not all(_text(r["risk_assessment"].get(k)) for k in ("volatility", "concentration", "drawdown"))):
            raise ValueError("invalid portfolio-level risk verdict")
        seen = set()
        for verdict in r["order_verdicts"]:
            c, lots, action = verdict["instrument"], verdict["approved_lots"], verdict["action"]
            if c not in original or c in seen or type(lots) is not int or not _text(verdict.get("risk_reason")):
                raise ValueError("expected one complete risk review per original instrument")
            size = original[c]
            if not ((action == "APPROVE" and lots == size) or (action == "VETO" and lots == 0)
                    or (action == "SCALE_DOWN" and 0 < lots < size)):
                raise ValueError("risk action and approved lots disagree")
            seen.add(c)
        if seen != original.keys():
            raise ValueError("risk review must cover every draft order")

    def demo(p):
        risk = p["portfolio_risk"]
        stress = p["regime_memo"]["defensive_bias"] or risk["drawdown_limit_breached"] is True
        verdicts = []
        for order in p["draft"]["orders"]:
            size = order["quantity_lots"]
            lots = size // 2 if stress and order["side"] == "buy" else size
            verdicts.append({"instrument": order["instrument"], "approved_lots": lots,
                             "action": "VETO" if lots == 0 else "SCALE_DOWN" if lots < size else "APPROVE",
                             "risk_reason": "Apply the observed regime equity band and per-order limits."})
        return {"order_verdicts": verdicts, "portfolio_equity_cap": p["regime_memo"]["recommended_equity_band"][1],
                "drawdown_regime_action": "TRIM_RISK" if stress else "NORMAL",
                "risk_assessment": {"volatility": str(risk["proposed"]["annualized_portfolio_vol"]),
                                    "concentration": str(risk["proposed"]["largest_name_weight"]),
                                    "drawdown": str(risk["drawdown_limit_breached"])},
                "overall_risk_note": "Respect the upper exposure bound."}

    return journal.ask(key + ".risk", "RISK_MANAGER", payload, schema, validate, demo=demo)


def bind_risk(snapshot, draft, review):
    """Bind the per-order verdicts and, when necessary, liquidate other holdings under the cap."""
    verdicts = {v["instrument"]: v["approved_lots"] for v in review["order_verdicts"]}
    cap = review["portfolio_equity_cap"]
    sells = [o for o in draft["orders"] if o["side"] == "sell"]
    orders = [dict(o, quantity_lots=verdicts[o["instrument"]]) for o in sells if verdicts[o["instrument"]]]
    reviewed_sales = {o["instrument"] for o in sells}
    additional, constraints = [], []
    over_cap = projected_exposure(snapshot, {"orders": orders}) > cap + 1e-9
    if over_cap:
        candidates = {c["instrument"]: c for c in snapshot["candidates"]}
        lot_size = snapshot["lot_size"]
        turnover_left = snapshot["equity_cny"] * snapshot["max_turnover"] - sum(
            o["quantity_lots"] * lot_size * candidates[o["instrument"]]["close_cny"] for o in orders)
        held = [c for c in candidates.values() if c["holding_weight"] > 0]
        # With limited order slots, take the largest available liquidation first.
        # Preserve every explicit veto/size limit on a PM sale in the same name.
        held.sort(key=lambda c: (-c["max_sell_lots"] * (c["close_cny"] or 0), -(c["rank"] or 1e9), c["instrument"]))
        for c in held:
            if projected_exposure(snapshot, {"orders": orders}) <= cap + 1e-9:
                break
            code, price = c["instrument"], c["close_cny"]
            if code in reviewed_sales:
                constraints.append("already_reviewed_sale")
                continue
            if len(orders) >= snapshot["max_orders"]:
                constraints.append("order_count_limit")
                break
            if not price or not c["max_sell_lots"]:
                constraints.append("unpriced_or_no_whole_lot")
                continue
            unit = lot_size * price
            available = min(c["max_sell_lots"], math.floor(turnover_left / unit))
            if available < c["max_sell_lots"]:
                constraints.append("turnover_budget")
            if available <= 0:
                continue
            sell = {"instrument": code, "side": "sell", "quantity_lots": available}
            lo, hi = 1, available
            while lo < hi:
                mid = (lo + hi) // 2
                test = {"orders": [*orders, dict(sell, quantity_lots=mid)]}
                if projected_exposure(snapshot, test) <= cap + 1e-9:
                    hi = mid
                else:
                    lo = mid + 1
            sell["quantity_lots"] = lo
            orders.append(sell)
            additional.append(sell)
            turnover_left -= lo * unit
    for order in draft["orders"]:
        if order["side"] != "buy" or over_cap:
            continue
        lots = verdicts[order["instrument"]]
        if lots:
            lo, hi = 0, lots
            while lo < hi:
                mid = (lo + hi + 1) // 2
                possible = {"orders": [*orders, dict(order, quantity_lots=mid)]}
                try:
                    validate_orders(snapshot, possible)
                    feasible = projected_exposure(snapshot, possible) <= cap + 1e-9
                except ValueError:
                    feasible = False
                if feasible:
                    lo = mid
                else:
                    hi = mid - 1
            lots = lo
        if lots:
            orders.append(dict(order, quantity_lots=lots))
    final = {"signal_date": snapshot["signal_date"], "orders": orders, "rationale": review["overall_risk_note"]}
    validate_decision(snapshot, final)
    projected = projected_exposure(snapshot, final)
    shortfall = max(0., projected - cap)
    final["risk_binding"] = {"cap": cap, "projected_exposure": projected, "projected_excess": shortfall,
                             "signal_status": "within_cap" if shortfall <= 1e-9 else "constrained",
                             "limiting_constraints": sorted(set(constraints or ["available_whole_lots_exhausted"]))
                                                     if shortfall > 1e-9 else [],
                             "additional_sales": additional}
    return final


def _team_decision(journal, snapshot, regime, config, full_team):
    label = "Full_Agent_Team" if full_team else "Single_Agent_PM"
    key = f"{label}.{snapshot['signal_date']}"
    trace = {}
    try:
        if full_team:
            trace["regime_snapshot"] = regime
            signal = trace["signal"] = _signal_memo(journal, key, snapshot)
            macro = trace["regime_memo"] = _regime_memo(journal, key, snapshot, regime)
            debate = trace["debate"] = {"rounds": []}
            debate.update(_debate(journal, key, snapshot, signal, macro, debate["rounds"]))
        draft = _draft(journal, key, snapshot, trace, config)
        trace["draft"] = draft
        if full_team:
            risk_context = trace["portfolio_risk"] = _risk_context(snapshot, draft, config)
            review = trace["risk"] = _risk(journal, key, snapshot, draft, macro, debate, risk_context)
            final = bind_risk(snapshot, draft, review)
        else:
            final = dict(draft)
    except RejectedResponses as exc:
        final = {"signal_date": snapshot["signal_date"], "orders": [],
                 "rationale": "Hold after bounded model response validation failed."}
        trace["decision_error"] = str(exc)
    citations = [claim for turn in trace.get("debate", {}).get("rounds", []) for claim in turn["cited_facts"]]
    citations.extend(trace.get("draft", {}).get("cited_facts", []))
    return {**final, "trace": trace, "audit": audit_citations(snapshot, citations),
            "target_exposure": projected_exposure(snapshot, final)}


def _index_account(market, cfg):
    index, ew = market.benchmarks(*cfg["periods"]["test"])
    if index is None:
        return {"status": "unavailable_index", "sessions": [], "nav": [], "metrics": {}}
    frame = pd.DataFrame({"net_return": index, "gross_return": index, "exposure": 1., "turnover": 0.,
                          "cost": 0., "cash_cny": 0., "fees_cny": 0., "traded_cny": 0.})
    frame["nav"] = (1 + index).cumprod()
    frame["equity_cny"] = frame.nav * cfg["trading"]["initial_cash"]
    metrics = compute_portfolio_metrics(frame, index, ew)
    frame.insert(0, "date", frame.index.strftime("%Y-%m-%d"))
    return {"status": "published_price_index", "sessions": [], "nav": frame.to_dict("records"), "metrics": metrics}


def run_trading(out, market, scores, cfg, journal):
    t = cfg["trading"]
    macro = Path(out) / "macro.csv"
    analyzer = MarketRegimeAnalyzer(market, macro if macro.is_file() else None)
    targets = {}
    def team(snapshot):
        decision = _team_decision(journal, snapshot, analyzer.snapshot(snapshot["signal_date"]), t, True)
        targets[snapshot["signal_date"]] = decision["target_exposure"]
        return decision

    def matched(snapshot):
        target = targets[snapshot["signal_date"]]
        decision = rank_rule(snapshot, target, t["target_names"])
        return {**decision, "team_target_exposure": target, "target_exposure": projected_exposure(snapshot, decision)}

    accounts = {"CSI300_BH": _index_account(market, cfg),
                "Full_Agent_Team": run_account(market, scores, cfg, team),
                "Exposure_Matched_Rule": run_account(market, scores, cfg, matched),
                "Fixed_Rank_Rule": run_account(market, scores, cfg,
                    lambda s: rank_rule(s, t["fixed_exposure"], t["target_names"])),
                "Single_Agent_PM": run_account(market, scores, cfg,
                    lambda s: _team_decision(journal, s, None, t, False))}
    dump(Path(out) / "accounts.json", accounts)
    return accounts


def risk_interventions(market, sessions, test_bounds):
    """Post-hoc markouts from execution close to close 20 sessions later, strictly inside Test."""
    fields, _, index = market.load_panel(*test_bounds, warmup=0)
    close = fields["close"]
    days = close.index
    events = []
    last_cap = 1.
    for session in sessions:
        decision = session["decision"]
        trace = decision.get("trace", {})
        review = trace.get("risk")
        if review is None:
            continue
        draft = trace["draft"]
        final_lots = {(o["instrument"], o["side"]): o["quantity_lots"] for o in decision["orders"]}
        verdicts = {v["instrument"]: v for v in review["order_verdicts"]}
        entry = pd.Timestamp(session["execution_date"])
        pos = days.get_indexer([entry])[0]
        if pos < 0:
            raise ValueError("risk markout outside test calendar")
        end = days[pos + 20] if pos + 20 < len(days) else None
        cap = review["portfolio_equity_cap"]
        shared = {"decision_date": session["snapshot"]["signal_date"], "execution_date": str(entry.date()),
                  "markout_end": str(end.date()) if end is not None else None,
                  "vol_label": trace["regime_snapshot"]["vol_label"], "portfolio_equity_cap": cap,
                  "previous_cap": last_cap}
        def markout(code, lots, direction):
            reason = "window_ends_after_test" if end is None else "missing_price"
            ret = None
            if end is not None and code in close:
                p0, p1 = close.at[entry, code], close.at[end, code]
                if pd.notna(p0) and p0 > 0 and pd.notna(p1) and p1 > 0:
                    ret, reason = float(p1 / p0 - 1), None
            # Quantity is a hypothetical raw-share instruction. Convert execution-day adjusted
            # close to CNY per share using that day's adjustment factor before valuing the markout.
            pnl = None
            if ret is not None:
                i = market.calendar.get_loc(entry)
                factor = market._prices(code, "factor", i, 1)[0]
                if pd.notna(factor) and factor > 0:
                    raw_value = float(close.at[entry, code] / factor) * session["snapshot"]["lot_size"] * lots
                    pnl = direction * raw_value * ret
                else:
                    reason = "missing_execution_factor"
            return {"forward_20d_return": ret, "missing_reason": reason, "hypothetical_gross_risk_effect_cny": pnl}

        has_order_cut = False
        for order in draft["orders"]:
            code, side, lots = order["instrument"], order["side"], order["quantity_lots"]
            approved = final_lots.get((code, side), 0)
            if lots <= approved:
                continue
            has_order_cut = True
            verdict = verdicts[code]
            events.append({**shared, "kind": "order", "instrument": code, "side": side,
                           "draft_lots": lots, "risk_approved_lots": verdict["approved_lots"],
                           "final_lots": approved, "withheld_lots": lots - approved,
                           "action": verdict["action"], "risk_reason": verdict["risk_reason"],
                           **markout(code, lots - approved, -1 if side == "buy" else 1)})
        added = decision.get("risk_binding", {}).get("additional_sales", [])
        for order in added:
            code, lots = order["instrument"], order["quantity_lots"]
            fill = next(r for r in session["orders"] if r["instrument"] == code and r["side"] == "sell")
            events.append({**shared, "kind": "cap_liquidation", "instrument": code, "side": "sell",
                           "draft_lots": 0, "final_lots": lots, "additional_lots": lots, "withheld_lots": 0,
                           "observed_filled_shares": fill["filled_shares"], "action": "CAP_LIQUIDATION",
                           "risk_reason": review["overall_risk_note"], **markout(code, lots, -1)})
        if cap < last_cap and not (has_order_cut or added):
            idx_return = None
            if end is not None and pd.notna(index.at[entry]) and index.at[entry] > 0 and pd.notna(index.at[end]):
                idx_return = float(index.at[end] / index.at[entry] - 1)
            events.append({**shared, "kind": "cap_only", "instrument": None, "side": None,
                           "withheld_lots": 0, "action": "LOWER_CAP", "risk_reason": review["overall_risk_note"],
                           "forward_20d_return": None, "index_forward_20d_return": idx_return,
                           "missing_reason": ("window_ends_after_test" if end is None else
                                              "missing_index_price" if idx_return is None else None),
                           "hypothetical_gross_risk_effect_cny": None})
        last_cap = cap
    return events
