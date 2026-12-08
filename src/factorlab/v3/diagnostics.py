"""Development-only diagnostics and a bounded, evidence-checked tool-use protocol."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .dsl import FIELDS, ast_similarity
from .metrics import _daily_ic

TOOLS = ("benchmark_attribution", "ic_decay", "quintile_analysis", "regime_stability",
         "turnover_and_microstructure", "pool_redundancy")
BOTTLENECKS = ("alpha_weak", "cost_drag", "high_turnover", "regime_fragile", "redundant", "long_leg_weak")


def _number(value):
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def rank_correlation(left, right):
    """Mean same-day Spearman after aligning both calendars and intersecting eligible stocks."""
    return _number(_daily_ic(left, right).mean())


def _order_restrictions(nav):
    columns = [k for k in nav if k.startswith("topk_")]
    if not columns:
        return {"suspension_limit_rejection_rate": None, "order_restrictions": {"status": "not_measured"}}
    observations = {k.removeprefix("topk_"): int(nav[k].sum()) for k in columns}
    candidates = observations["buy_candidates"] + observations["sell_candidates"]
    submitted = observations["submitted_orders"]
    positive = submitted - observations["zero_size_orders"]
    filtered = {k.removeprefix("filtered_"): v for k, v in observations.items() if k.startswith("filtered_")}
    unfilled = {k.removeprefix("unfilled_"): v for k, v in observations.items() if k.startswith("unfilled_")}
    if (candidates != submitted + sum(filtered.values())
            or positive != observations["filled_orders"] + observations["partial_orders"] + sum(unfilled.values())):
        raise ValueError("Topk candidate and submitted order counts do not reconcile")
    restricted = ("limit_up", "limit_down", "missing_close", "missing_quote")
    blocked = sum(filtered[k] + unfilled[k] for k in restricted)
    return {
        "suspension_limit_rejection_rate": blocked / candidates if candidates else None,
        "rejection_denominator": "Distinct ranked buy/sell intentions by execution date and instrument, before Qlib screens.",
        "order_restrictions": {
            "status": "measured", "ranked_candidates": candidates, "buy_candidates": observations["buy_candidates"],
            "sell_candidates": observations["sell_candidates"], "filtered_before_submission": filtered,
            "submitted": submitted, "zero_size": observations["zero_size_orders"], "submitted_positive": positive,
            "full_fills": observations["filled_orders"], "partial_fills": observations["partial_orders"],
            "zero_fills_after_submission": unfilled, "restricted_candidates": blocked,
            "positive_order_zero_fill_rate": sum(unfilled.values()) / positive if positive else None,
            "definition": "Qlib treats an absent quote or close as a suspension proxy; the data do not identify its cause. "
                          "The registered Topk blocks both directions at either 9.5% limit. Invalid execution factors "
                          "are reported separately because the exchange cannot convert lots to adjusted shares. Other omitted or unfilled "
                          "orders have no observed price restriction; they are not attributed to suspension or limits.",
        },
    }


def _stability(nav, signal, index_ret):
    ic = pd.Series(signal["daily_rank_ic"], dtype=float)
    ic.index = pd.to_datetime(ic.index)
    quarterly = ic.groupby(ic.index.to_period("Q")).mean()
    result = {"quarter_rank_ic": {str(k): _number(v) for k, v in quarterly.items()}}
    if index_ret is None:
        return {**result, "month_regimes": None}
    # These are descriptive, ex-post Dev diagnostics, never point-in-time trading features.
    bench = index_ret.reindex(nav.index)
    month = bench.index.to_period("M")
    direction = (1 + bench).groupby(month).prod(min_count=1) - 1
    vol = bench.groupby(month).std()
    active = nav.net_return - bench
    regimes = {}
    for label, choose in [("bull", direction > 0), ("bear_or_flat", direction <= 0),
                          ("high_vol", vol > vol.median()), ("low_vol", vol <= vol.median())]:
        dates = nav.index[month.isin(choose.index[choose])]
        regimes[label] = {"n_days": len(dates), "mean_rank_ic": _number(ic.reindex(dates).mean()),
                          "mean_active_return": _number(active.reindex(dates).mean())}
    return {**result, "month_regimes": regimes}


def build_tools(scores, nav, signal, quintile, portfolio, index_ret, peer_scores, tree, peer_trees):
    """Build six JSON reports on a closed Dev dataset; peers are {id: signed correlation or score frame} and {id: tree}.

    The caller binds the resulting reports to their version and Dev bounds. Requests during
    ReAct reveal only reports explicitly chosen so far. No tool has access to the Market object.
    """
    if not nav.index.equals(scores.index):
        raise ValueError("scores and portfolio must have the same split calendar")
    if peer_scores.keys() != peer_trees.keys():
        raise ValueError("supply both scores and AST for each peer factor")
    index_metrics = portfolio["benchmarks"]["SH000300"] or {}
    decay = signal["decay_curve"]
    ref = decay["1"]["rank_ic"]
    half = None
    if ref is not None and ref != 0:
        half = next((int(h) for h in sorted(decay, key=int) if int(h) > 1
                     and decay[h]["rank_ic"] is not None and decay[h]["rank_ic"] / ref <= .5), None)
    top = scores.rank(axis=1, ascending=False, method="first").le(30)
    previous = top.shift(1, fill_value=False)
    overlap = ((top & previous).sum(axis=1) / (top | previous).sum(axis=1).replace(0, np.nan)).iloc[1:]
    turnover = portfolio["turnover"]
    corr = {k: rank_correlation(scores, other) if isinstance(other, pd.DataFrame) else other
            for k, other in peer_scores.items()}
    valid_corr = {k: abs(v) for k, v in corr.items() if v is not None}
    neighbor = max(valid_corr, key=valid_corr.get) if valid_corr else None
    similarity = {k: ast_similarity(tree, t, (*FIELDS, "vwap")) for k, t in peer_trees.items()}
    return {
        "benchmark_attribution": {"gross_period_return": _number((1 + nav.gross_return).prod() - 1),
                                  "net_period_return": portfolio["period_return"], **index_metrics,
                                  "annual_fee_drag": portfolio["annual_fee_drag"], "turnover": turnover},
        "ic_decay": {"rank_ic": ref, "ic_t_stat_nw": signal["ic_t_stat_nw"],
                     "decay_curve": decay, "first_half_decay_horizon": half},
        "quintile_analysis": {k: v for k, v in quintile.items() if k != "q_nav"},
        "regime_stability": _stability(nav, signal, index_ret),
        "turnover_and_microstructure": {
            "turnover": turnover, "implied_holding_days": 2 / turnover if turnover and turnover > 0 else None,
            "mean_top30_jaccard": _number(overlap.mean()), **_order_restrictions(nav)},
        "pool_redundancy": {"peer_count": len(corr), "mean_abs_correlation": _number(np.mean(list(valid_corr.values())))
                            if valid_corr else None, "max_abs_correlation": valid_corr.get(neighbor),
                            "nearest_version_id": neighbor, "correlations": corr,
                            "max_ast_similarity": max(similarity.values(), default=None)},
    }


def _flatten(value, prefix=""):
    """Create stable dot-paths for observable numeric fields, including nested arrays."""
    if isinstance(value, (list, dict)):
        items = enumerate(value) if isinstance(value, list) else value.items()
        for key, child in items:
            yield from _flatten(child, (prefix + "." if prefix else "") + str(key))
    elif type(value) in (int, float) and math.isfinite(value):
        yield prefix, value


def _check_finish(result, observations):
    if not isinstance(result, dict) or result.keys() != {"primary_bottleneck", "key_observations",
                                                         "economic_diagnosis", "actionable_directions"}:
        raise ValueError("invalid final_diagnosis fields")
    if result["primary_bottleneck"] not in BOTTLENECKS:
        raise ValueError("unknown primary_bottleneck")
    directions = result["actionable_directions"]
    if not isinstance(directions, list) or not directions or not all(isinstance(s, str) and s.strip() for s in directions):
        raise ValueError("expected nonempty actionable_directions")
    if not isinstance(result["economic_diagnosis"], str) or not result["economic_diagnosis"].strip():
        raise ValueError("expected concise economic_diagnosis")
    evidence = dict(_flatten(observations))
    citations = result["key_observations"]
    if not isinstance(citations, list) or not citations:
        raise ValueError("cite numeric values observed in selected tools")
    for citation in citations:
        if not isinstance(citation, dict) or citation.keys() != {"key", "value"}:
            raise ValueError("invalid key_observations item")
        key, value = citation["key"], citation["value"]
        if (not isinstance(key, str) or key not in evidence or type(value) not in (float, int)
                or not math.isfinite(value) or abs(evidence[key] - value) >= 1e-4):
            raise ValueError("observation citation does not match a numeric value returned by the selected tools")


def run_react_diagnosis(journal, key, version_id, dev_bounds, record, policy, max_steps=4):
    """Return {version_id, bounds, trajectory, final_diagnosis}; requires two distinct observations.

    Successful runs take 3–4 model calls, including the mandatory final response. Each named
    tool can be opened once and only for the specified version on exactly the supplied Dev split.
    """
    if type(max_steps) is not int or not 3 <= max_steps <= 4:
        raise ValueError("a ReAct diagnosis needs 3 or 4 steps")
    bounds = list(dev_bounds)
    if (len(bounds) != 2 or pd.Timestamp(bounds[0]) > pd.Timestamp(bounds[1]) or
            record.get("id", record.get("version_id")) != version_id or list(record["bounds"]) != bounds):
        raise ValueError("version or development bounds mismatch")
    if set(record["tools"]) != set(TOOLS):
        raise ValueError("incomplete development tool registry")
    observations, trajectory = {}, []
    for step in range(1, max_steps + 1):
        payload = {"step": step, "max_steps": max_steps, "version_id": version_id, "dev_bounds": bounds,
                   "available_tools": [t for t in TOOLS if t not in observations], "observations": observations,
                   "diagnostic_playbook": policy.get("diagnostic_playbook", []),
                   "must_finish": step == max_steps}
        schema = ('Return {"action":"call_tool","tool_name":<available tool>,"target_version_id":<version_id>} '
                  'or {"action":"finish","final_diagnosis":{"primary_bottleneck":<one of '
                  + ", ".join(BOTTLENECKS) + '>, "key_observations":[{"key":"tool.field","value":<exact observed '
                  'number>}], "economic_diagnosis":<brief conclusion>,"actionable_directions":[<next experiment>]}}. '
                  'Open at least two distinct tools. Finish is mandatory on the last step. '
                  'Use dot paths and zero-based array indices for nested numeric values.')

        def validate(answer):
            if answer.get("action") == "call_tool":
                if (set(answer) != {"action", "tool_name", "target_version_id"} or step == max_steps or
                        answer["tool_name"] not in payload["available_tools"] or answer["target_version_id"] != version_id):
                    raise ValueError("choose one remaining tool for this Dev version before the last step")
            elif answer.get("action") == "finish" and set(answer) == {"action", "final_diagnosis"}:
                if len(observations) < 2:
                    raise ValueError("must call two distinct tools before finish")
                _check_finish(answer["final_diagnosis"], observations)
            else:
                raise ValueError("expected call_tool or finish")

        def demo(p):
            seen = p["observations"]
            if len(seen) < 2:
                preferred = [x for x in p["diagnostic_playbook"] if x in p["available_tools"]]
                default = "benchmark_attribution" if not seen else "ic_decay"
                tool = next(iter(preferred), default if default in p["available_tools"] else p["available_tools"][0])
                return {"action": "call_tool", "tool_name": tool, "target_version_id": version_id}
            evidence = [next(iter(_flatten(value, name)), None) for name, value in seen.items()]
            citations = [{"key": item[0], "value": item[1]} for item in evidence if item is not None]
            return {"action": "finish", "final_diagnosis": {
                "primary_bottleneck": "alpha_weak", "key_observations": citations,
                "economic_diagnosis": "比较已观测的成本与排序稳定性，检验因子改动带来的增量。",
                "actionable_directions": ["在同一开发窗口检验降低换手后的净信息比率。"]}}

        response = journal.ask(f"{key}.step{step}", "REACT_REVIEWER", payload, schema, validate,
                               policy_version=policy["policy_version"], demo=demo)
        if response["action"] == "finish":
            trajectory.append(response)
            return {"version_id": version_id, "bounds": bounds, "trajectory": trajectory,
                    "final_diagnosis": response["final_diagnosis"]}
        tool = response["tool_name"]
        observations[tool] = record["tools"][tool]
        trajectory.append({**response, "observation": observations[tool]})
    raise RuntimeError("ReAct loop finished without a checked diagnosis")
