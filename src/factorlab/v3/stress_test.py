"""Re-execute frozen signals and order intentions under registered transaction costs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from factorlab.experiment import dump
from .config import unseal, verify_freeze
from .factor_pool import combine_scores
from .metrics import compute_portfolio_metrics


def _breakeven(samples):
    """Report observed zeroes and sign-change brackets without extrapolating across a slippage change."""
    observed = [x for x, y in samples if y == 0]
    brackets = [[a, b] for (a, y), (b, z) in zip(samples, samples[1:]) if y * z < 0]
    if observed or brackets:
        status = "crossing_observed"
    else:
        status = "positive_at_all_tested_costs" if all(y > 0 for _, y in samples) else "negative_at_all_tested_costs"
    return {"status": status, "zero_at": observed, "brackets": brackets}


def _account_frame(result):
    frame = pd.DataFrame(result["nav"]).copy()
    if "date" in frame:
        frame.index = pd.to_datetime(frame.pop("date"))
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Account NAV records need dated returns")
    return frame


def _stressed_account(market, scores, config, base):
    from .execution_v3 import clip_orders, run_account

    calendar = {s["snapshot"]["signal_date"]: s["decision"]["orders"] for s in base["sessions"]}
    edits = []

    def decide(snapshot):
        key = snapshot["signal_date"]
        before = calendar[key]
        after = clip_orders(snapshot, before)
        lots = lambda orders: [(o["instrument"], o["side"], o["quantity_lots"]) for o in orders]
        if lots(before) != lots(after):
            edits.append({"signal_date": key, "base_orders": before, "feasible_orders": after})
        return {"orders": after}

    account = run_account(market, scores, config, decide)
    if len(account["sessions"]) != len(calendar):
        raise ValueError("Stressed decision dates differ from base")
    return account, edits


def _slices(nav, benchmarks, windows):
    results = {}
    for name, (begin, end) in windows.items():
        subset = nav.loc[begin:end]
        if subset.empty:
            results[name] = {"status": "outside_test", "n_days": 0}
            continue
        comparison = [b.reindex(subset.index) if b is not None else None for b in benchmarks]
        results[name] = {"status": "observed", "start": subset.index[0].date().isoformat(),
                         "end": subset.index[-1].date().isoformat(),
                         **compute_portfolio_metrics(subset, *comparison)}
    return results


def run_stress(out, market, cfg, frozen, accounts=None):
    """Keep the base decisions fixed, recheck affordability/holdings, and run the exchange again.

    `accounts` maps account identifiers to their one-times NAV and sessions.
    The fee-free SH000300 index is the same reference in every scenario.
    """
    out = Path(out)
    source = out / "source-freeze" if (out / "source-freeze").is_dir() else out
    if verify_freeze(source) != frozen or unseal(source / "manifest.json")["config"] != cfg:
        raise ValueError("Stress input differs from the sealed freeze")
    start, end = cfg["periods"]["test"]
    benchmarks = market.benchmarks(start, end)
    base_scores = {key: market.compute_scores(tree, start, end) for key, tree in frozen["trees"].items()}
    signals = {key: combine_scores(sel, base_scores) for key, sel in frozen["selections"].items()}
    accounts = (accounts or {}).get("accounts", accounts or {})
    trade_signal = None
    if accounts:
        # Use the identical warmup and shortlist history seen by the original team.
        first = market.calendar.searchsorted(pd.Timestamp(start))
        warm_start = market.calendar[max(0, first - 60)].date().isoformat()
        chosen = frozen["selections"][cfg["trading"]["signal_selection"]]
        trade_signal = combine_scores(chosen, {
            key: market.compute_scores(frozen["trees"][key], warm_start, end) for key in chosen["ids"]})
    stress = cfg["stress"]
    costs = stress["cost_scenarios"]
    if not costs or costs[0] != [1, 0] or any(b[0] <= a[0] for a, b in zip(costs, costs[1:])):
        raise ValueError("Stress scenarios must begin at the base costs and increase in order")
    scenarios, samples = {}, {}

    for multiple, slippage in costs:
        label = f"{multiple:g}x"
        if multiple == 1 and slippage == 0:
            priced = market
        else:
            priced = type(market)(market.data_dir, cfg["market"], allowed_fields=cfg["allowed_fields"],
                                  cost_multiplier=multiple, extra_slippage_bps=slippage, **cfg["portfolio"])
        scenario = {"cost_multiplier": multiple, "slippage_bps": slippage, "factors": {}, "accounts": {},
                    "slices": {}}
        scenarios[label] = scenario

        def record(category, key, nav):
            nav_path = Path("stress-nav") / label / category / f"{key}.csv"
            (out / nav_path.parent).mkdir(parents=True, exist_ok=True)
            nav.to_csv(out / nav_path, index_label="date", date_format="%Y-%m-%d")
            m = compute_portfolio_metrics(nav, *benchmarks)
            series = samples.setdefault(f"{category}/{key}", [])
            series.append((label, m["period_return"]))
            scenario[category][key] = {**m, "nav_file": str(nav_path),
                                       "period_return_minus_base": m["period_return"] - series[0][1]}
            scenario["slices"][f"{category}/{key}"] = _slices(nav, benchmarks, stress["windows"])

        # Identical frozen signals may occur in multiple ablation arms.
        equivalent_nav = {}
        for key, signal in signals.items():
            sel = frozen["selections"][key]
            identity = (sel["method"], tuple(sel["ids"]), tuple(sel["weights"]))
            if identity not in equivalent_nav:
                equivalent_nav[identity] = priced.backtest_scores(signal, start, end)
            record("factors", key, equivalent_nav[identity])

        for key, base in accounts.items():
            if key == "CSI300_BH" and benchmarks[0] is None:
                scenario["accounts"][key] = {"status": "index_unavailable"}
                continue
            adjustments = []
            if key == "CSI300_BH" or priced is market:
                executed = base
            else:
                executed, adjustments = _stressed_account(priced, trade_signal, cfg, base)
            nav = _account_frame(executed)
            record("accounts", key, nav)
            if key == "CSI300_BH":
                continue
            path = Path("stress-ledgers") / label / f"{key}.json"
            ledger = [{"signal_date": s["snapshot"]["signal_date"],
                       "execution_date": s["execution_date"],
                       "decision_orders": s["decision"]["orders"], "orders": s["orders"],
                       **({"inventory_adjustments": s["inventory_adjustments"]} if s.get("inventory_adjustments") else {})}
                      for s in executed["sessions"]]
            dump(out / path, {"feasibility_adjustments": adjustments, "sessions": ledger,
                              "reconciliation": executed.get("reconciliation")})
            scenario["accounts"][key].update(ledger_file=str(path), feasibility_changed_sessions=len(adjustments))

    result = {"scenarios": scenarios, "breakeven": {key: _breakeven(v) for key, v in samples.items()},
              "breakeven_basis": "net compounded period return; brackets include each scenario's registered slippage",
              "order_policy": stress["order_policy"]}
    dump(out / "stress.json", result)
    return result
