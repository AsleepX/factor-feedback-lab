"""Verify and summarize the four DeepSeek Flash high studies from their sealed evidence.

The default final mode requires four separately replayed archives and the registered
raw Qlib data. The preview mode reports whichever completed studies are verified.
CSV rates use decimal fractions. All measurement sources and missing-value
conventions are documented in the companion JSON.
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

PUBLICATION = Path(__file__).resolve().parents[1]
ROOT = PUBLICATION.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from factorlab.experiment import digest
from factorlab.v3.config import sha256_file, unseal, verify_data, verify_freeze
from factorlab.v3.execution_v3 import exposure_gaps
from factorlab.v3.metrics import deflated_sharpe_ratio
from factorlab.v3.replay import inventory
from scripts.verify_v3_accounts import verify as verify_accounts
from scripts.verify_v3_project import check_receipt

PROJECT = "9558f4a626be2a44b433c32d4e470da3338c4995ea29203f4c0a598c060df91a"
STUDIES = {
    "v3-w1-crash": ("W1", "run", "v3_w1_crash.json"),
    "v3-w2-shift": ("W2", "run", "v3_w2_shift.json"),
    "v3-w3-ablation": ("W3", "evaluate", "v3_w3_main.json"),
    "v3-w3-trading": ("W3", "trade", "v3_w3_main.json"),
}
TRADE = "v3-w3-trading"
RESEARCH = "v3-w3-ablation"
SPLITS = ["development", "validation", "test"]
FIELDS = [
    "model",
    "backend",
    "effort",
    "window",
    "study",
    "kind",
    "strategy",
    "split",
    "cost_multiplier",
    "slippage_bps_per_side",
    "start",
    "end",
    "sessions",
    "net_return",
    "gross_return",
    "annual_net_return",
    "max_drawdown",
    "volatility",
    "sharpe",
    "turnover",
    "mean_exposure",
    "annual_fee_drag",
    "fees_cny_total",
    "fee_source",
    "index_status",
    "index_days",
    "index_return",
    "index_excess_return",
    "index_ir",
    "ew_status",
    "ew_days",
    "ew_return",
    "ew_excess_return",
    "ew_ir",
    "rank_ic",
    "ic_days",
    "rank_icir_annual",
    "hac_t",
    "dsr",
    "dsr_trials",
    "dsr_source",
    "signal_source",
    "nav_source",
]


def load(path):
    return json.loads(path.read_bytes())


def need(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y, name):
    if x is None or y is None:
        need(x is None and y is None, name)
    else:
        need(np.isclose(x, y, rtol=1e-8, atol=1e-10), name)


def stage_gate(root, replay_root, name, receipt, data_hashes):
    folder, replay = root / name, replay_root / name
    need(folder.resolve() != replay.resolve(), "Independent replay must be a separate directory")
    manifest = unseal(folder / "manifest.json")
    proof = load(folder / "verification.json")
    need(
        proof["matched"] is True and proof["model_calls"] == 0 and proof["files"],
        "Missing independent zero-model proof",
    )
    need(proof == load(replay / "verification.json"), "Independent output proof differs")
    for directory in (folder, replay):
        hashes = inventory(directory)
        need(hashes == proof["files"], f"File content or inventory differs: {directory}")
        need(
            unseal(directory / "artifacts.json") == {k: v for k, v in hashes.items() if k != "artifacts.json"},
            f"Sealed artifact inventory differs: {directory}",
        )
    provider = manifest["provider"]
    need(
        provider
        == {
            "provider": "openai",
            "model": "deepseek-flash",
            "reasoning_effort": "high",
            "is_llm": True,
            "json_mode": True,
            "temperature": None,
        },
        f"{folder}: incorrect model settings",
    )
    journals = sorted((folder / "journal").glob("*.json"))
    need(
        len(journals) == load(folder / "usage.json")["attempts"] == proof["journal_attempts_replayed"] > 0,
        f"{folder}: incomplete journal",
    )
    roles = (
        {"SIGNAL_ANALYST", "MACRO_ANALYST", "BULL", "BEAR", "PORTFOLIO_MANAGER", "RISK_MANAGER"}
        if name == TRADE
        else {"FACTOR_RESEARCHER", "REACT_REVIEWER", "ADVERSARIAL_CRITIC", "META_EVOLVER"}
    )
    for path in journals:
        rec = load(path)
        need(
            rec["provider"] == provider
            and rec["role"] in roles
            and rec["prompt"].startswith("ROLE=" + rec["role"] + "\n"),
            f"{path}: identity/role mismatch",
        )
    need(
        manifest["project_sha256"] == PROJECT and manifest["source_sha256"] == receipt["study_sources"],
        f"{folder}: project or study hashes differ",
    )
    study_window, command, config_file = STUDIES[name]
    plan = unseal(folder / "run.json")
    need(plan["command"] == command and plan["external_freeze"] == (name == TRADE), f"{name}: wrong plan")
    need(manifest["config"] == load(ROOT / "configs" / config_file), f"{name}: wrong preregistration")
    frozen_at = folder / "source-freeze" if name == TRADE else folder
    freeze = verify_freeze(frozen_at)
    if name == TRADE:
        parent = root / RESEARCH
        need(
            freeze == verify_freeze(parent)
            and unseal(frozen_at / "manifest.json") == unseal(parent / "manifest.json"),
            "Trading and research freeze linkage differs",
        )
    audit = load(folder / "data-audit.json")
    for k in ("market_fingerprint", "index_close_sha256"):
        need(audit[k] == manifest["config"][k] == data_hashes[k], f"{folder}: incorrect data fingerprint")
    identity = {
        "model": provider["model"],
        "backend": provider["provider"],
        "effort": provider["reasoning_effort"],
        "window": study_window,
        "study": name,
    }
    evidence = {
        "project_sha256": PROJECT,
        "manifest_sha256": load(folder / "manifest.json")["sha256"],
        "frozen_sha256": load(frozen_at / "frozen_v3.json")["sha256"],
        "artifacts_seal": load(folder / "artifacts.json")["sha256"],
        "verification_file_sha256": sha256_file(folder / "verification.json"),
        "files": len(proof["files"]),
        "replayed_attempts": proof["journal_attempts_replayed"],
        "replay_model_calls": proof["model_calls"],
        "original_and_separate_replay_sha256_verified": True,
        "registered_budget": plan["budget"],
    }
    return identity, manifest["config"], audit["periods"], evidence, freeze


def usage(folder):
    totals = Counter()
    role = Counter()
    groups = {}
    available = Counter()
    for p in sorted((folder / "journal").glob("*.json")):
        r = load(p)
        role[r["role"]] += 1
        groups.setdefault(r["key"], []).append(r)
        totals["attempts"] += 1
        for field in ("parse_error", "transport_error", "validation_error"):
            totals[field + "s"] += int(r[field] is not None)
        for field, alias in [("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")]:
            value = r["usage"].get(field, r["usage"].get(alias))
            need(value is None or type(value) is int and value >= 0, str(p))
            available[field] += int(value is not None)
            totals[field] += value or 0
    need(totals == Counter(load(folder / "usage.json")), "Journal totals mismatch")
    exhausted = []
    for key, records in groups.items():
        sorted_records = sorted(records, key=lambda v: v["attempt"])
        need([v["attempt"] for v in sorted_records] == list(range(1, len(records) + 1)), key)
        if any(sorted_records[-1][f] for f in ("parse_error", "transport_error", "validation_error")):
            exhausted.append(key)
    return {
        **totals,
        **{k: (totals[k] if available[k] else None) for k in ("input_tokens", "output_tokens")},
        "logical_requests": len(groups),
        "retry_attempts": totals["attempts"] - len(groups),
        "attempts_with_reported_tokens": dict(available),
        "attempts_by_role": dict(sorted(role.items())),
        "failed_final_requests": sorted(exhausted),
    }


def daily_net(nav, m, calendar, label):
    dates = pd.to_datetime(nav.date, format="%Y-%m-%d")
    need(
        dates.is_unique
        and dates.is_monotonic_increasing
        and len(nav) == m["n_days"] == calendar["trading_days"]
        and str(dates.iloc[0].date()) == calendar["start"]
        and str(dates.iloc[-1].date()) == calendar["end"],
        f"{label}: daily calendar mismatch",
    )
    need(
        np.isfinite(nav[["net_return", "gross_return", "nav", "cost"]]).all().all() and (nav.cost >= 0).all(),
        f"{label}: non-finite or invalid daily observations",
    )
    np.testing.assert_allclose(nav.net_return, nav.gross_return - nav.cost, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(nav.nav, (1 + nav.net_return).cumprod(), rtol=1e-8, atol=1e-10)
    close(nav.nav.iloc[-1] - 1, m["period_return"], label)
    return nav.net_return


def raw_benchmarks(data, calendar, spans, bounds):
    """Independent daily price-index and prior-member equal-weight series, directly from raw Qlib files."""
    lo, hi = (calendar.index(d) for d in bounds)
    days = calendar[lo : hi + 1]

    def closes(code):
        values = np.full(len(days), np.nan)
        path = data / "features" / code.lower() / "close.day.bin"
        if path.exists():
            with path.open("rb") as stream:
                origin = int(np.fromfile(stream, dtype="<f4", count=1)[0])
                left = max(lo, origin)
                if left <= hi:
                    stream.seek(4 * (1 + left - origin))
                    raw = np.fromfile(stream, dtype="<f4", count=hi + 1 - left)
                    values[left - lo : left - lo + len(raw)] = raw
        return values

    index = closes("SH000300")
    if np.all(index > 0):
        idx = np.r_[0.0, index[1:] / index[:-1] - 1.0]
    else:
        idx = np.full(len(days), np.nan)
    previous = np.array(days[:-1])
    totals = np.zeros(len(previous))
    counts = np.zeros(len(previous), dtype=int)
    group = spans[(spans.start <= days[-1]) & (spans.end >= days[0])]
    for code, intervals in group.groupby("code", sort=True):
        member = np.zeros(len(previous), dtype=bool)
        for lo_day, hi_day in intervals[["start", "end"]].itertuples(index=False, name=None):
            member |= (lo_day <= previous) & (previous <= hi_day)
        px = closes(code)
        with np.errstate(divide="ignore", invalid="ignore"):
            change = px[1:] / px[:-1] - 1.0
        observed = member & ~np.isnan(change)
        totals[observed] += change[observed]
        counts[observed] += 1
    ew = np.r_[0.0, np.divide(totals, counts, out=np.full(len(previous), np.nan), where=counts > 0)]
    series = {"SH000300": idx, "CSI300_EW": ew}
    return {"days": days, "returns": series}, {
        key: {
            "sessions": len(days),
            "dates_with_unavailable_return": [days[i] for i in np.flatnonzero(~np.isfinite(v) | (v <= -1))],
        }
        for key, v in series.items()
    }


def check_signal(folder, split, name, m, raw):
    data = load(folder / "signals" / split / (name + ".json"))
    need(
        data["rank_ic_date_basis"] == "signal_close" and data["q_nav_date_basis"] == "realization_close",
        f"{name}: incorrect signal/realization date convention",
    )
    daily = data["rank_ic"]
    if raw is not None:
        need(sorted(daily) == raw["days"], f"{name}: archived IC calendar differs")
    values = np.array([np.nan if daily[k] is None else daily[k] for k in sorted(daily)], dtype=float)
    valid = values[np.isfinite(values)]
    need(len(valid) == m["ic_days"], "Daily rank IC denominator differs")
    avg = float(valid.mean()) if len(valid) else None
    sd = float(valid.std(ddof=1)) if len(valid) > 1 else None
    close(m["rank_ic"], avg, "Daily rank IC mean")
    close(m["rank_ic_std"], sd, "Daily rank IC dispersion")
    close(
        m["rank_icir_ann"],
        np.sqrt(252) * avg / sd if sd is not None and sd > 1e-14 else None,
        "Annual rank ICIR",
    )
    groups = data["q_nav"]
    need(set(groups) == {f"Q{i}" for i in range(1, 6)}, "Missing quintile")
    for i in range(5):
        curve = groups[f"Q{i + 1}"]
        count = m["quintile_days"]
        need(len(curve) == (count + 1 if count else 0), "Wrong quintile count")
        if curve:
            days = sorted(curve)
            close(curve[days[0]], 1, "Quintile entry base")
            close(m["q_annual_returns"][i], curve[days[-1]] ** (252 / count) - 1, "Quintile return")


def row(
    identity,
    kind,
    name,
    split,
    multiple,
    slip,
    m,
    calendar,
    nav,
    nav_source,
    signal=None,
    signal_source=None,
    raw=None,
):
    rs = daily_net(nav, m, calendar, nav_source)
    close(m["max_drawdown"], (nav.nav / nav.nav.cummax().clip(lower=1) - 1).min(), "drawdown")
    close(m["annual_fee_drag"], 252 * nav.cost.mean(), "annual fee drag")
    fees = nav.cost * nav.equity_cny.shift(1).fillna(nav.equity_cny.iloc[0])
    fee_source = "daily_cost_rate_times_previous_equity"
    if "fees_cny" in nav:
        close(fees.sum(), nav.fees_cny.sum(), "fee cash ledger")
        fees = nav.fees_cny
        fee_source = "daily_cash_ledger"
    record = {
        **identity,
        "kind": kind,
        "strategy": name,
        "split": split,
        "cost_multiplier": multiple,
        "slippage_bps_per_side": slip,
        "start": calendar["start"],
        "end": calendar["end"],
        "sessions": m["n_days"],
        "net_return": m["period_return"],
        "gross_return": float((1 + nav.gross_return).prod() - 1),
        "annual_net_return": m["annual_return"],
        "max_drawdown": m["max_drawdown"],
        "volatility": m["annual_vol"],
        "sharpe": m["sharpe"],
        "turnover": m["turnover"],
        "mean_exposure": m["avg_exposure"],
        "annual_fee_drag": m["annual_fee_drag"],
        "fees_cny_total": float(fees.sum()),
        "fee_source": fee_source,
        "nav_source": nav_source,
    }
    for key, prefix in [("SH000300", "index"), ("CSI300_EW", "ew")]:
        b = m["benchmarks"][key]
        if raw is not None:
            need(raw["days"] == nav.date.tolist(), "Raw and reported session calendars differ")
            benchmark = raw["returns"][key]
            usable = np.isfinite(benchmark).all() and (benchmark > -1).all()
            need((b is not None) == usable, f"{nav_source}: raw {key} availability mismatch")
            if usable:
                active = rs.to_numpy() - benchmark
                vol = active.std(ddof=1)
                ir = float(np.sqrt(252) * active.mean() / vol) if vol > 1e-14 else None
                close(b["information_ratio"], ir, f"{nav_source}: raw {key} IR")
                close(
                    b["benchmark_period_return"],
                    float(np.prod(1 + benchmark) - 1),
                    f"{nav_source}: raw {key} return",
                )
        record[prefix + "_status"] = "available" if b is not None else "unavailable_in_archived_split"
        record[prefix + "_days"] = b["n_days"] if b is not None else None
        if b is None:
            record.update({prefix + "_return": None, prefix + "_excess_return": None, prefix + "_ir": None})
            continue
        need(b["n_days"] == len(nav), "Incomplete benchmark presented as a full split")
        close(
            b["excess_period_return"],
            (1 + m["period_return"]) / (1 + b["benchmark_period_return"]) - 1,
            "excess return",
        )
        record.update(
            {
                prefix + "_return": b["benchmark_period_return"],
                prefix + "_excess_return": b["excess_period_return"],
                prefix + "_ir": b["information_ratio"],
            }
        )
    if signal is not None:
        record.update(
            rank_ic=signal["rank_ic"],
            ic_days=signal["ic_days"],
            rank_icir_annual=signal["rank_icir_ann"],
            hac_t=signal["ic_t_stat_nw"],
            dsr_trials=signal["dsr_trials"],
            signal_source=signal_source,
        )
        calculated = deflated_sharpe_ratio(rs, signal["dsr_trials"])
        if multiple == 1:
            close(calculated, signal["dsr"], "baseline DSR")
            record.update(dsr=signal["dsr"], dsr_source="archived_signal_metrics")
        else:
            record.update(dsr=calculated, dsr_source="recomputed_stressed_returns_and_frozen_trial_count")
    return record


def research_summary(folder, freeze):
    archive = load(folder / "archive.json")
    cycle = load(folder / "policies/Evo_SelfImproving-cycles.json")
    selections = freeze["selections"]
    return {
        "candidate_status_by_arm": {
            k: dict(sorted(Counter(x["status"] for x in v).items())) for k, v in archive.items()
        },
        "operator_counts_by_arm": {
            k: dict(sorted(Counter(x["operator"] for x in v).items())) for k, v in archive.items()
        },
        "frozen_selections": {
            k: {t: v[t] for t in ("ids", "weights", "method")} for k, v in selections.items()
        },
        "policies": [
            {
                k: c.get(k)
                for k in (
                    "generation",
                    "tested_version",
                    "policy_yield",
                    "rollback_event",
                    "active_version",
                    "prediction_check",
                )
            }
            for c in cycle
        ],
        "rollback_count": sum(c["rollback_event"] for c in cycle),
        "test_paired_bootstrap": load(folder / "out-of-sample.json")["paired_bootstrap"],
    }


def attribution(folder, cfg, books):
    """Attribute changes in initial-capital wealth to disjoint intervals. Contributions telescope."""
    team, fixed, matched = "Full_Agent_Team", "Fixed_Rank_Rule", "Exposure_Matched_Rule"
    saved = load(folder / "attribution.json")
    matching = exposure_gaps(books)
    need(matching == saved["exposure_matching"], "Projected/realized exposure audit differs")
    dates = [(x["signal_date"], x["execution_date"]) for x in matching["decisions"]]
    need(len(dates) == 21 and len({s[:7] for s, e in dates}) == 21, "Expected 21 distinct monthly decisions")
    nav = {}
    for k in (team, fixed, matched, "Single_Agent_PM"):
        need(
            [(s["snapshot"]["signal_date"], s["execution_date"]) for s in books[k]["sessions"]] == dates,
            f"Monthly decision dates differ: {k}",
        )
        n = pd.DataFrame(books[k]["nav"]).set_index("date")
        nav[k] = n.nav
    days = nav[team].index
    need(all(s.index.equals(days) for s in nav.values()), "Account calendars differ")
    monthly = []
    for i, (_, execution) in enumerate(dates):
        a = 0 if i == 0 else days.get_loc(execution)
        b = days.get_loc(dates[i + 1][1]) - 1 if i + 1 < len(dates) else len(days) - 1
        opening = {k: s.iloc[a - 1] if a else 1.0 for k, s in nav.items()}
        delta = {k: float(s.iloc[b] - opening[k]) for k, s in nav.items()}
        interval_returns = {k: float(s.iloc[b] / opening[k] - 1.0) for k, s in nav.items()}
        monthly.append(
            {
                **matching["decisions"][i],
                "period_start": days[a],
                "period_end": days[b],
                "account_interval_net_returns": interval_returns,
                "total": delta[team] - delta[fixed],
                "exposure": delta[matched] - delta[fixed],
                "selection_execution": delta[team] - delta[matched],
            }
        )
    for key in ("total", "exposure", "selection_execution"):
        close(sum(v[key] for v in monthly), saved[key], f"Monthly contributions do not sum: {key}")
    close(saved["total"], saved["exposure"] + saved["selection_execution"], "Exposure decomposition")
    quality = load(folder / "trading-quality.json")
    for k, q in quality.items():
        reports = [s["decision"]["audit"] for s in books[k]["sessions"] if "audit" in s["decision"]]
        need(
            (q["claims"], q["incorrect_claims"])
            == (sum(v["n_claims"] for v in reports), sum(v["n_errors"] for v in reports)),
            f"Citation denominator: {k}",
        )
    return {
        "total": saved["total"],
        "exposure": saved["exposure"],
        "selection_execution": saved["selection_execution"],
        "additivity_residual": saved["additivity_residual"],
        "initial_cash_cny": cfg["trading"]["initial_cash"],
        "cost_multiplier": 1,
        "slippage_bps_per_side": 0,
        "monthly_count": len(monthly),
        "monthly": monthly,
        "actual_exposure_matching": matching["actual"],
        "projected_exposure_matching": matching["projected"],
        "trading_quality": quality,
        "ledger_reconciliation": {k: b["reconciliation"] for k, b in books.items() if "reconciliation" in b},
    }


def extract(root, folder_name, identity, cfg, calendar, freeze, benchmarks=None):
    folder = root / folder_name
    parent = root / RESEARCH if folder_name == TRADE else folder
    test = load(parent / "out-of-sample.json")["test"]
    need(set(test) == set(freeze["selections"]), "Test signals and freeze differ")
    rows = []
    summary = {
        "usage": usage(folder),
        "registered_costs_and_factor_portfolio": cfg["portfolio"],
        "registered_cost_scenarios": cfg["stress"]["cost_scenarios"],
    }
    for name, m in test.items():
        check_signal(parent, "test", name, m, benchmarks["test"] if benchmarks else None)
    if folder_name != TRADE:
        summary["research"] = research_summary(folder, freeze)
        for split, group in load(folder / "in-sample.json").items():
            need(split in SPLITS[:2] and set(group) == set(test), "Unexpected in-sample methods")
            for name, m in group.items():
                check_signal(folder, split, name, m, benchmarks[split] if benchmarks else None)
                nav = pd.read_csv(folder / m["nav_file"])
                rows.append(
                    row(
                        identity,
                        "factor",
                        name,
                        split,
                        1,
                        0,
                        m,
                        calendar[split],
                        nav,
                        f"{folder_name}/{m['nav_file']}",
                        m,
                        f"{folder_name}/in-sample.json#{split}/{name}",
                        benchmarks[split] if benchmarks else None,
                    )
                )
    books = load(folder / "accounts.json") if folder_name == TRADE else {}
    if books:
        need(len(books) == 5 and cfg["trading"]["run_team"] is True, "Missing trading accounts")
        summary["trading_attribution"] = attribution(folder, cfg, books)
    stress = load(folder / "stress.json")
    need(
        [[v["cost_multiplier"], v["slippage_bps"]] for v in stress["scenarios"].values()]
        == cfg["stress"]["cost_scenarios"],
        "Cost/slippage registry mismatch",
    )
    for case in stress["scenarios"].values():
        mult, slip = case["cost_multiplier"], case["slippage_bps"]
        need(set(case["factors"]) == set(test) and set(case["accounts"]) == set(books), "Stress lineup differs")
        for category, methods in (("factor", case["factors"]), ("account", case["accounts"])):
            for name, m in methods.items():
                nav = pd.read_csv(folder / m["nav_file"])
                signal = test[name] if category == "factor" else None
                signal_source = f"{parent.name}/out-of-sample.json#test/{name}" if signal else None
                if mult == 1:
                    base = (
                        pd.read_csv(parent / signal["nav_file"])
                        if signal is not None
                        else pd.DataFrame(books[name]["nav"])
                    )
                    need(nav.date.tolist() == base.date.tolist(), "Base calendar differs")
                    np.testing.assert_allclose(nav.net_return, base.net_return, rtol=1e-8, atol=1e-10)
                rows.append(
                    row(
                        identity,
                        category,
                        name,
                        "test",
                        mult,
                        slip,
                        m,
                        calendar["test"],
                        nav,
                        f"{folder_name}/{m['nav_file']}",
                        signal,
                        signal_source,
                        benchmarks["test"] if benchmarks else None,
                    )
                )
    return rows, summary


def collect(root, replay, data, mode):
    accepted = ROOT / "docs/phase7-project-verification.json"
    receipt = check_receipt(accepted)
    need(
        digest(receipt) == PROJECT
        and check_receipt(root / "project.json") == receipt
        and (root / "project.json").read_bytes() == accepted.read_bytes(),
        "Unknown project acceptance receipt or unbound matrix",
    )
    pending = [
        name for name in STUDIES if not all((p / name / "verification.json").is_file() for p in (root, replay))
    ]
    if mode == "final":
        need(not pending, "Final release requires four replayed DeepSeek stages: " + ", ".join(pending))
    config = load(ROOT / "configs/v3_w1_crash.json")
    data_hashes = verify_data(config, SimpleNamespace(data_dir=data))
    market_cal = (data / "calendars/day.txt").read_text().splitlines()
    spans = pd.read_csv(
        data / "instruments" / (config["market"] + ".txt"),
        header=None,
        sep=r"\s+",
        names=["code", "start", "end"],
    )
    rows = []
    summary = {}
    cache = {}
    for name in STUDIES:
        if name in pending:
            continue
        need(name != TRADE or RESEARCH in summary, "W3 trading's verified research parent is missing")
        identity, cfg, calendar, proof, freeze = stage_gate(root, replay, name, receipt, data_hashes)
        need(cfg["market"] == config["market"], "Registered universe differs between studies")
        references = {}
        coverage = {}
        for split, period in cfg["periods"].items():
            key = tuple(period)
            if key not in cache:
                cache[key] = raw_benchmarks(data, market_cal, spans, period)
            references[split], coverage[split] = cache[key]
        new, stage = extract(root, name, identity, cfg, calendar, freeze, references)
        stage["independently_recomputed_benchmark_coverage"] = coverage
        rows.extend(new)
        summary[name] = {"model_identity": identity, "proof": proof, **stage}
        if name == TRADE:
            audit = verify_accounts(root / name, root / RESEARCH, data)
            need(
                audit["matched"] is True and audit["trading_days"] == calendar["test"]["trading_days"],
                "Independent raw-price trading ledger reconstruction failed",
            )
            summary[name]["independent_trading_ledger_verification"] = audit
    need(rows, "No verified DeepSeek studies available")
    rows.sort(
        key=lambda r: (
            r["model"],
            list(STUDIES).index(r["study"]),
            r["kind"],
            r["strategy"],
            SPLITS.index(r["split"]),
            r["cost_multiplier"],
        )
    )
    keys = [
        tuple(r[k] for k in ("model", "study", "kind", "strategy", "split", "cost_multiplier")) for r in rows
    ]
    need(len(keys) == len(set(keys)), "Duplicate output rows")
    details = {
        "status": mode,
        "source_project_sha256": PROJECT,
        "project_receipt_file_sha256": sha256_file(accepted),
        "verified_studies": len(summary),
        "pending_studies": pending,
        "raw_market_source": data_hashes,
        "row_count": len(rows),
        "csv_missing_value": "NA",
        "definitions": {
            "rates": "Decimal fractions. IR uses annualized arithmetic active returns; benchmark excess is the ratio of compounded net wealth to compounded benchmark wealth minus one.",
            "annual_fee_drag": "252 times the mean daily fee as a fraction of prior equity. fees_cny_total sums daily cash charges, with fee_source identifying explicit cash or reconstructed values.",
            "costs": "One and two times registered fees have zero extra slippage. Three times fees includes 10 bps extra slippage per side. gross_return compounds pre-fee daily returns under that same execution scenario.",
            "risk": "max_drawdown uses net wealth with an initial peak of one. RankIC is a cross-sectional signal metric. DSR uses the frozen trial count and independent-Gaussian null Sharpe dispersion.",
            "missing": "Signal metrics and DSR do not apply to explicit/monthly accounts. An unavailable archived benchmark and undefined ratios such as the price index's IR against itself are NA. The per-benchmark status identifies absent benchmark coverage. Model token sums cover the attempts with reported tokens; a completely unreported total is null. Cash billing is outside this archive.",
            "evidence": "All nav_source and signal_source paths are relative to that model's archived matrix. The two W3 studies share a factor freeze; factor results in the trading study repeat the independent execution against that same frozen signal. The research_case row is a prespecified illustrative case.",
            "monthly_attribution": "Separate monthly contributions to the terminal difference in initial-capital wealth. Each interval begins on its execution day and ends the session before the next execution, with any starting cash-only sessions included in the first interval. The execution-day return includes prior holdings and that day's costs. Exposure = matched minus fixed; selection_execution = team minus matched. Signed exposure gaps are matched minus team; projected and realized exposures can differ.",
        },
        "studies": summary,
    }
    return rows, details


def write_output(dest, mode, rows, details):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".staged-") as scratch:
        staged = Path(scratch) / mode
        staged.mkdir()
        with (staged / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow({k: "NA" if r.get(k) is None else r[k] for k in FIELDS})
        details["summary_csv_sha256"] = sha256_file(staged / "summary.csv")
        (staged / "summary.json").write_text(
            json.dumps(details, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        if not dest.exists():
            staged.rename(dest)
        else:
            existing = dest / "summary.json"
            if existing.is_file() and load(existing).get("status") == "final":
                need(
                    mode == "final"
                    and all(
                        (dest / f.name).is_file() and sha256_file(dest / f.name) == sha256_file(f)
                        for f in staged.iterdir()
                    ),
                    "A different final output already exists",
                )
            else:
                for f in staged.iterdir():
                    f.replace(dest / f.name)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        nargs="?",
        default="final",
        choices=("preview", "final"),
        help="final requires all four studies; preview permits an incomplete matrix",
    )
    p.add_argument(
        "--evidence", type=Path, default=PUBLICATION, help="published model directory with project.json"
    )
    p.add_argument("--replay", type=Path, default=ROOT / "runs/verify-deepseek", help="independent replay root")
    p.add_argument(
        "--data",
        type=Path,
        default=os.getenv("QLIB_DATA_DIR"),
        help="raw Qlib cn_data directory (or QLIB_DATA_DIR)",
    )
    p.add_argument("--output", type=Path, help="destination for summary.csv and summary.json")
    args = p.parse_args()
    if args.data is None:
        p.error("provide --data or set QLIB_DATA_DIR")
    default_output = "verify-deepseek-summary" if args.mode == "final" else "verify-deepseek-summary-preview"
    dest = (args.output or ROOT / "runs" / default_output).resolve()
    for parent in (args.evidence.resolve(), args.replay.resolve()):
        if dest == parent or any(dest.is_relative_to(parent / name) for name in STUDIES):
            p.error("The summary output must be outside each sealed study")
    rows, details = collect(args.evidence, args.replay, args.data, args.mode)
    target = write_output(dest, args.mode, rows, details)
    print(f"{details['verified_studies']}/4 verified; {len(rows)} rows: {target}")


if __name__ == "__main__":
    main()
