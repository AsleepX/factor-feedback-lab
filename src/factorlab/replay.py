"""Replay frozen Qlib test portfolios and verify the published evidence without an LLM."""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .cli import data_fingerprint
from .experiment import digest, dump, read, validate
from .formula import seed_formula, smooth_seed
from .market import Market


RTOL = 1e-8
ATOL = 1e-10
METRICS = {"rank_ic", "turnover", "annual_return", "sharpe", "max_drawdown"}
NAV_COLUMNS = ["date", "gross_return", "cost", "turnover", "net_return", "nav", "rank_ic"]


def _verify_archive(evidence: Path):
    manifest = read(evidence / "manifest.json")
    config = manifest["config"]
    validate(config)
    run_id = manifest["run_id"]
    if digest({k: v for k, v in manifest.items() if k != "run_id"}) != run_id:
        raise ValueError("manifest run_id does not match its contents")
    trials = read(evidence / "trials.json")
    frozen = read(evidence / "frozen.json")
    summary = read(evidence / "summary.json")
    if frozen["run_id"] != run_id or any(summary.get(k) != v for k, v in manifest.items()):
        raise ValueError("summary or freeze refers to a different manifest")
    if digest(trials) != frozen["trials_sha256"] or digest(frozen) != summary["freeze_sha256"]:
        raise ValueError("trial ledger or freeze digest mismatch")
    if summary.get("usage") != frozen["usage"]:
        raise ValueError("summary usage differs from frozen usage")

    chosen = frozen["chosen"]
    expected_arms = {*config["arms"], "seed", "smooth5"}
    if set(chosen) != expected_arms or set(summary["results"]) != expected_arms:
        raise ValueError("expected arms missing from frozen or published results")
    for arm in config["arms"]:
        records = [r for r in trials if r["arm"] == arm]
        expected_slots = {(r, s) for r in range(1, config["rounds"] + 1)
                          for s in range(1, config["batch_size"] + 1)}
        if len(records) != len(expected_slots) or {(r["round"], r["slot"]) for r in records} != expected_slots:
            raise ValueError(f"trial budget or slot numbering differs for {arm}")
        eligible = [r for r in records if r["status"] == "ok"]
        if not eligible:
            raise ValueError(f"no eligible trials for {arm}")
        winner = max(eligible, key=lambda r: (r["validation"]["sharpe"], -r["validation"]["turnover"]))
        if any(chosen[arm][k] != winner[k] for k in ("formula", "validation")):
            raise ValueError(f"frozen {arm} differs from the validation winner")
    if any(r["arm"] not in config["arms"] for r in trials):
        raise ValueError("trial ledger contains unexpected arms")
    if chosen["seed"]["formula"] != seed_formula() or chosen["smooth5"]["formula"] != smooth_seed():
        raise ValueError("frozen fixed baseline differs from its preset")
    for arm, entry in chosen.items():
        published = summary["results"][arm]
        if any(entry[k] != published[k] for k in ("formula", "validation")):
            raise ValueError(f"published {arm} differs from frozen choice")
        if published["nav_file"] != f"nav/{arm}.csv":
            raise ValueError(f"unexpected published NAV location for {arm}")
    return manifest, frozen, summary


def _compare_metrics(actual: dict, expected: dict, arm: str) -> None:
    if set(actual) != METRICS or set(expected) != METRICS:
        raise ValueError(f"test metric names differ for {arm}")
    for key, observed in actual.items():
        reference = expected[key]
        if not math.isfinite(observed) or not math.isclose(observed, reference, rel_tol=RTOL, abs_tol=ATOL):
            raise ValueError(f"test metric mismatch for {arm}.{key}: {observed} vs {reference}")


def _compare_nav(actual_path: Path, expected_path: Path) -> int:
    actual, expected = (pd.read_csv(p) for p in (actual_path, expected_path))
    if any(list(frame.columns) != NAV_COLUMNS for frame in (actual, expected)):
        raise ValueError(f"unexpected NAV columns for {expected_path.name}")
    if not actual["date"].equals(expected["date"]) or actual.empty:
        raise ValueError(f"NAV trading dates differ for {expected_path.name}")
    for key in NAV_COLUMNS[1:]:
        if not np.allclose(actual[key], expected[key], rtol=RTOL, atol=ATOL, equal_nan=True):
            raise ValueError(f"NAV column {key} differs for {expected_path.name}")
    return len(actual)


def _trade_excerpt(fills_path: Path) -> dict:
    orders = pd.read_csv(fills_path)
    fills = orders.loc[orders["filled_amount"] > 0].sort_values("execution_date", kind="stable")
    dates = fills["execution_date"].unique()
    case = {"arm": "feedback", "source": "Qlib simulated fills", "fills": []}
    if len(dates) < 2:
        return {**case, "note": "No filled rebalance after the initial position build."}
    daily = fills[fills["execution_date"] == dates[1]]
    if not (daily["signal_date"] < daily["execution_date"]).all():
        raise ValueError("expected the rebalance signal to precede execution")
    case.update(
        execution_date=dates[1], fills_on_date=len(daily),
        total_fee_cny=round(float(daily["fee"].sum()), 2),
    )
    # Retain execution order while showing the first two positive fills on each side.
    excerpt = daily.groupby("side", sort=False).head(2)
    aliases = {instrument: f"S{i:02d}" for i, instrument in enumerate(excerpt["instrument"].unique(), 1)}
    for row in excerpt.itertuples():
        case["fills"].append({
            "signal_date": row.signal_date, "execution_date": row.execution_date,
            "instrument_alias": aliases[row.instrument], "side": row.side,
            "fee_cny": round(float(row.fee), 2),
        })
    return case


def replay(evidence: Path, data: Path, output: Path):
    evidence, output = evidence.resolve(), output.resolve()
    if output.is_relative_to(evidence) or evidence.is_relative_to(output):
        raise ValueError("replay output and published evidence must be separate directories")
    manifest, frozen, summary = _verify_archive(evidence)
    if output.exists() and any(output.iterdir()):
        marker = output / "verification.json"
        if not marker.is_file() or read(marker).get("run_id") != manifest["run_id"]:
            raise ValueError("choose a fresh replay directory for this run")
    config = manifest["config"]
    market = Market(data, config["market"], **config["portfolio"])
    if data_fingerprint(market.data_dir, config["market"]) != manifest["data_fingerprint"]:
        raise ValueError("local market data fingerprint differs from published evidence")
    verification = {
        "run_id": manifest["run_id"], "freeze_sha256": summary["freeze_sha256"],
        "data_fingerprint": manifest["data_fingerprint"], "rtol": RTOL, "atol": ATOL,
        "arms": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".factorlab-replay-", dir=output.parent) as tmp:
        stage = Path(tmp)
        for arm, entry in frozen["chosen"].items():
            path = Path(summary["results"][arm]["nav_file"])
            archive_nav = (evidence / path).resolve()
            if not archive_nav.is_relative_to(evidence):
                raise ValueError(f"published NAV escapes evidence directory: {path}")
            fills_path = stage / "feedback-orders.csv" if arm == "feedback" else None
            metrics = market.evaluate(entry["formula"], *config["periods"]["test"],
                                      nav_path=stage / path, fills_path=fills_path)
            _compare_metrics(metrics, summary["results"][arm]["test"], arm)
            days = _compare_nav(stage / path, archive_nav)
            verification["arms"][arm] = {"trading_days": days, "test": metrics}
            if fills_path is not None:
                dump(stage / "trade-case.json", _trade_excerpt(fills_path))
        dump(stage / "verification.json", verification)
        output.mkdir(parents=True, exist_ok=True)
        # Commit the verification record last. Refuse symbolic links into any other directory.
        files = [p for p in stage.rglob("*") if p.is_file()]
        files.sort(key=lambda p: p.name == "verification.json")
        targets = [(p, output / p.relative_to(stage)) for p in files]
        if any(not path.resolve().is_relative_to(output) for _, path in targets):
            raise ValueError("replay paths must remain within the output directory")
        for p, path in targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            p.replace(path)
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=os.getenv("QLIB_DATA_DIR"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.data:
        parser.error("Pass --data or set QLIB_DATA_DIR")
    try:
        manifest = read(args.evidence / "manifest.json")
        seed = str(manifest.get("hash_seed", "random"))
        if seed.isdigit() and 0 <= int(seed) <= 4294967295 and os.getenv("PYTHONHASHSEED") != seed:
            os.execve(sys.executable, [sys.executable, "-m", "factorlab.replay", *sys.argv[1:]],
                      {**os.environ, "PYTHONHASHSEED": seed})
        result = replay(args.evidence, args.data, args.output)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"factorlab replay: {exc}\n")
    print(f"Verified {len(result['arms'])} portfolios. Evidence: {args.output / 'verification.json'}")


if __name__ == "__main__":
    main()
