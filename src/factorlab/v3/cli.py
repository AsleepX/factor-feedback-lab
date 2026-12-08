"""Run pre-registered research, trading, cost stress tests or a zero-model replay."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import sys

from factorlab.experiment import dump, read
from .config import (lock_record, manifest, seal, sha256_file, unseal, validate, validate_project_sha256,
                     verify_data, verify_freeze)
from .journal import Journal
from .market_v3 import MarketV3
from .provider import create_provider
from .replay import inventory, verify_replay
from .research import research, test_selections
from .factor_pool import combine_scores


def _copy_freeze(source, destination, source_manifest):
    """Standalone trading evidence retains the exact inputs of the parent study's freeze."""
    frozen = verify_freeze(source)
    lock_record(destination / "manifest.json", seal(source_manifest))
    for rel in ["frozen_v3.json", "archive.json", "validation.json",
                *(f"{stage}-input.json" for stage in frozen.get("stage_input_sha256", {})),
                *(str(p.relative_to(source)) for p in sorted((source / "policies").glob("*.json")))]:
        lock_record(destination / rel, read(source / rel))
    verify_freeze(destination)


def estimates(cfg):
    """Successful logical calls before transport retries and schema repairs."""
    r = cfg["research"]
    n = r["generations"] * r["slots"]
    evos = sum(a.startswith("Evo_") for a in cfg["arms"])
    linear = int("Linear_AutoResearch" in cfg["arms"]) * n
    meta = int("Evo_SelfImproving" in cfg["arms"] and r["enable_meta_evolution"])
    meta *= (r["generations"] - 1) // r["meta_interval"]
    from datetime import date
    a, b = map(date.fromisoformat, cfg["periods"]["test"])
    months = (b.year-a.year)*12+b.month-a.month+1 if cfg["trading"]["run_team"] else 0
    return {"candidate_slots": {arm: 1 if arm == "Seed_Rev5" else 3+n for arm in cfg["arms"]},
            "monthly_decision_dates_expected": months,
            "trading_calls_range_before_retries": [months*9, months*11],
            "research_calls_range_before_retries": [linear+meta+evos*n*5, linear+meta+evos*n*7]}


def _execute(args, out, evidence):
    source = args.frozen_from
    project_hash = args.project_sha256
    if evidence:
        expected_files = unseal(evidence / "artifacts.json")
        actual_files = inventory(evidence)
        actual_files.pop("artifacts.json", None)
        if actual_files != expected_files:
            raise ValueError("archived artifacts differ from their sealed receipt")
        plan = unseal(evidence / "run.json")
        command = plan["command"]
        recorded = unseal(evidence / "manifest.json")
        if project_hash is not None and project_hash != recorded.get("project_sha256"):
            raise ValueError("project_sha256 differs from the replay evidence")
        project_hash = recorded.get("project_sha256")
        cfg, identity, provider = recorded["config"], recorded["provider"], None
        source = evidence / "source-freeze" if plan["external_freeze"] else None
    else:
        command = args.command
        if source and command not in {"trade", "stress"}:
            raise ValueError("--frozen-from is available for trade or stress")
    source_manifest = unseal(source / "manifest.json") if source else None
    if source:
        source_hash = (validate_project_sha256(source_manifest["project_sha256"])
                       if "project_sha256" in source_manifest else None)
        if source_hash != project_hash:
            raise ValueError("project_sha256 differs from the frozen research manifest")
    saved_manifest = out / "manifest.json"
    if saved_manifest.is_file() and unseal(saved_manifest).get("project_sha256") != project_hash:
        raise ValueError("project_sha256 differs from the existing study manifest")
    if not evidence:
        cfg = source_manifest["config"] if source else read(args.config)
        validate(cfg)
        provider = create_provider(args.provider, args.model, args.reasoning_effort)
        identity = provider.metadata
        plan = {"command": command, "external_freeze": source is not None, "budget": estimates(cfg)}
    macro = args.macro or (Path(cfg["macro_csv_path"]) if cfg.get("macro_csv_path") else None)
    if evidence and (evidence / "macro.csv").is_file():
        macro = evidence / "macro.csv"
    macro_hash = sha256_file(macro) if macro else None
    provenance = manifest(cfg, identity, macro_hash, project_sha256=project_hash)
    if evidence and provenance != read(evidence / "manifest.json"):
        raise ValueError("recorded configuration, source code, runtime or macro file differs")
    lock_record(out / "manifest.json", provenance)
    lock_record(out / "run.json", seal(plan))
    if macro and macro.resolve() != (out / "macro.csv").resolve():
        shutil.copyfile(macro, out / "macro.csv")
    market = MarketV3(args.data, cfg["market"], allowed_fields=cfg["allowed_fields"], **cfg["portfolio"])
    if command == "audit-data":
        periods = {name: market.audit_split_coverage(*bounds) for name, bounds in cfg["periods"].items()}
        dump(out / "data-audit.json", {**verify_data(cfg, market), "periods": periods})
        return
    journal = Journal(out, provider, evidence)
    if source:
        if source.resolve().is_relative_to(out.resolve()) and not evidence:
            raise ValueError("supply a separate completed source research archive")
        frozen_out = out / "source-freeze"
        _copy_freeze(source, frozen_out, source_manifest)
    else:
        frozen_out = out
        research(out, market, cfg, journal)
    frozen = verify_freeze(frozen_out)
    if command != "research":
        periods = {name: market.audit_split_coverage(*bounds) for name, bounds in cfg["periods"].items()}
        dump(out / "data-audit.json", {**verify_data(cfg, market), "periods": periods})
        if not source:
            test_selections(frozen_out, out, market, cfg)
        accounts = None
        if command in {"trade", "run", "stress"} and cfg["trading"]["run_team"]:
            from .agent_team import run_trading
            sel = frozen["selections"][cfg["trading"]["signal_selection"]]
            bounds = cfg["periods"]["test"]
            # Include known pre-split rankings in the first decision's trailing evidence.
            first_pos = market.calendar.get_indexer([bounds[0]])[0]
            start = market.calendar[max(0, first_pos - 60)].date().isoformat()
            scores = combine_scores(sel, {key: market.compute_scores(frozen["trees"][key], start, bounds[1])
                                          for key in sel["ids"]})
            trading_cfg = {**cfg, "macro_csv_path": out / "macro.csv" if macro else None}
            accounts = run_trading(out, market, scores, trading_cfg, journal)
            dump(out / "accounts.json", accounts)
        if command in {"run", "stress", "evaluate", "trade"}:
            from .stress_test import run_stress
            run_stress(out, market, cfg, frozen, accounts)
    usage = journal.finish()
    dump(out / "usage.json", usage)
    from .report import write_report
    write_report(out, frozen_out, market, cfg, identity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit-data", "research", "evaluate", "trade", "stress", "run", "replay"])
    parser.add_argument("--data", default=os.getenv("QLIB_DATA_DIR"), type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/v3_demo.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provider", choices=["codex", "openai", "demo"], default="demo")
    parser.add_argument("--model")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="low")
    parser.add_argument("--macro", type=Path, help="optional numeric CSV with publication dates")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--project-sha256", type=validate_project_sha256, metavar="HEX64",
                        help="lowercase SHA-256 digest of the verified project receipt")
    parser.add_argument("--frozen-from", type=Path, help="independently frozen research archive for trading")
    args = parser.parse_args(argv)
    if not args.data or (args.command == "replay") != bool(args.evidence):
        parser.error("set --data or QLIB_DATA_DIR; only replay takes --evidence")
    if os.getenv("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-m", "factorlab.v3.cli", *(sys.argv[1:] if argv is None else argv)],
                  {**os.environ, "PYTHONHASHSEED": "0"})
    out = args.output.resolve()
    evidence = args.evidence.resolve() if args.evidence else None
    if any(out.is_relative_to(p.resolve()) or p.resolve().is_relative_to(out)
           for p in (evidence, args.frozen_from) if p):
        parser.error("input evidence and output must be separate directories")
    try:
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not (out / "manifest.json").exists() and any(p.name != ".lock" for p in out.iterdir()):
                raise ValueError("choose an empty output directory")
            _execute(args, out, evidence)
            artifacts = inventory(out)
            artifacts.pop("artifacts.json", None)
            lock_record(out / "artifacts.json", seal(artifacts))
            if evidence:
                verify_replay(evidence, out)
        print(f"{args.command} completed in {out}")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"factorlab-v3: {exc}\n")


if __name__ == "__main__":
    main()
