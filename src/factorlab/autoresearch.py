"""Run or independently replay the pre-registered autonomous factor and order study."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys
from datetime import date

from .autoresearch_provider import create_json_provider
from .cli import data_fingerprint
from .experiment import digest, dump, read
from .program_research import ProgramMarket, research, test_factor


class Journal:
    """Record exact role inputs, parsed model outputs, rejections and usage; replay without a model."""

    def __init__(self, output, provider=None, evidence=None):
        self.output = output
        self.provider = provider
        self.evidence = evidence
        self.consumed = set()

    def ask(self, key, prompt, validator):
        request = prompt
        for attempt in range(1, 4):
            name = f"{key}-{attempt}.json"
            file = self.output / "journal" / name
            source = self.evidence / "journal" / name if self.evidence else file
            if source.exists():
                record = read(source)
                if record["prompt"] != request or record["key"] != key:
                    raise ValueError(f"Model input changed for archived request {name}")
            else:
                if self.evidence:
                    raise ValueError(f"Missing recorded model call {name}")
                try:
                    answer = self.provider.ask(request)
                    parse_error = None
                except ValueError as exc:
                    answer, parse_error = None, str(exc)
                record = {"key": key, "attempt": attempt, "prompt": request, "response": answer,
                          "parse_error": parse_error, "usage": self.provider.last_usage}
            error = record["parse_error"]
            if error is None:
                try:
                    validator(record["response"])
                except ValueError as exc:
                    error = str(exc)
            if "validation_error" in record and record["validation_error"] != error:
                raise ValueError(f"Replayed validation differs for {name}")
            record["validation_error"] = error
            dump(file, record)
            self.consumed.add(name)
            if error is None:
                return record["response"]
            request = (prompt + "\nYour previous proposal failed validation: " + error +
                       "\nPrevious parsed response: " + str(record["response"]) +
                       "\nCorrect it within the same evidence and constraints.")
        raise ValueError(f"Three rejected attempts for {key}; inspect the recorded reasons")


def code_hashes(names):
    root = Path(__file__).parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def record_or_check(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Saved {path.name} differs; use a new experiment directory")
    dump(path, value)


def check_config(cfg):
    periods = [date.fromisoformat(d) for key in ("development", "validation", "test")
               for d in cfg["periods"][key]]
    if len(periods) != 6 or any(a >= b for a,b in zip(periods, periods[1:])):
        raise ValueError("Research, validation and test intervals must be ordered and disjoint")
    if type(cfg["research_versions"]) is not int or cfg["research_versions"] < 2:
        raise ValueError("At least two versions are needed for a revision")
    dates = cfg["trading"]["signal_dates"]
    if not dates or dates != sorted(set(dates)):
        raise ValueError("Use unique, chronological signal dates")
    if not (periods[4] <= date.fromisoformat(dates[0]) and
            date.fromisoformat(dates[-1]) < date.fromisoformat(cfg["trading"]["end_date"]) == periods[5]):
        raise ValueError("All trading decisions must be in the test split")


def workflow(args, out, evidence):
    if evidence:
        saved = read(evidence / "manifest.json")
        cfg, identity, backend = saved["config"], saved["provider"], None
    else:
        cfg = read(Path(args.config))
        backend = create_json_provider(args.provider, args.model)
        identity = backend.metadata
    check_config(cfg)
    market = ProgramMarket(args.data, cfg["market"], **cfg["portfolio"])
    manifest = {"config": cfg, "provider": identity, "data_fingerprint": data_fingerprint(market.data_dir, market.market),
                "runtime": {k: importlib.metadata.version(k) for k in ("pyqlib", "pandas", "numpy")},
                "hash_seed": os.environ.get("PYTHONHASHSEED"),
                "research_code": code_hashes(["alpha_program.py","program_research.py","market.py",
                                              "provider.py","autoresearch_provider.py"])}
    if evidence and manifest != saved:
        raise ValueError("Data, runtime or research code differs from the recorded run")
    record_or_check(out/"manifest.json", manifest)
    journal = Journal(out, backend, evidence)
    study = research(out, market, cfg, journal.ask, identity)
    if args.command == "research":
        print("Frozen winner:", study["freeze"]["winner"])
        return
    from .portfolio_study import run_portfolios
    from .autoresearch_report import write_report
    execution = code_hashes(["order_execution.py", "portfolio_study.py", "autoresearch.py"])
    if evidence and read(evidence/"execution-code.json") != execution:
        raise ValueError("Execution code differs from recorded study")
    record_or_check(out/"execution-code.json", execution)
    study["factor_test"] = test_factor(out, study, market)
    dump(out/"research.json", study)
    book = run_portfolios(market, study["freeze"]["program"], cfg, journal.ask)
    dump(out/"portfolios.json", book)
    dump(out/"trade-case.json", book["case"])
    if evidence:
        expected = {f.name for f in (evidence/"journal").glob("*.json")}
        if journal.consumed != expected:
            raise ValueError("Unused or missing model calls in the evidence directory")
        checks = {}
        for f in ["research.json","versions.json","frozen-program.json","portfolios.json","trade-case.json"]:
            checks[f] = digest(read(out/f))
            if checks[f] != digest(read(evidence/f)):
                raise ValueError(f"Replay mismatch in {f}")
        for path in sorted([*(out/"factor-nav").glob("*.csv"), *(out/"dev-nav").glob("*.csv")]):
            rel = path.relative_to(out)
            if path.read_bytes() != (evidence/rel).read_bytes():
                raise ValueError(f"Daily factor NAV mismatch in {rel}")
            checks[str(rel)] = hashlib.sha256(path.read_bytes()).hexdigest()
        dump(out/"verification.json", {"matched": checks, "model_calls_replayed":len(expected),
                                      "data_fingerprint":manifest["data_fingerprint"]})
    write_report(out, study, book)
    print("Report:", out/"README.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["research", "run", "replay"])
    parser.add_argument("--data", default=os.getenv("QLIB_DATA_DIR"))
    parser.add_argument("--config", default="configs/autoresearch.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provider", choices=["codex","openai"], default="codex")
    parser.add_argument("--model")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if not args.data or (args.command == "replay") != bool(args.evidence):
        parser.error("Set --data or QLIB_DATA_DIR; only replay requires --evidence")
    if os.getenv("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-m", "factorlab.autoresearch", *sys.argv[1:]],
                  {**os.environ,"PYTHONHASHSEED":"0"})
    out = args.output.resolve()
    evidence = args.evidence.resolve() if args.evidence else None
    if evidence and (out.is_relative_to(evidence) or evidence.is_relative_to(out)):
        parser.error("Write the replay to a separate directory")
    out.mkdir(parents=True, exist_ok=True)
    try:
        with (out/".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            workflow(args, out, evidence)
    except (RuntimeError, OSError, ValueError) as exc:
        parser.exit(1, f"factorlab-auto: {exc}\n")


if __name__ == "__main__":
    main()
