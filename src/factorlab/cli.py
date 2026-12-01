"""Command line entry point for search, frozen testing and end-to-end runs."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import os
import sys
from pathlib import Path

from .experiment import digest, dump, finish, read, search, validate
from .market import Market
from .provider import create_provider


def data_fingerprint(root, universe):
    names = root / "instruments" / f"{universe}.txt"
    stocks = {row.split()[0].lower() for row in names.read_text().splitlines() if row.strip()}
    files = [root / "calendars" / "day.txt", names]
    for stock in sorted(stocks):
        files.extend(sorted((root / "features" / stock).glob("*.day.bin")))
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(root)).encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def run(args):
    cfg = read(Path(args.config))
    validate(cfg)
    if not args.data:
        raise ValueError("Pass --data /path/to/cn_data or set QLIB_DATA_DIR")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    provider_factory = lambda: create_provider(args.provider, args.model)
    with (out / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is writing this experiment") from exc
        market = Market(args.data, cfg["market"], **cfg["portfolio"])
        source = Path(__file__).parent
        logic = {f: hashlib.sha256((source / f).read_bytes()).hexdigest()
                 for f in ("experiment.py", "formula.py", "market.py", "provider.py")}
        manifest = {
            "config": cfg, "provider": provider_factory().metadata,
            "data_fingerprint": data_fingerprint(market.data_dir, cfg["market"]),
            "code_sha256": logic,
            "runtime": {p: importlib.metadata.version(p) for p in ("pyqlib", "pandas", "numpy")},
            "python": sys.version.split()[0], "hash_seed": os.getenv("PYTHONHASHSEED", "random"),
        }
        manifest["run_id"] = digest(manifest)
        manifest_path = out / "manifest.json"
        if manifest_path.exists() and read(manifest_path) != manifest:
            raise ValueError("Config, code, provider, or data differs from saved run; choose a fresh directory")
        dump(manifest_path, manifest)
        frozen_path = out / "frozen.json"
        if not frozen_path.exists() and args.command == "test":
            raise ValueError("Run search first to freeze candidates before testing")
        freeze = read(frozen_path) if frozen_path.exists() else search(out, cfg, market, provider_factory)
        if args.command in {"test", "run"}:
            finish(out, cfg, market, freeze)
            print(f"Report: {out / 'README.md'}")
        else:
            print(f"Frozen candidates: {frozen_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["search", "test", "run"])
    parser.add_argument("--data", default=os.getenv("QLIB_DATA_DIR"), help="Qlib daily data directory")
    parser.add_argument("--config", default="configs/course.json")
    parser.add_argument("--provider", choices=["codex", "openai", "demo"], required=True)
    parser.add_argument("--model")
    parser.add_argument("--output", required=True)
    try:
        run(parser.parse_args())
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"factorlab: {exc}\n")


if __name__ == "__main__":
    main()
