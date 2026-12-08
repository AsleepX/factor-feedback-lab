"""Pre-registered experiment settings and tamper-evident stage receipts."""

from datetime import date
import hashlib
import math
from importlib.metadata import version
from pathlib import Path

from factorlab.experiment import digest, dump, read


ARMS = ("Seed_Rev5", "Random_AST", "Linear_AutoResearch", "Evo_NoMeta", "Evo_SelfImproving")
SPLITS = ("development", "validation", "test")


def validate(config):
    if set(config["periods"]) != set(SPLITS):
        raise ValueError("expected development, validation and test periods")
    ends = []
    for split in SPLITS:
        start, end = (date.fromisoformat(value) for value in config["periods"][split])
        if start >= end or (ends and start <= ends[-1]):
            raise ValueError("periods must be ordered, non-overlapping date intervals")
        ends.append(end)
    fields = config["allowed_fields"]
    if fields not in (["open", "high", "low", "close", "volume"],
                      ["open", "high", "low", "close", "volume", "vwap"]):
        raise ValueError("expected audited OHLCV fields, optionally with VWAP")
    arms = config["arms"]
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError("unknown or duplicate ablation group")
    research = config["research"]
    for key in ("generations", "slots", "pool_size", "meta_interval"):
        if type(research[key]) is not int or research[key] < 1:
            raise ValueError(f"expected positive integer for {key}")
    if not 0 < research["correlation_limit"] <= 1 or not 1 <= research["pool_size"] <= 5:
        raise ValueError("invalid orthogonal pool settings")
    if research["selection_metric"] != "information_ratio":
        raise ValueError("unsupported selection metric")
    margin = research.get("rollback_yield_margin", 0.0)
    if type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0:
        raise ValueError("rollback yield margin must be finite and nonnegative")
    t = config["trading"]
    horizon = t.get("drawdown_horizon_sessions", 20)
    multiple = t.get("drawdown_vol_multiple", 2.)
    floor, ceiling = t.get("drawdown_limit_floor", .05), t.get("drawdown_limit_ceiling", .20)
    if (type(horizon) is not int or horizon <= 0 or type(multiple) not in (float, int)
            or not math.isfinite(multiple) or multiple <= 0
            or any(type(v) not in (float, int) for v in (floor, ceiling)) or not 0 < floor <= ceiling <= 1):
        raise ValueError("invalid drawdown risk parameters")
    if not (0 < t["max_position_weight"] <= 1 and 0 < t["max_turnover"] <= 2
            and t["initial_cash"] > 0 and 1 <= t["target_names"] <= t["shortlist_size"]
            and t["max_orders"] > 0):
        raise ValueError("invalid trading limits")
    return config


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock_record(path, data):
    """Write once, or verify the identical input before resuming a stage."""
    if path.exists():
        if read(path) != data:
            raise ValueError(f"{path.name} differs from the recorded experiment")
    else:
        dump(path, data)


def seal(data):
    return {"sha256": digest(data), "data": data}


def unseal(path):
    record = read(path)
    if seal(record["data"]) != record:
        raise ValueError(f"{path.name} digest mismatch")
    return record["data"]


def manifest(config, identity, macro_hash=None):
    validate(config)
    root = Path(__file__).parent
    sources = [*root.glob("*.py"), *(root.parent / s for s in (
        "market.py", "cli.py", "order_execution.py", "experiment.py", "provider.py",
        "autoresearch_provider.py"))]
    return seal({
        "config": config, "provider": identity,
        "runtime": {p: version(p) for p in ("pyqlib", "numpy", "pandas", "scipy")},
        "macro_sha256": macro_hash,
        "source_sha256": {str(p.relative_to(root.parent)): sha256_file(p) for p in sorted(sources)},
    })


def verify_data(config, market):
    """Full byte-level input check for offline audit or after the research freeze."""
    from factorlab.cli import data_fingerprint

    fingerprint = data_fingerprint(market.data_dir, config["market"])
    index_file = market.data_dir / "features" / "sh000300" / "close.day.bin"
    index_hash = sha256_file(index_file) if index_file.exists() else None
    for value, key in [(fingerprint, "market_fingerprint"), (index_hash, "index_close_sha256")]:
        if key in config and config[key] != value:
            raise ValueError(f"local data do not match the registered {key}")
    return {"market_fingerprint": fingerprint, "index_close_sha256": index_hash}


def verify_freeze(out):
    """Open the test gate only after the research inputs, archive and policy checks."""
    frozen = unseal(out / "frozen_v3.json")
    recorded = unseal(out / "manifest.json")
    if frozen["manifest_sha256"] != digest(recorded):
        raise ValueError("freeze belongs to a different manifest")
    if frozen["archive_digest"] != digest(read(out / "archive.json")):
        raise ValueError("archive differs from freeze")
    if "validation_digest" in frozen and digest(read(out / "validation.json")) != frozen["validation_digest"]:
        raise ValueError("validation results differ from freeze")
    policies = {p.name: read(p) for p in sorted((out / "policies").glob("*.json"))}
    if frozen["policies_digest"] != digest(policies):
        raise ValueError("policies differ from freeze")
    return frozen
