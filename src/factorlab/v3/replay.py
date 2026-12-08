"""Compare freshly recomputed evidence with the archived ledgers and daily curves."""
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.experiment import dump
from .config import sha256_file


def inventory(root):
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name not in {".lock", "verification.json", ".DS_Store"}}


def verify_replay(source: Path, output: Path):
    expected, actual = inventory(source), inventory(output)
    if expected.keys() != actual.keys():
        raise ValueError(f"replay file set differs: {sorted(expected.keys() ^ actual.keys())}")
    # Both receipts must match their own files. Their CSV hashes may legitimately
    # differ within the declared numeric tolerance on another supported CPU.
    from .config import unseal
    for root, files in ((source, expected), (output, actual)):
        if "artifacts.json" in files:
            receipt = unseal(root / "artifacts.json")
            if receipt != {p: v for p, v in files.items() if p != "artifacts.json"}:
                raise ValueError(f"{root.name} artifact receipt mismatch")
    for name, checksum in expected.items():
        if name == "artifacts.json":
            continue
        if checksum == actual[name]:
            continue
        if not name.endswith(".csv"):
            raise ValueError(f"replay mismatch in {name}")
        left, right = pd.read_csv(source / name), pd.read_csv(output / name)
        if left.shape != right.shape or not left.columns.equals(right.columns):
            raise ValueError(f"ledger rows or columns differ in {name}")
        for col in left.columns:
            if pd.api.types.is_numeric_dtype(left[col]) and pd.api.types.is_numeric_dtype(right[col]):
                same = np.allclose(left[col], right[col], rtol=1e-8, atol=1e-10, equal_nan=True)
            else:
                same = left[col].equals(right[col])
            if not same:
                raise ValueError(f"replay mismatch in {name} column {col}")
    report = {"matched": True, "files": expected, "model_calls": 0,
              "journal_attempts_replayed": sum(p.startswith("journal/") for p in expected),
              "rtol": 1e-8, "atol": 1e-10}
    dump(output / "verification.json", report)
    return report
