"""Plan, run or independently replay the four preregistered v3 studies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from factorlab.v3.cli import estimates
from factorlab.v3.config import unseal

ROOT = Path(__file__).resolve().parents[1]
STUDIES = (
    ("v3-w1-crash", "run", "v3_w1_crash.json"),
    ("v3-w2-shift", "run", "v3_w2_shift.json"),
    ("v3-w3-ablation", "evaluate", "v3_w3_main.json"),
    ("v3-w3-trading", "trade", "v3_w3_main.json"),
)


def plan():
    """The W3 execution-only study reuses the ablation freeze and pays no research calls."""
    rows = []
    for name, command, filename in STUDIES:
        cfg = json.loads((ROOT / "configs" / filename).read_text())
        budget = estimates(cfg)
        research = budget["research_calls_range_before_retries"] if command != "trade" else [0, 0]
        trading = budget["trading_calls_range_before_retries"] if command != "evaluate" else [0, 0]
        rows.append({"study": name, "command": command, "config": filename,
                     "research_calls": research, "trading_calls": trading})
    return rows


def invoke(*args):
    subprocess.run([sys.executable, "-m", "factorlab.v3.cli", *map(str, args)],
                   cwd=ROOT, env={**os.environ, "PYTHONHASHSEED": "0"}, check=True)


def verify_study(root, replay, name, command, filename, data):
    study = root / name
    config = json.loads((ROOT / "configs" / filename).read_text())
    if unseal(study / "manifest.json")["config"] != config:
        raise ValueError(f"{name}: evidence differs from its registered configuration")
    recorded = unseal(study / "run.json")
    if recorded["command"] != command or recorded["external_freeze"] != (command == "trade"):
        raise ValueError(f"{name}: recorded command or input freeze differs from its registration")
    if command == "trade":
        frozen = root / "v3-w3-ablation" / "frozen_v3.json"
        if frozen.read_bytes() != (study / "source-freeze" / "frozen_v3.json").read_bytes():
            raise ValueError("W3 accounts must use the W3 ablation freeze")
    out = replay / name
    invoke("replay", "--evidence", study, "--output", out, "--data", data)
    proof = out / "verification.json"
    record = json.loads(proof.read_text())
    if record["matched"] is not True or record["model_calls"] != 0:
        raise ValueError(f"{name}: independent zero-model replay failed")
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run", "replay"])
    p.add_argument("--output", type=Path, default=ROOT / "runs/v3-matrix", help="root containing the four studies")
    p.add_argument("--replay-output", type=Path, help="independent output root (default: sibling with -replay suffix)")
    p.add_argument("--data", type=Path, default=os.getenv("QLIB_DATA_DIR"))
    p.add_argument("--provider", choices=["demo", "codex", "openai"], default="demo")
    p.add_argument("--model")
    p.add_argument("--jobs", type=int, choices=[1, 2, 3], default=1, help="independent windows in parallel")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="high")
    args = p.parse_args()
    if args.action == "plan":
        rows = plan()
        for row in rows:
            print("{study}: {command} {config}; research {research_calls}; trading {trading_calls}".format(**row))
        totals = [sum(r["research_calls"][i] + r["trading_calls"][i] for r in rows) for i in (0, 1)]
        print(f"Total logical model calls before retries: {totals[0]}–{totals[1]}")
        return
    if args.data is None:
        p.error("supply --data or set QLIB_DATA_DIR")
    root = args.output.resolve()
    replay = args.replay_output.resolve() if args.replay_output else root.with_name(root.name + "-replay")
    if root.is_relative_to(replay) or replay.is_relative_to(root):
        p.error("evidence and independent replay roots must be separate")
    data = args.data.resolve()
    def execute(study_spec):
        name, command, filename = study_spec
        study = root / name
        if args.action == "run":
            source = (["--frozen-from", root / "v3-w3-ablation"] if command == "trade"
                      else ["--config", ROOT / "configs" / filename])
            model = ["--model", args.model] if args.model else []
            invoke(command, *source, "--data", data, "--output", study, "--provider", args.provider,
                   "--reasoning-effort", args.reasoning_effort, *model)
        proof = verify_study(root, replay, name, command, filename, data)
        if args.action == "run":
            with NamedTemporaryFile(dir=root, prefix=".proof-", delete=False) as tmp:
                tmp.write(proof.read_bytes())
            os.replace(tmp.name, study / "verification.json")
        print(f"{name}: verified", flush=True)

    def run_window(studies):
        for study in studies:
            execute(study)

    # Each subprocess owns a Qlib runtime and journal. W3 trading waits for
    # the independently verified W3 research freeze, even with three workers.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_window, (STUDIES[:1], STUDIES[1:2], STUDIES[2:])))


if __name__ == "__main__":
    main()
