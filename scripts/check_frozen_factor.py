"""Evaluate the two archived experiment B factors on the next two complete years."""
import argparse
import os
from pathlib import Path

from factorlab.alpha_program import seed_program
from factorlab.cli import data_fingerprint
from factorlab.experiment import dump, read
from factorlab.program_research import ProgramMarket


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.getenv("QLIB_DATA_DIR"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.data or os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Set QLIB_DATA_DIR (or --data) and PYTHONHASHSEED=0 before running.")
    evidence = Path(__file__).resolve().parents[1] / "results" / "autoresearch-v2"
    manifest = read(evidence / "manifest.json")
    config = manifest["config"]
    frozen = read(evidence / "frozen-program.json")
    market = ProgramMarket(args.data, config["market"], **config["portfolio"])
    fingerprint = data_fingerprint(market.data_dir, market.market)
    if fingerprint != manifest["data_fingerprint"]:
        raise ValueError("The data do not match the original experiment.")
    report = {"data_fingerprint": fingerprint, "frozen_version": frozen["winner"],
              "versions_digest": frozen["versions_digest"], "windows": {}}
    for year in (2015, 2016):
        start, end = f"{year}-01-01", f"{year}-12-31"
        days = market.calendar[(market.calendar >= start) & (market.calendar <= end)]
        window = {"first_day": str(days[0].date()), "last_day": str(days[-1].date()),
                  "days": len(days), "metrics": {}}
        for name, program in (("winner", frozen["program"]), ("seed", seed_program())):
            nav = args.output / f"{year}-{name}.csv"
            window["metrics"][name] = market.evaluate(program, start, end, nav_path=nav)
        report["windows"][str(year)] = window
    dump(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
