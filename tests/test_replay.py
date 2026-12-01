import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from factorlab.experiment import digest, dump, read
from factorlab.formula import seed_formula, smooth_seed
from factorlab.replay import NAV_COLUMNS, _trade_excerpt, _verify_archive, replay


METRICS = {"rank_ic": 0.1, "turnover": 0.2, "annual_return": 0.1, "sharpe": 1.0, "max_drawdown": -0.1}


class StubMarket:
    def __init__(self, data, market, **portfolio):
        self.data_dir = data

    def evaluate(self, formula, start, end, *, nav_path, fills_path):
        frame = pd.DataFrame([
            ("2020-01-02", 0, 0, 0, 0, 1, None),
            ("2020-01-03", 0, 0.0004, 0.2, -0.0004, 0.9996, 0.125),
        ], columns=NAV_COLUMNS)
        nav_path.parent.mkdir(exist_ok=True, parents=True)
        frame.to_csv(nav_path, index=False)
        if fills_path:
            rows = [
                ("2020-01-02", "2020-01-03", "stock-A", "buy", 10, 15.21),
                ("2020-01-03", "2020-01-06", "stock-A", "sell", 10, 6.63),
                ("2020-01-03", "2020-01-06", "unfilled", "buy", 0, 0.0),
                ("2020-01-03", "2020-01-06", "stock-B", "buy", 20, 12.85),
            ]
            pd.DataFrame(rows, columns=[
                "signal_date", "execution_date", "instrument", "side", "filled_amount", "fee",
            ]).to_csv(fills_path, index=False)
        return METRICS.copy()


def make_evidence(folder):
    config = {
        "market": "csi300", "portfolio": {}, "arms": ["feedback"], "rounds": 2, "batch_size": 3,
        "periods": {"development": ["2017-01-01", "2017-12-31"],
                    "validation": ["2018-01-01", "2018-12-31"], "test": ["2020-01-01", "2020-12-31"]},
    }
    manifest = {"config": config, "data_fingerprint": "expected"}
    manifest["run_id"] = digest(manifest)
    dump(folder / "manifest.json", manifest)
    candidates = [{"round": rnd, "slot": slot, "arm": "feedback", "formula": seed_formula(),
                   "status": "ok", "validation": METRICS}
                  for rnd in (1, 2) for slot in (1, 2, 3)]
    dump(folder / "trials.json", candidates)
    chosen = {arm: {"formula": fn(), "validation": METRICS}
              for arm, fn in (("feedback", seed_formula), ("seed", seed_formula), ("smooth5", smooth_seed))}
    freeze = {"run_id": manifest["run_id"], "trials_sha256": digest(candidates), "chosen": chosen, "usage": {}}
    dump(folder / "frozen.json", freeze)
    results = {a: {**entry, "test": METRICS, "nav_file": f"nav/{a}.csv"} for a, entry in chosen.items()}
    dump(folder / "summary.json", {**manifest, "usage": {}, "freeze_sha256": digest(freeze), "results": results})
    market = StubMarket(folder, "csi300")
    for result in results.values():
        market.evaluate(result["formula"], *config["periods"]["test"],
                        nav_path=folder / result["nav_file"], fills_path=None)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.archive = self.root / "archive"
        self.out = self.root / "out"
        make_evidence(self.archive)

    @patch("factorlab.replay.Market", StubMarket)
    @patch("factorlab.replay.data_fingerprint", return_value="expected")
    def test_replay_checks_daily_rows_and_preserves_archive(self, _fingerprint):
        before = {p: p.read_bytes() for p in self.archive.rglob("*") if p.is_file()}
        verification = replay(self.archive, self.root / "data", self.out)
        self.assertEqual(verification["arms"]["feedback"]["trading_days"], 2)
        excerpt = read(self.out / "trade-case.json")
        self.assertEqual([row["side"] for row in excerpt["fills"]], ["sell", "buy"])
        self.assertEqual(excerpt["execution_date"], "2020-01-06")
        self.assertEqual(excerpt["total_fee_cny"], 19.48)
        self.assertNotIn("stock-A", str(excerpt))
        for p, original in before.items():
            self.assertEqual(p.read_bytes(), original)
        self.assertEqual(replay(self.archive, self.root / "data", self.out), verification)

    @patch("factorlab.replay.Market", StubMarket)
    @patch("factorlab.replay.data_fingerprint", return_value="expected")
    def test_altered_daily_cost_fails_even_when_summary_matches(self, _fingerprint):
        source = self.archive / "nav/seed.csv"
        frame = pd.read_csv(source)
        frame.loc[1, "cost"] = 0.123
        frame.to_csv(source, index=False)
        with self.assertRaisesRegex(ValueError, "column cost"):
            replay(self.archive, self.root / "data", self.out)
        self.assertFalse((self.out / "verification.json").exists())

    @patch("factorlab.replay.Market", StubMarket)
    @patch("factorlab.replay.data_fingerprint", return_value="different")
    def test_wrong_dataset_is_rejected(self, _fingerprint):
        with self.assertRaisesRegex(ValueError, "data fingerprint"):
            replay(self.archive, self.root / "changed", self.out)
        self.assertFalse(self.out.exists())

    def test_rejects_modified_ledger(self):
        dump(self.archive / "trials.json", [])
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            _verify_archive(self.archive)

    def test_forged_winner_fails_with_recomputed_freeze_hash(self):
        freeze_path = self.archive / "frozen.json"
        freeze = read(freeze_path)
        freeze["chosen"]["feedback"]["formula"] = smooth_seed()
        dump(freeze_path, freeze)
        summary_path = self.archive / "summary.json"
        summary = read(summary_path)
        summary["freeze_sha256"] = digest(freeze)
        summary["results"]["feedback"]["formula"] = smooth_seed()
        dump(summary_path, summary)
        with self.assertRaisesRegex(ValueError, "validation winner"):
            _verify_archive(self.archive)

    def test_evidence_is_not_a_replay_target(self):
        with self.assertRaisesRegex(ValueError, "separate directories"):
            replay(self.archive, self.root / "data", self.archive / "new")


if __name__ == "__main__":
    unittest.main()
