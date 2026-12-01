import tempfile
import unittest
from pathlib import Path

from factorlab.experiment import finish, get_batch, read, search, validate, visible_history, dump
from factorlab.provider import create_provider


class MarketSpy:
    def __init__(self):
        self.calls = []

    def evaluate(self, formula, start, end, **kwargs):
        self.calls.append((start, end))
        score = (formula["window"] - formula.get("smooth", 1)) / 100
        return dict(sharpe=score, annual_return=score, turnover=0.12, max_drawdown=-0.1, rank_ic=score)


class ExperimentTests(unittest.TestCase):
    def test_no_correct_mapping_survives_shuffling(self):
        rows = [dict(round=1, slot=i, status="ok", formula={"window": i},
                     metrics={"sharpe": float(i)}) for i in (2, 3, 5)]
        history = visible_history(rows, "shuffled", 41)
        self.assertCountEqual([x["metrics"]["sharpe"] for x in history], [2, 3, 5])
        self.assertTrue(all(x["metrics"]["sharpe"] != x["formula"]["window"] for x in history))
        self.assertTrue(all("metrics" not in x for x in visible_history(rows, "blind", 41)))
        self.assertNotIn("metrics", visible_history(rows[:1], "shuffled", 41)[0])

    def test_equal_slots_and_frozen_holdout(self):
        config = read(Path(__file__).parents[1] / "configs/course.json")
        config["rounds"] = 2
        market = MarketSpy()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            dump(out / "manifest.json", {"run_id": "example"})
            freeze = search(out, config, market, lambda: create_provider("demo"))
            self.assertCountEqual(freeze["chosen"], config["arms"] + ["seed", "smooth5"])
            rows = read(out / "trials.json")
            for arm in config["arms"]:
                self.assertEqual(sum(r["arm"] == arm for r in rows), 6)
            self.assertNotIn(tuple(config["periods"]["test"]), market.calls)
            freeze["trials_sha256"] = "corrupted"
            with self.assertRaises(ValueError):
                finish(out, config, market, freeze)
            self.assertNotIn(tuple(config["periods"]["test"]), market.calls)

    def test_overlap_rejected(self):
        config = read(Path(__file__).parents[1] / "configs/course.json")
        config["periods"]["validation"][1] = config["periods"]["test"][0]
        with self.assertRaises(ValueError):
            validate(config)


if __name__ == "__main__":
    unittest.main()
