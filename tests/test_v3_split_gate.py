"""Observe every data request through the normal research and test entry points."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.experiment import dump, read
from factorlab.v3.config import manifest
from factorlab.v3.dsl import evaluate_frame
from factorlab.v3.journal import Journal
from factorlab.v3.provider import create_provider
from factorlab.v3.research import research, test_selections as run_test


class SpyMarket:
    def __init__(self, cfg, out):
        self.periods, self.out = cfg["periods"], out
        self.allowed_fields = cfg["allowed_fields"]
        self.opened = []

    def dates(self, start, end):
        for split, dates in self.periods.items():
            if list((start, end)) == dates:
                break
        else:
            raise AssertionError("requested unregistered interval")
        if split == "test" and not (self.out / "frozen_v3.json").is_file():
            raise AssertionError("test read before freeze")
        if split == "development" and "validation" in self.opened and not (self.out / "archive.json").exists():
            raise AssertionError("agents accessed validation")
        self.opened.append(split)
        return pd.bdate_range(start, end)

    def benchmarks(self, start, end):
        dates = self.dates(start, end)
        ret = pd.Series(0.0001 * np.cos(np.arange(len(dates))), index=dates)
        return ret, ret.copy()

    def load_panel(self, start, end):
        dates = self.dates(start, end)
        idx = pd.bdate_range(end=dates[-1], periods=70 + len(dates))
        rng = np.random.default_rng(93)
        close = pd.DataFrame(np.exp(rng.normal(0, .01, (len(idx), 15)).cumsum(axis=0)), index=idx)
        frame = {f: (close * (1 + .01 * j)) for j, f in enumerate(self.allowed_fields)}
        return frame, close.notna(), close.iloc[:, 0]

    def compute_scores(self, tree, start, end):
        data, members, _ = self.load_panel(start, end)
        return evaluate_frame(tree, data, members).loc[start:end]

    def backtest_scores(self, scores, start, end):
        returns = self.benchmarks(start, end)[0]
        net = returns + .001 * np.sin(np.arange(len(returns)) + .2)
        return pd.DataFrame(dict(net_return=net, gross_return=net, nav=(1+net).cumprod(),
                                 turnover=.1, cost=0., exposure=.95))


class SplitGateTests(unittest.TestCase):
    def test_research_freezes_before_first_test_read(self):
        cfg = read(Path(__file__).resolve().parents[1] / "configs/v3_demo.json")
        cfg["arms"] = ["Seed_Rev5", "Evo_SelfImproving"]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            provider = create_provider("demo")
            journal = Journal(out, provider)
            market = SpyMarket(cfg, out)
            dump(out / "manifest.json", manifest(cfg, provider.metadata))
            with self.assertRaises(FileNotFoundError):
                run_test(out, out, market, cfg)
            self.assertEqual(market.opened, [])
            research(out, market, cfg, journal)
            self.assertNotIn("test", market.opened)
            self.assertIn("validation", market.opened)
            run_test(out, out, market, cfg)
            self.assertIn("test", market.opened)
            market.opened.clear()
            changed = read(out / "frozen_v3.json")
            changed["data"]["trees"].clear()
            dump(out / "frozen_v3.json", changed)
            with self.assertRaisesRegex(ValueError, "digest"):
                run_test(out, out, market, cfg)
            self.assertEqual(market.opened, [])
