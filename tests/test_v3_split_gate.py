"""Observe every data request through the normal research and test entry points."""
from contextlib import redirect_stderr
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from factorlab.experiment import digest, dump, read
from factorlab.v3.cli import main as run_cli
from factorlab.v3.config import manifest, seal, unseal
from factorlab.v3.dsl import evaluate_frame
from factorlab.v3.journal import Journal
from factorlab.v3.provider import create_provider
from factorlab.v3.replay import inventory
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

    def input_digest(self, start, end):
        return digest({"seed": 93, "fields": self.allowed_fields,
                       "dates": self.dates(start, end).strftime("%Y-%m-%d").tolist()})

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

    def test_project_mismatch_stops_before_provider_or_market_initialization(self):
        project, other = "a" * 64, "b" * 64
        cfg = read(Path(__file__).resolve().parents[1] / "configs/v3_demo.json")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PYTHONHASHSEED="0"):
            root = Path(tmp)
            source, existing = root / "source", root / "existing"
            for old, new in [(None, project), (project, other), (project, None)]:
                original = manifest(cfg, {}, project_sha256=old)
                for dest in [source, existing]:
                    dump(dest / "manifest.json", original)
                override = ["--project-sha256", new] if new is not None else []
                cases = [["trade", "--frozen-from", str(source), "--output", str(root / "trade")],
                         ["research", "--output", str(existing)]]
                for args in cases:
                    stderr = io.StringIO()
                    with self.subTest(old=old, new=new, command=args[0]), redirect_stderr(stderr), \
                         patch("factorlab.v3.cli.create_provider") as make, patch("factorlab.v3.cli.MarketV3") as market, \
                         self.assertRaises(SystemExit) as error:
                        run_cli([*args, "--data", tmp, *override])
                    self.assertEqual(error.exception.code, 1)
                    self.assertIn("project_sha256 differs", stderr.getvalue())
                    make.assert_not_called()
                    market.assert_not_called()

    def test_project_bound_research_trade_and_zero_model_replay(self):
        from test_v3_end_to_end_demo import fixture

        project = "a9" * 32
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PYTHONHASHSEED="0"):
            root = Path(tmp)
            research_dir, trade, replay = root / "research", root / "trade", root / "replay"
            data = root / "data"
            dates = fixture(data)
            cfg = read(Path(__file__).resolve().parents[1] / "configs/v3_demo.json")
            for key in ("market_fingerprint", "index_close_sha256"):
                cfg.pop(key, None)
            for name, (lo, hi) in zip(cfg["periods"], [(100, 135), (150, 178), (300, 346)]):
                cfg["periods"][name] = list(dates[[lo, hi]].strftime("%Y-%m-%d"))
            cfg["portfolio"].update(topk=5, n_drop=2)
            config = root / "config.json"
            dump(config, cfg)
            shared = ["--provider", "demo", "--data", str(data), "--project-sha256", project]
            run_cli(["research", "--config", str(config), "--output", str(research_dir), *shared])
            run_cli(["trade", "--frozen-from", str(research_dir), "--output", str(trade), *shared])
            with patch("factorlab.v3.cli.create_provider", side_effect=AssertionError("model access on replay")):
                run_cli(["replay", "--evidence", str(trade), "--output", str(replay), "--data", str(data)])
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit):
                    run_cli(["replay", "--evidence", str(trade), "--output", str(root / "mismatch"),
                             "--data", str(data), "--project-sha256", "b" * 64])
                self.assertIn("differs from the replay evidence", stderr.getvalue())
            for archive in (research_dir, trade, trade / "source-freeze", replay, replay / "source-freeze"):
                self.assertEqual(unseal(archive / "manifest.json")["project_sha256"], project)
            self.assertEqual(unseal(research_dir / "frozen_v3.json")["manifest_sha256"],
                             read(research_dir / "manifest.json")["sha256"])
            proof = read(replay / "verification.json")
            stages = unseal(research_dir / "frozen_v3.json")["stage_input_sha256"]
            self.assertEqual(set(stages), {"development", "validation"})
            for stage, expected in stages.items():
                filename = f"{stage}-input.json"
                self.assertEqual(read(research_dir / filename), expected)
                for bundle in (trade, replay):
                    self.assertEqual((bundle / "source-freeze" / filename).read_bytes(),
                                     (research_dir / filename).read_bytes())
            self.assertTrue(proof["matched"])
            self.assertEqual(proof["model_calls"], 0)

            # Even a newly sealed outer receipt must not mix projects inside a replay bundle.
            nested = trade / "source-freeze/manifest.json"
            replaced = {**unseal(nested), "project_sha256": "b" * 64}
            dump(nested, seal(replaced))
            files = inventory(trade)
            del files["artifacts.json"]
            dump(trade / "artifacts.json", seal(files))
            stderr = io.StringIO()
            with patch("factorlab.v3.cli.MarketV3") as market, redirect_stderr(stderr), self.assertRaises(SystemExit):
                run_cli(["replay", "--evidence", str(trade), "--output", str(root / "mixed"), "--data", str(data)])
            market.assert_not_called()
            self.assertIn("differs from the frozen research manifest", stderr.getvalue())
