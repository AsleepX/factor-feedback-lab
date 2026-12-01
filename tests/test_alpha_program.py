import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import qlib
from qlib.data import D

from factorlab.alpha_program import compile_program, seed_program


class AlphaProgramTests(unittest.TestCase):
    def test_composition_and_canonical_commutative_operands(self):
        rank = {"op": "rank", "arg": {"field": "volume"}, "window": 5}
        spread = {"op": "sub", "left": {"field": "high"}, "right": {"field": "low"}}
        product = {"op": "mul", "left": rank, "right": spread}
        self.assertEqual(compile_program(product), "(($high - $low) * Rank($volume, 5))")
        self.assertEqual(compile_program(product), compile_program({**product, "left": spread, "right": rank}))
        self.assertNotEqual(compile_program(spread), compile_program({**spread, "left": spread["right"], "right": spread["left"]}))

    def test_rejects_unsupported_shapes_and_future_windows(self):
        close = {"field": "close"}
        bad = [4, "Ref($close,-5)", {"field": "label"}, {"field": "close", "window": 1},
               {"op": "lag", "arg": close, "window": -1}, {"op": "lag", "arg": close, "window": 0},
               {"op": "mean", "arg": close, "window": True}, {"op": "rank", "arg": close, "window": 1},
               {"op": "std", "arg": close, "window": 61}, {"op": "mean", "arg": close},
               {"op": "neg", "arg": close, "right": close}, {"op": "mul", "left": close},
               {"op": "Ref", "arg": close, "window": 1}]
        for node in bad:
            with self.subTest(node=node), self.assertRaises(ValueError):
                compile_program(node)

    def test_depth_and_size_limits(self):
        deepest = {"field": "open"}
        for _ in range(4):
            deepest = {"op": "abs", "arg": deepest}
        compile_program(deepest)
        with self.assertRaises(ValueError):
            compile_program({"op": "neg", "arg": deepest})
        widest = {"field": "volume"}
        for _ in range(3):
            widest = {"op": "add", "left": widest, "right": widest}
        compile_program(widest)
        with self.assertRaises(ValueError):
            compile_program({"op": "abs", "arg": widest})

    def test_qlib_executes_reversal_and_protects_tiny_signed_denominators(self):
        close = {"field": "close"}
        spread = {"op": "sub", "left": close, "right": {"field": "open"}}
        ratio = {"op": "div", "left": close, "right": spread}
        expressions = [compile_program(seed_program()), compile_program(ratio)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dates = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"]
            (root / "calendars").mkdir()
            (root / "calendars" / "day.txt").write_text("\n".join(dates) + "\n")
            quotes = root / "features" / "sh600001"
            quotes.mkdir(parents=True)
            for name, values in {"close": [10, 2e-9, 12, 10, 10, 11],
                                 "open": [10, 1e-9, 13, 8, 10, 10]}.items():
                np.array([0, *values], dtype="<f4").tofile(quotes / f"{name}.day.bin")
            qlib.init(provider_uri=str(root), kernels=1, logging_level=logging.ERROR)
            frame = D.features(["SH600001"], expressions, dates[0], dates[-1])
            np.testing.assert_allclose(frame.iloc[:, 1], [0, 0, -12, 5, 0, 11])
            self.assertTrue(frame.iloc[:5, 0].isna().all())
            self.assertAlmostEqual(frame.iloc[-1, 0], -0.1)
