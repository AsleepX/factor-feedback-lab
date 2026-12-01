import unittest
from random import Random

from factorlab.formula import compile_formula, random_formula, seed_formula, smooth_seed


class FormulaTests(unittest.TestCase):
    def test_seed_prefers_past_five_day_losers(self):
        expected = "(1 - ($close / Ref($close, 5)))"
        self.assertEqual(compile_formula(seed_formula()), expected)
        self.assertEqual(compile_formula({"kind": "reversal", "window": 5}), expected)
        self.assertEqual(compile_formula(smooth_seed()), f"Mean({expected}, 5)")

    def test_family_semantics(self):
        expressions = {
            "momentum": "(($close / Ref($close, 7)) - 1)",
            "reversal": "(1 - ($close / Ref($close, 7)))",
            "low_volatility": "(0 - Std($close / Ref($close, 1) - 1, 7))",
            "volume_surge": "($volume / (Mean($volume, 7) + 1e-12) - 1)",
        }
        for kind, expected in expressions.items():
            with self.subTest(kind=kind):
                self.assertEqual(compile_formula({"kind": kind, "window": 7}), expected)

    def test_delay_is_applied_to_final_smoothed_signal(self):
        base = compile_formula(seed_formula())
        delayed = {**seed_formula(), "smooth": 3, "lag": 2}
        self.assertEqual(compile_formula(delayed), f"Ref(Mean({base}, 3), 2)")

    def test_invalid_or_forward_looking_formulas_are_rejected(self):
        invalid = [
            None, "Ref($close, -1)", {}, {"kind": "momentum"},
            {**seed_formula(), "kind": "Ref($close,-1)"},
            {**seed_formula(), "kind": ["reversal"]},
            {**seed_formula(), "window": False},
            {**seed_formula(), "window": "5"},
            {**seed_formula(), "window": 0},
            {**seed_formula(), "window": 61},
            {**seed_formula(), "smooth": 21},
            {**seed_formula(), "smooth": 1.5},
            {**seed_formula(), "lag": -1},
            {**seed_formula(), "lag": 11},
            {**seed_formula(), "expression": "Ref($close,-1)"},
        ]
        for formula in invalid:
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                compile_formula(formula)

    def test_random_proposals_are_reproducible_and_executable(self):
        first = Random(7)
        second = Random(7)
        for _ in range(100):
            proposal = random_formula(first)
            self.assertEqual(proposal, random_formula(second))
            self.assertIsInstance(compile_formula(proposal), str)
