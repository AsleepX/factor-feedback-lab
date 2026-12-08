import unittest
from unittest.mock import Mock, patch

import pandas as pd

from factorlab.v3.dsl import FIELDS, ast_stats, canonical_expr
from factorlab.v3.evaluation import SplitEvaluator


class FitnessTests(unittest.TestCase):
    def test_only_active_elites_contribute_to_penalty_and_deep_nodes_are_penalized(self):
        evaluator = SplitEvaluator.__new__(SplitEvaluator)
        evaluator.bounds = ("2016-01-04", "2016-01-08")
        evaluator.market = Mock(allowed_fields=FIELDS)
        evaluator.index_ret = None
        evaluator.pair_correlations = {}
        leaf = {"field": "close"}
        tree = leaf
        for _ in range(3):
            tree = {"op": "add", "left": tree, "right": tree}
        self.assertEqual(ast_stats(tree)["node_count"], 15)
        a, b = {"field": "open"}, {"field": "high"}
        scores = pd.DataFrame([[1., 2., 3., 4.], [1., 2., 3., 4.]])
        values = {canonical_expr(tree): scores, canonical_expr(a): -scores,
                  canonical_expr(b): pd.DataFrame([[1., 3., 2., 4.]] * 2)}
        def factor(t):
            ev = Mock(scores=values[canonical_expr(t)])
            ev.metrics.return_value = {"information_ratio": .2, "rank_icir_ann": .4}
            return ev
        evaluator.factor = factor
        peers = [{"id": "previous", "tree": a, "elite": False}, {"id": "active", "tree": b, "elite": True}]
        with patch("factorlab.v3.evaluation.build_tools", return_value={}) as tools:
            summary = evaluator.candidate(tree, peers)
        self.assertAlmostEqual(summary["correlations"]["previous"], -1.)
        self.assertAlmostEqual(summary["correlations"]["active"], .8)
        self.assertAlmostEqual(summary["fitness"], .2 + .5*.4 - .5*(.8-.5) - .03*3)
        self.assertEqual(list(tools.call_args.args[6]), ["active"])
        self.assertEqual(summary["bounds"], list(evaluator.bounds))
        with self.assertRaisesRegex(ValueError, "different split"):
            evaluator.candidate(tree, [dict(peers[0], bounds=["2018-01-01", "2019-01-01"])])
