import copy
import json
from pathlib import Path
import tempfile
import unittest

from factorlab.v3.diagnostics import TOOLS
from factorlab.v3.dsl import ast_stats
from factorlab.v3.evo_research import admit, evolve, _crossover_pairs, _exploration_target
from factorlab.v3.journal import Journal
from factorlab.v3.meta_evolver import MetaEvolver, quality, telemetry
from factorlab.v3.provider import create_provider


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/v3_demo.json").read_text())

    def test_cells_keep_only_best_and_crossover_requires_measured_low_correlation(self):
        archive = {}
        a = {"id": "a", "fitness": 1, "metrics": {"turnover": .08}, "stats": {"signal_family": "f"},
             "correlations": {}}
        self.assertTrue(admit(archive, a))
        self.assertFalse(admit(archive, dict(a, fitness=-2)))
        b = dict(a, id="b", metrics={"turnover": .22}, correlations={"a": -.7}, fitness=2)
        self.assertTrue(admit(archive, b))
        self.assertEqual(quality(archive), (2, 1.5))
        self.assertFalse(_crossover_pairs(archive, .45))
        b["correlations"]["a"] = .449
        self.assertEqual(_crossover_pairs(archive, .45), [(a, b)])

    def test_exploration_rotates_unfilled_cells_and_telemetry_distinguishes_losses(self):
        target = _exploration_target({}, [])
        self.assertNotEqual(target, _exploration_target({}, [{"target_cell": target}]))
        row = {"id": "one", "status": "ok", "operator": "explore", "delta_fitness": -.1,
               "stats": {"signal_family": "price_mom_rev"}, "metrics": {"information_ratio": .5, "turnover": .1}}
        self.assertEqual(telemetry([row])["most_improved"], [])
        self.assertEqual(telemetry([row])["most_degraded"][0]["id"], "one")

    def test_rollback_margin_and_parent_relative_prediction(self):
        meta = MetaEvolver("test", self.out, rollback_margin=.05)
        row = {"id": "a", "status": "ok", "operator": "explore", "delta_fitness": .1,
               "stats": {"signal_family": "price_mom_rev"}, "metrics": {"information_ratio": .5, "turnover": .1}}
        meta.close_cycle(2, (0, 0), (1, 0), [row])
        journal = Journal(self.out, create_provider("demo"))
        meta.propose(journal)
        event = meta.close_cycle(4, (0, 0), (.97, 0), [row])
        self.assertFalse(event["rollback_event"])
        self.assertFalse(event["prediction_check"]["achieved"])
        meta.propose(journal)
        event = meta.close_cycle(6, (0, 0), (.84, 0), [row])
        self.assertTrue(event["rollback_event"])
        self.assertEqual(event["active_version"], "v0")

    def test_evolution_consumes_budget_and_stays_within_development(self):
        journal = Journal(self.out, create_provider("demo"))
        bounds = self.cfg["periods"]["development"]
        del self.cfg["periods"]["validation"], self.cfg["periods"]["test"]
        calls = []

        def dev_only_evaluate(tree, peers):
            self.assertTrue(all(r["bounds"] == bounds and "elite" in r for r in peers))
            calls.append(tree)
            return {"fitness": 0.5 * len(calls), "bounds": bounds, "stats": ast_stats(tree),
                    "metrics": {"turnover": .11, "information_ratio": .3, "rank_icir": .1},
                    "tools": {tool: {"score": .1} for tool in TOOLS},
                    "correlations": {r["id"]: .2 for r in peers}}

        records = evolve("Evo_SelfImproving", self.cfg, dev_only_evaluate, journal, self.out)
        self.assertEqual(len(records), 5)
        revised = records[3]
        self.assertEqual(revised["critic"]["verdict"], "REVISE")
        self.assertNotEqual(revised["tree"], revised["initial_proposal"]["tree"])
        self.assertEqual(revised["react"]["bounds"], bounds)
        self.assertEqual(records[4]["policy_version"], "v1")
        self.assertTrue((self.out / "policies/Evo_SelfImproving-policy_v1.json").exists())
        self.assertEqual(journal.finish()["parse_errors"], 0)

    def test_darwin_gate_rolls_back_negative_policy_yield(self):
        meta = MetaEvolver("test", self.out)
        row = {"id": "a", "status": "ok", "operator": "exploit", "delta_fitness": 1,
               "stats": {"signal_family": "price"}, "metrics": {"information_ratio": .3, "turnover": .12}}
        meta.close_cycle(2, (1, .5), (2, .7), [row])
        meta.propose(Journal(self.out, create_provider("demo")))
        self.assertEqual(meta.active["policy_version"], "v1")
        event = meta.close_cycle(4, (2, .7), (2, .7), [dict(row, status="duplicate")])
        self.assertTrue(event["rollback_event"])
        self.assertEqual(event["policy_yield"], -.5)
        self.assertEqual(meta.active["policy_version"], "v0")

    def test_evaluator_cannot_supply_validation_bounds(self):
        cfg = copy.deepcopy(self.cfg)
        def invalid(tree, peers):
            return {"bounds": cfg["periods"]["validation"]}
        with self.assertRaisesRegex(RuntimeError, "outside"):
            evolve("Seed_Rev5", cfg, invalid, None, self.out)


if __name__ == "__main__":
    unittest.main()
