import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factorlab.v3.diagnostics import TOOLS, _order_restrictions, build_tools, rank_correlation, run_react_diagnosis
from factorlab.v3.metrics import compute_portfolio_metrics, compute_quintile_metrics, compute_signal_metrics
from factorlab.v3.journal import Journal
from factorlab.v3.provider import DemoJsonProvider


class DiagnosticsTests(unittest.TestCase):
    def test_market_screen_and_order_rejection_have_separate_denominators(self):
        counts = {"buy_candidates": 5, "sell_candidates": 2, "submitted_orders": 5, "zero_size_orders": 1,
                  "filled_orders": 1, "partial_orders": 1}
        counts.update({phase + reason: 0 for phase in ("filtered_", "unfilled_")
                       for reason in ("missing_close", "missing_quote", "limit_up", "limit_down", "other")})
        counts.update(filtered_limit_down=1, filtered_other=1, unfilled_missing_quote=1, unfilled_other=1)
        nav = pd.DataFrame([{f"topk_{k}": v for k,v in counts.items()}])
        tool = _order_restrictions(nav)
        self.assertEqual(tool["suspension_limit_rejection_rate"], 2 / 7)
        self.assertEqual(tool["order_restrictions"]["positive_order_zero_fill_rate"], 2 / 4)
        empty = _order_restrictions(nav * 0)
        self.assertIsNone(empty["suspension_limit_rejection_rate"])
        self.assertIsNone(empty["order_restrictions"]["positive_order_zero_fill_rate"])
        with self.assertRaisesRegex(ValueError, "do not reconcile"):
            _order_restrictions(nav.assign(topk_submitted_orders=4))

    def fixture(self):
        dates = pd.bdate_range("2016-01-04", periods=30)
        rng = np.random.default_rng(21)
        scores = pd.DataFrame(rng.normal(size=(30, 12)), index=dates)
        close = pd.DataFrame(np.exp(rng.normal(scale=.01, size=(30, 12)).cumsum(axis=0)), index=dates)
        nav = pd.DataFrame({"gross_return": rng.normal(scale=.01, size=30), "turnover": .1, "cost": .0005}, index=dates)
        nav["net_return"] = nav.gross_return - nav.cost
        benchmark = pd.Series(rng.normal(scale=.007, size=30), index=dates)
        tree = {"field": "close"}
        allocations = build_tools(scores, nav, compute_signal_metrics(scores, close),
                                  compute_quintile_metrics(scores, close.shift(-2) / close.shift(-1) - 1),
                                  compute_portfolio_metrics(nav, benchmark, benchmark), benchmark,
                                  {"reverse": rank_correlation(scores, -scores)}, tree,
                                  {"reverse": {"op": "neg", "arg": tree}})
        return {"id": "dev1", "tools": allocations, "bounds": [str(dates[0].date()), str(dates[-1].date())]}

    def test_six_reports_demo_and_exact_offline_replay(self):
        record = self.fixture()
        self.assertEqual(set(record["tools"]), set(TOOLS))
        self.assertAlmostEqual(record["tools"]["pool_redundancy"]["correlations"]["reverse"], -1.)
        self.assertIsNone(record["tools"]["turnover_and_microstructure"]["suspension_limit_rejection_rate"])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "live"
            journal = Journal(output, DemoJsonProvider())
            policy = {"policy_version": "v1", "diagnostic_playbook": ["ic_decay", "pool_redundancy"]}
            args = "research.g1", "dev1", record["bounds"], record, policy
            result = run_react_diagnosis(journal, *args)
            self.assertEqual(journal.finish()["attempts"], 3)
            trace = result["trajectory"]
            self.assertEqual([x["tool_name"] for x in trace[:-1]], ["ic_decay", "pool_redundancy"])
            first = json.loads((output / "journal" / "research.g1.step1--01.json").read_text())
            self.assertNotIn("max_abs_correlation", first["prompt"])
            replay = Journal(Path(tmp) / "replay", evidence=output)
            self.assertEqual(run_react_diagnosis(replay, *args), result)
            replay.finish()

    def test_reject_unseen_or_forged_observations_and_early_finish(self):
        record = self.fixture()
        policy = {"policy_version": "v0"}
        test = self
        class Adversary:
            def ask(self, key, role, p, schema, validate, **options):
                good = options["demo"](copy.deepcopy(p))
                if good["action"] == "finish":
                    for citation in [{"key": "ic_decay.rank_ic", "value": 9999},
                                     {"key": "regime_stability.mean_rank_ic", "value": 0}]:
                        forged = copy.deepcopy(good)
                        forged["final_diagnosis"]["key_observations"] = [citation]
                        with test.assertRaisesRegex(ValueError, "does not match"):
                            validate(forged)
                else:
                    with test.assertRaisesRegex(ValueError, "two distinct"):
                        validate({"action": "finish", "final_diagnosis": {}})
                    with test.assertRaisesRegex(ValueError, "Dev version"):
                        validate(dict(good, target_version_id="valid1"))
                validate(good)
                return good
        result = run_react_diagnosis(Adversary(), "key", "dev1", record["bounds"], record, policy, max_steps=3)
        self.assertEqual(len(result["trajectory"]), 3)
        with self.assertRaisesRegex(ValueError, "bounds"):
            run_react_diagnosis(None, "key", "dev1", ["2017-01-01", "2017-12-31"], record, policy)
