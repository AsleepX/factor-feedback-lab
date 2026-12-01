import tempfile
import unittest
from pathlib import Path
from factorlab.alpha_program import seed_program
from factorlab.autoresearch import Journal, check_config
from factorlab.experiment import read
from factorlab.program_research import _formula_check, research, test_factor as score_holdout


class SpyMarket:
    def __init__(self):
        self.periods = []

    def evaluate(self, program, *dates, **kwargs):
        self.periods.append(tuple(dates))
        return {"sharpe": 1.0, "turnover": 0.2, "rank_ic": 0.1}

    def diagnose(self, name, tree, bounds, nav):
        self.periods.append(tuple(bounds))
        return {"rank_ic_5d": 0.07}


class ProgramResearchTests(unittest.TestCase):
    @staticmethod
    def config():
        return read(Path(__file__).resolve().parents[1]/"configs/autoresearch.json")

    def test_research_freezes_without_querying_holdout(self):
        config = self.config()
        check_config(config)
        market = SpyMarket()
        programs = [seed_program(), {"op":"mean","window":4,"arg":seed_program()},
                    {"op":"mean","window":6,"arg":seed_program()}]
        def ask(key, prompt, validator):
            if key.endswith("review"):
                proposal = {"tools": ["decay"], "why": "Check persistence"}
            else:
                proposal = {"hypothesis":"Reversal", "diagnosis":"Check decay", "change":"Smooth noise",
                            "program": programs.pop(0),
                            "evidence_key": None if key == "v1-author" else "decay.rank_ic_5d"}
            validator(proposal)
            return proposal
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            study = research(out, market, config, ask, {})
            test_bounds = tuple(config["periods"]["test"])
            self.assertNotIn(test_bounds, market.periods)
            self.assertEqual(read(out/"frozen-program.json")["winner"], "v1")
            score_holdout(out, study, market)
            self.assertEqual(market.periods.count(test_bounds), 2)
            study["versions"][0]["program"] = {"field":"volume"}
            with self.assertRaisesRegex(ValueError,"freeze"):
                score_holdout(out, study, market)

    def test_first_revision_requires_a_structural_edit_and_diagnostic(self):
        tree = seed_program()
        previous = [{"id":"v1","program":tree,"expression":"original"}]
        other = seed_program()
        other["arg"]["window"] = 10
        proposal = {"program":other,"change":"window","hypothesis":"h","diagnosis":"d","evidence_key":"cost.x"}
        with self.assertRaisesRegex(ValueError, "operator"):
            _formula_check(proposal, previous, {"cost.x":0.3})
        proposal["program"] = {"field":"close"}
        with self.assertRaisesRegex(ValueError,"exact diagnostic"):
            _formula_check(proposal, previous, {})

    def test_journal_replays_rejection_and_acceptance_without_provider(self):
        class Provider:
            last_usage = {}
            def __init__(self):
                self.calls = 0
            def ask(self, prompt):
                self.calls += 1
                return {"value":self.calls}

        def check(obj):
            if obj["value"] != 2:
                raise ValueError("expected 2")
        with tempfile.TemporaryDirectory() as temp:
            source, dest = Path(temp)/"live", Path(temp)/"replayed"
            engine = Provider()
            first = Journal(source, engine).ask("one", "same prompt", check)
            self.assertEqual(engine.calls, 2)
            second = Journal(dest, evidence=source).ask("one", "same prompt", check)
            self.assertEqual(second, first)
            self.assertEqual(read(dest/"journal/one-1.json")["validation_error"], "expected 2")
            with self.assertRaisesRegex(ValueError, "input changed"):
                Journal(dest,evidence=source).ask("one","different prompt",check)
