"""Versioned, development-only changes to the research workflow and rollback gates."""
from __future__ import annotations

import math
from statistics import mean

from factorlab.experiment import dump
from .diagnostics import TOOLS
from .journal import RejectedResponses
from .dsl import BINARY, PAIR, UNARY, WINDOW_OPS


OPS = ("exploit", "crossover", "explore")
POLICY_LISTS = ("hypothesis_priors", "preferred_operators", "avoided_antipatterns",
                "diagnostic_playbook", "critic_checklist")


def initial_policy():
    return {"policy_version": "v0", "parent_version": None,
            "hypothesis_priors": ["Seek stable net ranking returns after turnover costs."],
            "preferred_operators": ["return", "std", "cs_rank"],
            "avoided_antipatterns": ["unscaled addition of volume and price"],
            "diagnostic_playbook": ["benchmark_attribution", "ic_decay", "pool_redundancy"],
            "critic_checklist": ["Check units, constant signals, redundancy, and transaction costs."],
            "selection_weights": {op: 1 / 3 for op in OPS}, "meta_rationale": "Registered initial policy",
            "expected_improvement_metric": "policy_yield"}


def _summary(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return mean(values) if values else None


def telemetry(rows):
    successful = [r for r in rows if r["status"] == "ok"]
    families = {}
    for row in successful:
        families.setdefault(row["stats"]["signal_family"], []).append(row["metrics"])
    changes = sorted((r for r in successful if r.get("delta_fitness") is not None),
                     key=lambda r: (r["delta_fitness"], r["id"]))
    examples = [{"id": r["id"], "operator": r["operator"], "delta_fitness": r["delta_fitness"]}
                for r in changes]
    revised = [r for r in rows if r.get("critic", {}).get("verdict") == "REVISE"]
    return {"attempts": len(rows), "invalid_or_duplicate_rate": 1 - len(successful) / len(rows),
            "delta_fitness_by_operator": {
                op: _summary([r for r in successful if r["operator"] == op], "delta_fitness") for op in OPS},
            "family_metrics": {k: {"information_ratio": _summary(v, "information_ratio"),
                                   "turnover": _summary(v, "turnover")} for k, v in families.items()},
            "critic_revisions": len(revised),
            "revision_win_rate": (sum((r.get("delta_fitness") or 0) > 0 for r in revised) / len(revised)
                                  if revised else None),
            "most_improved": [r for r in reversed(examples) if r["delta_fitness"] > 0][:2],
            "most_degraded": [r for r in examples if r["delta_fitness"] < 0][:2]}


def quality(archive):
    values = sorted((r["fitness"] for r in archive.values()), reverse=True)
    if not values:
        raise ValueError("policy gate requires at least one evaluated elite")
    return values[0], mean(values[:3])


def policy_yield(before, after, invalid_rate):
    return after[0] - before[0] + 0.5 * (after[1] - before[1]) - 0.5 * invalid_rate


class MetaEvolver:
    def __init__(self, arm, out, rollback_margin=0.0):
        self.rollback_margin = rollback_margin
        self.arm, self.out = arm, out
        self.policies = [initial_policy()]
        self.active = self.policies[0]
        self.history = []
        self.yields = {}
        self._save_policy()

    def _save_policy(self):
        dump(self.out / "policies" / f"{self.arm}-policy_{self.active['policy_version']}.json", self.active)

    def close_cycle(self, generation, before, after, rows):
        """Keep every policy trial, including failed proposals and score regressions."""
        data = telemetry(rows)
        value = policy_yield(before, after, data["invalid_or_duplicate_rate"])
        version, parent = self.active["policy_version"], self.active["parent_version"]
        self.yields[version] = value
        rollback = parent is not None and (value < 0 or self.yields[parent] - value > self.rollback_margin)
        if rollback:
            # Only previously evaluated and retained policies can be restored.
            retained = [e["tested_version"] for e in self.history if not e["rollback_event"]]
            winner = max(retained, key=self.yields.__getitem__)
            self.active = next(p for p in self.policies if p["policy_version"] == winner)
        event = {"generation": generation, "tested_version": version, "policy_yield": value,
                 "parent_yield": self.yields.get(parent), "rollback_margin": self.rollback_margin,
                 "rollback_event": rollback, "active_version": self.active["policy_version"], "telemetry": data}
        if parent is not None:
            parent_cycle = next(e for e in reversed(self.history) if e["tested_version"] == parent)
            trial = next(p for p in self.policies if p["policy_version"] == version)
            expected = trial["expected_improvement_metric"]
            if expected == "lower_invalid_or_duplicate_rate":
                actual, baseline = data["invalid_or_duplicate_rate"], parent_cycle["telemetry"]["invalid_or_duplicate_rate"]
                achieved = actual < baseline
            else:
                actual, baseline = value, self.yields[parent]
                achieved = actual > baseline
            event["prediction_check"] = {"metric": expected, "value": actual, "parent_value": baseline,
                                         "achieved": achieved}
        self.history.append(event)
        dump(self.out / "policies" / f"{self.arm}-cycles.json", self.history)
        return event

    def propose(self, journal):
        current = self.active
        latest = self.history[-1]
        observed = {"policy_yield": latest["policy_yield"],
                    **{k: latest["telemetry"][k] for k in ("attempts", "critic_revisions", "invalid_or_duplicate_rate")}}
        version = f"v{len(self.policies)}"
        payload = {"current_policy": current, "policy_cycles": self.history, "tools": list(TOOLS),
                   "latest_measures": observed, "permitted_operators": sorted(UNARY | BINARY | WINDOW_OPS | PAIR)}
        schema = ("Return a replacement for the mutable fields only: hypothesis_priors (1-5 short strings), "
                  "preferred_operators (list of permitted AST operators), avoided_antipatterns, "
                  "diagnostic_playbook (ordered tool names), critic_checklist (short lists of strings), "
                  "selection_weights (three finite positive weights exploit, crossover, explore summing to 1), "
                  "meta_rationale (explain an observed telemetry statistic), expected_improvement_metric "
                  "(exactly 'policy_yield_above_parent' or 'lower_invalid_or_duplicate_rate'), and evidence "
                  "(an object {key,value} citing an exact number from latest_measures). Change a workflow field.")

        def validate(answer):
            expected = set(POLICY_LISTS) | {"selection_weights", "meta_rationale", "expected_improvement_metric", "evidence"}
            if answer.keys() != expected:
                raise ValueError("return exactly the mutable policy fields")
            for field in POLICY_LISTS:
                vals = answer[field]
                if (not isinstance(vals, list) or not 1 <= len(vals) <= 8
                        or not all(isinstance(x, str) and x.strip() for x in vals)):
                    raise ValueError(f"invalid policy list: {field}")
            if len(answer["hypothesis_priors"]) > 5 or not set(answer["diagnostic_playbook"]) <= set(TOOLS):
                raise ValueError("invalid priors or diagnostic tools")
            if not set(answer["preferred_operators"]) <= set(payload["permitted_operators"]):
                raise ValueError("preferred_operators contains unknown operator")
            weights = answer["selection_weights"]
            if (not isinstance(weights, dict) or weights.keys() != set(OPS)
                    or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in weights.values())
                    or not math.isclose(sum(weights.values()), 1, abs_tol=1e-5)):
                raise ValueError("selection weights must be positive and sum to 1")
            for field in ("meta_rationale", "expected_improvement_metric"):
                if not isinstance(answer[field], str) or not answer[field].strip():
                    raise ValueError(f"missing {field}")
            if answer["expected_improvement_metric"] not in {"policy_yield_above_parent", "lower_invalid_or_duplicate_rate"}:
                raise ValueError("prediction must name a measurable next-cycle comparison")
            cite = answer["evidence"]
            if (not isinstance(cite, dict) or cite.keys() != {"key", "value"} or not isinstance(cite["key"], str)
                    or cite["key"] not in observed or type(cite["value"]) not in (int, float)
                    or abs(cite["value"] - observed[cite["key"]]) >= 1e-6):
                raise ValueError("meta policy must cite an observed development measure")
            if all(answer[f] == current[f] for f in (*POLICY_LISTS, "selection_weights")):
                raise ValueError("proposal must change the research workflow")

        def demo(p):
            old = p["current_policy"]
            rate = p["policy_cycles"][-1]["telemetry"]["invalid_or_duplicate_rate"]
            playbook = old["diagnostic_playbook"]
            return {**{f: old[f] for f in POLICY_LISTS}, "diagnostic_playbook": playbook[1:] + playbook[:1],
                    "selection_weights": {"exploit": 0.3, "crossover": 0.2, "explore": 0.5},
                    "meta_rationale": f"Observed invalid/duplicate fraction {rate:.3f}; diagnose redundancy earlier.",
                    "expected_improvement_metric": "policy_yield_above_parent",
                    "evidence": {"key": "invalid_or_duplicate_rate", "value": rate}}

        try:
            reply = journal.ask(f"{self.arm}.meta.after{self.history[-1]['generation']}.{version}",
                                "META_EVOLVER", payload, schema, validate,
                                policy_version=current["policy_version"], demo=demo)
        except RejectedResponses as exc:
            self.history[-1]["policy_proposal_error"] = str(exc)
            dump(self.out / "policies" / f"{self.arm}-cycles.json", self.history)
            return
        self.active = dict(reply, policy_version=version, parent_version=current["policy_version"])
        self.policies.append(self.active)
        self._save_policy()
