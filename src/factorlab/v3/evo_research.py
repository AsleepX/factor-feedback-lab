"""Budget-matched Dev research with bounded mutation, crossover, review and rollback."""
from __future__ import annotations

import copy
from itertools import combinations, product
import math
from pathlib import Path
import random

from .config import ARMS
from .diagnostics import run_react_diagnosis
from .dsl import BINARY, PAIR, UNARY, WINDOW_OPS, canonical_expr
from .journal import RejectedResponses
from .meta_evolver import MetaEvolver, OPS, initial_policy, quality


def _field(name):
    return {"field": name}


def _op(name, arg, window=None):
    tree = {"op": name, "arg": arg}
    if window is not None:
        tree["window"] = window
    return tree


def seeds():
    returns = _op("return", _field("close"), 1)
    return [(_op("neg", _op("return", _field("close"), 5)), "Short-horizon price reversal."),
            (_op("neg", _op("std", returns, 20)), "Prefer stable returns to high volatility."),
            (_op("neg", {"op": "corr", "left": returns, "right": _field("volume"), "window": 10}),
             "Reverse returns that concentrate in high-volume sessions.")]


def random_tree(rng, fields):
    """Sample directly from the registered DSL without model calls or observed performance."""
    def draw(depth):
        if depth == 0 or rng.random() < 0.16:
            return _field(rng.choice(fields))
        op = rng.choice(sorted(UNARY | BINARY | WINDOW_OPS | PAIR))
        result = {"op": op}
        if op in WINDOW_OPS | PAIR:
            result["window"] = rng.choice([5, 10, 20, 40, 60])
        if op in BINARY | PAIR:
            result.update(left=draw(depth - 1), right=draw(depth - 1))
        else:
            result["arg"] = draw(depth - 1)
        return result
    return draw(rng.randint(2, 4))


def archive_cell(record):
    turnover = record["metrics"]["turnover"]
    bucket = "low" if turnover < 0.10 else "mid" if turnover < 0.22 else "high"
    return bucket, record["stats"]["signal_family"]


def admit(archive, candidate):
    cell = archive_cell(candidate)
    old = archive.get(cell)
    if old is None or candidate["fitness"] > old["fitness"]:
        archive[cell] = candidate
        return True
    return False


def _exploration_target(archive, rows):
    cells = list(product(("low", "mid", "high"), ("price_mom_rev", "volatility_risk",
                                                  "volume_price", "cross_sectional_composite")))
    empty = [cell for cell in cells if cell not in archive]
    if empty:
        # Rotate across unfilled cells, also counting unsuccessful attempts.
        previous = [r.get("target_cell") for r in rows]
        return list(min(empty, key=lambda cell: previous.count(list(cell))))
    return list(min(cells, key=lambda cell: archive[cell]["fitness"]))


def _crossover_pairs(archive, threshold):
    pairs = []
    for left, right in combinations(archive.values(), 2):
        corr = right["correlations"].get(left["id"], left["correlations"].get(right["id"]))
        if corr is not None and abs(corr) < threshold:
            pairs.append((left, right))
    return pairs


def _operations(policy, slots, rng):
    # Systematic sampling preserves three different slots under the equal initial weights.
    weights = policy["selection_weights"]
    offset = rng.random() / slots
    tickets = []
    for slot in range(slots):
        point = offset + slot / slots
        mass = 0.0
        for action in OPS:
            mass += weights[action]
            if point < mass or action == OPS[-1]:
                tickets.append(action)
                break
    return tickets


def _choose_parents(archive, action, cfg, rng):
    elites = list(archive.values())
    if action == "crossover":
        pairs = _crossover_pairs(archive, cfg["crossover_limit"])
        if pairs:
            return action, list(rng.choice(pairs))
        action = "explore"
    if action == "exploit":
        tournament = rng.sample(elites, min(3, len(elites)))
        return action, [max(tournament, key=lambda r: r["fitness"])]
    return action, [rng.choice(elites)]


def _brief(row):
    return {"id": row["id"], "tree": row.get("tree"), "status": row["status"],
            "fitness": row.get("fitness"), "turnover": row.get("metrics", {}).get("turnover"),
            "error": row.get("error")}


def _author(journal, key, payload, policy, fields):
    example = seeds()[0][0]
    payload = {**payload, "dsl": {"fields": fields, "unary_arg": sorted(UNARY),
                                  "arg_window": sorted(WINDOW_OPS), "binary_left_right": sorted(BINARY),
                                  "left_right_window": sorted(PAIR), "example": example}}
    schema = ("Return exactly {tree, hypothesis, change}, with a new causal AST and two short nonempty strings. "
              "Use {field: name} leaves. Operators use {op,arg} or {op,left,right}; window operators add "
              "integer window up to 60 (lag/delta/return >=1, corr/cov/skew >=5, other rolling >=2). "
              "Maximum depth 6 and 25 nodes. Use only supplied parents, diagnostics and policy. "
              "For crossover combine economic mechanisms of both parents. For explore target an empty niche.")

    def validate(obj):
        if (obj.keys() != {"tree", "hypothesis", "change"} or not isinstance(obj["tree"], dict)
                or not all(isinstance(obj[k], str) and obj[k].strip() for k in ("hypothesis", "change"))):
            raise ValueError("expected tree object and nonempty hypothesis and change")

    def demo(p):
        parent = p["parents"][0]["tree"]
        ix = p["candidate_number"]
        if p["generation"] == 1 and p["slot"] == 1 and "critique" not in p and p["operator"] != "linear":
            # The demo illustrates a directly auditable units failure and a bounded revision.
            tree = {"op": "add", "left": _field("close"), "right": _field("volume")}
            hypothesis = "Mix price and activity as an initial composite."
        elif p["operator"] == "crossover" and len(p["parents"]) == 2:
            tree = {"op": "add", "left": _op("cs_rank", parent),
                    "right": _op("cs_rank", p["parents"][1]["tree"])}
            hypothesis = "Combine equally scaled ranks of the two low-correlation parent mechanisms."
        elif p["operator"] == "explore":
            tree = _op("neg", {"op": "corr", "left": _op("return", _field("close"), 1),
                               "right": _op("return", _field("volume"), 1), "window": 5 + ix % 40})
            hypothesis = "Test reversal in recent price/activity comovement."
        else:
            tree = copy.deepcopy(parent)
            pending = [tree]
            while pending:
                node = pending.pop(0)
                if "window" in node:
                    node["window"] = 5 + ix % 55
                    break
                pending.extend(node[k] for k in ("arg", "left", "right") if k in node)
            else:
                tree = _op("mean", tree, 5 + ix % 55)
            hypothesis = "Vary the parent signal horizon to test stability versus trading cost."
        if "critique" in p:
            tree = _op("cs_rank", _op("neg", _op("return", _field("close"), 5 + ix % 55)))
            hypothesis = "Rank a unit-free reversal return cross-sectionally."
        return {"tree": tree, "hypothesis": hypothesis, "change": hypothesis}

    return journal.ask(key, "FACTOR_RESEARCHER", payload, schema, validate,
                       policy_version=policy["policy_version"], demo=demo)


def _critic(journal, key, proposal, policy, prior, flags):
    schema = ("Review dimensional consistency, constant or duplicate risk, previous failures and whether the "
              "hypothesis matches the AST. A nonempty deterministic_flags list requires REVISE. Return exactly "
              "{verdict: APPROVE|REVISE, critique: nonempty short text, risk_flags: list of strings}.")
    payload = {"proposal": proposal, "critic_checklist": policy["critic_checklist"],
               "history": prior, "deterministic_flags": flags}

    def validate(obj):
        if (obj.keys() != {"verdict", "critique", "risk_flags"} or obj["verdict"] not in ("APPROVE", "REVISE")
                or not isinstance(obj["critique"], str) or not obj["critique"].strip()
                or not isinstance(obj["risk_flags"], list)
                or not all(isinstance(v, str) for v in obj["risk_flags"])):
            raise ValueError("invalid critic verdict")
        if flags and obj["verdict"] != "REVISE":
            raise ValueError("mandatory deterministic checks require REVISE")

    def demo(p):
        issues = p["deterministic_flags"]
        return {"verdict": "REVISE" if issues else "APPROVE",
                "critique": ", ".join(issues) if issues else "Proceed to the registered development test.",
                "risk_flags": issues}

    return journal.ask(key, "ADVERSARIAL_CRITIC", payload, schema, validate,
                       policy_version=policy["policy_version"], demo=demo)


def _flags(tree, seen, fields):
    try:
        signature = canonical_expr(tree, fields)
    except ValueError as exc:
        return [str(exc)]
    problems = []
    if signature in seen:
        problems.append("already evaluated canonical AST")
    def inspect(node):
        a, b = node.get("left", {}), node.get("right", {})
        if node.get("op") in {"add", "sub"}:
            operands = (a.get("field"), b.get("field"))
            if "volume" in operands and any(k in {"open", "high", "low", "close", "vwap"} for k in operands):
                problems.append("addition/subtraction mixes raw shares and raw prices")
        if node.get("op") in {"sub", "div"} and a == b:
            problems.append("identical operands imply a degenerate signal")
        for k in ("arg", "left", "right"):
            if k in node:
                inspect(node[k])
    inspect(tree)
    return problems


def evolve(arm, cfg, evaluate, journal, out):
    """Return all budgeted trials. Only the supplied Dev-bound evaluator can read a market."""
    if arm not in ARMS:
        raise ValueError("unknown research arm")
    research, fields = cfg["research"], cfg["allowed_fields"]
    bounds = cfg["periods"]["development"]
    rng = random.Random(research["seed"])
    rows, archive, seen = [], {}, set()
    meta = (MetaEvolver(arm, Path(out), research.get("rollback_yield_margin", 0.0)) if arm == "Evo_SelfImproving"
            and research["enable_meta_evolution"] else None)
    policy = meta.active if meta else initial_policy()

    def evaluate_row(row):
        tree = row["tree"]
        try:
            signature = canonical_expr(tree, fields)
            if signature in seen:
                row.update(status="duplicate", error="canonical AST already submitted")
            else:
                seen.add(signature)
                elite_ids = {r["id"] for r in archive.values()}
                peers = [dict(r, elite=r["id"] in elite_ids) for r in rows if r["status"] == "ok"]
                result = evaluate(tree, peers)
                if list(result["bounds"]) != list(bounds):
                    raise RuntimeError("evaluator returned observations outside the registered development split")
                if result["fitness"] is None or not math.isfinite(result["fitness"]):
                    raise ValueError("undefined development fitness")
                row.update(result, status="ok")
                row["cell"] = list(archive_cell(row))
                if "target_cell" in row:
                    row["hit_target_cell"] = row["cell"] == row["target_cell"]
                row["admitted"] = admit(archive, row)
                parent_fit = [r["fitness"] for r in rows if r["id"] in row["parents"]]
                row["delta_fitness"] = row["fitness"] - max(parent_fit) if parent_fit else None
        except ValueError as exc:
            row.update(status="invalid", error=str(exc))
        row["archive_coverage"] = len(archive) / 12
        row["archive_best"] = max((r["fitness"] for r in archive.values()), default=None)
        rows.append(row)

    def propose_and_evaluate(base, key, op, parents, payload, prior):
        if op == "linear":
            payload["last_development_metrics"] = parents[0]["metrics"]
        else:
            if op == "explore":
                base["target_cell"] = _exploration_target(archive, rows)
                payload["target_cell"] = base["target_cell"]
            payload["occupied_cells"] = [list(cell) for cell in sorted(archive)]
            report = run_react_diagnosis(journal, key + ".react", parents[0]["id"], bounds, parents[0], policy)
            base["react"] = report
            payload["final_diagnosis"] = report["final_diagnosis"]
        proposal = _author(journal, key + ".author", payload, policy, fields)
        if op != "linear":
            flags = _flags(proposal["tree"], seen, fields)
            verdict = _critic(journal, key + ".critic", proposal, policy, prior, flags)
            base["critic"] = verdict
            if verdict["verdict"] == "REVISE":
                base["initial_proposal"] = proposal
                payload.update(initial_proposal=proposal, critique=verdict)
                proposal = _author(journal, key + ".revision", payload, policy, fields)
                unresolved = _flags(proposal["tree"], seen, fields)
                if unresolved and unresolved != ["already evaluated canonical AST"]:
                    rows.append(dict(base, **proposal, status="invalid", error="; ".join(unresolved),
                                     archive_coverage=len(archive) / 12, archive_best=quality(archive)[0]))
                    return
        evaluate_row(dict(base, **proposal))

    initial = seeds()[:1] if arm == "Seed_Rev5" else seeds()
    for slot, (tree, hypothesis) in enumerate(initial, 1):
        if arm == "Random_AST":
            tree, hypothesis = random_tree(rng, fields), "Pre-registered random grammar draw."
        evaluate_row({"id": f"{arm}.g0.s{slot}", "generation": 0, "slot": slot, "tree": tree,
                      "hypothesis": hypothesis, "parents": [], "operator": "seed" if arm != "Random_AST" else "random",
                      "policy_version": policy["policy_version"]})
    if arm == "Seed_Rev5":
        return rows
    if not archive and arm != "Random_AST":
        raise ValueError("all development seeds failed")
    if meta:
        before, cycle_start = quality(archive), len(rows)
    for generation in range(1, research["generations"] + 1):
        for slot, op in enumerate(_operations(policy, research["slots"], rng), 1):
            key = f"{arm}.g{generation}.s{slot}"
            base = {"id": key, "generation": generation, "slot": slot, "policy_version": policy["policy_version"]}
            if arm == "Random_AST":
                evaluate_row(dict(base, tree=random_tree(rng, fields), parents=[], operator="random",
                                  hypothesis="Pre-registered random grammar draw."))
                continue
            if arm == "Linear_AutoResearch":
                op, parents = "linear", [next(r for r in reversed(rows) if r["status"] == "ok")]
            else:
                op, parents = _choose_parents(archive, op, research, rng)
            base.update(operator=op, parents=[r["id"] for r in parents])
            prior = [_brief(r) for r in rows[-8:]]
            payload = {"generation": generation, "slot": slot, "operator": op, "candidate_number": len(rows),
                       "parents": [_brief(r) for r in parents], "policy": policy,
                       "recent_development": prior, "dev_bounds": bounds}
            try:
                propose_and_evaluate(base, key, op, parents, payload, prior)
            except RejectedResponses as exc:
                rows.append(dict(base, tree=None, status="invalid", error=str(exc),
                                 archive_coverage=len(archive) / 12, archive_best=quality(archive)[0]))
        if meta and (generation % research["meta_interval"] == 0 or generation == research["generations"]):
            after = quality(archive)
            meta.close_cycle(generation, before, after, rows[cycle_start:])
            if generation < research["generations"]:
                meta.propose(journal)
            policy, before, cycle_start = meta.active, after, len(rows)
    return rows
