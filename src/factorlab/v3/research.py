"""Run all agents on development, select on validation, then seal a shared freeze."""
from pathlib import Path
import hashlib

from factorlab.experiment import digest, dump, read

from .config import lock_record, seal, unseal, verify_freeze
from .evaluation import SplitEvaluator, write_result


def _evaluate_selection(evaluator, selection, trees):
    from .factor_pool import combine_scores

    if selection["method"] == "single":
        return evaluator.factor(trees[selection["ids"][0]])
    scores = {key: evaluator.factor(trees[key]).scores for key in selection["ids"]}
    return evaluator.evaluate_scores(combine_scores(selection, scores))


def _input_digest(market, bounds):
    """Fingerprint just the price history and membership visible inside this stage."""
    fields, membership, index_close = market.load_panel(*bounds)
    h = hashlib.sha256()
    for name, frame in [("membership", membership), ("index", index_close), *sorted(fields.items())]:
        h.update(name.encode())
        h.update(frame.index.to_numpy(dtype="datetime64[ns]").tobytes())
        if hasattr(frame, "columns"):
            h.update(digest(list(map(str, frame.columns))).encode())
        h.update(frame.to_numpy().tobytes())
    return h.hexdigest()


def research(out: Path, market, config, journal):
    from .evo_research import evolve
    from .factor_pool import select_factors

    lock_record(out / "development-input.json", _input_digest(market, config["periods"]["development"]))
    dev = SplitEvaluator(market, config["periods"]["development"])
    archive = {}
    for arm in config["arms"]:
        archive[arm] = evolve(arm, config, dev.candidate, journal, out)
    lock_record(out / "archive.json", archive)

    # No provider or journal is passed into the selection or evaluation functions below.
    lock_record(out / "validation-input.json", _input_digest(market, config["periods"]["validation"]))
    valid = SplitEvaluator(market, config["periods"]["validation"])
    trials, trees, selections, validation, reports = {}, {}, {}, {}, {}
    for arm, records in archive.items():
        rows = [r for r in records if r["status"] == "ok"]
        if not rows:
            raise ValueError(f"no eligible development candidates for {arm}")
        measures = {r["id"]: valid.factor(r["tree"]).metrics() for r in rows}
        validation[arm] = measures
        dev_scores = {r["id"]: dev.factor(r["tree"]).scores for r in rows}
        selected = select_factors(rows, measures, dev_scores, config)
        for method, item in selected.items():
            if method != "best_single" and arm != "Evo_SelfImproving":
                continue
            label = arm if method == "best_single" else method
            selections[label] = item
            trials[label] = len(records)
        trees.update({r["id"]: r["tree"] for r in rows})
    # Select the research case inside development, before looking up its test performance.
    evo_rows = archive.get("Evo_SelfImproving", [])
    case = next((r for r in evo_rows if r.get("critic", {}).get("verdict") == "REVISE"
                 or (r.get("policy_version") != "v0" and (r.get("delta_fitness") or 0) > 0)), None)
    if case and case["status"] == "ok":
        selections["research_case"] = {"method": "single", "ids": [case["id"]], "weights": [1.]}
        trials["research_case"] = len(evo_rows)
    lock_record(out / "validation.json", validation)
    for split, evaluator in (("development", dev), ("validation", valid)):
        reports[split] = {name: write_result(out, split, name, _evaluate_selection(evaluator, sel, trees),
                                             trials[name]) for name, sel in selections.items()}
    dump(out / "in-sample.json", reports)
    policies = {p.name: read(p) for p in sorted((out / "policies").glob("*.json"))}
    frozen = {"manifest_sha256": digest(unseal(out / "manifest.json")), "archive_digest": digest(archive),
              "policies_digest": digest(policies), "validation_digest": digest(validation),
              "research_case_id": case["id"] if case else None, "selections": selections, "trials": trials,
              "trees": {key: trees[key] for sel in selections.values() for key in sel["ids"]}}
    lock_record(out / "frozen_v3.json", seal(frozen))
    return verify_freeze(out)


def test_selections(evidence, out, market, config):
    """Require a valid on-disk freeze before constructing the test evaluator."""
    from .metrics import paired_block_bootstrap

    frozen = verify_freeze(evidence)
    if unseal(evidence / "manifest.json")["config"] != config:
        raise ValueError("configuration does not match the freeze")
    test = SplitEvaluator(market, config["periods"]["test"])
    measures, returns = {}, {}
    for name, selection in frozen["selections"].items():
        evaluation = _evaluate_selection(test, selection, frozen["trees"])
        measures[name] = write_result(out, "test", name, evaluation, frozen["trials"][name])
        returns[name] = evaluation.nav.net_return
    comparisons = {}
    for a, b in (("Evo_SelfImproving", "Seed_Rev5"), ("Evo_SelfImproving", "Evo_NoMeta"),
                 ("orthogonal_pool_icir_ridge", "orthogonal_pool_ew")):
        if a in returns and b in returns:
            comparisons[f"{a}_minus_{b}"] = paired_block_bootstrap(returns[a], returns[b], **config["bootstrap"])
    dump(out / "out-of-sample.json", {"test": measures, "paired_bootstrap": comparisons})
    return measures
