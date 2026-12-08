"""Validation selection and frozen positive-weight factor ensembles."""
from __future__ import annotations

import math

import numpy as np

from .diagnostics import rank_correlation
from .dsl import cs_zscore


def _pooled_icir(dev, valid):
    """Combine the two split's first two daily IC moments with sample-size weights."""
    parts = [metrics["decay_curve"]["1"] for metrics in (dev, valid)]
    parts = [p for p in parts if p["n_days"] >= 2 and p["rank_ic"] is not None
             and p["rank_ic_std"] is not None]
    if not parts:
        return 0.0
    n = sum(p["n_days"] for p in parts)
    mean = sum(p["n_days"] * p["rank_ic"] for p in parts) / n
    ss = sum((p["n_days"] - 1) * p["rank_ic_std"] ** 2 + p["n_days"] * (p["rank_ic"] - mean) ** 2
             for p in parts)
    return max(0, mean) / math.sqrt(ss / (n - 1)) if ss > 0 else 0.0


def select_factors(rows, validation, dev_scores, config):
    """Inputs are the successful candidate rows, validation metrics and development scores.

    Validation net IR breaks the selection; subsequent ties use smaller turnover and
    finally proposal order. Positive-IR entrants must be sufficiently uncorrelated
    in development; if all IRs are nonpositive, retain only the single best.
    """
    settings = config["research"]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(validation) or set(ids) != set(dev_scores):
        raise ValueError("All successful candidates need unique development scores and validation metrics")
    criterion = settings["selection_metric"]
    finite = [key for key in ids if validation[key].get(criterion) is not None
              and math.isfinite(validation[key][criterion])]
    if not finite:
        raise ValueError("No candidate has a finite validation selection metric")
    # sorted is stable, so a complete tie preserves the order of the archived proposals.
    def order(key):
        turnover = validation[key].get("turnover")
        return -validation[key][criterion], turnover if turnover is not None else math.inf

    ranked = sorted(finite, key=order)
    winner = ranked[0]
    pool = [winner]
    correlations = {winner: {winner: 1.0}}
    limit = settings["correlation_limit"]
    for key in ranked[1:]:
        if len(pool) >= settings["pool_size"] or validation[key][criterion] <= 0:
            break
        peers = {selected: rank_correlation(dev_scores[key], dev_scores[selected]) for selected in pool}
        if all(rho is not None and abs(rho) < limit for rho in peers.values()):
            for other, rho in peers.items():
                correlations[other][key] = rho
            correlations[key] = {**peers, key: 1.0}
            pool.append(key)

    development = {r["id"]: r["metrics"] for r in rows}
    strength = [_pooled_icir(development[key], validation[key]) for key in pool]
    total = sum(strength)
    equal = [1.0 / len(pool)] * len(pool)
    weighted = [x / total for x in strength] if total > 0 else equal
    return {
        "best_single": {"ids": [winner], "weights": [1.0], "method": "single"},
        "orthogonal_pool_ew": {"ids": pool, "weights": equal, "method": "equal_weight_zscore",
                               "dev_rank_correlations": correlations},
        "orthogonal_pool_icir_ridge": {"ids": pool, "weights": weighted,
                                       "method": "positive_pooled_icir" if total > 0 else "equal_weight_no_positive_icir",
                                       "dev_rank_correlations": correlations},
    }


def combine_scores(selection, scores_by_id):
    """Use frozen weights on each date. A missing positively weighted input gives a missing score."""
    ids, weights = selection["ids"], selection["weights"]
    if (not ids or len(ids) != len(weights) or len(set(ids)) != len(ids)
            or not np.isfinite(weights).all() or any(w < 0 for w in weights)
            or not math.isclose(sum(weights), 1.0, abs_tol=1e-12)):
        raise ValueError("Invalid frozen IDs or combination weights")
    if selection["method"] == "single":
        if len(ids) != 1:
            raise ValueError("Expected one frozen single-factor ID")
        return scores_by_id[ids[0]].copy()
    combined = None
    for key, weight in zip(ids, weights):
        if weight == 0:
            continue
        term = cs_zscore(scores_by_id[key]) * weight
        combined = term if combined is None else combined + term
    return combined
