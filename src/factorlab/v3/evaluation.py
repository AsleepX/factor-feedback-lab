"""Compute split-local observations for diagnostics, selection and frozen comparisons."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .diagnostics import build_tools, rank_correlation
from .dsl import ast_stats, canonical_expr
from .metrics import (compute_portfolio_metrics, compute_quintile_metrics, compute_signal_metrics,
                      deflated_sharpe_ratio)


@dataclass
class Evaluation:
    scores: pd.DataFrame
    nav: pd.DataFrame
    portfolio: dict
    signal: dict
    quintile: dict

    def metrics(self):
        """Short summary suitable for candidate logs and validation tables."""
        return {**self.portfolio, "ic_days": self.signal["n_days"], "quintile_days": self.quintile["n_days"],
                **{k: v for k, v in self.signal.items() if k not in {"daily_rank_ic", "n_days"}},
                **{k: v for k, v in self.quintile.items() if k not in {"q_nav", "n_days"}}}


class SplitEvaluator:
    """All reads are pinned to the bounds supplied by the current protocol stage."""

    def __init__(self, market, bounds):
        self.market = market
        self.bounds = tuple(bounds)
        self.index_ret, self.ew_ret = market.benchmarks(*self.bounds)
        fields, _, _ = market.load_panel(*self.bounds)
        self.close = fields["close"].loc[self.bounds[0]:self.bounds[1]]
        self.labels = self.close.shift(-2).div(self.close.shift(-1)).sub(1)
        self.cache = {}
        self.pair_correlations = {}

    def factor(self, tree):
        key = canonical_expr(tree, self.market.allowed_fields)
        if key not in self.cache:
            scores = self.market.compute_scores(tree, *self.bounds)
            self.cache[key] = self.evaluate_scores(scores)
        return self.cache[key]

    def candidate(self, tree, peers):
        """Score a proposed tree and compare it with previously observed trees on this split.

        Peers carry id, tree, and optionally elite. Signed correlations cover every peer;
        the redundancy penalty uses the active archive only. Numeric summaries are JSON-safe.
        """
        peers = list(peers)
        fields = self.market.allowed_fields
        key = canonical_expr(tree, fields)
        result = self.factor(tree)
        stats = ast_stats(tree, fields)
        metrics = result.metrics()
        ir, icir = metrics["information_ratio"], metrics["rank_icir_ann"]
        if ir is None or icir is None or not np.isfinite([ir, icir]).all():
            raise ValueError("candidate has undefined net index IR or annual RankICIR")
        correlations, elite_trees = {}, {}
        marked_archive = any("elite" in p for p in peers)
        for peer in peers:
            if "bounds" in peer and tuple(peer["bounds"]) != self.bounds:
                raise ValueError("peer belongs to a different split")
            name = peer["id"]
            if name in correlations:
                raise ValueError("duplicate peer identifier")
            peer_key = canonical_expr(peer["tree"], fields)
            pair = tuple(sorted((key, peer_key)))
            if pair not in self.pair_correlations:
                self.pair_correlations[pair] = rank_correlation(result.scores, self.factor(peer["tree"]).scores)
            correlations[name] = self.pair_correlations[pair]
            if peer.get("elite", not marked_archive):
                elite_trees[name] = peer["tree"]
        elite_corr = {name: correlations[name] for name in elite_trees}
        max_corr = max((abs(v) for v in elite_corr.values() if v is not None), default=0.)
        fitness = ir + .5 * icir - .5 * max(0., max_corr - .5) - .03 * max(0, stats["node_count"] - 12)
        tools = build_tools(result.scores, result.nav, result.signal, result.quintile,
                            result.portfolio, self.index_ret, elite_corr, tree, elite_trees)
        return {"tree": tree, "bounds": list(self.bounds), "stats": stats, "metrics": metrics,
                "correlations": correlations, "fitness": float(fitness), "tools": tools}

    def evaluate_scores(self, scores):
        nav = self.market.backtest_scores(scores, *self.bounds)
        signal = compute_signal_metrics(scores, self.close)
        quintile = compute_quintile_metrics(scores, self.labels)
        portfolio = compute_portfolio_metrics(nav, self.index_ret, self.ew_ret)
        return Evaluation(scores, nav, portfolio, signal, quintile)


def write_result(out, split, selection, ev, n_trials):
    """Archive actual daily curves separately from JSON summary tables."""
    from factorlab.experiment import dump

    base = out / "factor-nav" / split
    base.mkdir(parents=True, exist_ok=True)
    ev.nav.to_csv(base / f"{selection}.csv", index_label="date", date_format="%Y-%m-%d")
    dump(out / "signals" / split / f"{selection}.json",
         {"rank_ic": ev.signal["daily_rank_ic"], "rank_ic_date_basis": "signal_close",
          "q_nav": ev.quintile["q_nav"], "q_nav_date_basis": "realization_close"})
    return {**ev.metrics(), "dsr": deflated_sharpe_ratio(ev.nav.net_return, n_trials),
            "dsr_trials": n_trials, "dsr_null_dispersion": "independent Gaussian null",
            "nav_file": f"factor-nav/{split}/{selection}.csv"}
