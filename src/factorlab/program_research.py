"""Develop executable factor programs using a model-selected diagnostic and a causal DSL."""
from __future__ import annotations

import difflib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from qlib.data import D

from .alpha_program import PROGRAM_SPEC, compile_program, seed_program
from .experiment import digest, dump, read
from .market import Market, _daily_rank_ic


class ProgramMarket(Market):
    _compile = staticmethod(compile_program)

    def diagnose(self, tool, tree, bounds, nav_path):
        nav = pd.read_csv(nav_path, index_col="date", parse_dates=True)
        if tool == "cost":
            return {
                "mean_daily_fee_bps": float(10000 * nav["cost"].mean()),
                "mean_daily_turnover": float(nav["turnover"].mean()),
                "gross_total_return": float((1 + nav["gross_return"]).prod() - 1),
                "net_total_return": float(nav["nav"].iloc[-1] - 1),
            }
        if tool == "stability":
            quarters = nav["rank_ic"].groupby(nav.index.to_period("Q")).mean().dropna()
            return {str(period): float(ic) for period, ic in quarters.items()}
        if tool != "decay":
            raise ValueError("Unknown diagnostic tool")
        days, (exchange, _) = self._period(*bounds)
        close = exchange.quote_df["$close"].unstack("instrument").reindex(days)
        expression = compile_program(tree)
        scores = D.features(self.universe, [expression], days[0], days[-1]).iloc[:, 0]
        scores = scores.replace([np.inf, -np.inf], np.nan).unstack("instrument")
        diagnostics = {}
        for horizon in (1, 5, 10):
            label = close.shift(-(1 + horizon)).div(close.shift(-1)).sub(1)
            ic = _daily_rank_ic(scores, label)
            diagnostics[f"rank_ic_{horizon}d"] = float(ic.mean())
        return diagnostics


TOOLS = {
    "decay": "Mean RankIC for executable forward returns over 1, 5 and 10 sessions.",
    "cost": "Net versus gross cumulative performance, mean daily fees and turnover.",
    "stability": "Mean one-day RankIC by completed development calendar quarter.",
}


def _json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _text(obj, key):
    if not isinstance(obj.get(key), str) or not obj[key].strip() or len(obj[key]) > 1800:
        raise ValueError(f"Supply a short, nonempty string for {key}")


def _signature(tree):
    return {k: _signature(v) if isinstance(v, dict) else v
            for k, v in tree.items() if k != "window"}


def _formula_check(answer, previous, evidence):
    for key in ("hypothesis", "diagnosis", "change"):
        _text(answer, key)
    expression = compile_program(answer.get("program"))
    if not previous and ("evidence_key" not in answer or answer["evidence_key"] is not None):
        raise ValueError("Set evidence_key to null for the initial hypothesis")
    if previous:
        if expression in {p["expression"] for p in previous}:
            raise ValueError("Revision repeats a previous program")
        if len(previous) == 1 and _signature(answer["program"]) == _signature(previous[-1]["program"]):
            raise ValueError("First revision must change an input or operator, not only its lookback")
        if answer.get("evidence_key") not in evidence:
            raise ValueError("Reference an exact diagnostic key from the supplied observations")


def _tools_check(answer):
    names = answer.get("tools")
    if not isinstance(names, list) or not 1 <= len(names) <= 2:
        raise ValueError("Choose one or two diagnostic tools")
    if any(not isinstance(n, str) or n not in TOOLS for n in names) or len(set(names)) != len(names):
        raise ValueError("Tools must be distinct names from the supplied list")
    _text(answer, "why")


def _diff(old_tree, new_tree):
    def lines(tree):
        return json.dumps(tree, ensure_ascii=False, indent=2, sort_keys=True).splitlines()
    return "\n".join(difflib.unified_diff(lines(old_tree), lines(new_tree), fromfile="parent", tofile="child", lineterm=""))


def _metrics(m):
    if not all(math.isfinite(v) for v in m.values()):
        raise ValueError("Non-finite factor metrics")
    return {k: round(v, 8) for k, v in m.items()}


def research(out: Path, market, config, ask, metadata):
    """Only the development and validation splits are read until freeze is written."""
    dev = config["periods"]["development"]
    valid = config["periods"]["validation"]
    reference = seed_program()
    base = market.evaluate(reference, *dev)
    versions = []
    evidence = {}
    for index in range(config["research_versions"]):
        label = f"v{index + 1}"
        parent = versions[-1] if versions else None
        if parent:
            requested = ask(f"{label}-review",
                "You are the diagnostic reviewer. Based only on the development backtest, select one or two "
                "available tools before suggesting a revision. Output JSON {tools:[...],why:string}. "
                "Write the review in Chinese.\nTools: " + _json(TOOLS) +
                "\nCurrent experiment: " + _json({k: parent[k] for k in ("program","hypothesis","development")}),
                _tools_check)
            evidence = {}
            for name in requested["tools"]:
                values = market.diagnose(name, parent["program"], dev, out / "dev-nav" / f"{parent['id']}.csv")
                evidence.update({f"{name}.{k}": round(v, 8) for k, v in values.items() if math.isfinite(v)})
            if not evidence:
                raise ValueError("No finite measurements returned by the selected tool")
            parent["diagnostics"] = {**requested, "observations": evidence}
        prompt = (
            "Act as a quantitative factor researcher. Author an executable factor PROGRAM (AST); "
            "seek a cross-sectional signal with net performance and economic rationale. Use the supplied evidence only. "
            "Use simple scale-comparable signals appropriate for cross-sectional ranking. Output JSON with keys "
            "hypothesis,diagnosis,change,evidence_key,program. Explain briefly in Chinese, distinguish measured facts "
            "from conjectures. Do not write Python.\n" + PROGRAM_SPEC
        )
        if not parent:
            prompt += "\nPropose your first original program, explain why it could improve on a simple reversal. " \
                      "Use null for evidence_key. Reference reversal development metrics: " + _json(_metrics(base))
        else:
            prompt += ("\nRevise the immediately preceding program. State which result challenges its hypothesis, "
                       "what code subtree changes, and how that change could help. Use an EXACT observation key in "
                       "evidence_key. In the first revision change an operator/input, not merely a window. History: "
                       + _json([{k: v[k] for k in ("program", "hypothesis","development")} for v in versions])
                       + "\nDiagnostics for immediate parent: " + _json(parent["diagnostics"]))
        def verify(candidate):
            _formula_check(candidate, versions, evidence)
            # Degenerate but syntactically legal programs must be repaired before selection.
            stats = market.evaluate(candidate["program"], *dev)
            _metrics(stats)
        answer = ask(f"{label}-author", prompt, verify)
        prog = answer["program"]
        dev_metrics = market.evaluate(prog, *dev, nav_path=out/"dev-nav"/f"{label}.csv")
        version = {"id":label, "parent":parent["id"] if parent else None,
                   **{k:answer[k] for k in ("program","hypothesis","diagnosis","change","evidence_key")},
                   "expression":compile_program(prog), "diff":_diff(parent["program"] if parent else reference, prog),
                   "development":_metrics(dev_metrics)}
        versions.append(version)
        print(f"Completed development of {label}", flush=True)
    candidates = {v["id"]: _metrics(market.evaluate(v["program"], *valid)) for v in versions}
    winner = max(versions, key=lambda v: (candidates[v["id"]]["sharpe"], -candidates[v["id"]]["turnover"]))
    freeze = {"winner":winner["id"], "program":winner["program"], "validation":candidates,
              "versions_digest":digest(versions), "selection":"highest validation net Sharpe, then lowest turnover, then earliest"}
    file = out/"frozen-program.json"
    if file.exists() and read(file) != freeze:
        raise ValueError("Existing freeze record differs from recomputed validation selection")
    dump(out/"versions.json", versions)
    dump(file, freeze)
    return {"config":config,"provider":metadata,"versions":versions,"freeze":freeze,
            "reference_development":_metrics(base)}


def test_factor(out, study, market):
    frozen = read(out/"frozen-program.json")
    if frozen != study["freeze"] or digest(study["versions"]) != frozen["versions_digest"]:
        raise ValueError("Test requires a matching recorded freeze")
    test_period = study["config"]["periods"]["test"]
    return {name: _metrics(market.evaluate(tree, *test_period, nav_path=out/"factor-nav"/f"{name}.csv"))
            for name,tree in (("winner",frozen["program"]), ("seed",seed_program()))}
