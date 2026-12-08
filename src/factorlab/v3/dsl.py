"""A bounded, causal factor AST and equivalent pandas / Qlib operators."""
from __future__ import annotations

from collections import Counter
import json

import numpy as np
import pandas as pd

from factorlab.alpha_program import _safe_div

FIELDS = ("open", "high", "low", "close", "volume")
MAX_DEPTH, MAX_NODES = 6, 25
UNARY = {"neg", "abs", "sign", "log1p_abs", "cs_rank", "cs_zscore"}
ROLLING = {"lag": "Ref", "mean": "Mean", "ema": "EMA", "std": "Std", "ts_rank": "Rank",
           "ts_max": "Max", "ts_min": "Min", "skew": "Skew"}
WINDOW_OPS = set(ROLLING) | {"delta", "return", "ts_argmax", "ts_argmin"}
BINARY = {"add", "sub", "mul", "div", "max2", "min2"}
PAIR = {"corr", "cov"}
COMMUTATIVE = {"add", "mul", "max2", "min2", "corr", "cov"}


def _key(node):
    return json.dumps(node, sort_keys=True, separators=(",", ":"))


def _normalize(tree, allowed_fields):
    count = 0

    def visit(node, depth):
        nonlocal count
        count += 1
        if depth > MAX_DEPTH or count > MAX_NODES:
            raise ValueError("AST exceeds 6 levels or 25 nodes")
        if not isinstance(node, dict):
            raise ValueError("AST nodes must be objects")
        if "field" in node:
            field = node["field"]
            if set(node) != {"field"} or not isinstance(field, str) or field not in allowed_fields:
                raise ValueError("invalid market field")
            return {"field": field}
        op = node.get("op")
        if not isinstance(op, str) or op not in UNARY | WINDOW_OPS | BINARY | PAIR:
            raise ValueError(f"unknown operator {op!r}")
        args = ["left", "right"] if op in BINARY | PAIR else ["arg"]
        windowed = op in WINDOW_OPS | PAIR
        if set(node) != {"op", *args, *(["window"] if windowed else [])}:
            raise ValueError(f"unexpected or missing keys for {op}")
        result = {"op": op}
        if windowed:
            minimum = 1 if op in {"lag", "delta", "return"} else 5 if op in PAIR | {"skew"} else 2
            w = node["window"]
            if type(w) is not int or not minimum <= w <= 60:
                raise ValueError(f"{op} needs an integer window in [{minimum}, 60]")
            result["window"] = w
        for name in args:
            result[name] = visit(node[name], depth + 1)
        if op in COMMUTATIVE and _key(result["left"]) > _key(result["right"]):
            result["left"], result["right"] = result["right"], result["left"]
        return result

    if not set(allowed_fields) <= set(FIELDS) | {"vwap"}:
        raise ValueError("unsupported field whitelist")
    return visit(tree, 1)


def canonical_expr(tree, allowed_fields=FIELDS):
    """Canonical JSON independent of operand order for commutative nodes."""
    return _key(_normalize(tree, allowed_fields))


def _nodes(node, depth=1):
    yield node, depth
    for child in ("arg", "left", "right"):
        if child in node:
            yield from _nodes(node[child], depth + 1)


def ast_stats(tree, allowed_fields=FIELDS):
    nodes = list(_nodes(_normalize(tree, allowed_fields)))
    fields = {n["field"] for n, _ in nodes if "field" in n}
    ops = {n["op"] for n, _ in nodes if "op" in n}
    if {"cs_rank", "cs_zscore"} & ops:
        family = "cross_sectional_composite"
    elif fields & {"volume", "vwap"}:
        family = "volume_price"
    elif {"std", "skew", "cov", "corr"} & ops:
        family = "volatility_risk"
    else:
        family = "price_mom_rev"
    return {"node_count": len(nodes), "depth": max(d for _, d in nodes), "fields_used": sorted(fields),
            "ops_used": sorted(ops), "signal_family": family}


def ast_similarity(tree_a, tree_b, allowed_fields=FIELDS):
    """Multiset Jaccard on canonical subtrees (counts repeated leaves)."""
    a, b = (Counter(_key(n) for n, _ in _nodes(_normalize(t, allowed_fields))) for t in (tree_a, tree_b))
    return sum((a & b).values()) / sum((a | b).values())


def history_sessions(tree, allowed_fields=FIELDS):
    """Minimum prior sessions needed for split-invariant values; None means calendar inception.

    EMA has infinite memory. Shifts need w past rows; a rolling window including
    today needs w-1. Independent branches share history rather than adding it.
    """
    def visit(node):
        if "field" in node:
            return 0
        op = node["op"]
        if op == "ema":
            return None
        children = [visit(node[k]) for k in ("arg", "left", "right") if k in node]
        if None in children:
            return None
        required = max(children)
        if op in {"return", "delta", "lag"}:
            return required + node["window"]
        if "window" in node:
            return required + node["window"] - 1
        return required
    return visit(_normalize(tree, allowed_fields))


def to_qlib_expr(tree, allowed_fields=FIELDS):
    """Return executable Qlib text, or None when cross-sectional/pandas evaluation is needed."""
    def emit(n):
        if "field" in n:
            return "$" + n["field"]
        op = n["op"]
        if op in {"cs_rank", "cs_zscore", "log1p_abs", "ts_argmax", "ts_argmin"}:
            return None
        if "arg" in n:
            a = emit(n["arg"])
            if a is None:
                return None
            if op in ROLLING:
                return f"{ROLLING[op]}({a}, {n['window']})"
            if op in ("delta", "return"):
                prev = f"Ref({a}, {n['window']})"
                diff = f"({a} - {prev})"
                return diff if op == "delta" else _safe_div(diff, prev)
            return {"neg": f"(0 - {a})", "abs": f"Abs({a})", "sign": f"Sign({a})"}[op]
        a, b = emit(n["left"]), emit(n["right"])
        if a is None or b is None:
            return None
        if op in PAIR:
            return f"{op.title()}({a}, {b}, {n['window']})"
        if op == "div":
            return _safe_div(a, b)
        if op in ("max2", "min2"):
            name = "Greater" if op == "max2" else "Less"
            return f"{name}({a}, {b})"
        symbol = {"add": "+", "sub": "-", "mul": "*"}[op]
        return f"({a} {symbol} {b})"
    return emit(_normalize(tree, allowed_fields))


def cs_zscore(values):
    """Row-wise MAD winsorization and population standardization; preserve missing stocks."""
    values = values.astype(float)
    median = values.median(axis=1)
    radius = values.sub(median, axis=0).abs().median(axis=1) * (3 * 1.4826)
    clipped = values.clip(median - radius, median + radius, axis=0)
    sd = clipped.std(axis=1, ddof=0)
    scaled = clipped.sub(clipped.mean(axis=1), axis=0).div(sd.mask(sd < 1e-8, 1), axis=0)
    return scaled.mul(sd.ge(1e-8), axis=0)


def _divide(a, b):
    small = b.abs() < 1e-8
    return (a.mask(small, 0) / b.mask(small, 1))


def evaluate_frame(tree, fields, membership, allowed_fields=FIELDS):
    """Evaluate date × stock panels. Apply historical membership at every cross-section and output.

    Price history before index entry is observable for security-level rolling operators.
    Cross-sectional intermediates exclude all nonmembers on each historical date.
    """
    def evaluate(n):
        if "field" in n:
            return fields[n["field"]]
        op = n["op"]
        w = n.get("window")
        if "arg" in n:
            a = evaluate(n["arg"])
            if op == "cs_rank":
                a = a.where(membership)
                size = a.count(axis=1)
                # Map ordinal endpoints to +/-0.5; ties get their midrank.
                return a.rank(axis=1).sub((size + 1) / 2, axis=0).div((size - 1).clip(lower=1), axis=0)
            if op == "cs_zscore":
                return cs_zscore(a.where(membership))
            if op == "neg":
                return -a
            if op == "abs":
                return a.abs()
            if op == "sign":
                return np.sign(a)
            if op == "log1p_abs":
                return np.sign(a) * np.log1p(a.abs())
            if op in {"lag", "delta", "return"}:
                previous = a.shift(w)
                if op == "lag":
                    return previous
                return a - previous if op == "delta" else _divide(a - previous, previous)
            if op == "ema":
                return a.ewm(span=w, min_periods=1).mean()
            rolling = a.rolling(w, min_periods=1)
            if op == "ts_rank":
                return rolling.rank(pct=True)
            if op in {"ts_argmax", "ts_argmin"}:
                func = np.nanargmax if op == "ts_argmax" else np.nanargmin
                return a.rolling(w, min_periods=w).apply(lambda x: func(x) / (w - 1), raw=True)
            return getattr(rolling, {"ts_max": "max", "ts_min": "min"}.get(op, op))()
        a, b = evaluate(n["left"]), evaluate(n["right"])
        if op in PAIR:
            r = a.rolling(w, min_periods=1)
            if op == "cov":
                return r.cov(b, pairwise=False)
            flat = r.std().abs().le(2e-5) | b.rolling(w, min_periods=1).std().abs().le(2e-5)
            return r.corr(b, pairwise=False).mask(flat)
        if op == "div":
            return _divide(a, b)
        if op in ("max2", "min2"):
            return (np.maximum if op == "max2" else np.minimum)(a, b)
        return getattr(a, op)(b)

    return evaluate(_normalize(tree, allowed_fields)).replace([np.inf, -np.inf], np.nan).where(membership)
