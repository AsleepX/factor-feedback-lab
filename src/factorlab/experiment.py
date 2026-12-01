"""Run budget-matched factor research. Only development scores enter the prompts."""
from __future__ import annotations

import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from .formula import compile_formula, random_formula, seed_formula, smooth_seed


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate(config):
    dates = []
    for name in ("development", "validation", "test"):
        start, end = map(date.fromisoformat, config["periods"][name])
        if start >= end:
            raise ValueError(f"Empty or reversed {name} period")
        dates.extend([start, end])
    if any(a >= b for a, b in zip(dates, dates[1:])):
        raise ValueError("Time segments must be strictly ordered and non-overlapping")
    if config["batch_size"] != 3 or config["rounds"] < 2:
        raise ValueError("Use three candidates per round and at least two rounds")
    arms = config["arms"]
    if not arms or len(set(arms)) != len(arms) or set(arms) - {"blind", "feedback", "shuffled", "random"}:
        raise ValueError("Invalid or duplicate experiment arms")


def visible_history(records, arm, seed):
    """Permute whole metric vectors *within* rounds, never across dates or arms."""
    history = []
    for rnd in sorted({row["round"] for row in records}):
        rows = [r for r in records if r["round"] == rnd]
        valid = [r for r in rows if r["status"] == "ok"]
        scores = [r["metrics"] for r in valid]
        if arm == "shuffled" and len(scores) > 1:
            offset = random.Random(seed + rnd).randrange(1, len(scores))
            scores = scores[offset:] + scores[:offset]
        for i, row in enumerate(valid):
            item = {"round": rnd, "formula": row["formula"]}
            if arm != "blind" and (arm != "shuffled" or len(valid) > 1):
                item["metrics"] = {k: round(v, 6) for k, v in scores[i].items()}
            history.append(item)
        for row in rows:
            if row["status"] != "ok":
                history.append({"round": rnd, "formula": row["formula"], "status": row["status"]})
    return history


def make_prompt(history, review):
    return (
        "Design three distinct daily cross-sectional equity factors. Seek positive after-cost Sharpe "
        "with stable rankings. Submit three new formulas, avoiding previously proposed formulas. "
        "Where numeric diagnostics are supplied, annual_return is geometric net annual return, "
        "sharpe is based on daily net returns, turnover is mean daily traded fraction, "
        "rank_ic is rank correlation with the executable next close-to-close return, and "
        "max_drawdown is negative. Use only the allowed formula language.\n"
        + "Reviewer note: " + review + "\nPrevious development trials:\n"
        + json.dumps(history, ensure_ascii=False, separators=(",", ":"))
    )


def starting_batch():
    return [seed_formula(), {"kind": "momentum", "window": 20}, {"kind": "low_volatility", "window": 20}]


def get_batch(output, arm, rnd, config, records, provider):
    file = output / "batches" / arm / f"{rnd:02d}.json"
    if file.exists():
        return read(file)
    history = visible_history(records, arm, config["seed"]) if arm != "random" else []
    usage = {}
    error = None
    review = None
    if rnd == 1:
        candidates = starting_batch()
    elif arm == "random":
        rng = random.Random(config["seed"] + 1009 * rnd)
        candidates = [random_formula(rng) for _ in range(config["batch_size"])]
    else:
        review_file = output / "reviews" / arm / f"{rnd:02d}.json"
        if review_file.exists():
            saved_review = read(review_file)
        else:
            request = (
                "Act as a quantitative research reviewer. Using only the supplied observations, "
                "write at most three sentences to the factor researcher: diagnose one problem or "
                "uncertainty, then suggest one economically motivated next change to test. If outcome "
                "data is missing, discuss hypothesis coverage only. Do not invent numerical evidence. "
                "RankIC measures predictive rank correlation; turnover is the mean fraction traded "
                "daily; net annual return and Sharpe include fees. Evidence:\n"
                + json.dumps(history, separators=(",", ":"))
            )
            review = provider.review(request)
            saved_review = {"review": review, "usage": dict(provider.last_usage)}
            dump(review_file, saved_review)
        review = saved_review["review"]
        try:
            candidates = provider.propose_batch(make_prompt(history, review), config["batch_size"])
            if not isinstance(candidates, list) or len(candidates) != config["batch_size"]:
                raise ValueError("Provider returned an incorrect batch size")
        except ValueError:
            # A malformed model answer consumes all allocated candidates. Transport
            # errors propagate, enabling a later resume from stored successful calls.
            error = "malformed model response"
            candidates = [None] * config["batch_size"]
        usage = {"review": saved_review["usage"], "propose": dict(provider.last_usage)}
    batch = {"round": rnd, "arm": arm, "delivered_feedback": history,
             "formulas": candidates, "review": review, "usage": usage, "error": error}
    dump(file, batch)
    return batch


def score(market, cache, formula, bounds):
    key = (compile_formula(formula), *bounds)
    if key not in cache:
        cache[key] = market.evaluate(formula, *bounds)
    return cache[key]


def search(output, config, market, provider_factory):
    cache = {}
    arms = config["arms"]
    providers = {arm: provider_factory() for arm in arms if arm != "random"}
    records = {arm: [] for arm in arms}
    usage = {arm: [] for arm in arms}
    for rnd in range(1, config["rounds"] + 1):
        print(f"Search round {rnd}/{config['rounds']}", flush=True)
        with ThreadPoolExecutor(max_workers=len(arms)) as pool:
            futures = {a: pool.submit(get_batch, output, a, rnd, config, records[a], providers.get(a))
                       for a in arms}
            batches = {a: future.result() for a, future in futures.items()}
        for arm, batch in batches.items():
            file = output / "trials" / arm / f"{rnd:02d}.json"
            usage[arm].append(batch["usage"])
            if file.exists():
                records[arm].extend(read(file))
                continue
            seen = {compile_formula(r["formula"]) for r in records[arm] if r["status"] == "ok"}
            rows = []
            for slot, formula in enumerate(batch["formulas"], 1):
                row = {"arm": arm, "round": rnd, "slot": slot, "formula": formula,
                       "delivered_feedback": batch["delivered_feedback"], "review": batch["review"], "status": "invalid", "metrics": None}
                try:
                    expr = compile_formula(formula)
                except ValueError:
                    rows.append(row)
                    continue
                if expr in seen:
                    row["status"] = "duplicate"
                else:
                    row["metrics"] = score(market, cache, formula, config["periods"]["development"])
                    seen.add(expr)
                    row["status"] = "ok"
                rows.append(row)
            dump(file, rows)
            records[arm].extend(rows)
    # Every arm receives the same validation procedure. Models never see its values.
    chosen = {}
    for arm in arms:
        eligible = [r for r in records[arm] if r["status"] == "ok"]
        if not eligible:
            raise ValueError(f"No executable candidate in arm {arm}")
        for row in eligible:
            row["validation"] = score(market, cache, row["formula"], config["periods"]["validation"])
        winner = max(eligible, key=lambda r: (r["validation"]["sharpe"], -r["validation"]["turnover"]))
        chosen[arm] = {"formula": winner["formula"], "validation": winner["validation"]}
    for arm, formula in [("seed", seed_formula()), ("smooth5", smooth_seed())]:
        chosen[arm] = {"formula": formula,
                       "validation": score(market, cache, formula, config["periods"]["validation"])}
    all_rows = [row for arm in arms for row in records[arm]]
    dump(output / "trials.json", all_rows)
    freeze = {"run_id": read(output / "manifest.json")["run_id"], "chosen": chosen, "usage": usage,
              "trials_sha256": digest(all_rows)}
    dump(output / "frozen.json", freeze)
    return freeze


def finish(output, config, market, freeze):
    from .report import write_report
    manifest = read(output / "manifest.json")
    records = read(output / "trials.json")
    if freeze["run_id"] != manifest["run_id"] or digest(records) != freeze["trials_sha256"]:
        raise ValueError("Manifest, trial ledger and frozen candidates must match")
    summary_file = output / "summary.json"
    if summary_file.exists():
        summary = read(summary_file)
        if summary["freeze_sha256"] != digest(freeze):
            raise ValueError("Finalized experiment has a different candidate freeze")
    else:
        results = {}
        for arm, winner in freeze["chosen"].items():
            nav_file = f"nav/{arm}.csv"
            metrics = market.evaluate(winner["formula"], *config["periods"]["test"],
                                      nav_path=output / nav_file)
            results[arm] = {**winner, "test": metrics, "nav_file": nav_file}
        summary = {**manifest, "freeze_sha256": digest(freeze), "usage": freeze["usage"], "results": results}
        dump(summary_file, summary)
    write_report(output, summary, records)
    return summary
