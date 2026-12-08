"""Render paper figures directly from v3 research and simulated-trading evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .verify_paper_numbers import (ACCOUNTS, CONFIGS, FIGURES, ROOT, _check_matrix, figure_evidence, sha256_file)
else:
    from verify_paper_numbers import (ACCOUNTS, CONFIGS, FIGURES, ROOT, _check_matrix, figure_evidence, sha256_file)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

LABELS = {
    "Seed_Rev5": "Reversal", "Random_AST": "Random", "Linear_AutoResearch": "Linear",
    "Evo_NoMeta": "Evo", "Evo_SelfImproving": "Evo+meta",
    "orthogonal_pool_ew": "Pool EW", "orthogonal_pool_icir_ridge": "Pool ICIR",
    "CSI300_BH": "CSI 300", "Fixed_Rank_Rule": "Fixed rank", "Exposure_Matched_Rule": "Matched",
    "Single_Agent_PM": "Single PM", "Full_Agent_Team": "Full team",
}
COLORS = ["#7b8791", "#a37832", "#614a80", "#5d93ae", "#17635c", "#cb704d", "#293f75"]
BLUE = "#376d93"
POOL = "orthogonal_pool_ew"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _ordered(names):
    return [name for name in LABELS if name in names]


def _curves(axis, xs, ys, name, **kwargs):
    color = COLORS[list(LABELS).index(name) % len(COLORS)]
    axis.plot(xs, ys, color=color, label=LABELS[name], **kwargs)


def _label(axis, title, ylabel):
    axis.set_title(title, loc="left", fontweight="bold", fontsize=10)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", linestyle=":", linewidth=.65, alpha=.55)
    axis.spines[["top", "right"]].set_visible(False)


def _dates(axis):
    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _save(fig, output, name, formats, source):
    fig.text(0.01, 0.002, source, fontsize=7, color="#4b565c", va="bottom")
    # Reserve a strip for the experiment and model identity outside the axes.
    fig.tight_layout(rect=(0, .028, 1, 1), h_pad=1.15)
    for ext in formats:
        kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}
        fig.savefig(output / f"{name}.{ext}", dpi=190, **kwargs)
    plt.close(fig)


def _evolution(directory, output, formats, source):
    archive = _read(directory / "archive.json")
    splits = _read(directory / "in-sample.json")
    splits["test"] = _read(directory / "out-of-sample.json")["test"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.7))
    for arm in _ordered(archive):
        rows = archive[arm]
        positions = np.arange(len(rows)) + 1
        for axis, key in zip(axes[0], ("archive_best", "archive_coverage")):
            _curves(axis, positions, [r[key] for r in rows], arm,
                    marker="o" if len(rows) == 1 else None, linewidth=1.6)
    cycle_file = directory / "policies/Evo_SelfImproving-cycles.json"
    if cycle_file.exists():
        rows = archive["Evo_SelfImproving"]
        marks = {}
        for event in _read(cycle_file):
            end = sum(r["generation"] <= event["generation"] for r in rows)
            marker = "x" if event["rollback_event"] else "o"
            point, = axes[0, 1].plot(end, rows[end - 1]["archive_coverage"], marker=marker,
                                     color="black", markersize=4, fillstyle="none", linestyle="none")
            marks["Rollback" if event["rollback_event"] else "Policy retained"] = point
        axes[0, 1].legend(marks.values(), marks.keys(), fontsize=7)
    _label(axes[0, 0], "Development search", "Best fitness")
    _label(axes[0, 1], "Behaviour cells occupied", "Fraction of 12 cells")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 1].set_ylim(-.03, 1.03)
    axes[0, 0].legend(fontsize=7, ncol=2)
    for axis in axes[0]:
        axis.set_xlabel("Candidate slots used")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    keys = _ordered(splits["test"])
    positions = np.arange(len(keys))
    for axis, metric, title in zip(axes[1], ("information_ratio", "dsr"), ("Net information ratio", "Deflated Sharpe probability")):
        for i, (split, label) in enumerate((("development", "Train"), ("validation", "Valid"), ("test", "Test"))):
            vals = [splits[split][key].get(metric) for key in keys]
            axis.bar(positions + (i - 1) * .24, [np.nan if n is None else n for n in vals],
                     width=.24, label=label, color=(BLUE, "#d99c5c", "#27796b")[i])
        _label(axis, title, "IR" if metric == "information_ratio" else "Probability")
        axis.axhline(0, color="black", linewidth=.6)
        axis.set_xticks(positions, [LABELS[x] for x in keys], rotation=24, ha="right")
    axes[1, 0].legend(fontsize=7, ncol=3)
    axes[1, 1].set_ylim(0, 1.05)
    _save(fig, output, "fig_evolution_trajectory", formats, source)


def _quintiles(directory, output, formats, source):
    test = _read(directory / "out-of-sample.json")["test"]
    if POOL not in test:
        return
    metrics = test[POOL]
    signal = _read(directory / f"signals/test/{POOL}.json")
    quintiles = signal["q_nav"]
    # Earlier v3 archives dated these forward returns on the signal day.
    basis = signal.get("q_nav_date_basis", "signal_close")
    if basis not in {"realization_close", "signal_close"}:
        raise ValueError("Unknown date convention for quintile wealth")
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6))
    for color, (q, nav) in zip(plt.cm.viridis(np.linspace(.12, .8, len(quintiles))), sorted(quintiles.items())):
        series = pd.Series(nav, dtype=float).sort_index()
        if basis == "realization_close":
            n = metrics["quintile_days"]
            if len(series) != n + int(n > 0) or (n and series.iloc[0] != 1.0):
                raise ValueError("Quintile wealth must include its initial entry close and all exit closes")
        axes[0, 0].plot(pd.to_datetime(series.index), series, color=color, label=q, linewidth=1.35)
    _label(axes[0, 0], "Equal-weight pool, test quintiles", "Gross wealth")
    axes[0, 0].set_xlabel("Realized close date" if basis == "realization_close" else "Signal date (forward returns)")
    _dates(axes[0, 0])
    axes[0, 0].legend(ncol=3, fontsize=7)
    annual = metrics["q_annual_returns"]
    axes[0, 1].bar([f"Q{i + 1}" for i in range(len(annual))], [np.nan if x is None else x for x in annual], color=BLUE)
    rho = metrics["monotonicity_spearman"]
    subtitle = f"  (rank corr. {rho:.2f})" if rho is not None else ""
    _label(axes[0, 1], "Quintile monotonicity" + subtitle, "Gross annualized return")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    for key in ("Seed_Rev5", POOL):
        if key in test:
            curve = test[key]["decay_curve"]
            horizon = sorted(map(int, curve))
            _curves(axes[1, 0], horizon, [curve[str(h)]["rank_ic"] for h in horizon], key, marker="o", markersize=3)
    _label(axes[1, 0], "Executable forward-return horizons", "Mean daily RankIC")
    axes[1, 0].set_xticks(sorted(map(int, metrics["decay_curve"])))
    axes[1, 0].set_xlabel("Sessions after next-close entry")
    axes[1, 0].legend(fontsize=7)
    frozen = _read(directory / "frozen_v3.json")["data"]["selections"][POOL]
    keys = frozen["ids"]
    corr = pd.DataFrame(frozen["dev_rank_correlations"]).reindex(index=keys, columns=keys)
    im = axes[1, 1].imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    for iy in range(len(keys)):
        for ix in range(len(keys)):
            value = corr.iloc[iy, ix]
            axes[1, 1].text(ix, iy, f"{value:.2f}", ha="center", va="center",
                            color="white" if abs(value) > .7 else "black", fontsize=8)
    short = [k.split(".", 1)[-1] for k in keys]
    axes[1, 1].set_xticks(range(len(keys)), short, rotation=18)
    axes[1, 1].set_yticks(range(len(keys)), short)
    axes[1, 1].set_title("Development factor rank correlations", loc="left", fontweight="bold", fontsize=10)
    fig.colorbar(im, ax=axes[1, 1], fraction=.04)
    _save(fig, output, "fig_quintile_and_decay", formats, source)


def _trading(directory, output, formats, source):
    base = _read(directory / "stress.json")["scenarios"]["1x"]["accounts"]
    required = ("CSI300_BH", "Fixed_Rank_Rule", "Exposure_Matched_Rule", "Full_Agent_Team")
    if not base:
        return
    if set(base) != ACCOUNTS:
        raise ValueError("Trading figure requires all five registered accounts")
    navs = {k: pd.read_csv(directory / base[k]["nav_file"], parse_dates=["date"]).set_index("date")
            for k in _ordered(base)}
    index = (1 + navs["CSI300_BH"]["net_return"]).cumprod()
    if (not index.index.is_unique or not index.index.is_monotonic_increasing
            or any(not f.index.equals(index.index) or f.net_return.isna().any() for f in navs.values())):
        raise ValueError("Trading NAVs must share unique, ordered dates and finite daily returns")
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8))
    for key, frame in navs.items():
        wealth = (1 + frame["net_return"]).cumprod()
        _curves(axes[0, 0], wealth.index, wealth, key, linewidth=1.2)
        _curves(axes[0, 1], wealth.index, wealth / index, key, linewidth=1.2)
        if key != "CSI300_BH":
            exposure = frame.get("exposure")
            if exposure is None:
                exposure = 1 - frame["cash_cny"] / frame["equity_cny"]
            _curves(axes[1, 0], frame.index, exposure, key, linewidth=1.15)
    for axis, title, unit in ((axes[0, 0], "Trading accounts", "Net wealth"),
                              (axes[0, 1], "Relative wealth", "Net wealth / CSI 300"),
                              (axes[1, 0], "Daily stock exposure", "Equity weight")):
        _label(axis, title, unit)
        _dates(axis)
        covid_start, covid_end = pd.Timestamp("2020-01-20"), pd.Timestamp("2020-03-31")
        if index.index.min() <= covid_end and index.index.max() >= covid_start:
            axis.axvspan(max(index.index.min(), covid_start), min(index.index.max(), covid_end),
                         alpha=.12, color="gray", zorder=0)
    axes[0, 0].legend(ncol=2, fontsize=6.7)
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    fixed, matched, team = (base[k]["period_return"] for k in required[1:])
    timing, selection, total = (matched - fixed) * 100, (team - matched) * 100, (team - fixed) * 100
    a = axes[1, 1]
    a.bar([0, 1, 2], [timing, selection, total], bottom=[0, timing, 0], color=[BLUE, "#bc724d", "#27796b"])
    a.axhline(0, color="black", linewidth=.7)
    a.set_xticks([0, 1, 2], ["Matched − fixed", "Team − matched", "Team − fixed"], rotation=15, ha="right")
    _label(a, "Return differences by comparison", "Percentage points")
    _save(fig, output, "fig_trading_attribution", formats, source)


def _stress(directory, extras, output, formats, source):
    stress = _read(directory / "stress.json")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8))
    scenarios = sorted(stress["scenarios"].values(), key=lambda s: s["cost_multiplier"])
    focus = _ordered(scenarios[0]["factors"])
    for key in focus:
        for a, metric in zip(axes[:2], ("sharpe", "information_ratio")):
            _curves(a, range(len(scenarios)), [s["factors"][key][metric] for s in scenarios],
                    key, marker="o", markersize=3)
    for a, name in zip(axes[:2], ("Net Sharpe", "Net IR vs CSI 300")):
        a.set_xticks(range(len(scenarios)), [f"{s['cost_multiplier']:g}x" + (" + slip" if s["slippage_bps"] else "")
                                             for s in scenarios])
        _label(a, name, "Annualized ratio")
    axes[0].legend(ncol=2, fontsize=6.4)
    windows = []
    provider = _read(directory / "manifest.json")["data"]["provider"]
    for run in (directory, *extras):
        record = _read(run / "manifest.json")["data"]
        if record["provider"] != provider:
            raise ValueError("Cross-window charts require the same provider and model")
        vals = _read(run / "out-of-sample.json")["test"]
        windows.append((record["config"]["periods"]["test"][0], vals, record["config"]["arms"]))
    windows.sort(key=lambda row: row[0])
    if len({start for start, _, _ in windows}) != len(windows):
        raise ValueError("Cross-window charts cannot repeat a test window")
    matrix = np.full((len(focus), len(windows)), np.nan)
    for col, (_, vals, arms) in enumerate(windows):
        for row, key in enumerate(focus):
            if key not in arms and key not in {POOL, "orthogonal_pool_icir_ridge"}:
                continue
            excess = vals[key]["benchmarks"]["SH000300"]["excess_period_return"]
            if not np.isfinite(excess):
                raise ValueError(f"Missing index-relative wealth for {key}")
            matrix[row, col] = excess
    bound = max(.01, np.nanmax(np.abs(matrix)))
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#e9ecef")
    axes[2].imshow(matrix, cmap=cmap, vmin=-bound, vmax=bound, aspect="auto")
    for (row,col), val in np.ndenumerate(matrix):
        label = f"{val:.1%}" if np.isfinite(val) else "n/r"
        axes[2].text(col,row,label,ha="center",va="center",fontsize=7,
                     color="white" if np.isfinite(val) and abs(val) > .62*bound else "#17262d")
    axes[2].set_xticks(range(len(windows)), [w[0][:4] for w in windows])
    axes[2].set_yticks(range(len(focus)), [LABELS[k] for k in focus])
    axes[2].set_xlabel("Test start year (n/r = not registered)")
    axes[2].set_title("Geometric excess vs CSI 300",loc="left",fontweight="bold",fontsize=10)
    _save(fig, output, "fig_stress_and_cost", formats, source)


def generate_figures(research_dir, output_dir, trading_dir=None, cross_window_dirs=(), formats=("pdf", "png")):
    research_dir, output = Path(research_dir), Path(output_dir)
    if not set(formats) <= {"pdf", "png"} or not formats:
        raise ValueError("Choose pdf and/or png output")
    record = _read(research_dir / "manifest.json")["data"]
    identity, cfg = record["provider"], record["config"]
    provider = identity.get("name", identity.get("provider", identity.get("type", "unknown")))
    caption = f"{cfg['name']}  |  {provider}" + (f" / {identity['model']}" if identity.get("model") else "")
    trading = Path(trading_dir) if trading_dir else research_dir
    extras = [Path(x) for x in cross_window_dirs]
    tr = _read(trading / "manifest.json")["data"]
    if tr["config"] != cfg or tr["provider"] != identity:
        raise ValueError("Trading and research evidence must use the same configuration and provider")
    windows = {}
    publication = identity["is_llm"] is True
    if publication:
        if "pdf" not in formats:
            raise ValueError("Publication output requires vector PDFs")
        for key, cfg_file in CONFIGS.items():
            registered = _read(ROOT / "configs" / cfg_file)
            matches = [p for p in [research_dir, *extras] if _read(p/"manifest.json")["data"]["config"] == registered]
            if len(matches) != 1:
                raise ValueError(f"Supply the registered {key} research archive exactly once")
            windows[key] = matches[0]
        if len(extras) != 2 or windows["W3"] != research_dir:
            raise ValueError("Publication needs W3 research and distinct W1/W2 cross-window inputs")
        _check_matrix(windows, trading)
    if not publication and output.resolve().is_relative_to((ROOT/"docs/期末论文").resolve()):
        raise ValueError("Choose a separate output directory for demonstration figures")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".v3-figures-", dir=output) as staging, plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8.3, "pdf.fonttype": 42,
        "axes.labelcolor": "#33434b", "axes.edgecolor": "#a1aaad"}):
        stage = Path(staging)
        _evolution(research_dir, stage, formats, caption)
        _quintiles(research_dir, stage, formats, caption)
        _trading(trading, stage, formats, caption)
        _stress(research_dir, extras, stage, formats, caption)
        receipt = None
        if publication:
            hashes = {f"{stem}.pdf": sha256_file(stage/f"{stem}.pdf") for stem in FIGURES}
            receipt = stage/"v3-figure-evidence.json"
            receipt.write_text(json.dumps({"source_artifacts": figure_evidence(windows,trading),
                                           "renderer_sha256": sha256_file(Path(__file__)),
                                           "pdf_sha256": hashes}, indent=2,sort_keys=True)+"\n")
        for path in sorted(stage.iterdir()):
            if path != receipt:
                path.replace(output/path.name)
        if receipt is not None:
            receipt.replace(output/receipt.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--research", type=Path, required=True)
    p.add_argument("--trading", type=Path)
    p.add_argument("--cross-window", type=Path, action="append", default=[])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--format", choices=["pdf", "png"], action="append")
    args = p.parse_args()
    generate_figures(args.research, args.output, args.trading, args.cross_window, args.format or ("pdf", "png"))
