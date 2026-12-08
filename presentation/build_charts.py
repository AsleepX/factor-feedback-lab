"""Generate 16 minimalist, single-panel, 300 DPI Chinese charts directly from verified v3 archives.

Consistent Visual Grammar across the entire deck:
- OUR METHODS (本文方法) -> Unified Stanford Red family:
    * Primary (双层自进化 / 五角色团队): #8C1515 (Stanford Cardinal)
    * Derived ICIR Orthogonal Pool:      #C84B4B (Brick Red)
    * Derived EW Orthogonal Pool:        #E69A94 (Soft Coral Red)
- EACH OTHER METHOD -> Consistent distinct non-red color across ALL charts:
    * 沪深 300:             #334155 (Charcoal)
    * 线性研究:             #2B5B84 (Steel Blue)
    * 单层进化 (关元策略):  #D9822B (Amber)
    * 五日反转:             #0E7C7B (Teal)
    * 随机搜索:             #94A3B8 (Light Cool Gray)
    * 固定排名 / 单经理:    #2B5B84 (Steel Blue)
    * 等敞口对照:           #D9822B (Amber)
- Time splits (02 / 04 / 08): Dev (#94A3B8) / Valid (#334155) / Test (#8C1515)
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "results" / "deepseek-v4.1-flash"
OUT = ROOT / "presentation" / "figures"

# 1. Unified Red Family — OUR METHODS (本文方法)
OUR_MAIN = "#8C1515"    # 双层自进化 (本文) / 五角色团队 (本文)
OUR_MID = "#C84B4B"     # ICIR 正交池 (本文)
OUR_LIGHT = "#E69A94"   # 等权正交池 (本文)

# 2. Distinct Per-Method Colors — Baselines & Ablations (non-red)
COL_CSI = "#334155"     # 沪深 300
COL_BLUE = "#2B5B84"    # 线性研究 / 固定排名 & 单经理
COL_AMBER = "#D9822B"   # 单层进化 (关元策略) / 等敞口对照
COL_TEAL = "#0E7C7B"    # 五日反转 / 避险正效应
COL_GRAY = "#94A3B8"    # 随机搜索 / Dev
COL_PALE = "#CBD5E1"    # 浅灰分隔

BORDER = "#CBD5E1"
BG = "#FFFFFF"

plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#334155",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
    "font.size": 12,
})


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean_ax(ax, ylabel: str = "", xlabel: str = "", grid_axis: str = "y"):
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12, fontweight="bold", labelpad=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11.5, labelpad=8)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.75, alpha=0.40, color=COL_GRAY)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=11)


def save_fig(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / name
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path.relative_to(ROOT)}")


def chart_01_architecture():
    """Minimalist 3-layer system flow diagram."""
    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def zone(x, y, w, h, label, edge, fill):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.16",
            linewidth=1.3, linestyle="--", edgecolor=edge, facecolor=fill, zorder=1
        ))
        ax.text(x + 0.16, y + h - 0.12, label, ha="left", va="top",
                fontsize=10.5, fontweight="bold", color=edge, zorder=2)

    def node(x, y, w, h, title, sub, edge, fill):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
            linewidth=1.6, edgecolor=edge, facecolor=fill, zorder=3
        ))
        if sub:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                    fontsize=11.0, fontweight="bold", color=edge, zorder=4)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=9.2, color="#334155", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=10.6, fontweight="bold", color=edge, zorder=4)

    def arrow(x1, y1, x2, y2, col=COL_CSI, ls="-", rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                            color=col, lw=1.7, ls=ls, connectionstyle=f"arc3,rad={rad}"),
            zorder=5
        )

    zone(0.15, 4.02, 11.7, 1.25, "Level 2  元策略递归自改进（Dev）", OUR_MAIN, "#FDF6F6")
    node(0.45, 4.16, 3.20, 0.72, "Meta-Evolver", "开发期遥测审计", OUR_MAIN, "#FFFFFF")
    node(4.40, 4.16, 3.20, 0.72, "AgentPolicy 版本库", "v0 -> v1 -> v2", OUR_MAIN, "#FFFFFF")
    node(8.35, 4.16, 3.20, 0.72, "达尔文回滚门控", "退化自动回滚", OUR_MAIN, "#FFFFFF")
    arrow(3.70, 4.52, 4.35, 4.52, OUR_MAIN)
    arrow(7.65, 4.52, 8.30, 4.52, OUR_MAIN)

    zone(0.15, 2.25, 11.7, 1.50, "Level 1  对象级自主因子进化（Dev）", COL_CSI, "#F8FAFC")
    node(0.38, 2.48, 1.98, 0.88, "MAP-Elites", "变异 / 交叉 / 探索", COL_CSI, "#FFFFFF")
    node(2.68, 2.48, 2.02, 0.88, "ReAct 评审员", "6 工具动态诊断", COL_CSI, "#FFFFFF")
    node(5.02, 2.48, 1.98, 0.88, "因子研究员", "因果 AST 编写", COL_CSI, "#FFFFFF")
    node(7.32, 2.48, 1.92, 0.88, "红蓝质检员", "REVISE / APPROVE", OUR_MAIN, "#FDF6F6")
    node(9.56, 2.48, 2.04, 0.88, "Qlib 回测评估", "抗衰减适应度", COL_TEAL, "#F2FAF9")
    arrow(2.40, 2.92, 2.64, 2.92, COL_CSI)
    arrow(4.74, 2.92, 4.98, 2.92, COL_CSI)
    arrow(7.04, 2.92, 7.28, 2.92, COL_CSI)
    arrow(9.28, 2.92, 9.52, 2.92, OUR_MAIN)
    arrow(8.28, 2.44, 6.01, 2.44, OUR_MAIN, ls="--", rad=-0.16)
    arrow(10.58, 3.40, 9.95, 4.12, OUR_MAIN, ls="--")
    arrow(6.00, 4.12, 6.00, 3.40, OUR_MAIN)

    node(0.15, 1.56, 11.7, 0.46, "SHA-256 验证选型与冻结闸门（frozen_v3.json · 正交 |ρ|<0.65 · 锁闭后开 Test）", "", "#B45309", "#FFFBEB")
    arrow(10.58, 2.44, 10.58, 2.06, "#B45309")
    arrow(1.37, 1.52, 1.37, 1.26, "#B45309")

    zone(0.15, 0.10, 11.7, 1.26, "样本外五角色交易闭环（Test）", COL_CSI, "#F8FAFC")
    node(0.38, 0.22, 1.98, 0.78, "信号 + 宏观", "排名与市场状态", COL_CSI, "#FFFFFF")
    node(2.68, 0.22, 2.02, 0.78, "红蓝多空辩论", "2 轮 + 事实核查", OUR_MAIN, "#FDF6F6")
    node(5.02, 0.22, 1.98, 0.78, "组合经理", "整手交易草案", COL_CSI, "#FFFFFF")
    node(7.32, 0.22, 1.92, 0.78, "独立风控官", "减仓 / 否决 / 仓位帽", OUR_MAIN, "#FDF6F6")
    node(9.56, 0.22, 2.04, 0.78, "Qlib 撮合", "0.00 元精确对账", COL_TEAL, "#F2FAF9")
    arrow(2.40, 0.61, 2.64, 0.61, COL_CSI)
    arrow(4.74, 0.61, 4.98, 0.61, OUR_MAIN)
    arrow(7.04, 0.61, 7.28, 0.61, COL_CSI)
    arrow(9.28, 0.61, 9.52, 0.61, OUR_MAIN)

    save_fig(fig, "01_architecture.png")


def chart_02_rolling_windows():
    """Minimalist 3-window rolling timeline (Dev / Valid / Test)."""
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    windows = [
        ("W3", (2015.0, 2018.0), (2018.0, 2019.0), (2019.0, 2020.73)),
        ("W2", (2013.0, 2016.0), (2016.0, 2017.0), (2017.0, 2019.0)),
        ("W1", (2011.0, 2014.0), (2014.0, 2015.0), (2015.0, 2017.0)),
    ]
    crises = [
        (2015.46, 2015.71, "15股灾", 2015.65, "right"),
        (2016.01, 2016.17, "16熔断", 2016.03, "left"),
        (2018.08, 2018.99, "18熊市", 2018.53, "center"),
        (2020.05, 2020.25, "20疫情", 2020.15, "center"),
    ]
    for s, e, lbl, tx, ha in crises:
        ax.axvspan(s, e, color="#E2E8F0", alpha=0.65, zorder=1)
        ax.text(tx, 2.52, lbl, ha=ha, va="bottom", fontsize=10, color=OUR_MAIN, fontweight="bold")

    for y, (name, dev, val, tst) in enumerate(windows):
        ax.barh(y, dev[1] - dev[0], left=dev[0], height=0.48, color=COL_GRAY, alpha=0.88, label="Dev" if y == 0 else "")
        ax.barh(y, val[1] - val[0], left=val[0], height=0.48, color=COL_CSI, alpha=0.88, label="Valid" if y == 0 else "")
        ax.barh(y, tst[1] - tst[0], left=tst[0], height=0.48, color=OUR_MAIN, alpha=0.94, label="Test" if y == 0 else "")
        ax.text((dev[0] + dev[1]) / 2, y, f"{int(dev[0])}-{int(dev[1])-1}", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
        ax.text((val[0] + val[1]) / 2, y, f"{int(val[0])}", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        end_lbl = "20.09" if tst[1] % 1 else str(int(tst[1]) - 1)
        ax.text((tst[0] + tst[1]) / 2, y, f"{int(tst[0])}-{end_lbl}", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["W3\n(423日)", "W2\n(487日)", "W1\n(456日)"], fontsize=12, fontweight="bold", color=COL_CSI)
    ax.set_xlim(2010.7, 2021.2)
    ax.set_ylim(-0.55, 2.95)
    ax.set_xticks(range(2011, 2022))
    clean_ax(ax, xlabel="年份", grid_axis="x")
    ax.legend(loc="upper left", frameon=False, fontsize=11, ncol=3)
    save_fig(fig, "02_rolling_windows.png")


def chart_03_w3_oos_returns():
    """Single horizontal bar chart: W3 OOS returns (Red family = Ours; distinct colors per other method)."""
    oos = load_json(DS / "v3-w3-ablation" / "out-of-sample.json")["test"]
    order = [
        ("Random_AST", "随机搜索", COL_GRAY, False),
        ("Evo_NoMeta", "单层进化 (关元策略)", COL_AMBER, False),
        ("Seed_Rev5", "五日反转", COL_TEAL, False),
        ("orthogonal_pool_ew", "等权正交池 (本文)", OUR_LIGHT, True),
        ("orthogonal_pool_icir_ridge", "ICIR 正交池 (本文)", OUR_MID, True),
        ("Evo_SelfImproving", "双层自进化 (本文)", OUR_MAIN, True),
        ("Linear_AutoResearch", "线性研究", COL_BLUE, False),
    ]
    csi = oos["Seed_Rev5"]["benchmarks"]["SH000300"]["benchmark_period_return"] * 100
    rets = [oos[k]["period_return"] * 100 for k, _, _, _ in order]
    cols = [c for _, _, c, _ in order]

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    y = np.arange(len(order))
    ax.barh(y, rets, height=0.58, color=cols, alpha=0.95)
    ax.axvline(csi, color=COL_CSI, linestyle="--", linewidth=1.7, zorder=4)
    ax.text(csi + 1.4, 0.12, f"沪深300 +{csi:.1f}%", color=COL_CSI, fontsize=10.5, fontweight="bold")

    for i, (r, (_, _, col, is_ours)) in enumerate(zip(rets, order)):
        ax.text(r + 1.5, i, f"+{r:.2f}%", va="center", ha="left",
                fontsize=10.8, fontweight="bold" if is_ours else "normal",
                color=OUR_MAIN if is_ours else COL_CSI)

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl, _, _ in order], fontsize=10.8)
    for tick, (_, _, _, is_ours) in zip(ax.get_yticklabels(), order):
        tick.set_fontweight("bold" if is_ours else "normal")
        tick.set_color(OUR_MAIN if is_ours else "#334155")

    ax.set_xlim(0, 106)
    clean_ax(ax, xlabel="W3 样本外累计净收益 (%)", grid_axis="x")
    ax.legend(
        handles=[Patch(facecolor=OUR_MAIN, label="红系 = 本文方法（其余各色为独立对比基线 / 消融）")],
        loc="upper center", bbox_to_anchor=(0.45, 1.12), ncol=1, frameon=False, fontsize=9.8
    )
    save_fig(fig, "03_w3_oos_returns.png")


def chart_04_w3_split_ir():
    """Single grouped bar chart: W3 Dev / Valid / Test Net IR."""
    ins = load_json(DS / "v3-w3-ablation" / "in-sample.json")
    oos = load_json(DS / "v3-w3-ablation" / "out-of-sample.json")["test"]
    order = [
        ("Linear_AutoResearch", "线性研究", False),
        ("Evo_SelfImproving", "双层进化\n(本文)", True),
        ("orthogonal_pool_icir_ridge", "ICIR池\n(本文)", True),
        ("orthogonal_pool_ew", "等权池\n(本文)", True),
        ("Seed_Rev5", "五日反转", False),
        ("Evo_NoMeta", "关元策略", False),
        ("Random_AST", "随机", False),
    ]
    x = np.arange(len(order))
    w = 0.26
    dev = [ins["development"][k]["information_ratio"] for k, _, _ in order]
    val = [ins["validation"][k]["information_ratio"] for k, _, _ in order]
    tst = [oos[k]["information_ratio"] for k, _, _ in order]

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    ax.bar(x - w, dev, width=w, color=COL_PALE, label="Dev")
    ax.bar(x, val, width=w, color=COL_CSI, alpha=0.72, label="Valid")
    ax.bar(x + w, tst, width=w, color=OUR_MAIN, label="Test")
    ax.axhline(0, color=COL_CSI, linewidth=1.0)

    for i, v in enumerate(tst):
        off = 0.08 if v >= 0 else -0.10
        va = "bottom" if v >= 0 else "top"
        ax.text(i + w + 0.05, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=9.2,
                fontweight="bold", color=OUR_MAIN if v >= 0 else COL_CSI)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=10.5)
    for tick, (_, _, is_ours) in zip(ax.get_xticklabels(), order):
        tick.set_fontweight("bold" if is_ours else "normal")
        tick.set_color(OUR_MAIN if is_ours else "#334155")

    ax.set_ylim(-1.45, 2.35)
    clean_ax(ax, ylabel="相对沪深 300 净信息比率 (IR)")
    ax.legend(loc="upper right", frameon=False, fontsize=11, ncol=3)
    save_fig(fig, "04_w3_split_ir.png")


def chart_05_quintile_monotonicity():
    """Single grouped bar chart: Q1-Q5 annualized return monotonicity (Both are Ours in red family)."""
    oos3 = load_json(DS / "v3-w3-ablation" / "out-of-sample.json")["test"]
    oos1 = load_json(DS / "v3-w1-crash" / "out-of-sample.json")["test"]
    q_w3 = [v * 100 for v in oos3["Evo_SelfImproving"]["q_annual_returns"]]
    q_w1 = [v * 100 for v in oos1["orthogonal_pool_icir_ridge"]["q_annual_returns"]]

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    x = np.arange(5)
    w = 0.36
    b1 = ax.bar(x - w / 2, q_w3, width=w, color=OUR_MAIN, alpha=0.94, label="W3 双层自进化 (本文, ρ=1.00)")
    b2 = ax.bar(x + w / 2, q_w1, width=w, color=OUR_LIGHT, alpha=0.95, label="W1 ICIR 正交池 (本文, ρ=1.00)")
    ax.axhline(0, color=COL_CSI, linewidth=1.0)

    for rect, v in zip(b1, q_w3):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"+{v:.1f}%", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=OUR_MAIN)
    for rect, v in zip(b2, q_w1):
        va, off = ("bottom", 1.2) if v >= 0 else ("top", -1.4)
        dx = 0.08 if v > 0 else 0.0
        ax.text(rect.get_x() + rect.get_width() / 2 + dx, v + off, f"{v:+.1f}%", ha="center", va=va,
                fontsize=10, fontweight="bold", color=OUR_MID)

    ax.set_xticks(x)
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=12, fontweight="bold")
    ax.set_ylim(-17, 54)
    clean_ax(ax, ylabel="五分组年化收益率 (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=10.5)
    save_fig(fig, "05_quintile_monotonicity.png")


def chart_06_rank_ic_horizons():
    """Single line chart: Multi-horizon forward RankIC (Red family = Ours; distinct colors per other)."""
    oos3 = load_json(DS / "v3-w3-ablation" / "out-of-sample.json")["test"]
    horizons = [1, 3, 5, 10, 20]
    series = [
        ("Evo_SelfImproving", "双层自进化 (本文)", OUR_MAIN, "-", "o", 3.0),
        ("orthogonal_pool_icir_ridge", "ICIR 池 (本文)", OUR_MID, "-.", "^", 2.4),
        ("Linear_AutoResearch", "线性研究", COL_BLUE, "--", "s", 2.2),
        ("Seed_Rev5", "五日反转", COL_TEAL, ":", "D", 2.4),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    for key, lbl, col, ls, mk, lw in series:
        vals = [oos3[key]["decay_curve"][str(h)]["rank_ic"] for h in horizons]
        ax.plot(horizons, vals, label=lbl, color=col, linestyle=ls, marker=mk, markersize=7.5, linewidth=lw)
        ax.text(20.5, vals[-1], f"{vals[-1]:.4f}", va="center", ha="left", fontsize=10.5,
                fontweight="bold" if col in (OUR_MAIN, OUR_MID) else "normal", color=col)

    ax.set_xticks(horizons)
    ax.set_xticklabels([f"{h}日" for h in horizons], fontsize=11.5, fontweight="bold")
    ax.set_xlim(0.2, 23.6)
    ax.set_ylim(0.008, 0.072)
    clean_ax(ax, ylabel="平均 RankIC", xlabel="持有交易日数")
    ax.legend(loc="upper left", frameon=False, fontsize=10.5)
    save_fig(fig, "06_rank_ic_horizons.png")


def chart_07_cross_window_returns():
    """Single grouped bar chart: W1 / W2 / W3 returns (Left 3 distinct baselines, Right 3 red family Ours)."""
    w_dirs = ["v3-w1-crash", "v3-w2-shift", "v3-w3-ablation"]
    ds_oos = [load_json(DS / d / "out-of-sample.json")["test"] for d in w_dirs]

    groups = [
        ("沪深 300", [m["Seed_Rev5"]["benchmarks"]["SH000300"]["benchmark_period_return"] * 100 for m in ds_oos], COL_CSI, False),
        ("五日反转", [m["Seed_Rev5"]["period_return"] * 100 for m in ds_oos], COL_TEAL, False),
        ("随机搜索", [m["Random_AST"]["period_return"] * 100 for m in ds_oos], COL_GRAY, False),
        ("双层进化 (本文)", [m["Evo_SelfImproving"]["period_return"] * 100 for m in ds_oos], OUR_MAIN, True),
        ("等权池 (本文)", [m["orthogonal_pool_ew"]["period_return"] * 100 for m in ds_oos], OUR_LIGHT, True),
        ("ICIR 池 (本文)", [m["orthogonal_pool_icir_ridge"]["period_return"] * 100 for m in ds_oos], OUR_MID, True),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    x = np.arange(3)
    bw = 0.13
    for i, (lbl, vals, col, is_ours) in enumerate(groups):
        pos = x + (i - 2.5) * bw
        bars = ax.bar(pos, vals, width=bw, color=col, alpha=0.95, label=lbl)
        for j, (rect, v) in enumerate(zip(bars, vals)):
            show = (lbl in ("双层进化 (本文)", "ICIR 池 (本文)")
                    or (j == 0 and lbl in ("沪深 300", "等权池 (本文)"))
                    or (j == 1 and lbl == "五日反转")
                    or (j == 2 and lbl == "沪深 300"))
            if not show:
                continue
            va, off = ("bottom", 1.8) if v >= 0 else ("top", -1.8)
            dx = 0.03 if (j == 0 and lbl == "ICIR 池 (本文)") else (-0.03 if (j == 0 and lbl == "等权池 (本文)") else 0.0)
            tcol = OUR_MAIN if is_ours else col
            ax.text(rect.get_x() + rect.get_width() / 2 + dx, v + off, f"{v:+.0f}%",
                    ha="center", va=va, fontsize=9.2, fontweight="bold", color=tcol)

    ax.axhline(0, color=COL_CSI, linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["W1 股灾熔断\n(15-16)", "W2 风格切换\n(17-18)", "W3 疫情修复\n(19-20)"], fontsize=11.5, fontweight="bold")
    ax.set_ylim(-40, 94)
    clean_ax(ax, ylabel="样本外累计净收益 (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, ncol=2)
    save_fig(fig, "07_cross_window_returns.png")


def chart_08_cross_window_ir():
    """Single grouped bar chart: W1 / W2 / W3 Dev/Valid/Test Net IR of our two core outputs."""
    w_dirs = ["v3-w1-crash", "v3-w2-shift", "v3-w3-ablation"]
    ds_ins = [load_json(DS / d / "in-sample.json") for d in w_dirs]
    ds_oos = [load_json(DS / d / "out-of-sample.json")["test"] for d in w_dirs]

    labels = ["W1\n双层单因子", "W1\nICIR池", "W2\n双层单因子", "W2\nICIR池", "W3\n双层单因子", "W3\nICIR池"]
    dev, val, tst = [], [], []
    for ins, oos in zip(ds_ins, ds_oos):
        for arm in ("Evo_SelfImproving", "orthogonal_pool_icir_ridge"):
            dev.append(ins["development"][arm]["information_ratio"])
            val.append(ins["validation"][arm]["information_ratio"])
            tst.append(oos[arm]["information_ratio"])

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = np.arange(len(labels))
    w = 0.26
    ax.bar(x - w, dev, width=w, color=COL_PALE, label="Dev")
    ax.bar(x, val, width=w, color=COL_CSI, alpha=0.72, label="Valid")
    ax.bar(x + w, tst, width=w, color=OUR_MAIN, label="Test")
    ax.axhline(0, color=COL_CSI, linewidth=1.0)
    ax.axvline(1.5, color=BORDER, linestyle=":", linewidth=1.2)
    ax.axvline(3.5, color=BORDER, linestyle=":", linewidth=1.2)

    for i, v in enumerate(tst):
        va, off = ("bottom", 0.08) if v >= 0 else ("top", -0.09)
        ax.text(i + w + 0.04, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=9.4,
                fontweight="bold", color=OUR_MAIN if v >= 0 else COL_CSI)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.2, fontweight="bold", color=OUR_MAIN)
    ax.set_ylim(-1.45, 2.08)
    clean_ax(ax, ylabel="相对沪深 300 净信息比率 (IR)")
    ax.legend(loc="upper left", frameon=False, fontsize=10.8, ncol=3)
    save_fig(fig, "08_cross_window_ir.png")


def chart_09_crisis_excess():
    """Single grouped bar chart: 4 extreme crisis excess returns (Teal = Rev5, Red family = Ours)."""
    st1 = load_json(DS / "v3-w1-crash" / "stress.json")["scenarios"]["1x"]["slices"]
    st2 = load_json(DS / "v3-w2-shift" / "stress.json")["scenarios"]["1x"]["slices"]
    st3 = load_json(DS / "v3-w3-ablation" / "stress.json")["scenarios"]["1x"]["slices"]
    specs = [
        ("2015 股灾", st1, "2015_Crash"),
        ("2016 熔断", st1, "2016_Circuit_Breaker"),
        ("2018 熊市", st2, "2018_Bear"),
        ("2020 疫情", st3, "2020_COVID_Shock"),
    ]
    seed = [s[1]["factors/Seed_Rev5"][s[2]]["benchmarks"]["SH000300"]["excess_period_return"] * 100 for s in specs]
    ew = [s[1]["factors/orthogonal_pool_ew"][s[2]]["benchmarks"]["SH000300"]["excess_period_return"] * 100 for s in specs]
    icir = [s[1]["factors/orthogonal_pool_icir_ridge"][s[2]]["benchmarks"]["SH000300"]["excess_period_return"] * 100 for s in specs]

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    x = np.arange(4)
    w = 0.25
    b_s = ax.bar(x - w, seed, width=w, color=COL_TEAL, alpha=0.88, label="五日反转")
    b_e = ax.bar(x, ew, width=w, color=OUR_LIGHT, label="等权池 (本文)")
    b_i = ax.bar(x + w, icir, width=w, color=OUR_MAIN, label="ICIR 池 (本文)")
    ax.axhline(0, color=COL_CSI, linewidth=1.0)

    for bars, col, dx in [(b_s, COL_TEAL, -0.02), (b_e, OUR_MID, -0.06), (b_i, OUR_MAIN, 0.04)]:
        for rect in bars:
            v = rect.get_height()
            va, off = ("bottom", 0.7) if v >= 0 else ("top", -0.8)
            ax.text(rect.get_x() + rect.get_width() / 2 + dx, v + off, f"{v:+.1f}%",
                    ha="center", va=va, fontsize=9.4, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in specs], fontsize=11.5, fontweight="bold")
    ax.set_ylim(-13.5, 25.5)
    clean_ax(ax, ylabel="相对沪深 300 几何超额收益 (%)")
    ax.legend(loc="upper right", frameon=False, fontsize=10.5)
    save_fig(fig, "09_crisis_excess.png")


def chart_10_cost_sensitivity():
    """Single line chart: 1x / 2x / 3x+slippage cost sensitivity (Red family = Ours; distinct per other)."""
    st1 = load_json(DS / "v3-w1-crash" / "stress.json")["scenarios"]
    st3 = load_json(DS / "v3-w3-ablation" / "stress.json")["scenarios"]
    keys = ["1x", "2x", "3x"]
    xs = [0, 1, 2]
    lines = [
        ("W3 线性研究", [st3[s]["factors"]["Linear_AutoResearch"]["period_return"] * 100 for s in keys], COL_BLUE, "--", "s", 2.2),
        ("W3 双层进化 (本文)", [st3[s]["factors"]["Evo_SelfImproving"]["period_return"] * 100 for s in keys], OUR_MAIN, "-", "o", 3.0),
        ("W3 ICIR池 (本文)", [st3[s]["factors"]["orthogonal_pool_icir_ridge"]["period_return"] * 100 for s in keys], OUR_MID, "-.", "^", 2.5),
        ("W1 ICIR池 (本文)", [st1[s]["factors"]["orthogonal_pool_icir_ridge"]["period_return"] * 100 for s in keys], OUR_LIGHT, "-", "P", 2.5),
        ("W3 五日反转", [st3[s]["factors"]["Seed_Rev5"]["period_return"] * 100 for s in keys], COL_TEAL, ":", "D", 2.3),
    ]

    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    for lbl, vals, col, ls, mk, lw in lines:
        ax.plot(xs, vals, label=lbl, color=col, linestyle=ls, marker=mk, markersize=7.5, linewidth=lw)
        ax.text(2.07, vals[-1], f"{vals[-1]:+.1f}%", va="center", ha="left", fontsize=10.2,
                fontweight="bold" if col in (OUR_MAIN, OUR_MID, OUR_LIGHT) else "normal",
                color=OUR_MAIN if col == OUR_LIGHT else col)

    ax.axhline(0, color=COL_CSI, linewidth=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(["1x 基础费率", "2x 双倍费率", "3x + 滑点"], fontsize=11.5, fontweight="bold")
    ax.set_xlim(-0.12, 2.42)
    ax.set_ylim(-6, 96)
    clean_ax(ax, ylabel="样本外累计净收益 (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=True, facecolor="white", framealpha=0.95, edgecolor="none", fontsize=9.4)
    save_fig(fig, "10_cost_sensitivity.png")


def chart_11_trading_nav():
    """Single line chart: W3 5-account OOS NAV (Red = Our 5-Role Team; distinct colors per control)."""
    tr = DS / "v3-w3-trading"
    st = load_json(tr / "stress.json")["scenarios"]["1x"]["accounts"]
    specs = [
        ("CSI300_BH", "沪深 300", COL_CSI, "--", 1.9),
        ("Fixed_Rank_Rule", "固定排名 / 单经理", COL_BLUE, "-", 2.2),
        ("Exposure_Matched_Rule", "等敞口对照", COL_AMBER, "-.", 2.3),
        ("Full_Agent_Team", "五角色团队 (本文)", OUR_MAIN, "-", 3.0),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axvspan(pd.Timestamp("2020-01-20"), pd.Timestamp("2020-03-31"), color="#E2E8F0", alpha=0.60, zorder=0)
    ax.text(pd.Timestamp("2020-02-24"), 1.69, "疫情冲击", ha="center", va="top", fontsize=9.5, color=COL_CSI, fontweight="bold")
    for k, lbl, col, ls, lw in specs:
        df = pd.read_csv(tr / st[k]["nav_file"], parse_dates=["date"]).set_index("date")
        wealth = (1 + df["net_return"]).cumprod()
        ax.plot(wealth.index, wealth, label=lbl, color=col, linestyle=ls, linewidth=lw)

    ax.set_ylim(0.86, 1.72)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    clean_ax(ax, ylabel="账户净值 (初值=1)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False, fontsize=9.8, ncol=2)
    save_fig(fig, "11_trading_nav.png")


def chart_12_trading_exposure():
    """Single line chart: W3 daily stock exposure (Red = Our Team; distinct colors per control)."""
    tr = DS / "v3-w3-trading"
    st = load_json(tr / "stress.json")["scenarios"]["1x"]["accounts"]
    specs = [
        ("Fixed_Rank_Rule", "固定排名 / 单经理", COL_BLUE, "-", 2.2),
        ("Exposure_Matched_Rule", "等敞口对照", COL_AMBER, "--", 2.4),
        ("Full_Agent_Team", "五角色团队 (本文)", OUR_MAIN, "-", 2.8),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.axvspan(pd.Timestamp("2020-01-20"), pd.Timestamp("2020-03-31"), color="#E2E8F0", alpha=0.60, zorder=0)
    ax.text(pd.Timestamp("2020-02-24"), 106, "疫情冲击", ha="center", va="top", fontsize=9.5, color=COL_CSI, fontweight="bold")
    for k, lbl, col, ls, lw in specs:
        df = pd.read_csv(tr / st[k]["nav_file"], parse_dates=["date"]).set_index("date")
        exp = df["exposure"] if "exposure" in df.columns else (1 - df["cash_cny"] / df["equity_cny"])
        ax.plot(df.index, exp * 100, label=lbl, color=col, linestyle=ls, linewidth=lw)

    ax.set_ylim(-4, 110)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    clean_ax(ax, ylabel="股票仓位 (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=10.0, ncol=3)
    save_fig(fig, "12_trading_exposure.png")


def chart_13_attribution_waterfall():
    """Single waterfall bar chart: Exposure vs Selection return attribution."""
    attr = load_json(DS / "v3-w3-trading" / "attribution.json")
    timing = attr["exposure"] * 100
    selection = attr["selection_execution"] * 100
    total = attr["total"] * 100

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.bar([0, 1, 2], [timing, selection, total], bottom=[0, timing, 0],
           width=0.50, color=[COL_AMBER, COL_BLUE, OUR_MAIN], alpha=0.94)
    ax.axhline(0, color=COL_CSI, linewidth=1.1)
    ax.plot([0.25, 0.75], [timing, timing], color=COL_GRAY, linestyle="--", linewidth=1.1)
    ax.plot([1.25, 1.75], [total, total], color=COL_GRAY, linestyle="--", linewidth=1.1)

    ax.text(0, timing / 2, f"{timing:+.2f} pp\n(68.5%)", ha="center", va="center", color="white", fontsize=11.5, fontweight="bold")
    ax.text(1, timing + selection / 2, f"{selection:+.2f} pp\n(31.5%)", ha="center", va="center", color="white", fontsize=11.0, fontweight="bold")
    ax.text(2, total / 2, f"{total:+.2f} pp", ha="center", va="center", color="white", fontsize=12.0, fontweight="bold")

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["仓位择时", "选股执行", "总收益差"], fontsize=12, fontweight="bold")
    ax.set_ylim(-26.5, 2.5)
    clean_ax(ax, ylabel="相对固定排名收益差 (pp)")
    save_fig(fig, "13_attribution_waterfall.png")


def chart_14_hallucination_rate():
    """Single vertical bar chart: Citation hallucination rate (Steel Blue = Single PM, Red = Ours)."""
    tq = load_json(DS / "v3-w3-trading" / "trading-quality.json")
    h_s = tq["Single_Agent_PM"]["hallucination_rate"] * 100
    h_t = tq["Full_Agent_Team"]["hallucination_rate"] * 100

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.bar([0, 1], [h_s, h_t], width=0.46, color=[COL_BLUE, OUR_MAIN], alpha=0.95)
    ax.text(0, h_s + 0.35, f"{h_s:.2f}%", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=COL_BLUE)
    ax.text(1, h_t + 0.35, f"{h_t:.2f}%", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=OUR_MAIN)

    ax.annotate("-77.6%", xy=(1, h_t + 1.5), xytext=(0.5, 6.2),
                arrowprops=dict(arrowstyle="->", color=COL_CSI, lw=1.8),
                ha="center", fontsize=12.5, fontweight="bold", color=COL_CSI)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["单经理 (消融)", "五角色辩论 (本文)"], fontsize=11.8)
    ax.get_xticklabels()[1].set_fontweight("bold")
    ax.get_xticklabels()[1].set_color(OUR_MAIN)
    ax.set_ylim(0, 10.6)
    clean_ax(ax, ylabel="事实引用错误率 (%)")
    save_fig(fig, "14_hallucination_rate.png")


def chart_15_covid_drawdown():
    """Single horizontal bar chart: 2020 COVID shock max drawdown (Red = Ours; distinct colors per control)."""
    slices = load_json(DS / "v3-w3-trading" / "stress.json")["scenarios"]["1x"]["slices"]
    accs = [
        ("CSI300_BH", "沪深 300", COL_CSI, False),
        ("Fixed_Rank_Rule", "固定排名 / 单经理", COL_BLUE, False),
        ("Exposure_Matched_Rule", "等敞口对照", COL_AMBER, False),
        ("Full_Agent_Team", "五角色团队 (本文)", OUR_MAIN, True),
    ]
    mdds = [abs(slices[f"accounts/{k}"]["2020_COVID_Shock"]["max_drawdown"]) * 100 for k, _, _, _ in accs]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y = np.arange(len(accs))
    ax.barh(y, mdds, height=0.52, color=[c for _, _, c, _ in accs], alpha=0.94)
    for i, (m, (_, _, col, is_ours)) in enumerate(zip(mdds, accs)):
        ax.text(m + 0.4, i, f"-{m:.2f}%", va="center", ha="left",
                fontsize=11.5, fontweight="bold" if is_ours else "normal",
                color=OUR_MAIN if is_ours else COL_CSI)

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl, _, _ in accs], fontsize=11.3)
    for tick, (_, _, _, is_ours) in zip(ax.get_yticklabels(), accs):
        tick.set_fontweight("bold" if is_ours else "normal")
        tick.set_color(OUR_MAIN if is_ours else "#334155")

    ax.set_xlim(0, 19.5)
    clean_ax(ax, xlabel="2020 疫情冲击最大回撤幅度 (%)", grid_axis="x")
    save_fig(fig, "15_covid_drawdown.png")


def chart_16_risk_markout():
    """Single bar chart: Monthly Risk Officer 20-day ex-post gross impact."""
    ri = load_json(DS / "v3-w3-trading" / "risk-interventions.json")
    by_month = defaultdict(float)
    for ev in ri:
        val = ev.get("hypothetical_gross_risk_effect_cny")
        if val is not None:
            by_month[ev["decision_date"][:7]] += val

    months = sorted(by_month.keys())
    vals = [by_month[m] / 1000.0 for m in months]
    cols = [COL_TEAL if v >= 0 else OUR_MAIN for v in vals]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    x = np.arange(len(months))
    ax.bar(x, vals, width=0.66, color=cols, alpha=0.93)
    ax.axhline(0, color=COL_CSI, linewidth=1.0)

    for idx, m in enumerate(months):
        if m in ("2019-03", "2019-05", "2020-01", "2020-03", "2020-07"):
            v = vals[idx]
            va, off = ("bottom", 1.2) if v >= 0 else ("top", -1.4)
            ax.text(idx, v + off, f"{v:+.1f}k", ha="center", va=va, fontsize=10,
                    fontweight="bold", color=COL_TEAL if v >= 0 else OUR_MAIN)

    ax.set_xticks(x)
    ax.set_xticklabels([m[2:] for m in months], fontsize=9.0, rotation=45, ha="right")
    ax.set_ylim(-55, 22)
    clean_ax(ax, ylabel="20 日事后毛影响（千元）", xlabel="调仓月份")
    ax.legend(
        handles=[
            Patch(facecolor=COL_TEAL, label="避险正效应"),
            Patch(facecolor=OUR_MAIN, label="踏空负效应"),
        ],
        loc="lower left", frameon=False, fontsize=10.2
    )
    save_fig(fig, "16_risk_markout.png")


def main():
    chart_01_architecture()
    chart_02_rolling_windows()
    chart_03_w3_oos_returns()
    chart_04_w3_split_ir()
    chart_05_quintile_monotonicity()
    chart_06_rank_ic_horizons()
    chart_07_cross_window_returns()
    chart_08_cross_window_ir()
    chart_09_crisis_excess()
    chart_10_cost_sensitivity()
    chart_11_trading_nav()
    chart_12_trading_exposure()
    chart_13_attribution_waterfall()
    chart_14_hallucination_rate()
    chart_15_covid_drawdown()
    chart_16_risk_markout()
    print("All 16 color-coded single-panel figures generated cleanly.")


if __name__ == "__main__":
    main()
