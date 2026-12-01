"""Write a portable report from the recorded experiment and its daily NAV files."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path


ARM_NAMES = {
    "seed": "原始五日反转", "smooth5": "平滑五日反转",
    "random": "随机搜索", "blind": "无指标反馈",
    "feedback": "真实反馈", "shuffled": "打乱反馈",
}


def _metric(metrics, name, fmt=".3f"):
    value = (metrics or {}).get(name)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return format(value, fmt)
    return "—"


def _formula_text(formula):
    if not isinstance(formula, dict):
        return "—"
    # Only print the four public DSL fields; invalid proposal payloads can include
    # unrelated model output. Keep the archive as the full source of proposals.
    fields = ("kind", "window", "smooth", "lag")
    return json.dumps({k: formula[k] for k in fields if k in formula},
                      ensure_ascii=False, separators=(", ", ": "))


def _plot_nav(output, results):
    curves = {}
    for arm, result in results.items():
        name = result.get("nav_file")
        if not name or Path(name).is_absolute():
            continue
        path = (output / name).resolve()
        if not path.is_relative_to(output.resolve()) or not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not {"date", "nav"}.issubset(reader.fieldnames or []):
                continue
            points = [(date.fromisoformat(row["date"]), float(row["nav"])) for row in reader]
        if points:
            curves[arm] = points
    if not curves:
        return False

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    styles = {
        "seed": ("#575e66", "--"), "smooth5": ("#a85c00", ":"),
        "random": ("#237142", "-."), "blind": ("#6851a6", "--"),
        "feedback": ("#0b6288", "-"), "shuffled": ("#a13a51", ":"),
    }
    for arm, points in curves.items():
        dates, navs = zip(*points)
        color, style = styles.get(arm, (None, "-"))
        ax.plot(dates, navs, label=arm, color=color, linestyle=style, linewidth=1.6)
    locator = AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    ax.set(title="Out-of-sample portfolio value", ylabel="Net asset value (initial = 1)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(ncol=3, frameon=False)
    figure.savefig(output / "nav.png", dpi=150)
    return True


def _replay(arm, trials):
    first = next((t for t in trials if t.get("arm") == arm and t.get("round") == 1
                  and t.get("status") == "ok"), None)
    second = next((t for t in trials if t.get("arm") == arm and t.get("round") == 2
                   and t.get("status") == "ok"), None)
    if first is None or second is None:
        return []
    lines = [f"### {ARM_NAMES[arm]}", "",
             "以下各取同组前两轮中第一条有效提案。每轮的开发期指标均来自该候选自己的回测。", ""]
    for record in (first, second):
        metrics = record.get("metrics") or {}
        detail = [f"第 {record['round']} 轮", f"公式 `{_formula_text(record.get('formula'))}`"]
        if "rank_ic" in metrics:
            detail.append("开发期 RankIC " + _metric(metrics, "rank_ic", ".4f"))
        if "turnover" in metrics:
            detail.append("日均换手 " + _metric(metrics, "turnover", ".2%"))
        lines.append("- " + "，".join(detail) + "。")
    review = second.get("review")
    if isinstance(review, str) and review.strip():
        lines.extend(["", "第 2 轮评审意见原文", "", *[f"> {line}" for line in review.splitlines()]])
    if "delivered_feedback" in second:
        digest = second["delivered_feedback"]
        lines.extend(["", "<details><summary>查看第 2 轮实际收到的历史记录</summary>", "",
                      "以下指标保留传入时与公式的对应关系。", "",
                      "```json", json.dumps(digest, indent=2, ensure_ascii=False), "```", "", "</details>"])
    return [*lines, ""]


def _usage_table(usage):
    lines = ["### 模型调用与 token 用量", "",
             "| 组别 | 评审调用 | 提案调用 | 输入 token | 输出 token | 总 token | 有总量记录的调用 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, rounds in usage.items():
        calls = [(stage, record[stage]) for record in rounds for stage in ("review", "propose")
                 if isinstance(record.get(stage), dict)]
        stages = Counter(stage for stage, _ in calls)
        inputs, outputs, totals = [], [], []
        for _, call in calls:
            in_tokens = call.get("input_tokens", call.get("prompt_tokens"))
            out_tokens = call.get("output_tokens", call.get("completion_tokens"))
            total = call.get("total_tokens")
            if isinstance(in_tokens, int):
                inputs.append(in_tokens)
            if isinstance(out_tokens, int):
                outputs.append(out_tokens)
            if isinstance(total, int):
                totals.append(total)
            elif isinstance(in_tokens, int) and isinstance(out_tokens, int):
                totals.append(in_tokens + out_tokens)
        # Partial reports must not read as a whole-arm token total.
        amounts = [str(sum(counts)) if len(counts) == len(calls) else "—"
                   for counts in (inputs, outputs, totals)]
        row = [ARM_NAMES.get(arm, arm), str(stages["review"]), str(stages["propose"]), *amounts,
               f"{len(totals)}/{len(calls)}"]
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(["", "有调用缺少某类用量时，对应列显示“—”。", ""])
    return lines


def write_report(output: Path, summary: dict, trials: list[dict]) -> None:
    """Create README.md and a NAV chart next to the run's portable result files."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provider = summary.get("provider") or {}
    config = summary.get("config") or {}
    results = summary.get("results") or {}
    lines = ["# 因子研究 Agent 实验报告", ""]
    if provider.get("is_llm") is False:
        lines += ["**规则演示模式（未调用大语言模型）**。候选由程序生成，本次结果用于检验研究流程。", ""]
    elif provider.get("is_llm") is True:
        lines += [f"本次实验使用大语言模型 `{provider.get('model', '未记录')}` 生成候选公式。", ""]

    if config.get("periods"):
        lines += ["## 实验设置", "", "| 区间 | 起止日期 |", "|---|---|"]
        for key, label in [("development", "开发"), ("validation", "验证"), ("test", "样本外测试")]:
            interval = config["periods"].get(key)
            if interval:
                lines.append(f"| {label} | {interval[0]} 至 {interval[1]} |")
        lines.append("")
    if config.get("rounds") and config.get("batch_size"):
        lines += [f"每个搜索组计划提出 {config['rounds']} 轮候选，每轮 {config['batch_size']} 个。", ""]
    if results and trials:
        lines += ["各搜索组从同一批种子公式开始。真实反馈组获得候选的开发期指标，打乱反馈组在同一轮内重排指标与公式的对应关系，无指标组只获得历史公式和运行状态。随机组从相同的公式空间抽样。", "",
                  "候选仅按验证集费后夏普选优，夏普相同时取日均换手较低者。选定的公式冻结后，再分别计算测试期净值。", ""]

    if results:
        lines.extend(["## 样本外组合表现", "",
                      "| 组别 | 验证夏普 | 测试 RankIC | 费后年化收益 | 测试费后夏普 | 最大回撤 | 日均换手 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for arm, result in results.items():
            test = result.get("test")
            row = [f"{ARM_NAMES.get(arm, arm)} (`{arm}`)", _metric(result.get("validation"), "sharpe", ".2f"),
                   _metric(test, "rank_ic", ".4f"), _metric(test, "annual_return", ".2%"),
                   _metric(test, "sharpe", ".2f"), _metric(test, "max_drawdown", ".2%"),
                   _metric(test, "turnover", ".2%")]
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", "年化收益按 252 个交易日复利折算。夏普使用日费后收益，最大回撤以负值表示。短区间的年化读数对起止日期敏感。", ""]
        feedback_sharpe = (results.get("feedback", {}).get("test") or {}).get("sharpe")
        if isinstance(feedback_sharpe, (float, int)) and math.isfinite(feedback_sharpe):
            differences = []
            for other in ("blind", "shuffled", "random", "smooth5"):
                baseline = (results.get(other, {}).get("test") or {}).get("sharpe")
                if isinstance(baseline, (float, int)) and math.isfinite(baseline):
                    differences.append(f"相对{ARM_NAMES[other]}组 {feedback_sharpe - baseline:+.3f}")
            if differences:
                lines += ["本次测试期真实反馈组的费后夏普差值为" + "，".join(differences) + "。", ""]
        if _plot_nav(output, results):
            lines += ["![各组样本外费后净值](nav.png)", ""]
        lines += ["### 各组选定的公式", ""]
        for arm, result in results.items():
            if result.get("formula"):
                lines.append(f"- {ARM_NAMES.get(arm, arm)}　`{_formula_text(result['formula'])}`")
        lines.append("")

    if trials:
        lines += ["## 实际搜索预算", "", "| 组别 | 全部尝试 | 有效 | 非法 | 重复 | 错误 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm in dict.fromkeys(t["arm"] for t in trials if t.get("arm")):
            records = [t for t in trials if t.get("arm") == arm]
            statuses = Counter(t.get("status") for t in records)
            counts = [len(records), *(statuses[tag] for tag in ("ok", "invalid", "duplicate", "error"))]
            lines.append("| " + " | ".join([ARM_NAMES.get(arm, arm), *map(str, counts)]) + " |")
        lines.append("")
    if summary.get("usage") and provider.get("is_llm") is True:
        lines.extend(_usage_table(summary["usage"]))
    replay = [line for arm in ("feedback", "shuffled", "blind") for line in _replay(arm, trials)]
    if replay:
        lines += ["## 前两轮实验回放", "", *replay]

    sources = [f"[{title}]({file})" for file, title in
               (("summary.json", "全部指标"), ("trials.json", "逐条实验记录"), ("frozen.json", "冻结的公式"))
               if (output / file).is_file()]
    if sources:
        lines += ["原始记录见 " + "、".join(sources) + "。", ""]
    (output / "README.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
