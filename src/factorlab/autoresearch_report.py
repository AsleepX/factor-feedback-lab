"""Build the Chinese experiment report from the recorded research and execution ledgers."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from .report import _metric


def _table(headers, rows):
    def render(values):
        return "| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in values) + " |"
    return [render(headers), render(["---"] * len(headers)), *(render(r) for r in rows), ""]


def _as_json(obj):
    return ["```json", json.dumps(obj, indent=2, ensure_ascii=False), "```", ""]


def _metric_rows(entries):
    return _table(["组合或因子", "RankIC", "费后年化收益", "费后夏普", "最大回撤", "日均换手"],
                  [(name, _metric(m, "rank_ic", ".4f"), _metric(m, "annual_return", ".2%"),
                    _metric(m, "sharpe", ".3f"), _metric(m, "max_drawdown", ".2%"),
                    _metric(m, "turnover", ".2%")) for name, m in entries])


def _formula(tree):
    if "field" in tree:
        return tree["field"]
    if "arg" in tree:
        args = [_formula(tree["arg"])]
        if "window" in tree:
            args.append(str(tree["window"]))
    else:
        args = [_formula(tree["left"]), _formula(tree["right"])]
    return f"{tree['op']}({', '.join(args)})"


def _journal_links(output, key):
    paths = sorted((output / "journal").glob(f"{key}-*.json"))
    if not paths:
        return []
    return ["原始请求与响应见 " + "、".join(
        f"[{p.stem}]({p.relative_to(output).as_posix()})" for p in paths) + "。", ""]


def _version_journal(output, versions, freeze):
    if not versions:
        return []
    lines = ["## 研究员的因子修订记录", ""]
    rows = []
    for version in versions:
        version_id = version["id"]
        dev = version.get("development") or {}
        valid = (freeze.get("validation") or {}).get(version_id) or {}
        rows.append((version_id, version.get("parent") or "起始版本",
                     _metric(dev, "rank_ic", ".4f"), _metric(dev, "sharpe"),
                     _metric(dev, "turnover", ".2%"), _metric(valid, "sharpe")))
    lines += _table(["版本", "父版本", "开发 RankIC", "开发费后夏普", "开发日均换手", "验证费后夏普"], rows)
    for version in versions:
        lines += [f"### {version['id']}", ""]
        if version.get("program"):
            lines += [f"因子程序　`{_formula(version['program'])}`", ""]
        for field, title in (("hypothesis", "假设"), ("diagnosis", "研究员诊断"), ("change", "修改依据")):
            if version.get(field):
                lines += [f"**{title}**　{version[field]}", ""]
        parent = next((v for v in versions if v["id"] == version.get("parent")), {})
        evidence_key = version.get("evidence_key")
        observations = (parent.get("diagnostics") or {}).get("observations") or {}
        if evidence_key in observations:
            lines += [f"本版引用的父版本诊断值为 `{evidence_key}` = `{observations[evidence_key]}`。", ""]
        if version.get("diagnostics"):
            lines += ["<details><summary>查看开发期诊断工具的实测输出</summary>", "",
                      *_as_json(version["diagnostics"]), "</details>", ""]
        if version.get("expression"):
            lines += ["<details><summary>查看编译后的 Qlib 表达式</summary>", "",
                      "```text", version["expression"], "```", "", "</details>", ""]
        if version.get("diff"):
            baseline = "父版本" if version.get("parent") else "五日反转起点"
            lines += [f"<details><summary>查看相对{baseline}的语法树变化</summary>", "",
                      "```diff", version["diff"], "```", "", "</details>", ""]
        lines.extend(_journal_links(output, f"{version['id']}-review"))
        lines.extend(_journal_links(output, f"{version['id']}-author"))
    return lines


def _plot_nav(output, portfolios):
    series = {key: (portfolios.get(key) or {}).get("daily_nav") for key in ("agent", "fixed")}
    if not any(series.values()):
        return False

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.4, 4.4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for key, label, color, style in (("agent", "Portfolio agent", "#086a83", "-"),
                                     ("fixed", "Fixed ranking rule", "#af5629", "--")):
        if series[key]:
            dates = [date.fromisoformat(row["date"]) for row in series[key]]
            ax.plot(dates, [row["nav"] for row in series[key]], label=label,
                    color=color, linestyle=style, linewidth=1.9)
    locator = AutoDateLocator(minticks=3, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    ax.set(ylabel="Net asset value", title="Held-out portfolios after trading fees")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.24)
    fig.savefig(output / "nav.png", dpi=150)
    return True


def _case_report(output, case, shortlist=None):
    if not case:
        return []
    lines = ["## 从指令到成交的逐笔案例", ""]
    if case.get("selector"):
        lines += [f"案例选取记录　{case['selector']}", ""]
    fill = case.get("fill") or {}
    if not fill:
        if case.get("status"):
            lines += [f"执行记录状态　{case['status']}", ""]
        return lines
    instrument = fill["instrument"]
    signal_date, executed = case.get("signal_date"), case.get("execution_date")
    lines += [f"**{instrument}**　信号日 {signal_date}，Qlib 模拟执行日 {executed}。", ""]
    inputs = case.get("input") or {}
    candidate = inputs.get("candidate") or inputs
    observed = [(label, _metric(candidate, key, fmt)) for label, key, fmt in (
        ("本期因子排名", "rank", ".0f"), ("上期因子排名", "previous_rank", ".0f"),
        ("本期因子值", "score", ".6f"), ("上期因子值", "previous_score", ".6f"),
        ("信号日收盘价（元）", "close_cny", ",.4f"), ("信号日持股（股）", "held_shares", ",.2f"),
        ("信号日仓位", "holding_weight", ".2%"), ("仅按单票仓位估算的买入上限（手）", "max_buy_lots", ",.0f"),
        ("可以卖出的手数上限", "max_sell_lots", ",.0f")) if candidate.get(key) is not None]
    if inputs.get("previous_date"):
        lines += [f"前一交易日的排名和因子值取自 {inputs['previous_date']}。", ""]
    observed += [(label, _metric(inputs, key, ",.2f")) for key, label in
                 (("cash_cny", "信号日可用现金（元）"), ("equity_cny", "信号日总资产（元）")) if key in inputs]
    if observed:
        lines += _table(["下单时可见的数据", "数值"], observed)

    if shortlist and (candidate.get("rank") is None or candidate["rank"] > shortlist):
        lines += [f"该持仓位于可买入的前 {shortlist} 名之外，本次只允许保留或卖出。", ""]

    decision = case.get("decision") or {}
    if decision.get("rationale"):
        lines += [f"**组合经理给出的理由**　{decision['rationale']}", ""]
    intent = next((order for order in (decision.get("orders") or [])
                   if order.get("instrument") == instrument and order.get("side") == fill.get("side")), {})
    if intent.get("reason") or fill.get("reason"):
        lines += [f"**该笔指令的理由**　{intent.get('reason') or fill['reason']}", ""]
    side = {"buy": "买入", "sell": "卖出"}.get(fill.get("side"), fill.get("side", "—"))
    lines += _table(["证券", "方向", "指令手数", "实际成交（股）", "成交价（元）", "成交金额（元）", "费用（元）", "状态"],
                    [(instrument, side, intent.get("quantity_lots", fill.get("quantity_lots", "—")),
                      _metric(fill, "filled_shares", ",.2f"), _metric(fill, "fill_price_cny", ",.4f"),
                      _metric(fill, "trade_value_cny", ",.2f"),
                      _metric(fill, "fee_cny", ",.2f"), fill.get("status", "—"))])
    if decision:
        lines += ["<details><summary>查看该日完整原始组合指令</summary>", "", *_as_json(decision), "</details>", ""]
    if signal_date:
        lines.extend(_journal_links(output, f"portfolio-{signal_date}"))
    if (output / "trade-case.json").is_file():
        lines += ["该笔交易的原始决策快照、模拟成交和两个账户时点见[逐笔案例账本](trade-case.json)。", ""]

    position = case.get("position") or {}
    if position:
        lines += ["### 该证券的持仓核对", "", *_table(
            ["证券", "信号日股数", "公司行动调整", "执行日成交前股数", "净成交股数", "预计成交后股数", "账本成交后股数", "股数差额"],
            [(position.get("instrument", instrument),
              *(_metric(position, key, ",.2f") for key in ("signal_date_shares", "corporate_action_delta_shares", "shares_before", "filled_share_delta",
                      "expected_shares_after", "shares_after", "difference_shares")))])]
    reconciliation = case.get("reconciliation") or {}
    if reconciliation:
        lines += ["### 全账户当日现金核对", "",
                  "按当日全部成交计算。期初现金加卖出金额、减买入金额和交易费用，得到应有的期末现金。", ""]
        values = [(title, _metric(reconciliation, key, ",.2f")) for key, title in
                  (("cash_before_cny", "成交前现金"), ("sales_cny", "卖出成交金额"),
                   ("purchases_cny", "买入成交金额"), ("fees_cny", "当日全部费用"),
                   ("calculated_cash_after_cny", "计算所得期末现金"), ("reported_cash_after_cny", "账本期末现金"),
                   ("difference_cny", "现金差额")) if key in reconciliation]
        lines += _table(["现金项目", "人民币元"], values)
    return lines


def _session_log(sessions):
    rows = []
    for session in sessions:
        decision = session["decision"]
        orders = session["orders"]
        executed = [o for o in orders if (o.get("filled_shares") or 0) > 0]
        rows.append((decision["signal_date"], session["execution_date"], len(decision["orders"]),
                     sum(o.get("side") == "buy" for o in executed),
                     sum(o.get("side") == "sell" for o in executed),
                     f"{sum(o['fee_cny'] for o in executed):,.2f}"))
    return ["<details><summary>查看组合经理每个决策日的成交</summary>", "",
            *_table(["信号日", "执行日", "指令数", "买入成交笔数", "卖出成交笔数", "总费用（元）"], rows),
            "</details>", ""] if rows else []


def write_report(output: Path, research: dict, portfolios: dict) -> None:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = research.get("config") or {}
    freeze = research.get("freeze") or {}
    winner = freeze.get("winner")
    lines = ["# 自主因子研究与组合决策回测", ""]
    provider = research.get("provider") or {}
    if provider.get("is_llm") is False:
        lines += ["本次使用规则演示模式，未调用大语言模型。", ""]
    elif provider.get("model"):
        lines += [f"模型　`{provider['model']}`", ""]
    if config.get("periods"):
        lines += _table(["历史区间", "开始日期", "结束日期"],
                        [(title, *config["periods"][key]) for key, title in
                         (("development", "开发"), ("validation", "验证"), ("test", "样本外测试"))
                         if key in config["periods"]])
    if winner:
        lines += [f"验证期选定并冻结的因子为 **{winner}**。", ""]
    factor_test = research.get("factor_test") or {}
    selected_sharpe = (factor_test.get("winner") or {}).get("sharpe")
    reference_sharpe = (factor_test.get("seed") or {}).get("sharpe")
    if isinstance(selected_sharpe, (int, float)) and isinstance(reference_sharpe, (int, float)):
        lines += [f"在相同的组合规则下，入选因子相对五日反转的测试期费后夏普差值为 **{selected_sharpe - reference_sharpe:+.3f}**。", ""]
    agent_return = ((portfolios.get("agent") or {}).get("metrics") or {}).get("period_return")
    fixed_return = ((portfolios.get("fixed") or {}).get("metrics") or {}).get("period_return")
    if isinstance(agent_return, (int, float)) and isinstance(fixed_return, (int, float)):
        lines += [f"在相同因子下，组合经理账户相对固定规则账户的区间费后收益差为 **{100 * (agent_return - fixed_return):+.2f} 个百分点**。", ""]
    if "factor_test" in research:
        labels = {"winner": f"入选因子 {winner or ''}", "seed": "五日反转基线"}
        lines += ["## 固定组合规则下的因子对照", "", *_metric_rows(
            [(labels.get(key, key), m) for key, m in research["factor_test"].items()])]
    entries = [(title, portfolios[key]) for key, title in (("agent", "组合经理 Agent"), ("fixed", "固定排名规则"))
               if portfolios.get(key)]
    if entries:
        lines += ["## 使用同一冻结因子的两个账户", ""]
        limits = portfolios.get("limits") or {}
        if {"shortlist_size", "fixed_target_names", "max_orders", "max_position_weight", "max_turnover"} <= limits.keys():
            lines += [f"两账户都从排名前 {limits['shortlist_size']} 的候选中买入，固定规则以排名前 {limits['fixed_target_names']} 只为目标。"
                      f"每次最多提交 {limits['max_orders']} 笔指令，信号日估算的单证券仓位上限为 {limits['max_position_weight']:.0%}，"
                      f"单次买卖总金额上限为当时总资产的 {limits['max_turnover']:.0%}。", ""]
        rows = []
        for title, result in entries:
            m = result.get("metrics") or {}
            rows.append((title, _metric(m, "period_return", ".2%"), _metric(m, "annual_return", ".2%"),
                         _metric(m, "sharpe", ".3f"), _metric(m, "max_drawdown", ".2%"),
                         _metric(m, "turnover", ".2%"), _metric(m, "fees_cny", ",.2f")))
        lines += _table(["账户", "区间费后收益", "年化收益", "夏普", "最大回撤", "日均换手", "交易费用（元）"], rows)
        if config.get("trading", {}).get("initial_cash") is not None:
            lines += [f"两账户各以 {_metric(config['trading'], 'initial_cash', ',.2f')} 元起始现金独立记账。净值使用逐日盯市和实际模拟交易费用；年化口径为 252 个交易日。", ""]
        exposure = []
        for title, result in entries:
            nav = result.get("daily_nav") or []
            if nav and all(day.get("equity_cny", 0) > 0 and "cash_cny" in day for day in nav):
                weights = [1 - day["cash_cny"] / day["equity_cny"] for day in nav]
                exposure.append((title, f"{sum(weights)/len(weights):.2%}", f"{weights[-1]:.2%}"))
        if exposure:
            lines += _table(["账户", "日均股票仓位（含首日现金）", "期末股票仓位"], exposure)
            lines += ["固定规则先卖出掉出前三名的持仓。卖出也占用同次调仓的总成交额度，剩余额度会限制当期买入，因此账户可能持有较多现金。两条净值曲线同时反映持股选择和资金投入比例。", ""]
        if _plot_nav(output, portfolios):
            lines += ["![组合经理与固定规则的样本外费后净值](nav.png)", ""]
        agent_sessions = (portfolios.get("agent") or {}).get("sessions") or []
        if agent_sessions:
            lines += [f"组合经理在本窗口有 {len(agent_sessions)} 个决策日。收益差来自这一次市场路径与这批指令，"
                      "判断跨行情、跨采样的稳定性还需要重复评估。", ""]
        lines += _session_log(agent_sessions)
    lines += _case_report(output, portfolios.get("case") or {}, (portfolios.get("limits") or {}).get("shortlist_size"))
    lines += _version_journal(output, research.get("versions") or [], freeze)
    links = [(path, label) for path, label in (("research.json", "研究日志"), ("portfolios.json", "完整决策与成交账本"),
                                               ("versions.json", "各版语法树和诊断证据"), ("frozen-program.json", "冻结凭据"),
                                               ("factor-nav/winner.csv", "入选因子日净值"), ("factor-nav/seed.csv", "五日反转日净值"),
                                               ("manifest.json", "运行环境和行情指纹"), ("verification.json", "回放核对记录"))
             if (output / path).is_file()]
    if links:
        lines += ["## 原始证据", "",
                  *[f"- [{label}]({path})" for path, label in links], ""]
    (output / "README.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
