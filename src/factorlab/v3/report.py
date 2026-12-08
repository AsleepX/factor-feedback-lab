"""Build evidence-linked experiment reports from the locally recomputed accounts."""
from collections import Counter
from pathlib import Path

from factorlab.experiment import dump, read
from .execution_v3 import exposure_gaps


def _fmt(v, percent=False):
    if v is None:
        return "—"
    return f"{v:.2%}" if percent else f"{v:.3f}"


def select_risk_case(events):
    """First registered high-volatility veto, scale-down or newly lowered equity cap."""
    return next((r for r in events if r["vol_label"] == "HIGH_VOL_STRESS" and (
        r["action"] in {"VETO", "SCALE_DOWN", "LOWER_CAP"}
        or r["portfolio_equity_cap"] < r["previous_cap"])), None)


def _trading_quality(accounts):
    result = {}
    for name, book in accounts.items():
        sessions = book["sessions"]
        orders = [o for s in sessions for o in s["orders"]]
        citations = [s["decision"]["audit"] for s in sessions if "audit" in s["decision"]]
        claims = sum(item["n_claims"] for item in citations)
        errors = sum(item["n_errors"] for item in citations)
        reasons = {}
        for o in orders:
            if o["status"] in {"partial", "rejected"}:
                key = o.get("rejection_reason") or "unspecified"
                reasons[key] = reasons.get(key, 0) + 1
        result[name] = {"sessions": len(sessions), "submitted_orders": len(orders),
                        "partial_or_rejected": reasons, "claims": claims, "incorrect_claims": errors,
                        "hallucination_rate": errors/claims if claims else None,
                        "grounding_score": 1-errors/claims if claims else None,
                        "fail_closed_sessions": sum("decision_error" in s["decision"].get("trace", {})
                                                    for s in sessions)}
        # Older ledgers have only the number of intended lines. Do not infer submissions from fills.
        flow = {"decision_order_lines": len(orders), "exchange_submitted": None,
                "pre_exchange_rejected": None, "exchange_zero_fills": None, "exchange_partial_fills": None,
                "exchange_zero_fill_rate": None, "exchange_partial_fill_rate": None,
                "exchange_zero_fills_by_reason": None, "exchange_partial_fills_by_reason": None,
                "pre_exchange_rejections_by_reason": None}
        if all("exchange_submitted" in o for o in orders):
            exchange_orders = [o for o in orders if o["exchange_submitted"]]
            pre = [o for o in orders if not o["exchange_submitted"]]
            unfilled = [o for o in exchange_orders if o["status"] == "rejected"]
            partial = [o for o in exchange_orders if o["status"] == "partial"]
            n = len(exchange_orders)
            flow.update(exchange_submitted=n, pre_exchange_rejected=len(pre),
                        exchange_zero_fills=len(unfilled), exchange_partial_fills=len(partial),
                        exchange_zero_fill_rate=len(unfilled) / n if n else None,
                        exchange_partial_fill_rate=len(partial) / n if n else None,
                        exchange_zero_fills_by_reason=dict(Counter(o["rejection_reason"] for o in unfilled)),
                        exchange_partial_fills_by_reason=dict(Counter(o["rejection_reason"] for o in partial)),
                        pre_exchange_rejections_by_reason=dict(Counter(o["rejection_reason"] for o in pre)))
        result[name]["order_flow"] = flow
        reviewed = [s for s in sessions if "risk_binding" in s["decision"]]
        if reviewed:
            result[name]["cap_feasibility"] = {
                "reviewed_sessions": len(reviewed),
                "constrained_at_signal": [s["snapshot"]["signal_date"] for s in reviewed
                                          if s["decision"]["risk_binding"]["signal_status"] == "constrained"],
                "above_at_execution": [s["execution_date"] for s in reviewed
                                       if s["risk_execution"]["execution_status"] == "above_cap"],
                "max_projected_excess": max(s["decision"]["risk_binding"]["projected_excess"] for s in reviewed),
                "max_execution_excess": max(s["risk_execution"]["actual_excess"] for s in reviewed),
                "cap_liquidation_orders": sum(len(s["decision"]["risk_binding"]["additional_sales"]) for s in reviewed),
            }
    return result


def write_report(out: Path, study: Path, market, cfg, identity):
    from .config import verify_freeze

    frozen = verify_freeze(study)
    archive = read(study / "archive.json")
    usage = read(out / "usage.json")
    lines = [f"# {cfg['name']} 实验记录", "",
             f"调用方式为 {identity['provider']}，模型标识为 {identity['model']}。"]
    if not identity["is_llm"]:
        lines.append("本次使用确定性演示响应。数值来自真实行情上的 Qlib 模拟撮合。")
    lines += ["", "| 搜索组 | 提案预算 | 有效 | 无效或重复 |", "|---|---:|---:|---:|"]
    for arm, rows in archive.items():
        count = sum(r["status"] == "ok" for r in rows)
        lines.append(f"| {arm} | {len(rows)} | {count} | {len(rows)-count} |")
    if (out / "out-of-sample.json").exists():
        results = read(out / "out-of-sample.json")["test"]
        lines += ["", "## 样本外因子表现", "",
                  "| 策略 | 费后区间收益 | 相对沪深300收益 | 净 IR | RankIC | 最大回撤 | DSR |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, m in results.items():
            b = m["benchmarks"]["SH000300"] or {}
            values = [_fmt(m["period_return"], True), _fmt(b.get("excess_period_return"), True),
                      _fmt(m["information_ratio"]), _fmt(m["rank_ic"]),
                      _fmt(m["max_drawdown"], True), _fmt(m["dsr"])]
            lines.append(f"| {name} | " + " | ".join(values) + " |")
    cases = {}
    case_id = frozen.get("research_case_id")
    if case_id:
        rows = archive["Evo_SelfImproving"]
        row = next(r for r in rows if r["id"] == case_id)
        cases["research"] = {"rule": cfg["cases"][0], "selected": row,
                             "performance_key": "research_case" if row["status"] == "ok" else None}
    else:
        cases["research"] = {"rule": cfg["cases"][0], "selected": None}
    if (out / "accounts.json").is_file():
        accounts = read(out / "accounts.json")
        quality = _trading_quality(accounts)
        dump(out / "trading-quality.json", quality)
        lines += ["", "## 交易对照", "", "| 账户 | 费后收益 | 平均仓位 | 最大回撤 |", "|---|---:|---:|---:|"]
        for name, account in accounts.items():
            m = account["metrics"]
            lines.append(f"| {name} | {_fmt(m.get('period_return'),True)} | "
                         f"{_fmt(m.get('avg_exposure'),True)} | {_fmt(m.get('max_drawdown'),True)} |")
        r = {k: v["metrics"].get("period_return") for k,v in accounts.items()}
        total = r["Full_Agent_Team"] - r["Fixed_Rank_Rule"]
        timing = r["Exposure_Matched_Rule"] - r["Fixed_Rank_Rule"]
        selection = r["Full_Agent_Team"] - r["Exposure_Matched_Rule"]
        matching = exposure_gaps(accounts)
        dump(out / "attribution.json", {"total": total, "exposure": timing, "selection_execution": selection,
                                        "additivity_residual": total-timing-selection, "exposure_matching": matching})
        n = matching["decision_count"]
        missed = len(matching["actual"]["at_or_above_threshold"])
        lines += ["", f"{n} 次调仓中有 {n-missed} 次的成交后股票仓位相差小于 3 个百分点，"
                      f"最大差距为 {_fmt(matching['actual']['max_abs_gap'],True)}。"
                      "仓位差会影响选股与执行部分的解释。[逐次仓位对照](attribution.json)"]
        cap = quality["Full_Agent_Team"].get("cap_feasibility")
        if cap:
            lines += ["", f"风控审查 {cap['reviewed_sessions']} 次。按信号日价格和可卖手数测算，"
                      f"{len(cap['constrained_at_signal'])} 次受约束未能达到仓位上限。"
                      f"系统为执行上限新增 {cap['cap_liquidation_orders']} 笔卖单。按成交日收盘价计算，"
                      f"{len(cap['above_at_execution'])} 次仓位高于上限，最大超出 "
                      f"{_fmt(cap['max_execution_excess'], True)}。[风控上限核对](trading-quality.json)"]
        lines += ["", f"团队相对固定规则的收益差为 {_fmt(total,True)}。以匹配目标仓位的机械账户拆解，"
                      f"仓位部分为 {_fmt(timing,True)}，选股与执行部分为 {_fmt(selection,True)}。"]
        sessions = accounts["Full_Agent_Team"]["sessions"]
        positive = [i for i,s in enumerate(sessions) if any(
            o.get("filled_shares", 0) > 0 and o["side"] == "buy" for o in s["orders"])]
        sale = next(((s,o) for s in sessions[positive[0]+1:] for o in s["orders"]
                     if o["side"] == "sell" and o.get("filled_shares", 0) > 0), None) if positive else None
        cases["first_sale"] = {"rule":cfg["cases"][1], "session": sale[0] if sale else None,
                               "fill": sale[1] if sale else None}
        from .agent_team import risk_interventions
        interventions = risk_interventions(market, sessions, cfg["periods"]["test"])
        dump(out / "risk-interventions.json", interventions)
        cases["risk"] = {"rule":cfg["cases"][2], "selected":select_risk_case(interventions)}
    dump(out / "cases.json", cases)
    lines += ["", f"日志记录 {usage['attempts']} 次请求尝试，输入 {usage['input_tokens']} token，"
                  f"输出 {usage['output_tokens']} token。"]
    if (out / "stress.json").exists():
        lines += ["", "[成本与危机窗口明细](stress.json)"]
    lines += ["", "[预登记与运行环境](manifest.json) · [案例](cases.json) · [调用日志](journal/)"]
    (out / "README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
