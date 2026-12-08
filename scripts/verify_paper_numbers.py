"""Check archived legacy tables and regenerate or independently compare all v3 paper tables."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from factorlab.v3.metrics import paired_block_bootstrap

PAPER = ROOT / "docs/期末论文/课程报告单栏版"
WINDOWS = {"W1": "v3-w1-crash", "W2": "v3-w2-shift", "W3": "v3-w3-ablation"}
LABEL = {"Seed_Rev5": "五日反转", "Random_AST": "随机树", "Linear_AutoResearch": "线性研究",
         "Evo_NoMeta": "进化（固定策略）", "Evo_SelfImproving": "双层进化",
         "orthogonal_pool_ew": "等权池", "orthogonal_pool_icir_ridge": "ICIR 池",
         "CSI300_BH": "沪深 300", "Fixed_Rank_Rule": "固定排名", "Exposure_Matched_Rule": "目标仓位匹配",
         "Single_Agent_PM": "单经理", "Full_Agent_Team": "完整团队"}
SPLITS = {"development": "开发", "validation": "验证", "test": "测试"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def legacy_checks(results, paper):
    """Parse every numeric data cell in the seven original results tables at printed precision."""
    text = (paper / "sections/results.tex").read_text()
    first, second = results / "first-run", results / "autoresearch-v2"
    ablation = read(first / "summary.json")["results"]
    research, books = read(second / "research.json"), read(second / "portfolios.json")
    extra = results / "frozen-factor-extension"
    expected = {}

    def metrics(m):
        return [m["rank_ic"], 100*m["annual_return"], m["sharpe"], 100*m["max_drawdown"], 100*m["turnover"]]

    expected["feedback-ablation"] = [(1, [ablation[key]["validation"]["sharpe"], *metrics(ablation[key]["test"])])
                                     for key in ("blind", "feedback", "shuffled", "random", "seed", "smooth5")]
    expected["program-selection"] = [(2, [v["development"]["rank_ic"], 100*v["development"]["annual_return"],
                                           v["development"]["sharpe"], research["freeze"]["validation"][v["id"]]["sharpe"]])
                                     for v in research["versions"]]
    expected["frozen-factor-control"] = [(1, metrics(research["factor_test"][key])) for key in ("winner", "seed")]
    accounts = [books[k] for k in ("agent", "fixed")]
    account_values = []
    for b in accounts:
        m = b["metrics"]
        exposure = [1 - d["cash_cny"] / d["equity_cny"] for d in b["daily_nav"]]
        filled = sum(o["filled_shares"] > 0 for s in b["sessions"] for o in s["orders"])
        account_values.append([100*m["period_return"], 100*m["annual_return"], m["sharpe"], 100*m["max_drawdown"],
                               100*m["turnover"], 100*np.mean(exposure), 100*exposure[-1], m["fees_cny"], filled])
    expected["monthly-accounts"] = [(1, row) for row in zip(*account_values)]
    case_date = books["case"]["signal_date"]
    session = next(s for s in books["agent"]["sessions"] if s["snapshot"]["signal_date"] == case_date)
    expected["case-order-batch"] = [(2, [o["quantity_lots"], o["filled_shares"], o["fill_price_cny"],
                                          o["trade_value_cny"], o["fee_cny"]]) for o in session["orders"]]
    feedback = pd.read_csv(first / "nav/feedback.csv").net_return
    pairs = [(feedback, pd.read_csv(first / f"nav/{key}.csv").net_return) for key in ("blind", "shuffled", "random")]
    pairs.append(tuple(pd.DataFrame(b["daily_nav"]).net_return for b in accounts))
    expected["paired-return-intervals"] = []
    for a, b in pairs:
        m = paired_block_bootstrap(a, b, seed=20261202)["mean_diff_bps"]
        expected["paired-return-intervals"].append((1, [len(a), m["estimate"], *m["ci95"]]))
    expected["extra"] = []
    for year, data in read(extra / "summary.json")["windows"].items():
        for key in ("winner", "seed"):
            row = metrics(data["metrics"][key])
            row.insert(1, 100*(pd.read_csv(extra / f"{year}-{key}.csv").nav.iloc[-1] - 1))
            expected["extra"].append((2, row))

    count = 0
    for label, rows in expected.items():
        body = text.split(r"\label{tab:" + label + "}", 1)[1].split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
        printed = [line.split("&") for line in body.splitlines() if "&" in line]
        if len(printed) != len(rows):
            raise ValueError(f"Legacy table {label}: row count mismatch")
        for row, (ignore, values) in zip(printed, rows):
            numbers = " ".join(row[ignore:]).replace(r"\,", " ")
            numbers = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", numbers)
            tokens = re.findall(r"[+-]?\d+(?:\.\d+)?", numbers)
            if len(tokens) != len(values):
                raise ValueError(f"Legacy table {label}: numeric column count mismatch ({row[0]})")
            for token, value in zip(tokens, values):
                decimals = len(token.partition(".")[2])
                if abs(float(token) - value) > 0.500001 * 10**(-decimals):
                    raise ValueError(f"Legacy table {label}: {row[0].strip()} prints {token}, archive gives {value}")
                count += 1
    return count


def _fmt(n, digits=3, pct=False):
    if n is None:
        return "—"
    if not math.isfinite(n):
        raise ValueError("Non-finite number in paper evidence")
    rounded = round(n * (100 if pct else 1), digits)
    return f"{rounded or 0:.{digits}f}"


def _table(key, caption, headers, rows):
    if not rows:
        raise ValueError(f"No rows for {key}")
    start = [r"\begin{table}[htbp]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{" + caption + "}", r"\label{tab:v3-" + key + "}",
             r"\begin{tabular}{l" + "r"*(len(headers) - 1) + "}", r"\toprule"]
    return "\n".join([*start, " & ".join(headers) + r" \\", r"\midrule",
                      *[" & ".join(map(str, row)) + r" \\" for row in rows],
                      r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\FloatBarrier", ""])


def validate_real_archive(directory):
    manifest = read(directory / "manifest.json")["data"]
    if not manifest["provider"]["is_llm"] or manifest["provider"]["provider"] == "demo":
        raise ValueError(f"Real-provider evidence required: {directory.name}")
    verification = read(directory / "verification.json")
    if not verification["matched"] or verification["model_calls"] != 0 or not verification["files"]:
        raise ValueError(f"Expected independent zero-model verification for {directory.name}")
    for name, digest in verification["files"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archive differs from replay verification: {directory.name}/{name}")
    return manifest


def _research_tables(directory, window):
    archive = read(directory / "archive.json")
    inside = read(directory / "in-sample.json")
    test = read(directory / "out-of-sample.json")["test"]
    valid = inside["validation"]
    arms = [key for key in LABEL if key in test]
    desc = [(LABEL[k], *[_fmt(d[k]["information_ratio"]) for d in (inside["development"], valid, test)],
             _fmt(test[k]["dsr"]), _fmt(test[k]["rank_ic"], 4), _fmt(test[k]["turnover"], 2, True))
            for k in arms]
    title = window + " 各冻结因子的三段净信息比率及样本外结果"
    tables = [_table(window+"-ablation", title,
                     ["方法", "开发 IR", "验证 IR", "测试 IR", "DSR", "RankIC", r"换手（\%）"], desc)]
    # Both benchmarks are present in every split table; missing benchmark histories stay blank.
    for split, metrics in {**inside, "test": test}.items():
        rows = []
        for key in arms:
            m = metrics[key]
            idx, ew = (m["benchmarks"][b] or {} for b in ("SH000300", "CSI300_EW"))
            rows.append((LABEL[key], _fmt(m["period_return"], 2, True), _fmt(m["annual_return"], 2, True),
                         _fmt(m["sharpe"]), _fmt(m["max_drawdown"], 2, True),
                         _fmt(idx.get("excess_period_return"), 2, True), _fmt(ew.get("excess_period_return"), 2, True),
                         _fmt(ew.get("information_ratio"))))
        tables.append(_table(window+"-"+split, window + " " + SPLITS[split] + "期绝对表现与双基准超额（收益和回撤以百分数计）",
                             ["方法", "区间", "年化", "夏普", "回撤", "对指数", "对等权", "等权 IR"], rows))

    proposals = []
    for k, rows in archive.items():
        accepted = [r for r in rows if r["status"] == "ok"]
        proposals.append([LABEL[k], len(rows), len(accepted), sum(r["status"] == "duplicate" for r in rows),
                          sum(r["status"] == "invalid" for r in rows),
                          sum(r.get("critic", {}).get("verdict") == "REVISE" for r in rows),
                          _fmt(max((r["fitness"] for r in accepted), default=None))])
    tables.append(_table(window+"-candidates", window+" 开发期全部提案的去向", ["方法","总数","有效","重复","无效","质检修订","最佳适应度"], proposals))
    return "".join(tables)


def _pair_rows(comparisons):
    rows = []
    for key, entry in comparisons.items():
        left, right = key.split("_minus_")
        for metric, unit in (("mean_diff_bps", "基点/日"), ("sharpe_diff", "年化夏普")):
            stats = entry[metric]
            bounds = stats["ci95"] or [None, None]
            rows.append((LABEL[left] + "相对" + LABEL[right], unit, _fmt(stats["estimate"], 2),
                         _fmt(bounds[0], 2), _fmt(bounds[1], 2), _fmt(stats["p_value"])))
    return rows


def _trading_tables(directory):
    books = read(directory / "accounts.json")
    navs = {k: pd.DataFrame(b["nav"]).set_index("date").net_return for k, b in books.items() if b["nav"]}
    cfg = read(directory / "manifest.json")["data"]["config"]["bootstrap"]
    quality = read(directory / "trading-quality.json")
    table_rows = []
    for key in LABEL:
        if key not in books:
            continue
        m, a = books[key]["metrics"], quality[key]
        table_rows.append((LABEL[key], _fmt(m.get("period_return"), 2, True), _fmt(m.get("max_drawdown"), 2, True),
                           _fmt(m.get("information_ratio")), _fmt(m.get("avg_exposure"), 2, True),
                           a["submitted_orders"], sum(a["partial_or_rejected"].values()),
                           str(a["incorrect_claims"]) + "/" + str(a["claims"])))
    tables = [_table("accounts","W3 同源冻结信号下的交易账户、风险及引用核验（收益、回撤、仓位以百分数计）",
                     ["账户","区间","回撤","净 IR","均仓","指令","部分/拒","错引/总引"],table_rows)]
    data = read(directory / "attribution.json")
    matching = data["exposure_matching"]["actual"]
    rows = [("团队减固定", _fmt(data["total"], 2, True)),
            ("匹配减固定", _fmt(data["exposure"], 2, True)),
            ("团队减匹配", _fmt(data["selection_execution"], 2, True)),
            ("最大实际仓位差", _fmt(matching["max_abs_gap"], 2, True)),
            ("平均实际仓位差", _fmt(matching["mean_abs_gap"], 2, True))]
    tables.append(_table("attribution", "W3 收益差与匹配账户的实际仓位差", ["对照或诊断", "百分点"], rows))
    comparisons = {f"Full_Agent_Team_minus_{other}": paired_block_bootstrap(navs["Full_Agent_Team"], navs[other], **cfg)
                   for other in ("Single_Agent_PM", "Exposure_Matched_Rule", "Fixed_Rank_Rule")}
    tables.append(_table("trade-bootstrap", "W3 交易账户的配对区块自助检验",
                         ["对照","单位","估计","下限","上限","双侧 $p$"], _pair_rows(comparisons)))
    return "".join(tables)


def _stress_tables(windows, trading):
    tables = []
    for window, directory in windows.items():
        data = read(directory / "stress.json")["scenarios"]
        names = [k for k in LABEL if k in data["1x"]["factors"]]
        rows = []
        for name in names:
            vals = []
            for scenario in data.values():
                m = scenario["factors"][name]
                vals.extend([_fmt(m["period_return"], 2, True), _fmt(m["information_ratio"], 2)])
            rows.append((LABEL[name], *vals))
        tables.append(_table(window+"-cost", window+" 冻结因子的费用敏感性（区间收益以百分数计，3 倍场景每边另含 10 基点滑点）",
                             ["因子","1 倍收益","IR","2 倍收益","IR","3 倍收益","IR"], rows))
    rows = []
    for window, directory in windows.items():
        slices = read(directory / "stress.json")["scenarios"]["1x"]["slices"]
        for k, val in slices["factors/orthogonal_pool_ew"].items():
            if val["status"] != "observed":
                continue
            rows.append((window, k.replace("_", r"\_"), val["n_days"], _fmt(val["period_return"],2,True),
                         _fmt(val["max_drawdown"],2,True), _fmt(val["information_ratio"])))
    if rows:
        tables.append(_table("extreme", "等权池在预登记危机切片内的结果（收益、回撤以百分数计）",
                             ["窗口","冲击","交易日","区间","回撤","IR"], rows))
    data = read(trading / "stress.json")["scenarios"]
    rows = [(LABEL[key], *[_fmt((s["accounts"][key]).get("period_return"), 2, True) for s in data.values()])
            for key in LABEL if key in data["1x"]["accounts"]]
    tables.append(_table("trade-cost","W3 固定原始指令意图后的账户费后区间收益（百分数）",
                         ["账户","1 倍","2 倍","3 倍含滑点"],rows))
    return "".join(tables)


def _audit_tables(windows, trading):
    tables = []
    use = [(k, read(p / "usage.json")) for k,p in [*windows.items(), ("W3 交易",trading)]]
    tables.append(_table("usage","实际调用尝试、令牌用量与错误记录",
                         ["实验","尝试","输入 token","输出 token","解析错","校验错","传输出错"],
                         [(k,v["attempts"],v["input_tokens"],v["output_tokens"],v["parse_errors"],
                           v["validation_errors"],v["transport_errors"]) for k,v in use]))
    events = []
    for w, path in windows.items():
        for cy in read(path / "policies/Evo_SelfImproving-cycles.json"):
            events.append((w,cy["generation"],cy["tested_version"], _fmt(cy["policy_yield"]),
                           _fmt(cy["parent_yield"]), "回滚" if cy["rollback_event"] else "保留",cy["active_version"]))
    tables.append(_table("meta","开发期元策略验证记录",["窗口","代末","受试策略","周期收益分","父策略分","决定","生效策略"],events))
    w3 = windows["W3"]
    train = read(w3/"in-sample.json")["development"]
    test = read(w3/"out-of-sample.json")["test"]
    attempts = [read(p) for p in (w3/"journal").glob("*.json")]
    yields = []
    for arm in ("Linear_AutoResearch", "Evo_NoMeta", "Evo_SelfImproving"):
        if arm not in train:
            continue
        calls = [r for r in attempts if r["key"].startswith(arm+".")]
        tokens = sum(sum(r["usage"].get(a, r["usage"].get(b, 0)) or 0
                         for a,b in (("input_tokens","prompt_tokens"), ("output_tokens","completion_tokens")))
                     for r in calls)
        dev_ir, test_ir = train[arm]["information_ratio"], test[arm]["information_ratio"]
        base_ir = test["Seed_Rev5"]["information_ratio"]
        gap = None if dev_ir is None or test_ir is None else dev_ir - test_ir
        gain = (test_ir - base_ir)*10000/tokens if tokens and test_ir is not None and base_ir is not None else None
        yields.append((LABEL[arm],len(calls),tokens,_fmt(gap),_fmt(gain)))
    tables.append(_table("token-yield","W3 研究调用成本、开发与测试净 IR 差，以及相对五日反转的测试净 IR 增量",
                         ["方法","请求尝试","总 token","开发减测试 IR","每万 token 增量"], yields))
    risks = read(trading / "risk-interventions.json")
    categories = sorted({r["action"] for r in risks})
    counts = []
    for action in categories:
        group = [r for r in risks if r["action"] == action]
        effects = [r["hypothetical_gross_risk_effect_cny"] for r in group if r["hypothetical_gross_risk_effect_cny"] is not None]
        counts.append((action.replace("_",r"\_"),len(group),len(effects),sum(x>0 for x in effects),
                       _fmt(sum(effects), 2) if effects else "—"))
    if counts:
        tables.append(_table("interventions","W3 风控干预及其 20 日事后标记（同一股票可重复出现）",
                             ["干预","次数","可标记","正向次数","假设毛影响（元）"], counts))
    else:
        tables.append("W3 全部调仓记录中，共观察到 0 笔风控否决、减量或仓位上限下调。\n")
    return "".join(tables)


def _case_tables(research, trading):
    cases = read(trading/"cases.json")
    research_case = read(research/"cases.json")["research"]
    parts = []
    row = research_case["selected"]
    if row:
        tables = read(research/"in-sample.json")
        tables["test"] = read(research/"out-of-sample.json")["test"]
        key = research_case.get("performance_key")
        metrics = [tables[s].get(key, {}) for s in SPLITS]
        parts.append(_table("research-case","预登记研究案例的评估结果",["阶段","净 IR","RankIC","换手（百分数）"],
                     [(SPLITS[s],_fmt(m.get("information_ratio")),_fmt(m.get("rank_ic"),4),
                       _fmt(m.get("turnover"),2,True)) for s,m in zip(SPLITS,metrics)]))
    else:
        parts.append("研究档案未触发预登记的研究案例条件。\n")
    batch, sale = cases["first_sale"]["session"], cases["first_sale"]["fill"]
    if sale:
        before, after = batch["account_before"]["cash_cny"], batch["account_after"]["cash_cny"]
        proceeds = sum(o["trade_value_cny"] for o in batch["orders"] if o["side"] == "sell")
        buys = sum(o["trade_value_cny"] for o in batch["orders"] if o["side"] == "buy")
        fees = sum(o["fee_cny"] for o in batch["orders"])
        parts.append(_table("sale-case","建仓后首笔卖出所在批次的模拟账户现金核对（元）",
                     ["执行日","初始现金","卖出额","买入额","费用","期末现金","差额"],
                     [(batch["execution_date"],*[_fmt(v,2) for v in (before,proceeds,buys,fees,after,
                                                                     before+proceeds-buys-fees-after)])]))
    else:
        parts.append("样本内无符合预登记规则的建仓后卖出成交。\n")
    risk = cases["risk"]["selected"]
    if risk:
        parts.append(_table("risk-case","高波动期首次风控干预及执行后 20 个交易日回报",
                     ["信号日","动作","标的","减量（手）","标的收益（百分数）","指数收益（百分数）"],
                     [(risk["decision_date"],risk["action"].replace("_",r"\_"),risk["instrument"] or "组合仓位",
                       risk["withheld_lots"],_fmt(risk["forward_20d_return"],2,True),
                       _fmt(risk["index_forward_20d_return"],2,True))]))
    else:
        parts.append("样本内无符合预登记规则的高波动期风控干预。\n")
    return "".join(parts)


def render_tables(windows, trading):
    outputs = {"ablation": _research_tables(windows["W3"], "W3"),
               "crosswindow": "".join(_research_tables(windows[w],w) for w in ("W1","W2")),
               "trading": _trading_tables(trading), "stress": _stress_tables(windows, trading),
               "audit": _audit_tables(windows, trading), "cases": _case_tables(windows["W3"], trading)}
    path = windows["W3"]
    test = read(path / "out-of-sample.json")
    pairs = test["paired_bootstrap"]
    outputs["ablation"] += _table("factor-bootstrap","W3 样本外因子差异的配对区块自助区间",
                 ["对照","单位","估计","下限","上限","双侧 $p$"],_pair_rows(pairs))
    q = test["test"]["orthogonal_pool_ew"]
    outputs["ablation"] += _table("quintiles", "W3 样本外等权池的分组费前年化表现与夏普",
                ["分组","年化收益（百分数）","年化夏普"],
                [(f"Q{i+1}",_fmt(r,2,True),_fmt(q["q_sharpe"][i])) for i,r in enumerate(q["q_annual_returns"])])
    return {f"v3-{key}.tex": "% 由 scripts/verify_paper_numbers.py 从已回放归档生成。\n" + text
            for key,text in outputs.items()}


def paper_inputs(root):
    pending, seen = [root/"main.tex"], set()
    while pending:
        source = pending.pop()
        if source in seen:
            continue
        seen.add(source)
        text = re.sub(r"(?<!\\)%[^\n]*", "", source.read_text())
        for name in re.findall(r"\\(?:input|include)\{([^}]+)\}", text):
            pending.append(root / (name if name.endswith(".tex") else name+".tex"))
    return seen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify all paper tables (default)")
    mode.add_argument("--write", action="store_true", help="refresh the generated v3 table sources")
    mode.add_argument("--legacy-only", action="store_true", help="verify the original seven tables only")
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--paper", type=Path, default=PAPER)
    args = p.parse_args()
    try:
        count = legacy_checks(args.results, args.paper)
        print(f"Verified {count} printed numerical cells in the seven original tables.")
        if args.legacy_only:
            return
        windows = {w: args.results / name for w,name in WINDOWS.items()}
        trading = args.results / "v3-w3-trading"
        for path in (*windows.values(), trading):
            validate_real_archive(path)
        if read(trading/"source-freeze/frozen_v3.json") != read(windows["W3"]/"frozen_v3.json"):
            raise ValueError("W3 trading archive has a different freeze from the W3 research archive")
        rendered = render_tables(windows,trading)
        for name, contents in rendered.items():
            target = args.paper/"sections"/name
            if args.write:
                target.write_text(contents, encoding="utf-8")
            elif target.read_text(encoding="utf-8") != contents:
                raise ValueError(f"Paper table file differs from verified evidence: {target}")
        if not args.write:
            included = paper_inputs(args.paper)
            missing = [name for name in rendered if args.paper/"sections"/name not in included]
            if missing:
                raise ValueError(f"Paper does not include generated tables: {missing}")
        print(f"Verified four replayed real-model archives and {len(rendered)} v3 table sources.")
    except (ValueError, KeyError, IndexError, OSError) as exc:
        p.exit(1, f"Paper verification failed: {exc}\n")


if __name__ == "__main__":
    main()
