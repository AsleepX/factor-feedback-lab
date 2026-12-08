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
from factorlab.v3.config import sha256_file, unseal, verify_freeze
from factorlab.v3.metrics import paired_block_bootstrap

PAPER = ROOT / "docs/期末论文/课程报告单栏版"
WINDOWS = {"W1": "v3-w1-crash", "W2": "v3-w2-shift", "W3": "v3-w3-ablation"}
CONFIGS = {"W1": "v3_w1_crash.json", "W2": "v3_w2_shift.json", "W3": "v3_w3_main.json"}
POOLS = {"orthogonal_pool_ew", "orthogonal_pool_icir_ridge"}
ACCOUNTS = {"CSI300_BH", "Fixed_Rank_Rule", "Exposure_Matched_Rule", "Full_Agent_Team", "Single_Agent_PM"}
FIGURES = ("fig_evolution_trajectory", "fig_quintile_and_decay", "fig_trading_attribution", "fig_stress_and_cost")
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
    def daily(key):
        return pd.read_csv(first / f"nav/{key}.csv", index_col="date").net_return

    feedback = daily("feedback")
    pairs = [(feedback, daily(key)) for key in ("blind", "shuffled", "random")]
    pairs.append(tuple(pd.DataFrame(b["daily_nav"]).set_index("date").net_return for b in accounts))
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

    # Validate headings and row identities separately: swapping two labels must
    # fail even when their numeric cells are left in the original positions.
    columns = {
        "feedback-ablation": "组别|验证夏普|测试 RankIC|费后年化|费后夏普|最大回撤|日均换手",
        "program-selection": "版本|程序变动|开发 RankIC|开发费后年化|开发夏普|验证夏普",
        "frozen-factor-control": "因子|测试 RankIC|费后年化|费后夏普|最大回撤|日均换手",
        "monthly-accounts": "指标|组合经理|固定规则",
        "case-order-batch": "股票代码|方向|指令（手）|成交（股）|价格（元）|成交额（元）|费用（元）",
        "paired-return-intervals": r"比较（前者减后者）|交易日数|均值（基点/日）|95\% 区间（基点/日）",
        "extra": "年度|因子|RankIC|区间收益|费后年化|费后夏普|最大回撤|日均换手",
    }
    names = {
        "feedback-ablation": ["无指标反馈","真实反馈","错配反馈","随机搜索","五日反转","五日反转的五日均值"],
        "program-selection": ["1|按波动率缩放反转","2|对反转分子取三日均值","3|翻转分子方向"],
        "frozen-factor-control": ["冻结初版 $F^{(1)}$","原始五日反转"],
        "monthly-accounts": [r"区间费后收益率（\%）",r"费后年化收益率（\%）","费后夏普比率",
                             r"最大回撤（\%）",r"日均双边换手率（\%）",r"日均股票仓位（\%）",
                             r"期末股票仓位（\%）","累计交易费用（元）","成交笔数"],
        "case-order-batch": [o["instrument"] + "|" + ("买入" if o["side"]=="buy" else "卖出")
                             for o in session["orders"]],
        "paired-return-intervals": ["真实反馈与无指标反馈","真实反馈与错配反馈","真实反馈与随机搜索","组合经理与固定规则"],
        "extra": ["2015|冻结初版","|五日反转","2016|冻结初版","|五日反转"],
    }
    percent_columns = {"feedback-ablation": {3, 5, 6}, "program-selection": {3},
                       "frozen-factor-control": {2, 4, 5}, "extra": {3, 4, 6, 7}}
    count = 0
    for label, rows in expected.items():
        table = text.split(r"\label{tab:" + label + "}", 1)[1].split(r"\end{table}", 1)[0]
        header, body = table.split(r"\toprule", 1)[1].split(r"\midrule", 1)
        printed_headers = [s.strip() for s in header.strip().removesuffix(r"\\").split("&")]
        if printed_headers != columns[label].split("|"):
            raise ValueError(f"Legacy table {label}: unexpected column labels")
        body = body.split(r"\bottomrule", 1)[0]
        printed = [line.split("&") for line in body.splitlines() if "&" in line]
        if len(printed) != len(rows):
            raise ValueError(f"Legacy table {label}: row count mismatch")
        for name, row, (ignore, values) in zip(names[label], printed, rows):
            if len(row) != len(printed_headers) or name.split("|") != [s.strip() for s in row[:ignore]]:
                raise ValueError(f"Legacy table {label}: unexpected row identity or width (expected {name})")
            tokens = []
            for i, cell in enumerate(row[ignore:], ignore):
                numbers = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", cell.replace(r"\,", " "))
                data = re.findall(r"[+-]?\d+(?:\.\d+)?", numbers)
                size = 2 if label == "paired-return-intervals" and i == len(row)-1 else 1
                if len(data) != size or (r"\%" in cell) != (i in percent_columns.get(label, set())):
                    raise ValueError(f"Legacy table {label}: unexpected numeric field or units in {name}, column {i+1}")
                tokens.extend(data)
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
    if any(len(row) != len(headers) for row in rows):
        raise ValueError(f"Column count differs from headers in {key}")
    start = [r"\begin{table}[htbp]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{" + caption + "}", r"\label{tab:v3-" + key + "}",
             r"\begin{tabular}{l" + "r"*(len(headers) - 1) + "}", r"\toprule"]
    return "\n".join([*start, " & ".join(headers) + r" \\", r"\midrule",
                      *[" & ".join(map(str, row)) + r" \\" for row in rows],
                      r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\FloatBarrier", ""])


def validate_real_archive(directory):
    manifest = unseal(directory / "manifest.json")
    if manifest["provider"]["is_llm"] is not True or manifest["provider"]["provider"] not in {"codex", "openai"}:
        raise ValueError(f"Real-provider evidence required: {directory.name}")
    verification = read(directory / "verification.json")
    if verification["matched"] is not True or verification["model_calls"] != 0 or not verification["files"]:
        raise ValueError(f"Expected independent zero-model verification for {directory.name}")
    published = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()
                 and p.name not in {".lock", ".DS_Store", "verification.json"}}
    if published != set(verification["files"]):
        raise ValueError(f"Published files differ from the replay inventory: {directory.name}")
    for name, digest in verification["files"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archive differs from replay verification: {directory.name}/{name}")
    receipt = unseal(directory/"artifacts.json")
    if receipt != {k:v for k,v in verification["files"].items() if k != "artifacts.json"}:
        raise ValueError(f"Sealed artifact receipt differs from independent replay: {directory.name}")
    journal = sorted((directory/"journal").glob("*.json"))
    if (not journal or len(journal) != read(directory/"usage.json")["attempts"]
            or verification["journal_attempts_replayed"] != len(journal)
            or any(read(p)["provider"] != manifest["provider"] for p in journal)):
        raise ValueError(f"Archived journal count or provider differs from the run: {directory.name}")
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
            p = stats["p_value"]
            printed_p = "$<0.001$" if p is not None and 0 < p < 0.001 else _fmt(p)
            rows.append((LABEL[left] + "相对" + LABEL[right], unit, _fmt(stats["estimate"], 2),
                         _fmt(bounds[0], 2), _fmt(bounds[1], 2), printed_p))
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
            for label in ("1x", "2x", "3x"):
                scenario = data[label]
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
    rows = [(LABEL[key], *[_fmt(data[label]["accounts"][key].get("period_return"), 2, True)
                            for label in ("1x", "2x", "3x")])
            for key in LABEL if key in data["1x"]["accounts"]]
    tables.append(_table("trade-cost","W3 固定原始指令意图后的账户费后区间收益（百分数）",
                         ["账户","1 倍","2 倍","3 倍含滑点"],rows))
    return "".join(tables)


def _audit_tables(windows, trading):
    tables = []
    coverage = []
    for w, folder in windows.items():
        audit = read(folder/"data-audit.json")["periods"]
        inside = read(folder/"in-sample.json")
        for split, entries in {**inside, "test": read(folder/"out-of-sample.json")["test"]}.items():
            a = audit[split]
            coverage.append((w, SPLITS[split], a["trading_days"], a["scheduled_member_days"],
                             a["missing_close_days"], a["missing_file_member_days"], a["max_calendar_gap_days"]))
            risk_rows = []
            for arm in LABEL:
                if arm not in entries:
                    continue
                m = entries[arm]
                risk_rows.append((LABEL[arm],_fmt(m["annual_vol"],2,True),_fmt(m["sortino"],2),_fmt(m["calmar"],2),
                                  _fmt(m["annual_fee_drag"],2,True),_fmt(m["rank_icir_ann"],2),_fmt(m["ic_t_stat_nw"],2),
                                  _fmt(m["dsr"])))
            tables.append(_table(w+"-"+split+"-risk", w+" "+SPLITS[split]+"期风险、交易费用与排序稳定性",
                         ["方法",r"波动\%", "Sortino","Calmar",r"费拖累\%", "年化 ICIR","NW $t$","DSR"], risk_rows))
    tables.append(_table("coverage","课程行情的历史成分覆盖与最大相邻交易日历间隔",
                  ["窗口","阶段","交易日","应有成分股日","缺收盘","整档缺失","间隔（天）"], coverage))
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
    if row and research_case.get("performance_key") is not None:
        tables = read(research/"in-sample.json")
        tables["test"] = read(research/"out-of-sample.json")["test"]
        key = research_case["performance_key"]
        metrics = [tables[s][key] for s in SPLITS]
        parts.append(_table("research-case","预登记研究案例的评估结果",["阶段","净 IR","RankIC","换手（百分数）"],
                     [(SPLITS[s],_fmt(m["information_ratio"]),_fmt(m["rank_ic"],4),
                       _fmt(m["turnover"],2,True)) for s,m in zip(SPLITS,metrics)]))
    elif row:
        if row["status"] == "ok":
            raise ValueError("Evaluated research case is missing its performance key")
        parts.append("所选研究案例触发了预登记条件，修订后的候选未入选三段评估。\n")
    else:
        parts.append("研究档案未触发预登记的研究案例条件。\n")
    books = read(trading/"accounts.json")
    sessions = books["Full_Agent_Team"]["sessions"]
    opened = next((i for i,s in enumerate(sessions) if any(o["side"] == "buy" and o["filled_shares"] > 0
                                                            for o in s["orders"])), None)
    expected = next(((s,o) for s in sessions[opened+1:] for o in s["orders"]
                     if o["side"]=="sell" and o["filled_shares"] > 0), (None,None)) if opened is not None else (None,None)
    batch, sale = cases["first_sale"]["session"], cases["first_sale"]["fill"]
    if (batch, sale) != expected:
        raise ValueError("First-sale case does not match the first post-build sell fill")
    if sale:
        if not batch or sale not in batch["orders"] or sale["side"] != "sell" or sale["filled_shares"] <= 0:
            raise ValueError("First-sale case does not identify a filled sell order in its batch")
        before, after = batch["account_before"]["cash_cny"], batch["account_after"]["cash_cny"]
        proceeds = sum(o["trade_value_cny"] for o in batch["orders"] if o["side"] == "sell")
        buys = sum(o["trade_value_cny"] for o in batch["orders"] if o["side"] == "buy")
        fees = sum(o["fee_cny"] for o in batch["orders"])
        difference = before + proceeds - buys - fees - after
        if abs(difference) >= 0.01:
            raise ValueError("First-sale cash ledger differs by at least one cent")
        parts.append(_table("sale-case","建仓后首笔卖出所在批次的模拟账户现金核对（元）",
                     ["执行日","初始现金","卖出额","买入额","费用","期末现金","差额"],
                     [(batch["execution_date"],*[_fmt(v,2) for v in (before,proceeds,buys,fees,after,difference)])]))
    else:
        parts.append("样本外交易期无符合预登记规则的建仓后卖出成交。\n")
    risk = cases["risk"]["selected"]
    interventions = read(trading/"risk-interventions.json")
    # Reapply the preregistered event rule independently of the report generator.
    # An unchanged cap may cancel a purchase even when the reviewer approves it.
    first_risk = next((r for r in interventions
                       if r["vol_label"] == "HIGH_VOL_STRESS"
                       and (r["action"] in {"VETO", "SCALE_DOWN", "LOWER_CAP"}
                            or r["portfolio_equity_cap"] < r["previous_cap"])), None)
    if risk != first_risk:
        raise ValueError("Selected risk case differs from the first high-volatility intervention")
    if risk:
        # Only cap-only events archive an index return. Order cuts archive the
        # stock markout, with both dates available for an independent index mark.
        index_return = risk.get("index_forward_20d_return")
        end = risk["markout_end"]
        index_rows = books["CSI300_BH"]["nav"]
        if end is not None and index_rows:
            index_nav = pd.DataFrame(index_rows).set_index("date").nav
            entry = risk["execution_date"]
            if index_nav.index.get_loc(end) - index_nav.index.get_loc(entry) != 20:
                raise ValueError("Risk markout does not span 20 market sessions")
            derived = index_nav.loc[end] / index_nav.loc[entry] - 1
            if index_return is not None and not math.isclose(index_return, derived, abs_tol=1e-7):
                raise ValueError("Risk case's index markout differs from the archived index NAV")
            index_return = derived
        liquidation = risk["action"] == "CAP_LIQUIDATION"
        quantity = risk["additional_lots"] if liquidation else risk["withheld_lots"]
        if liquidation:
            effect = risk["hypothetical_gross_risk_effect_cny"]
            move = risk["forward_20d_return"]
            if (risk["side"] != "sell" or quantity <= 0 or risk["withheld_lots"] != 0
                    or (effect is not None and (move is None or effect * move > 0))):
                raise ValueError("Additional risk sale has inconsistent quantity or 20-day markout")
        parts.append(_table("risk-case","高波动期首次风控干预及执行后 20 个交易日回报",
                     ["信号日","动作","标的","调整手数","标的收益（百分数）","指数收益（百分数）"],
                     [(risk["decision_date"],risk["action"].replace("_",r"\_"),risk["instrument"] or "组合仓位",
                       quantity,_fmt(risk["forward_20d_return"],2,True),
                       _fmt(index_return,2,True))]))
    else:
        parts.append("样本外交易期无符合预登记规则的高波动期风控干预。\n")
    return "".join(parts)


def render_tables(windows, trading):
    outputs = {"ablation": _research_tables(windows["W3"], "W3"),
               "crosswindow": "".join(_research_tables(windows[w],w) for w in ("W1","W2")),
               "trading": _trading_tables(trading), "stress": _stress_tables(windows, trading),
               "audit": _audit_tables(windows, trading), "cases": _case_tables(windows["W3"], trading)}
    for window, path in windows.items():
        target = "ablation" if window == "W3" else "crosswindow"
        test = read(path/"out-of-sample.json")
        outputs[target] += _table(window+"-factor-bootstrap", window+" 样本外因子差异的配对区块自助区间",
                     ["对照","单位","估计","下限","上限","双侧 $p$"],_pair_rows(test["paired_bootstrap"]))
        q = test["test"]["orthogonal_pool_ew"]
        outputs[target] += _table(window+"-quintiles", window+" 样本外等权池的分组费前年化表现与夏普",
                    ["分组","年化收益（百分数）","年化夏普"],
                    [(f"Q{i+1}",_fmt(q["q_annual_returns"][i],2,True),_fmt(q["q_sharpe"][i])) for i in range(5)])
        decay = [(LABEL[k], *[_fmt(test["test"][k]["decay_curve"][str(h)]["rank_ic"],4)
                               for h in (1,3,5,10,20)]) for k in ("Seed_Rev5", "orthogonal_pool_ew",
                                                                  "orthogonal_pool_icir_ridge")]
        outputs[target] += _table(window+"-decay", window+" 样本外可执行远期收益的平均日截面秩相关",
                                  ["信号","1 日","3 日","5 日","10 日","20 日"],decay)
    return {f"v3-{key}.tex": "% 由 scripts/verify_paper_numbers.py 从已回放归档生成。\n" + text
            for key,text in outputs.items()}


def _check_costs(path, category, expected):
    scenarios = read(path/"stress.json")["scenarios"]
    if set(scenarios) != {"1x","2x","3x"}:
        raise ValueError(f"Incomplete fee scenarios in {path.name}")
    for i in (1,2,3):
        row = scenarios[f"{i}x"]
        if row["cost_multiplier"] != i or row["slippage_bps"] != (10 if i == 3 else 0):
            raise ValueError(f"Unexpected cost or slippage for {i}x in {path.name}")
        if expected - set(row[category]):
            raise ValueError(f"Missing {category} at {i}x in {path.name}")


def _check_matrix(windows, trading):
    if set(windows) != set(WINDOWS) or len({p.resolve() for p in [*windows.values(), trading]}) != 4:
        raise ValueError("The publication needs three distinct research windows and separate W3 trading evidence")
    manifests = {}
    for window, path in windows.items():
        manifest = validate_real_archive(path)
        manifests[window] = manifest
        cfg = manifest["config"]
        if cfg != read(ROOT/"configs"/CONFIGS[window]):
            raise ValueError(f"Expected the registered {window} configuration in {path.name}")
        needed = set(cfg["arms"]) | POOLS
        inside = read(path/"in-sample.json")
        test = read(path/"out-of-sample.json")["test"]
        if set(inside) != {"development","validation"} or any(needed - set(x) for x in (*inside.values(), test)):
            raise ValueError(f"Missing frozen arm or split result: {path.name}")
        frozen = verify_freeze(path)
        if needed - set(frozen["selections"]):
            raise ValueError(f"Missing registered selection: {path.name}")
        archive = read(path/"archive.json")
        plan = unseal(path/"run.json")
        slots = plan["budget"]["candidate_slots"]
        if plan["external_freeze"] or plan["command"] != ("evaluate" if window == "W3" else "run"):
            raise ValueError(f"Expected the registered research command: {path.name}")
        if set(archive) != set(cfg["arms"]) or set(slots) != set(archive) or any(len(archive[k]) != n for k,n in slots.items()):
            raise ValueError(f"Candidate counts differ from pre-registration: {path.name}")
        _check_costs(path, "factors", needed)
    manifest = validate_real_archive(trading)
    parent = windows["W3"]
    if manifest != manifests["W3"] or unseal(trading/"source-freeze/manifest.json") != manifests["W3"]:
        raise ValueError("Trading run and parent research have different manifest inputs")
    for w, other in manifests.items():
        if any(other[k] != manifest[k] for k in ("provider","runtime","source_sha256","macro_sha256")):
            raise ValueError(f"{w} has different provider, runtime, source or macro provenance")
    plan = unseal(trading/"run.json")
    if plan["external_freeze"] is not True or plan["command"] != "trade":
        raise ValueError("Expected a separate W3 trading run using the frozen research archive")
    if set(read(trading/"accounts.json")) != ACCOUNTS:
        raise ValueError("Expected five W3 trading accounts")
    _check_costs(trading, "accounts", ACCOUNTS)
    if verify_freeze(trading/"source-freeze") != verify_freeze(parent):
        raise ValueError("W3 trading archive has a different freeze from the W3 research archive")


def figure_evidence(windows, trading):
    return {w: sha256_file(p/"artifacts.json") for w,p in {**windows,"W3-trading":trading}.items()}


def check_figures(root, included, windows, trading):
    folder = root/"figures"
    if folder/"fig_architecture_v3.tex" not in included:
        raise ValueError("Main paper does not include the registered v3 architecture diagram")
    references = set()
    for path in included:
        tex = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text())
        graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
        references.update(root/(name if Path(name).suffix else name+".pdf") for name in graphics)
    expected = {f"{stem}.pdf" for stem in FIGURES}
    missing = [name for name in sorted(expected) if folder/name not in references]
    if missing:
        raise ValueError(f"Main paper does not include generated figures: {missing}")
    receipt = read(folder/"v3-figure-evidence.json")
    if (receipt["source_artifacts"] != figure_evidence(windows, trading)
            or receipt["renderer_sha256"] != sha256_file(ROOT/"scripts/v3_figures.py")
            or set(receipt["pdf_sha256"]) != expected):
        raise ValueError("Paper figures do not match the current archives and renderer")
    for name in expected:
        if receipt["pdf_sha256"][name] != sha256_file(folder/name):
            raise ValueError(f"Paper figure differs from its render receipt: {name}")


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
        _check_matrix(windows, trading)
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
            check_figures(args.paper, included, windows, trading)
        print(f"Verified four replayed real-model archives and {len(rendered)} v3 table sources.")
    except (ValueError, KeyError, IndexError, OSError) as exc:
        p.exit(1, f"Paper verification failed: {exc}\n")


if __name__ == "__main__":
    main()
