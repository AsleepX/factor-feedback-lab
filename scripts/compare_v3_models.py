"""Compare two independently replayed four-study matrices on the same dates and costs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

if __package__:
    from . import verify_paper_numbers as paper
else:
    import verify_paper_numbers as paper
from factorlab.experiment import digest
from factorlab.v3.config import sha256_file, unseal, verify_freeze
from factorlab.v3.dsl import ast_stats, canonical_expr
from factorlab.v3.factor_pool import _pooled_icir
from factorlab.v3.metrics import paired_block_bootstrap

POOL = "orthogonal_pool_ew"
RIDGE = "orthogonal_pool_icir_ridge"
EVO = "Evo_SelfImproving"
TEAM = "Full_Agent_Team"
SINGLE = "Single_Agent_PM"
INDEX = "CSI300_BH"
MATCHED = "Exposure_Matched_Rule"
FIXED = "Fixed_Rank_Rule"
TRADING = "W3-trading"
DEFAULT_TEX = paper.PAPER / "sections/v3-model-comparison.tex"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stages(root):
    return {**{w: root / name for w, name in paper.WINDOWS.items()}, TRADING: root / "v3-w3-trading"}


def check_design(a, b, stage):
    left, right = (unseal(p/"manifest.json") for p in (a, b))
    require({k: v for k, v in left.items() if k != "provider"} ==
            {k: v for k, v in right.items() if k != "provider"},
            f"{stage}: configuration, runtime, source SHA or macro inputs differ")
    plan = unseal(a/"run.json")
    require(plan == unseal(b/"run.json"), f"{stage}: command or registered budget differs")
    audit = paper.read(a/"data-audit.json")
    require(audit == paper.read(b/"data-audit.json"), f"{stage}: market inputs or split coverage differ")
    cfg = left["config"]
    for name in ("market_fingerprint", "index_close_sha256"):
        require(audit[name] == cfg[name], f"{stage}: registered data fingerprint differs")
    if stage != TRADING:
        for filename in ("development-input.json", "validation-input.json"):
            require(paper.read(a/filename) == paper.read(b/filename), f"{stage}: {filename} differs")
    return cfg, plan["budget"], audit["periods"]


def close_value(a, b, message):
    if a is None or b is None:
        require(a is b, message)
    else:
        require(np.isclose(a, b, atol=1e-10, rtol=1e-8), message)


def daily_net(frame, metrics, calendar, label):
    frame = frame.set_index("date")
    index = pd.to_datetime(frame.index, format="%Y-%m-%d", errors="raise")
    require(index.is_unique and index.is_monotonic_increasing and len(index) == calendar["trading_days"]
            and len(index) == metrics["n_days"] and len(index) > 1, f"{label}: invalid or incomplete NAV calendar")
    require((index[0], index[-1]) == (pd.Timestamp(calendar["start"]), pd.Timestamp(calendar["end"])),
            f"{label}: NAV coverage differs")
    frame.index = index
    values = frame[["net_return", "gross_return", "cost", "nav"]].to_numpy(dtype=float)
    require(np.isfinite(values).all() and (frame.cost >= 0).all(), f"{label}: missing return, cost or NAV")
    require(np.allclose(frame.gross_return - frame.cost, frame.net_return, atol=1e-10, rtol=1e-8),
            f"{label}: returns are inconsistent with the fee convention")
    wealth = (1 + frame.net_return).cumprod()
    require(np.allclose(wealth, frame.nav, atol=1e-10, rtol=1e-8), f"{label}: cumulative net wealth differs")
    close_value(wealth.iloc[-1] - 1, metrics["period_return"], f"{label}: reported return differs from NAV")
    idx = metrics["benchmarks"]["SH000300"]
    require(idx is not None and idx["n_days"] == len(frame), f"{label}: CSI 300 reference unavailable")
    close_value(idx["information_ratio"], metrics["information_ratio"], f"{label}: net IR uses another benchmark")
    return frame.net_return


def aligned_pair(frames, metrics, calendar, label, control=False):
    navs = [daily_net(f, m, calendar, label) for f, m in zip(frames, metrics)]
    require(navs[0].index.equals(navs[1].index), f"{label}: paired NAV dates differ")
    for name in ("SH000300", "CSI300_EW"):
        left, right = (m["benchmarks"][name] for m in metrics)
        if left is None or right is None:
            require(left is right, f"{label}: benchmark availability differs for {name}")
        else:
            require(left["n_days"] == right["n_days"], f"{label}: benchmark coverage differs for {name}")
            close_value(left["benchmark_period_return"], right["benchmark_period_return"], f"{label}: {name} changed")
    if control:
        require(np.allclose(navs[0], navs[1], atol=1e-12, rtol=1e-10), f"{label}: model-independent control changed")
    return navs


def performance_row(name, metrics):
    x, y = metrics
    return (paper.LABEL[name], paper._fmt(x["period_return"], 2, True), paper._fmt(y["period_return"], 2, True),
            paper._fmt(y["period_return"]-x["period_return"], 2, True),
            paper._fmt(x["information_ratio"]), paper._fmt(y["information_ratio"]))


def interval_row(name, navs, config):
    # An explicit challenger-minus-reference contrast; indices must match without intersection or dropping rows.
    result = paired_block_bootstrap(navs[1], navs[0], **config)
    m = result["mean_diff_bps"]
    return (name, result["n_days"], paper._fmt(m["estimate"], 2), paper._fmt(m["ci95"][0], 2),
            paper._fmt(m["ci95"][1], 2), paper._fmt(m["p_value"], 4))


def research_stage(folders, window, config, budget, calendar):
    arms = [*config["arms"], POOL, RIDGE]
    sources = []
    policy = []
    for p in folders:
        inside = paper.read(p/"in-sample.json")
        sources.append({**inside, "test": paper.read(p/"out-of-sample.json")["test"]})
        cycles = paper.read(p/f"policies/{EVO}-cycles.json")
        generations, interval = config["research"]["generations"], config["research"]["meta_interval"]
        require([r["generation"] for r in cycles] == sorted(set(range(interval, generations + 1, interval)) | {generations}),
                f"{window}: meta-policy checkpoint schedule differs")
        policy.append((len(cycles), sum(bool(r["rollback_event"]) for r in cycles)))
    rows, pairs = [], []
    split_ir = {name: [] for name in arms}
    for split in paper.SPLITS:
        reference_index = None
        for name in arms:
            metrics = [s[split][name] for s in sources]
            frames = [pd.read_csv(p/f"factor-nav/{split}/{name}.csv") for p in folders]
            navs = aligned_pair(frames, metrics, calendar[split], f"{window}/{split}/{name}",
                                control=name in {"Seed_Rev5", "Random_AST"})
            if reference_index is None:
                reference_index = navs[0].index
            require(reference_index.equals(navs[0].index), f"{window}/{split}: factor calendars differ")
            split_ir[name].extend(paper._fmt(m["information_ratio"]) for m in metrics)
            if split == "test":
                rows.append(performance_row(name, metrics))
                if name in {EVO, POOL}:
                    pairs.append(interval_row(window+" "+paper.LABEL[name], navs, config["bootstrap"]))
    slots = budget["candidate_slots"]
    expected = 3 + config["research"]["generations"] * config["research"]["slots"]
    require(set(slots) == set(config["arms"]) and all(
        n == (1 if name == "Seed_Rev5" else expected) for name, n in slots.items()),
        f"{window}: level-one slots differ from the registered generation budget")
    decisions = (window, expected, policy[0][0], policy[0][1], policy[1][1], *split_ir[EVO])
    return rows, decisions, pairs, [(paper.LABEL[name], *split_ir[name]) for name in arms]


FIELD_LABELS = {"open":"开盘价", "high":"最高价", "low":"最低价", "close":"收盘价",
                "volume":"成交量", "vwap":"成交量加权均价"}
OP_LABELS = {"neg":"取负", "abs":"绝对值", "sign":"符号", "log1p_abs":"保留符号的对数压缩",
             "cs_rank":"截面排名", "cs_zscore":"截面缩尾标准化", "lag":"滞后值", "delta":"差分",
             "return":"相对变化率", "mean":"均值", "ema":"指数加权均值", "std":"标准差",
             "ts_rank":"时序百分位", "ts_max":"最大值", "ts_min":"最小值", "skew":"偏度",
             "ts_argmax":"最大值相对位置", "ts_argmin":"最小值相对位置",
             "add":"相加", "sub":"前项减后项", "mul":"相乘", "div":"前项除以后项",
             "max2":"两项取大", "min2":"两项取小", "corr":"相关系数", "cov":"协方差"}
FAMILY_LABELS = {"volatility_risk":"波动风险", "volume_price":"量价", "price_mom_rev":"价格动量或反转",
                 "cross_sectional_composite":"截面复合"}


def describe_tree(tree):
    """Render the complete frozen DSL as breakable Chinese text, keeping operand order and horizons."""
    if "field" in tree:
        return FIELD_LABELS[tree["field"]]
    horizon = f"{tree['window']} 日" if "window" in tree else ""
    args = [describe_tree(tree[k]) for k in ("arg","left","right") if k in tree]
    return horizon + OP_LABELS[tree["op"]] + "（" + "，".join(args) + "）"


def frozen_members(folder, group):
    """Join only selected IDs; validate the two weighting rules and the formula against the archive."""
    frozen = verify_freeze(folder)
    config = unseal(folder/"manifest.json")["config"]
    validation = paper.read(folder/"validation.json")
    require(frozen.get("validation_digest") == digest(validation), "Missing or mismatched validation hash")
    validation = validation[EVO]
    rows = [r for r in paper.read(folder/"archive.json")[EVO] if r["status"] == "ok"]
    candidates = {r["id"]:r for r in rows}
    require(len(candidates) == len(rows) and set(candidates) == set(validation),
            "Candidate IDs differ between development and validation")
    equal, weighted = (frozen["selections"][name] for name in (POOL,RIDGE))
    ids = equal["ids"]
    require(isinstance(ids,list) and 1 <= len(ids) <= config["research"]["pool_size"] and
            all(isinstance(key,str) and re.fullmatch(r"Evo_SelfImproving\.g[0-9]+\.s[0-9]+",key) for key in ids)
            and len(set(ids)) == len(ids) and ids == weighted["ids"] and set(ids) <= candidates.keys()
            and frozen["selections"][EVO]["ids"] == [ids[0]], "Invalid, mismatched or unarchived pool IDs")
    def validation_order(key):
        turnover = validation[key]["turnover"]
        return -validation[key]["information_ratio"], float("inf") if turnover is None else turnover

    ranked = sorted((k for k in candidates if validation[k]["information_ratio"] is not None
                     and np.isfinite(validation[k]["information_ratio"])), key=validation_order)
    require(bool(ranked) and ranked[0] == ids[0] and [k for k in ranked if k in ids] == ids
            and all(validation[k]["information_ratio"] > 0 for k in ids[1:]),
            "Frozen members differ from validation ranking or admission threshold")
    correlations = equal["dev_rank_correlations"]
    require(correlations == weighted["dev_rank_correlations"] and set(correlations) == set(ids)
            and all(set(correlations[k]) == set(ids) for k in ids), "Frozen correlation matrix IDs differ")
    matrix = np.asarray([[correlations[k][j] for j in ids] for k in ids],dtype=float)
    require(np.isfinite(matrix).all() and np.allclose(np.diag(matrix), 1)
            and np.allclose(matrix,matrix.T)
            and (np.abs(matrix[~np.eye(len(ids),dtype=bool)]) < config["research"]["correlation_limit"]).all(),
            "Frozen members exceed the registered orthogonality threshold")
    strengths = [_pooled_icir(candidates[k]["metrics"],validation[k]) for k in ids]
    uniform = [1/len(ids)] * len(ids)
    total = sum(strengths)
    expected = [x/total for x in strengths] if total else uniform
    method = "positive_pooled_icir" if total else "equal_weight_no_positive_icir"
    for selection, weights, expected_method in ((equal,uniform,"equal_weight_zscore"),(weighted,expected,method)):
        actual = selection["weights"]
        require(selection["method"] == expected_method and isinstance(actual,list) and len(actual) == len(ids)
                and all(type(x) in (int,float) and np.isfinite(x) and 0 <= x <= 1 for x in actual)
                and np.isclose(sum(actual),1,rtol=0,atol=1e-12)
                and np.allclose(actual,weights,rtol=0,atol=1e-12), "Frozen pool weights differ from registered rule")
    numerical, formulas = [], []
    for index,key in enumerate(ids):
        require(key in frozen["trees"], f"{key}: frozen AST missing")
        tree = frozen["trees"][key]
        canonical = canonical_expr(tree,config["allowed_fields"])
        row = candidates[key]
        require(tree == row["tree"], f"{key}: frozen AST differs from development candidate")
        stats = ast_stats(tree,config["allowed_fields"])
        require(stats == row["stats"], f"{key}: frozen formula disagrees with archived AST statistics")
        valid_ir = validation[key]["information_ratio"]
        require(type(valid_ir) in (int,float) and np.isfinite(valid_ir), f"{key}: missing validation IR")
        close_value(valid_ir, validation[key]["benchmarks"]["SH000300"]["information_ratio"],
                    f"{key}: validation IR disagrees with index benchmark")
        formula_hash = sha256(canonical.encode("utf-8")).hexdigest()
        identifier = key.replace("_", r"\_")
        numerical.append((group, r"\texttt{"+identifier+"}", paper._fmt(equal["weights"][index],2,True),
                          paper._fmt(weighted["weights"][index],2,True), paper._fmt(valid_ir)))
        formulas.append(f"% {group} {key} canonical AST sha256 {formula_hash}\n" +
                        r"\noindent\textbf{"+group+" "+key.split(".",1)[1]+"}（"+
                        FAMILY_LABELS[stats["signal_family"]]+"）\n"+describe_tree(tree)+r"。\par"+"\n")
    return numerical, formulas


def trading_stage(folders, cfg, calendar):
    books = [paper.read(p/"accounts.json") for p in folders]
    pairs, rows, net = [], [], {}
    for name in [INDEX, FIXED, MATCHED, SINGLE, TEAM]:
        metrics = [b[name]["metrics"] for b in books]
        navs = aligned_pair([pd.DataFrame(b[name]["nav"]) for b in books], metrics, calendar, name, control=name == INDEX)
        if name == INDEX:
            benchmark = navs[0]
        require(navs[0].index.equals(benchmark.index), f"{name}: benchmark trading dates differ")
        for s, m in zip(navs, metrics):
            diff = s - benchmark
            ir = np.sqrt(252) * diff.mean() / diff.std() if diff.std() > 1e-14 else None
            close_value(ir, m["information_ratio"], f"{name}: archived IR differs from daily excess returns")
        net[name] = [m["period_return"] for m in metrics]
        rows.append(performance_row(name, metrics))
        if name in {SINGLE, TEAM}:
            pairs.append(interval_row("W3 "+paper.LABEL[name], navs, cfg["bootstrap"]))
    diagnostics = []
    decision_dates = []
    for side, (folder, book) in enumerate(zip(folders, books)):
        attribution = paper.read(folder/"attribution.json")
        for k, hi, lo in (("total", TEAM, FIXED), ("exposure", MATCHED, FIXED), ("selection_execution", TEAM, MATCHED)):
            close_value(attribution[k], net[hi][side]-net[lo][side], f"{k}: attribution differs from net wealth")
        extra = attribution["exposure_matching"]
        sessions = book[TEAM]["sessions"]
        dates = [(s["snapshot"]["signal_date"], s["execution_date"]) for s in sessions]
        require(dates == sorted(set(dates)) and len(dates) == extra["decision_count"],
                "Trading decision dates and exposure matching count differ")
        require(dates == [(d["signal_date"],d["execution_date"]) for d in extra["decisions"]],
                "Exposure matching has different decision dates")
        for name in (FIXED, MATCHED, SINGLE):
            require(dates == [(s["snapshot"]["signal_date"], s["execution_date"]) for s in book[name]["sessions"]],
                    f"{name}: monthly decision dates differ")
        decision_dates.append(dates)
        quality = paper.read(folder/"trading-quality.json")
        audits = []
        for name in (SINGLE, TEAM):
            claims = [s["decision"]["audit"] for s in book[name]["sessions"] if "audit" in s["decision"]]
            n, errors = sum(x["n_claims"] for x in claims), sum(x["n_errors"] for x in claims)
            require(0 <= errors <= n and (n, errors) == (quality[name]["claims"], quality[name]["incorrect_claims"]),
                    f"{name}: citation denominator or error count differs")
            audits.append(f"{errors}/{n}")
        verdicts = Counter(v["action"] for s in sessions for v in
                           s["decision"].get("trace",{}).get("risk",{}).get("order_verdicts",[]))
        events = paper.read(folder/"risk-interventions.json")
        cap_cuts = len({e["decision_date"] for e in events if e["portfolio_equity_cap"] < e["previous_cap"]})
        diagnostics.append([*(paper._fmt(attribution[k], 2, True) for k in ("total","exposure","selection_execution")),
                            paper._fmt(extra["actual"]["max_abs_gap"],2,True),
                            len(extra["actual"]["at_or_above_threshold"]), len(dates), *audits,
                            verdicts["VETO"], verdicts["SCALE_DOWN"], cap_cuts])
    require(decision_dates[0] == decision_dates[1], "Models used different W3 trading decision dates")
    return rows, diagnostics, pairs


def usage_row(stage, tag, folder):
    reported = paper.read(folder/"usage.json")
    journal = [paper.read(p) for p in sorted((folder/"journal").glob("*.json"))]
    tokens, counted = Counter(), 0
    for record in journal:
        usage = record["usage"]
        observed = [usage.get(k, usage.get(alias)) for k, alias in
                    (("input_tokens","prompt_tokens"), ("output_tokens","completion_tokens"))]
        counted += all(value is not None for value in observed)
        for key, value in zip(("input_tokens","output_tokens"), observed):
            require(value is None or type(value) is int and value >= 0, "Invalid journal token count")
            tokens[key] += value or 0
    errors = sum(r[field] is not None for r in journal for field in ("transport_error","parse_error","validation_error"))
    require(reported["attempts"] == len(journal)
            and all(reported[k] == tokens[k] for k in ("input_tokens","output_tokens"))
            and errors == sum(reported[k] for k in ("transport_errors","parse_errors","validation_errors")),
            f"{stage}: token or error totals differ from the journal")
    return (stage,tag,len(journal),counted,tokens["input_tokens"],tokens["output_tokens"],errors)


def comparison_tex(reference, challenger):
    roots = [stages(reference), stages(challenger)]
    require(len({p.resolve() for r in roots for p in r.values()}) == 8, "Expected eight distinct stage archives")
    for paths in roots:
        paper._check_matrix({w: paths[w] for w in paper.WINDOWS}, paths[TRADING])
    providers = [unseal(r["W3"]/"manifest.json")["provider"] for r in roots]
    require([m["provider"] for m in providers] == ["codex", "openai"],
            "Expected a Codex reference and an OpenAI-compatible challenger backend")
    labels = [m["model"] for m in providers]
    require(len(set(labels)) == 2 and all(isinstance(label,str) and re.fullmatch(r"[A-Za-z0-9./:_-]+",label)
                                         for label in labels), "Expected two distinct model identifiers")
    require(all(m.get("reasoning_effort") == "high" for m in providers),
            "Both archives must use the preregistered high reasoning effort")
    require(providers[1].get("json_mode") is True, "Challenger must use the registered JSON request mode")
    text = []
    for tag, paths in zip(("A","B"), roots):
        for stage,p in paths.items():
            text.append(f"% {tag} {stage} artifacts sha256 {sha256_file(p/'artifacts.json')}\n")
            freeze = p/"source-freeze/frozen_v3.json" if stage == TRADING else p/"frozen_v3.json"
            text.append(f"% {tag} {stage} frozen sha256 {sha256_file(freeze)}\n")
    text.append(paper._table("model-identity","各实验组记录的模型与请求参数",
                ["组别","模型","调用后端","推理强度参数","JSON 模式"],
                [(tag,m["model"].replace("_",r"\_"),m["provider"],m["reasoning_effort"],
                  {True:"启用",False:"关闭",None:"未记录"}[m.get("json_mode")]) for tag,m in zip(("A","B"),providers)]))
    text.append("两组各自按验证期结果冻结因子与权重，交易阶段采用本组冻结的等权池。"
                "同一费用方案下，所有差值按 B 减 A 计算。两种服务对推理强度和 token 的定义可能不同。\n")
    decisions, usage, all_pairs, bootstrap_specs = [], [], [], {}
    output_headers = ["策略","A 净收益","B 净收益","差（百分点）","A 净 IR","B 净 IR"]
    for stage in (*paper.WINDOWS,TRADING):
        folders = [r[stage] for r in roots]
        cfg, budget, coverage = check_design(*folders, stage)
        bootstrap_specs[stage] = cfg["bootstrap"]
        usage.extend(usage_row(stage, tag, p) for tag,p in zip(("A","B"),folders))
        if stage != TRADING:
            rows, decision, pairs, split_rows = research_stage(folders, stage, cfg, budget, coverage)
            decisions.append(decision)
            if stage == "W3":
                text.append(paper._table("models-W3-all-splits","W3 全部冻结方法相对沪深 300 的三段净 IR",
                                         ["方法","开发 A","开发 B","验证 A","验证 B","测试 A","测试 B"],split_rows))
                members, formulas = [], []
                for tag, folder in zip(("A","B"),folders):
                    member_rows, expressions = frozen_members(folder,tag)
                    members.extend(member_rows)
                    formulas.extend(expressions)
                text.append(paper._table("models-W3-members","W3 各模型冻结池的成分、权重与单因子验证净 IR",
                                         ["组别","归档因子 ID","等权（百分数）","ICIR 权重（百分数）","验证 IR"],members))
                text.append("下列公式依次给出各成分的价格或成交量输入、运算方向与交易日窗口。"
                            "模型内的代和槽编号对应上表同组归档 ID 的末两段。\n")
                text.extend(formulas)
        else:
            rows, diagnostic, pairs = trading_stage(folders, cfg, coverage["test"])
        all_pairs.extend(pairs)
        text.append(paper._table("models-"+stage, stage+" 样本外费后区间收益（百分数）与相对沪深 300 的净 IR",
                               output_headers, rows))
    text.append(paper._table("models-search","同预算双层搜索的试验机会与回滚次数",
                 ["窗口","每个搜索臂候选数","元策略检查点","A 回滚","B 回滚"],[d[:5] for d in decisions]))
    text.append(paper._table("models-splits","双层进化单因子的开发、验证与样本外净 IR",
                 ["窗口","开发 A","开发 B","验证 A","验证 B","测试 A","测试 B"],
                 [(d[0],*d[5:]) for d in decisions]))
    text.append(paper._table("models-attribution","W3 各组内部的仓位匹配归因（差值为百分点）",
                 ["组别","团队减固定","匹配减固定","团队减匹配","最大仓位差","达阈次数","决策日数"],
                 [(s,*d[:6]) for s,d in zip(("A","B"),diagnostic)]))
    text.append("实际仓位差按两种策略成交后的股票仓位计算，达阈指差距绝对值至少达到 3 个百分点。\n")
    text.append(paper._table("models-audit","W3 事实引用及独立风控审计",
                 ["组别","单经理错引/总引","团队错引/总引","否决单","减量单","降上限日"],
                 [(s,*d[6:]) for s,d in zip(("A","B"),diagnostic)]))
    text.append(paper._table("models-usage","原始日志的请求尝试、令牌和错误事件数",
                 ["实验","组别","尝试","有双向计数","输入 token","输出 token","错误事件"],usage))
    text.append(paper._table("models-paired","两组日均净收益差的同日配对区块自助检验（基点/日）",
                 ["窗口及策略","交易日","B 减 A","95\\% 下限","95\\% 上限","双侧 $p$"],all_pairs))
    specs = {(spec["block_size"],spec["n_resamples"],spec["seed"]) for spec in bootstrap_specs.values()}
    if len(specs) == 1:
        block, reps, seed = specs.pop()
        text.append(f"各窗口使用 {block} 个交易日的循环区块、{reps} 次重抽样和随机种子 {seed}。")
    else:
        text.append(paper._table("models-bootstrap-settings","预登记配对自助参数",
                    ["实验","区块长度","重抽样数","种子"],
                    [(s,b["block_size"],b["n_resamples"],b["seed"]) for s,b in bootstrap_specs.items()]))
    text.append("区间反映本次两条已冻结路径的时间序列不确定性。"
                "每个模型在每个窗口各进行了单次研究，未估计重新采样模型回答造成的差异。\n")
    return "".join(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=paper.ROOT/"results/deepseek-v4.1-flash")
    parser.add_argument("--challenger", type=Path, default=paper.ROOT/"results/challenger")
    parser.add_argument("--output", type=Path, default=DEFAULT_TEX)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify TeX contents (default)")
    mode.add_argument("--write", action="store_true", help="generate verified TeX")
    args = parser.parse_args(argv)
    try:
        target = args.output.resolve()
        require(target.suffix == ".tex", "Choose a .tex comparison output")
        for root in (args.reference, args.challenger):
            for path in stages(root).values():
                require(not target.is_relative_to(path.resolve()), "Output may not overwrite research evidence")
        contents = comparison_tex(args.reference, args.challenger)
        if args.write:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as temp:
                temp.write(contents)
            Path(temp.name).replace(target)
        else:
            require(target.read_text(encoding="utf-8") == contents, f"Comparison TeX differs from evidence: {target}")
            if target == DEFAULT_TEX.resolve():
                require(target in {p.resolve() for p in paper.paper_inputs(paper.PAPER)}, "Paper does not include model comparison")
        print(f"Verified two models, three windows and eight replayed studies: {target}")
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        parser.exit(1, f"Model comparison failed: {exc}\n")


if __name__ == "__main__":
    main()
