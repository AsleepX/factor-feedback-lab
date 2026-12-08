# Factor-Feedback-Lab v3.0：冲击 95+ 期末项目改进重构与实证执行方案

> **目标定位**：《量化金融与深度学习》期末项目 · **方向三：AI 前沿框架的探索（研究框架/范式层面的创新）**  
> **执行对象**：`gpt 6.2 astra urtra`（自主代码重构、实验运行、校验与论文更新 Agent）  
> **核心策略**：**保留现有仓库“零前视泄漏 + Qlib 精确撮合对账 + 确定性无模型回放 + 学术诚实”的顶级工程底座**，在独立 `v3` 模块化架构下补齐方向三 80–90 分与 90+ 分拓展要求中的核心空白，构建可验证、可消融、可发表水准的 **“双层自我进化因子研究（MAP-Elites + 元策略递归自改进）+ 五角色对抗辩论与独立风控交易闭环”** 框架。

---

## 一、现状审计：为什么当前版本只有 ~84–88 分，如何稳拿 95+？

### 1.1 已有核心优势（重构中**必须 100% 保留**）
1. **严格的防前视与冻结机制**：`manifest.json`、`frozen.json`、`frozen-program.json` 哈希锁，信号形成于 $t$ 日收盘、执行于 $t+1$ 日收盘、RankIC 标签为 $P_{t+2}/P_{t+1}-1$。
2. **Qlib 实盘级撮合与浮点精度对账**：`order_execution.py` 中的 `real_shares()` 解决 float32 复权因子导致的整手截断，现金与持仓对账误差 `< 0.01 元`。
3. **无模型确定性回放与高测试覆盖**：`Journal` 全量归档每次请求/响应/校验错误，`replay` 独立复算，现有 12 个测试文件结构清晰。
4. **极佳的学术诚实度**：明确披露 2011–2012 缺失 1,088 个成分股日、2015–2016 日历缺口与负面结果，绝无樱桃采摘。

### 1.2 对照评分说明的致命短板与 95+ 升级映射

| 评分维度（摘自评分说明） | 当前仓库现状与扣分隐患 | v3.0 95+ 重构升级方案 |
| :--- | :--- | :--- |
| **通用要求：金融实盘指标与基准对比** | `market.py` 中 `benchmark=0.0`，**完全缺少相对沪深 300 的超额收益、信息比率 (IR)、RankICIR、Calmar/Sortino、五分组单调性**。在 2011–2012 熊市中，绝对收益为负直接误导了 `v1→v2→v3` 的 Agent 诊断。 | 引入双基准（**沪深 300 指数 `SH000300`** + **沪深 300 等权基准 `CSI300_EW`**），全量输出 Train/Valid/Test 三段完整表、五分组单调性、多空价差、Newey-West $t$ 值、**Deflated Sharpe Ratio (DSR)** 与配对区块自助检验。 |
| **通用要求：组内分工与可复现性** | LaTeX 报告缺失**小组成员分工说明**（评分说明第 1 页硬要求）；`factorlab-auto` 不支持 `--provider demo`，助教无 API Key 无法端到端试跑。 | 论文增加规范的小组分工表模板；`factorlab-v3` 原生支持 `--provider codex\|openai\|demo`，并提供助教 2 分钟离线一键验证路径；严格保持 `results/first-run` 与 `results/autoresearch-v2` 的旧回放不失效。 |
| **方向三 70–80 分：Agent Teams 交易闭环** | 交易阶段实际只有 **1 个** `Portfolio Manager` Agent，无风控官、无宏观分析师；且固定规则因“双边换手额度被卖出占满”导致仓位跌至 **0.11%**（均仓 38.9% vs Agent 72.9%），**+10.5% 收益差严重混杂仓位暴露**；仅 6 次月度决策（118 交易日）样本过薄。 | 升级为 **5 角色交易团队**（信号分析师 + 市场状态/宏观分析师 + 多空对抗辩论 + 独立风控官 + 组合经理）；扩展至完整多行情区间（≥20–24 次调仓）；新增**等敞口机械对照 (`Exposure_Matched_Rule`)**，将收益差精确拆解为 **择时/仓位 Alpha** 与 **选股/换手 Alpha**。 |
| **方向三 80–90 分：高级复杂机制（红蓝军辩论、ReAct 动态工具、宏观上下文）** | ❌ **无多轮红蓝军对抗辩论消除幻觉**；⚠️ 工具调用仅为单次静态二选一（3 个简陋工具），非真正的多步 ReAct；❌ 无宏观/市场状态上下文。 | ① 引入 **2 轮红蓝军（多/空）对抗辩论 + 确定性事实核查器（量化幻觉率）**；② 实现真正多步 **ReAct 循环**（最多 4 步 `Thought→Action→Observation`），接入 **6 个深度量化诊断工具**；③ 引入严格点时（Point-in-Time）**市场状态与微观结构模块**（支持可选冻结宏观数据接入）。 |
| **方向三 90+ 拓展要求：完全自主进化闭环 & 递归自我改进（Recursive Self-Improvement）** | 仅 `v1→v2→v3` 线性 3 步（且后两版单调退化，无法回溯/交叉）；AST 缺少横截面算子（`cs_rank`/`cs_zscore`）与价量相关性算子（`corr`/`cov`）；仅单因子回测，无正交多因子库；**无自我改进（Meta-Evolution）机制与收益/风险评估**。 | ① **第一层（对象级进化，AlphaEvolve + AlphaAgent 范式）**：**MAP-Elites 质量-多样性档案库** + 交叉/变异 + AST 原创性与相关性抗衰减惩罚 + 进化后正交多因子合成（R&D-Agent-Quant 范式）；② **第二层（元级递归自我改进，Darwin Gödel Machine + FinCon Verbal RL 范式）**：每 2 代由 **Meta-Evolver** 审计开发期遥测日志，**自动改写并版本化 Agent 自身的研究策略与诊断工作流 (`AgentPolicy v0→v1→...`)**，附带 **达尔文回滚门控**，并做严格消融与收益/风险量化评估（过拟合缺口、DSR、Token 边际效益）。 |
| **极端行情压力测试与经济学叙事** | 交易测试仅在 2014 H1（窄幅震荡），未覆盖 2015 股灾、2016 熔断、2018 熊市、2020 疫情冲击；未做费率敏感性分析。 | 设计 **3 个跨周期滚动窗口（W1: 2015–2016 股灾熔断、W2: 2017–2018 风格切换、W3: 2019–2020 疫情冲击）** + **1x / 2x / 3x 费率敏感性压力测试** + 3 个深度推理与风控否决全链路案例。 |

---

## 二、总体系统架构（Factor-Feedback-Lab v3.0）

```mermaid
flowchart TB
    subgraph L2["Level 2: 递归自我改进层 (Meta-Evolution, 严格限 Dev 区间)"]
        ME["Meta-Evolver Agent<br/>审计多代遥测日志"] -->|"生成 AgentPolicy Diff<br/>(假设先验/工具策略/审查清单/采样权重)"| POL["版本化策略档案<br/>policy_v0 -> policy_v1 -> ..."]
        POL -->|"达尔文门控验证<br/>(退化自动回滚)"| L1
    end

    subgraph L1["Level 1: 对象级自主因子进化闭环 (MAP-Elites AutoResearch)"]
        ARC["MAP-Elites 行为-质量档案库<br/>(换手率维度 x 信号家族维度)"] -->|"UCB/锦标赛选择<br/>单亲变异 / 双亲交叉"| REACT["ReAct 诊断评审员<br/>(最多4步动态调用6大工具)"]
        REACT -->|"结构化观测证据"| RES["因子研究员 Agent<br/>编写因果 AST 程序"]
        RES -->|"候选 AST + 经济假设"| CRIT["红蓝对抗质检员 Critic<br/>(反量纲错误/反过拟合/反高换手)"]
        CRIT -->|"RED_FLAG 限1次修订"| RES
        CRIT -->|"APPROVE"| EVAL["因果 AST + Qlib 引擎<br/>(Dev 评估: IR + RankICIR - 相关性惩罚)"]
        EVAL -->|"写入档案 + 遥测日志"| ARC
    end

    ARC -->|"达到预算后锁定"| VAL["验证期选型与正交多因子合成<br/>(Valid: 单因子 + 等权/ICIR/Ridge 正交池)"]
    VAL -->|"写入 SHA-256 冻结凭据 frozen_v3.json<br/>此前严禁访问 Test 数据"| TEAM

    subgraph TEAM["样本外多智能体交易闭环 (5-Role Adversarial Agent Team)"]
        SIG["1. 信号与微观结构分析师<br/>(ReAct 查个股波动/排名轨迹)"]
        MAC["2. 宏观与市场状态分析师<br/>(Point-in-Time 趋势/波动/宽度)"]
        SIG & MAC --> DEB["3. 红蓝军多空对抗辩论<br/>(Bull vs Bear 2轮 + 事实幻觉核查器)"]
        DEB --> RISK["4. 独立风控官 Risk Manager<br/>(Approve / Scale-Down / Veto + 回撤降仓)"]
        RISK --> PM["5. 组合经理 Portfolio Manager<br/>输出整手 JSON 指令"]
        PM --> QLIB["本地硬约束校验 -> Qlib SimulatorExecutor<br/>次日收盘撮合 + 现金/持股精确对账"]
    end
```

---

## 三、不可违背的工程与学术红线（`gpt 6.2 astra urtra` 强制约束）

> [!CAUTION]
> 以下 6 条为硬性不变量，任何阶段违反均视为该阶段验收失败：

1. **旧版归档零破坏原则（Backward Compatibility）**：
   - `results/autoresearch-v2/manifest.json` 和 `execution-code.json` 锁定了旧文件（`alpha_program.py`, `program_research.py`, `market.py`, `provider.py`, `autoresearch_provider.py`, `order_execution.py`, `portfolio_study.py`, `autoresearch.py`）的 SHA-256 哈希。
   - **严禁直接修改上述 8 个旧文件的代码逻辑！** 所有新架构统一放在全新子包 `src/factorlab/v3/` 中，在 `pyproject.toml` 新增 CLI 入口 `factorlab-v3 = "factorlab.v3.cli:main"`。
   - 任何时候运行旧测试 `python -m unittest discover -s tests -v` 以及两条旧回放命令（`factorlab.replay` 和 `factorlab-auto replay`）都必须 **100% 通过**。
2. **绝对零前视偏差（Strict Point-in-Time & Causality）**：
   - AST 禁止任何未来偏移（`window >= 1`，严禁 `Ref(x, -k)`）；横截面算子 `cs_rank` / `cs_zscore` 必须严格在**当日历史沪深 300 成分股**上逐日独立计算。
   - 市场状态指标（趋势、波动率、宽度、涨跌停统计）只能使用 $\le t$ 日收盘数据。
   - 开发期进化与 Meta-Evolution **绝对不能读取 Valid 或 Test 区间**；验证期选型与多因子权重拟合 **绝对不能读取 Test 区间**；必须在 `frozen_v3.json` 落盘且哈希锁定之后，测试器才允许打开 Test 区间（必须有 `SpyMarket` 单元测试强断言证明）。
3. **学术诚实与无樱桃采摘（Zero Cherry-Picking）**：
   - 所有超参数、候选预算、时间切分、案例抽取规则必须在运行真实 LLM 实验前写入 `configs/v3_*.json` 并被 `manifest.json` 哈希锁定。
   - 无论实验结果优于、持平还是局部弱于基线，必须如实报告全部窗口、全部消融组、全部失败与回滚记录，严禁事后修改区间或挑选好结果。
   - 必须如实披露课程数据的缺失成分股日、停牌/涨跌停拒单率及日历缺口。
4. **100% 无模型确定性回放（Deterministic Offline Replay）**：
   - 所有 Agent 调用（ReAct 每一步、研究员、红蓝辩论每轮、风控官、组合经理、Meta-Evolver）必须经过 `v3/journal.py` 完整落盘（含精确 prompt、response、parse/validation error、token usage、policy version）。
   - `factorlab-v3 replay --evidence <dir> --output <out>` 必须在**不调用任何 LLM** 的情况下重新编译 AST、重新运行 Qlib 回测与撮合、逐日比对全部 NAV 与订单账本（`rtol=1e-8`），输出 `verification.json`。
5. **Qlib 账本精确对账（Exact Accounting Reconciliation）**：
   - 复用并保留 `real_shares()` 浮点修正逻辑；每笔模拟成交的股数变化、现金流、累计费用、日净值必须与 Qlib `SimulatorExecutor` 逐项闭环核对（现金差 `< 0.01 元`，股数差 `0.00`）。
6. **Provider 鲁棒性与离线可测性**：
   - `v3/provider.py` 支持 `codex`、`openai`（含自定义 `OPENAI_BASE_URL`）、`demo`（确定性离线演示，完整走通所有多角色/ReAct/辩论/Meta-Evolution 路径！）。
   - 支持 `--model` 和 `--reasoning-effort`（`low|medium|high`，不再写死 `"low"`）；对网络瞬时故障实现指数退避重试（最多 3 次），对 JSON 畸形/Schema 错误提供有界修复（最多 3 次，全部记录在 Journal 中）。

---

## 四、目标代码目录结构设计

```text
src/factorlab/
├── (原有 v1/v2 模块保持只读不变，确保旧回放 100% 兼容)
└── v3/
    ├── __init__.py
    ├── config.py           # v3 配置 Schema 校验、多窗口配置加载与哈希摘要
    ├── provider.py         # 统一 JSON Provider (codex / openai / demo), 重试与 reasoning_effort 支持
    ├── journal.py          # 全链路可回放审计日志 (支持 ReAct 多步、辩论轮次、Meta-Policy 版本追踪)
    ├── dsl.py              # 扩展因果 AST (OHLCV[+VWAP] + 时序滚动 + 相关性 + 点时横截面 cs_rank/cs_zscore)
    ├── metrics.py          # 金融级全指标 (RankIC/IR/NW-t/五分组/双基准超额/Sortino/Calmar/DSR/配对区块自助)
    ├── market_v3.py        # 扩展 Qlib 引擎 (AST 混合求值 + 双基准 SH000300/CSI300_EW + 数据覆盖审计)
    ├── diagnostics.py      # 6 大 ReAct 量化诊断工具 (benchmark_attribution/ic_decay/quintile/regime/microstructure/redundancy)
    ├── regime.py           # 点时市场状态与微观结构快照 + 可选冻结宏观数据适配器
    ├── evo_research.py     # Level-1: MAP-Elites 档案库 + ReAct 诊断评审 + 红蓝质检员 + 变异/交叉进化
    ├── meta_evolver.py     # Level-2: AgentPolicy 版本档案 + 遥测聚合 + 元策略自我改写 + 达尔文回滚门控
    ├── factor_pool.py      # 验证期正交因子池筛选 + 3 种透明合成器 (Best-Single / EW-Rank / ICIR & Ridge)
    ├── execution_v3.py     # 基于 Qlib 的多角色显式整手执行适配层 (复用精确对账 + 扩展换手/敞口控制)
    ├── agent_team.py       # 5 角色交易团队 (信号/宏观/2轮多空辩论/幻觉核查/风控官/组合经理) + 4 组对照
    ├── stress_test.py      # 极端行情切片评估 + 1x/2x/3x 交易成本敏感性压力测试
    ├── report.py           # 自动化 Markdown 报告 + 高分辨率出版级 PDF/PNG 图表生成
    ├── replay.py           # 无模型确定性全量回放与校验器
    └── cli.py              # 统一 CLI: factorlab-v3 {audit-data, research, trade, stress, run, replay}

configs/
├── v3_w3_main.json         # 主全消融实验配置 (Dev 2015-17 / Valid 2018 / Test 2019-2020.09)
├── v3_w1_crash.json        # 极端行情窗口 W1 (Dev 2011-13 / Valid 2014 / Test 2015-2016 股灾熔断)
└── v3_w2_shift.json        # 风格切换窗口 W2 (Dev 2013-15 / Valid 2016 / Test 2017-2018 蓝筹牛+熊市)

tests/
├── (原有 12 个测试文件全部保留并通过)
├── test_v3_dsl.py
├── test_v3_metrics.py
├── test_v3_diagnostics.py
├── test_v3_regime.py
├── test_v3_evo_and_meta.py
├── test_v3_factor_pool.py
├── test_v3_agent_team.py
├── test_v3_stress_and_replay.py
└── test_v3_end_to_end_demo.py
```

---

## 五、分阶段详细执行计划（Phase 0 → Phase 7）

> **执行指引**：请严格按阶段顺序推进。**每个阶段必须先通过该阶段的 Acceptance Gate（单元测试 + 不变量校验）才能进入下一阶段。**

---

### Phase 0：环境勘测与基线体检（不改代码）

**目标**：摸清本地 Python 环境、`QLIB_DATA_DIR` 真实数据范围、可用字段（`$vwap` 与 `SH000300` 是否存在）、LLM 调用渠道，以及现有测试与回放基线。

**具体任务**：
1. 检测可用的 Python 3.12 环境 / `.venv` / conda 环境，以及 `pyqlib==0.9.7`、`pandas`、`numpy`、`matplotlib`、`scipy`（及可选 `scikit-learn` / `lightgbm`）、`xelatex`、`latexmk`、`codex` CLI。
2. 定位并核查本地 Qlib `cn_data` 目录：
   - 记录 `calendars/day.txt` 首尾日期与各自然年交易日数（重点确认 2011–2020 覆盖）。
   - 检查 `features/sh000300/close.day.bin` 是否存在及日期完整性。
   - 抽样/全量检查 CSI 300 成分股的 `features/` 下是否存在 `vwap.day.bin` 及其覆盖率。
   - 检查 `instruments/csi300.txt` 在 W1/W2/W3 三个窗口的成分股文件缺失情况。
3. 运行现有全部测试与回放，确认基线全绿：
   ```bash
   export PYTHONHASHSEED=0
   python -m unittest discover -s tests -v
   python -m factorlab.replay --evidence results/first-run --output /tmp/verify-legacy-a
   factorlab-auto replay --evidence results/autoresearch-v2 --output /tmp/verify-legacy-b
   ```
4. 将环境勘测结论写入 `scratch/phase0_audit.json`（不污染 Git），据此微调 `configs/v3_*.json` 的精确交易日边界与 `allowed_fields`（仅在 `$vwap` 覆盖率 > 95% 时启用 `vwap`，否则严格锁定 5 个 OHLCV 字段）。

**Phase 0 验收门控**：
- 旧 12 个测试模块 100% 通过；两份旧归档回放 100% 匹配；明确确认 `QLIB_DATA_DIR` 和 `SH000300` 可用性。

---

### Phase 1：v3 基础设施、扩展因果 AST 与金融级全指标引擎

**新建文件**：`v3/__init__.py`, `v3/config.py`, `v3/provider.py`, `v3/journal.py`, `v3/dsl.py`, `v3/metrics.py`, `v3/market_v3.py`

#### 1.1 `v3/dsl.py` — 扩展因果因子 AST 与规范化器
- **允许节点**：
  - `Leaf`: `{"field": name}`，默认 `open, high, low, close, volume`（可选 `vwap`）。
  - `Unary`: `neg`, `abs`, `sign`, `log1p_abs` ($\operatorname{sign}(x)\ln(1+|x|)$)。
  - `CrossSectional`（**点时横截面算子**）：
    - `cs_rank`: `{"op": "cs_rank", "arg": node}` → 在当日有效成分股上计算 percentile rank 并中心化至 $[-0.5, +0.5]$。
    - `cs_zscore`: `{"op": "cs_zscore", "arg": node}` → 当日有效成分股先按 MAD 缩尾（$[\text{med} - 3\cdot 1.4826\cdot\text{MAD},\ \text{med} + 3\cdot 1.4826\cdot\text{MAD}]$），再标准化均值 0 标准差 1（若标准差 $<10^{-8}$ 返回 0）。
  - `RollingUnary`（严格因果，`window` 必须为 `int` 且非 `bool`）：
    - `lag` ($1\le w\le 60$), `delta` ($1\le w\le 60$), `return` ($1\le w\le 60$), `mean` ($2\le w\le 60$), `ema` ($2\le w\le 60$), `std` ($2\le w\le 60$), `ts_rank` ($2\le w\le 60$), `ts_max` ($2\le w\le 60$), `ts_min` ($2\le w\le 60$), `ts_argmax` ($2\le w\le 60$, 归一化至 $[0,1]$), `ts_argmin` ($2\le w\le 60$), `skew` ($5\le w\le 60$)。
  - `RollingBinary`: `corr(left, right, window)`, `cov(left, right, window)` ($5\le w\le 60$)。
  - `Binary`: `add`, `sub`, `mul`, `div`（安全除法，分母 $|d|<10^{-8}$ 置 0）, `max2`, `min2`。
- **复杂度约束**：最大深度 `_MAX_DEPTH = 6`，最大节点数 `_MAX_NODES = 25`。
- **关键辅助函数**：
  - `canonical_expr(tree) -> str`：规范化交换律操作数（`add`/`mul`/`max2`/`min2`/`corr`/`cov`），用于精确去重。
  - `ast_stats(tree) -> dict`：返回 `node_count`, `depth`, `fields_used`, `ops_used`, `signal_family`（自动分类为 `price_mom_rev` / `volatility_risk` / `volume_price` / `cross_sectional_composite`，作为 MAP-Elites 行为轴！）。
  - `ast_similarity(tree_a, tree_b) -> float`：基于子结构多重集 Jaccard 相似度（$[0, 1]$），用于 AlphaAgent 风格的 AST 原创性检验。
  - `to_qlib_expr(tree) -> str | None`：若不含 `cs_*` / `log1p_abs` / `ts_argmax` 等，直接编译为原生 Qlib 表达式；否则返回 `None` 交由 `MarketV3.compute_scores()` 的递归因果 DataFrame 求值器执行。
  - **等价性保障**：对所有纯时序子树，递归 DataFrame 求值结果与 Qlib `D.features` 结果在单元测试中校验一致（`rtol=1e-5`）。

#### 1.2 `v3/metrics.py` — 机构级全指标与多重检验校正
实现以下纯函数（全部有单元测试）：
- `compute_signal_metrics(scores_df, close_df, horizons=(1, 3, 5, 10, 20))`：
  - `rank_ic`, `rank_ic_std`, `rank_icir`（日度与年化 $\sqrt{252}\cdot\mathrm{RankICIR}$）, `ic_t_stat_nw`（Newey-West HAC 滞后 5 日 $t$ 统计量）, `ic_win_rate`, `decay_curve`（1/3/5/10/20d RankIC 与 RankICIR）。
- `compute_quintile_metrics(scores_df, next_ret_df, n_groups=5)`：
  - 每日按得分等分 5 组（Q1 最低分 → Q5 最高分），计算各组费前日均收益、年化收益、夏普、累计净值序列；输出 `q_annual_returns: [q1..q5]`, `long_short_annual` (Q5−Q1), `long_short_sharpe`, `monotonicity_spearman`（组号与年化收益的 Spearman 相关）, `top_vs_mid_spread` (Q5−Q3) vs `mid_vs_bot_spread` (Q3−Q1)（识别多头选优 vs 空头排雷不对称性）。
- `compute_portfolio_metrics(nav_df, benchmark_ret=None, ew_benchmark_ret=None)`：
  - 绝对指标：`period_return`, `annual_return`, `annual_vol`, `sharpe`, `sortino`, `calmar`, `max_drawdown`, `turnover`, `annual_fee_drag`, `avg_exposure`, `win_day_rate`。
  - 相对指标（对 `SH000300` 和 `CSI300_EW` 分别计算）：`excess_period_return`, `excess_annual_return`, `tracking_error`, `information_ratio`, `excess_max_drawdown`, `beta`, `annual_alpha`, `active_win_rate`。
- `deflated_sharpe_ratio(returns, n_trials)`：
  - 实现 Bailey & López de Prado (2014) 的 **DSR**（用 $\sigma_{\text{SR}}$、样本偏度 $\gamma_3$、峰度 $\gamma_4$ 与试验次数 $N_{\text{trials}}$ 计算预期最大零假设夏普 $\mathrm{SR}_0$ 及概率 $\mathrm{DSR}\in[0,1]$），量化搜索过拟合风险！
- `paired_block_bootstrap(ret_a, ret_b, block_size=10, n_resamples=10000, seed=20261208)`：
  - 输出平均日收益差（bps/日）与 **夏普比率差** 的 95% 置信区间及双侧 bootstrap $p$ 值。

#### 1.3 `v3/market_v3.py` — 双基准回测与数据覆盖自动审计
- **滚动预热缓冲（Lookback Warmup）**：对 `cs_*` 混合求值器，从 `start` 之前 120 个交易日加载原始 OHLCV 与历史成分，严格按每日成分掩码，再切片至 `[start, end]`，杜绝滚动窗口在区间开头缺失 60 天且绝对不读取 `> end` 的任何数据。
- **双基准对齐**：
  - 自动读取 `SH000300` 收盘价计算逐日指数收益率（若缺失则显式标记 `csi300_index_available=False`）。
  - 同步计算 `CSI300_EW`（当日有效历史成分次日等权收盘收益）。
- **数据审计器 `audit_split_coverage(start, end)`**：输出交易日数、缺失收盘价的成分股日数量与涉及代码、停牌率、涨跌停触及率、最大相邻交易日间隔（自动识别日历缺口）。
- **费率与滑点覆盖参数**：支持传入 `cost_multiplier`（1.0 / 2.0 / 3.0）及可选 `extra_slippage_bps`，用于压力测试。

#### 1.4 `v3/provider.py` & `v3/journal.py`
- `v3/provider.py`：
  - `OpenAICompatibleJsonProvider`：支持 `response_format={"type": "json_object"}`（可配置关闭以兼容所有端点）、`temperature`（可选）、`reasoning_effort`、指数退避重试（3 次，仅重试网络/429/5xx）。
  - `CodexJsonProvider`：从配置读取 `--model` 和 `--reasoning-effort`（不再硬编码 `"low"`），保留只读沙箱与禁用外部工具的安全隔离。
  - `DemoJsonProvider`：根据 prompt 中的角色标记（`ROLE=REACT_REVIEWER / FACTOR_RESEARCHER / CRITIC / META_EVOLVER / SIGNAL_ANALYST / MACRO_ANALYST / BULL / BEAR / RISK_MANAGER / PORTFOLIO_MANAGER`）返回**语法合法、金融逻辑合理、引用真实输入键值**的确定性 JSON，保证 `--provider demo` 能跑通完整 v3 闭环。
- `v3/journal.py`：
  - 记录每一笔调用的 `key`, `role`, `attempt`, `policy_version`, `prompt`, `response`, `parse_error`, `validation_error`, `usage`, `latency_ms`。
  - 回放模式严格核对 `prompt` 与 `key` 一致性，消费所有调用并在结束时断言无多余/缺失调用。

**Phase 1 验收门控**：
- `tests/test_v3_dsl.py`、`tests/test_v3_metrics.py` 全部通过：
  - 验证 `cs_rank`/`cs_zscore` 仅使用当日成分且改变未来日期行情不影响当日因子值（因果性单测）。
  - 验证纯时序 AST 的 DataFrame 求值与 Qlib `D.features` 一致。
  - 验证 `DSR`、五分组单调性、双基准 IR、配对区块自助在已知解析解上的数值精度。

---

### Phase 2：多步 ReAct 诊断引擎与点时市场状态模块

**新建文件**：`v3/diagnostics.py`, `v3/regime.py`, `tests/test_v3_diagnostics.py`, `tests/test_v3_regime.py`

#### 2.1 `v3/diagnostics.py` — 6 大工具 + 多步 ReAct 循环
- **6 个开发期诊断工具**（强制传入 `dev_bounds`，禁止访问 Valid/Test）：
  1. `benchmark_attribution(version_id)` → 毛/净累计收益、CSI300 收益、**超额年化、IR、Beta、年化费率拖累、日均换手**。
  2. `ic_decay(version_id)` → 1/3/5/10/20d RankIC、RankICIR、Newey-West $t$ 值及半衰期估计。
  3. `quintile_analysis(version_id)` → Q1–Q5 年化收益数组、单调性得分、多空价差、Q5−Q3 vs Q3−Q1 对称性。
  4. `regime_stability(version_id)` → 季度 RankIC、牛/熊月 RankIC 与超额收益、高波/低波月 RankIC 与超额收益。
  5. `turnover_and_microstructure(version_id)` → 日均换手、隐含平均持仓天数、Top30 逐日 Jaccard 重合率、因停牌/涨跌停被拒订单占比。
  6. `pool_redundancy(version_id)` → 与档案库所有现有精英因子的最大/平均横截面 Spearman 相关性（含最相似因子 ID）、以及最大 AST 结构相似度。
- **真正的多步 ReAct 协议**（`run_react_diagnosis(..., max_steps=4)`）：
  - 每步模型输出严格 JSON：
    ```json
    {
      "thought": "中文推理：基于目前观测，下一步为何需要查此工具或得出结论",
      "action": "call_tool" | "finish",
      "tool_name": "benchmark_attribution" | ... | null,
      "target_version_id": "g2_c1" | null,
      "final_diagnosis": {
        "primary_bottleneck": "alpha_weak | cost_drag | high_turnover | regime_fragile | redundant | long_leg_weak",
        "key_observations": [{"key": "benchmark_attribution.information_ratio", "value": 0.42}],
        "economic_diagnosis": "中文金融原理解释",
        "actionable_directions": ["建议方向1", "建议方向2"]
      }
    }
    ```
  - 确定性校验器：强制 `key_observations` 中的每一个 `key` 和 `value` 必须**精确匹配**本轮 ReAct 实际调用工具返回的真实数值（浮点误差 `< 1e-4`），**彻底杜绝诊断幻觉**！
  - 至少调用 2 个不同工具后才允许 `action="finish"`（或在达到 `max_steps=4` 时强制收敛）。

#### 2.2 `v3/regime.py` — 点时市场状态与可选宏观适配器
- `MarketRegimeAnalyzer.snapshot(as_of_date)`（严格使用 $\le t$ 日收盘数据）：
  - 计算并输出结构化 `regime_snapshot`：
    - `index_ret_5d`, `index_ret_20d`, `index_ret_60d`, `ma20_vs_ma60_ratio`, `trend_label` (`BULL_TREND` / `RANGE` / `BEAR_TREND`)
    - `market_vol_20d_ann`, `vol_percentile_252d`, `vol_label` (`LOW_VOL` / `NORMAL_VOL` / `HIGH_VOL_STRESS`)
    - `breadth_above_ma20`（当日成分股收盘高于 20 日均线的比例）
    - `cs_return_dispersion_5d`（横截面 5 日收益标准差，衡量选股机会空间）
    - `volume_ratio_20d`（市场总成交额/20 日均值）
    - `limit_down_pct`, `limit_up_pct`（当日触及 $\pm 9.5\%$ 近似涨跌停比例，极端恐慌探测！）
  - **可选冻结外部宏观数据接口**：若配置指定 `macro_csv_path`（必须包含 `release_date` 发布日列，严格按 `release_date <= as_of_date` 对齐最新一期，如中国官方制造业 PMI、Shibor 3M、10 年期国债收益率），则自动附加 `macro_indicators` 字段；若未提供，显式记录 `"macro_source": "market_microstructure_only"`。

**Phase 2 验收门控**：
- `test_v3_diagnostics.py` 证明 ReAct 至少执行多步工具调用、伪造观测值会被校验器拒绝。
- `test_v3_regime.py` 证明修改 `t+1` 日及之后行情对 `t` 日 `regime_snapshot` **零影响**（因果不变性测试）。

---

### Phase 3：双层自我进化 AutoResearch 引擎与正交多因子合成

**新建文件**：`v3/evo_research.py`, `v3/meta_evolver.py`, `v3/factor_pool.py`, `tests/test_v3_evo_and_meta.py`, `tests/test_v3_factor_pool.py`

#### 3.1 `v3/evo_research.py` — Level-1：MAP-Elites + 对抗质检 + 变异/交叉
- **MAP-Elites 行为-质量网格（3 × 4 = 12 格）**：
  - 行为轴 1（换手区间）：`low (<10%)`, `mid (10%–22%)`, `high (>=22%)`
  - 行为轴 2（信号家族）：`price_mom_rev`, `volatility_risk`, `volume_price`, `cross_sectional_composite`
- **抗衰减复合适应度（严格仅在 Dev 上计算，借鉴 AlphaAgent KDD 2025）**：
  $$\text{Fitness}(f) = \mathrm{IR}_{\text{net}}^{\text{dev}}(f) + 0.5 \cdot \mathrm{RankICIR}_{\text{ann}}^{\text{dev}}(f) - 0.5 \cdot \max\bigl(0,\ \max_{g \in \mathcal{A}_{\text{other}}} |\rho_{\text{cs}}(f, g)| - 0.50\bigr) - 0.03 \cdot \max(0, \text{Nodes}(f) - 12)$$
  - *经济学直觉*：以净信息比率（抗市场 Beta 干扰！）为主目标，叠加年化 RankICIR（奖赏稳定排序），并对高共线性因子（$|\rho|>0.50$）和过度复杂树（>12 节点）施加正则化惩罚，直接对抗 Alpha 衰减与过拟合。
- **每代工作流（默认 3 个种子 + 6 代 × 每代 3 个候选 = 总预算 21 个候选，支持配置化）**：
  1. **父代采样**：依据当前 `AgentPolicy.selection_weights` 从 MAP-Elites 精英中抽取：
     - Slot 1：`EXPLOIT_MUTATION`（对高 Fitness 精英执行 ReAct 诊断驱动的定向结构变异）
     - Slot 2：`CROSSOVER`（挑选 2 个来自**不同行为格且 $|\rho|<0.45$** 的精英，执行经济学驱动的跨因子组合/交叉）
     - Slot 3：`EXPLORE_NICHE`（针对空白或低覆盖行为格提出全新假设，或按 Policy 探索低换手/价量交互新家族）
  2. **ReAct 诊断**：由 `ReAct Reviewer` 对父代进行 2–4 步工具诊断，输出带真实数据锚点的 `final_diagnosis`。
  3. **因子提案**：`Factor Researcher` 结合 `AgentPolicy`、历史档案摘要、ReAct 诊断结果生成新 AST、经济假设与改动说明。
  4. **红蓝对抗质检员 (`Adversarial Critic`)**：
     - 在调用 Qlib 回测前，依据 `AgentPolicy.critic_checklist` 审查提案：① 是否存在量纲混加（如裸 `$close + $volume`）；② 是否与历史失败模式重复；③ 经济假设是否与 AST 数学行为一致；④ 是否存在明显退化/常数风险。
     - 输出 `{"verdict": "APPROVE" | "REVISE", "critique": "...", "risk_flags": [...]}`。若为 `REVISE`，研究员获得 **1 次定向修订机会**，修订前后均落盘供案例分析与“质检拦截价值”统计！
  5. **Dev 评估与入库**：编译校验 → 去重校验（重复仍消耗预算，保持预算公平！）→ Qlib Dev 回测 → 计算 Fitness → 若优于同格现有精英则更新 MAP-Elites 网格。

#### 3.2 `v3/meta_evolver.py` — Level-2：元级递归自我改进（Darwin Gödel Machine 风格）
- **`AgentPolicy` 结构化状态（全版本落盘 `policies/policy_v{k}.json`）**：
  - `policy_version`, `parent_version`, `hypothesis_priors`（≤5 条精炼研究指导原则）, `preferred_operators`（推荐优先探索算子）, `avoided_antipatterns`（从真实失败中提炼的反模式清单）, `diagnostic_playbook`（ReAct 工具调用优先级策略）, `critic_checklist`（质检员重点排查项）, `selection_weights`（`exploit`/`crossover`/`explore` 权重）, `meta_rationale`（引用具体遥测指标的修改理由）。
- **元进化触发与达尔文验证门控（严格限定在 Dev 内！）**：
  - 在第 2 代、第 4 代结束后触发 `Meta-Evolver Agent`：
    - 输入仅限 Dev 期汇总遥测：各变异类型（mutation/crossover/explore）的平均 $\Delta\text{Fitness}$、各信号家族的平均 Dev IR 与换手、Critic 拦截修改后的胜率、失败/重复率、过去 2 代中提升最大与退化最严重的 2 个具体案例。
    - `Meta-Evolver` 输出结构化补丁生成 `policy_v{k}`，并明确给出可检验的 `expected_improvement_metric`。
  - **达尔文回滚门控（Rollback Gate）**：
    - 运行随后 2 代（一个评估周期）后，自动计算该周期的 **Policy Yield**：
      $$\text{Yield}(p_k) = \Delta\text{ArchiveBestFitness} + 0.5 \cdot \Delta\text{Top3MeanFitness} - 0.5 \cdot \text{InvalidOrDuplicateRate}$$
    - 若新策略周期的 `Yield` 为负或显著低于父策略，系统自动执行 **Rollback** 至历史最佳 `AgentPolicy`，记录 `rollback_event`，并将该次失败经验反馈给下一次元审计！
  - **自我改进消融开关**：配置中设置 `"enable_meta_evolution": true | false`，以便在等预算下精确对比开启与关闭元自改进的真实收益与过拟合风险！

#### 3.3 `v3/factor_pool.py` — 验证期正交多因子池构建与冻结
- 当 Dev 进化达到预算后，**一次性**对全部有效候选在 **Validation 区间**进行评估（此时所有 Agent 均已停机，绝不回传任何 Valid 信息给 LLM）。
- 自动产出并冻结 **3 个层级的结果** 至 `frozen_v3.json`：
  1. `best_single`: 验证期净 IR（或净夏普，可配置且须事前固定！推荐以 **Valid 净信息比率 `information_ratio`** 为主选型标准，并列看较低换手）最高的单因子。
  2. `orthogonal_pool_ew`: 贪心前向筛选最多 $K_f=5$ 个正交因子（要求：Valid 净 IR > 0 或排名靠前，且与已入选因子在 **Dev 期**的截面平均相关系数 $|\rho| < 0.65$），对每个因子每日做 `cs_zscore` 后等权平均合成。
  3. `orthogonal_pool_icir_ridge`: 同一正交池，使用严格在 **Dev+Valid** 上估计的截断正权重（按 Dev/Valid RankICIR 加权或 L2 正则化 Ridge 回归，严禁接触 Test！），并对比 `orthogonal_pool_ew` 验证复杂度是否过拟合。
- 写入 `frozen_v3.json`（含 `archive_digest`, `policies_digest`, `selected_factors`, `combination_weights`），完成哈希锁闭后，方可进入样本外 Test 评估！

**Phase 3 验收门控**：
- `test_v3_evo_and_meta.py` 证明：① MAP-Elites 正确按行为格保留最优解；② Critic 拦截触发修订；③ Meta-Evolver 生成新版本 Policy 并在模拟退化时正确触发 Rollback；④ `SpyMarket` 强断言整个 Research 阶段从未访问 Test 区间。
- `test_v3_factor_pool.py` 证明正交筛选满足 $|\rho| < 0.65$、冻结后篡改任意字段会在测试阶段报错拦截。

---

### Phase 4：五角色对抗辩论交易团队、等敞口归因与极端行情压力测试

**新建文件**：`v3/execution_v3.py`, `v3/agent_team.py`, `v3/stress_test.py`, `v3/report.py`, `v3/replay.py`, `v3/cli.py`, 以及对应测试文件。

#### 4.1 `v3/agent_team.py` — 五角色协作与多轮红蓝辩论交易闭环
在测试期的每个预登记调仓日（如**双周或月度首个交易日**，完整 1.7–2 年区间共 **20–40 个决策日**）：
1. **Role 1 — Signal & Microstructure Analyst（信号分析师，支持 ReAct 工具调用）**：
   - 输入：冻结多因子合成得分的 Top-12 Shortlist + 当前全部持仓（含现价、因子分、当前/前日/5日前排名、20日个股波动率、5日涨跌幅、持仓浮盈亏）。
   - 可选调用 ReAct 工具（最多 2 步）：`inspect_stock_history(code)`（近 20 日量价与排名走势）、`holdings_correlation()`（持仓与候选之间的 60 日收益相关性矩阵，防集中暴露）。
   - 输出：`SignalMemo`（精选 Top 买入候选与需警惕的弱化持仓）。
2. **Role 2 — Macro & Regime Analyst（市场状态分析师）**：
   - 输入：`regime.snapshot(signal_date)`（点时趋势、波动率分位、宽度、涨跌停压力、可选宏观数据）+ 账户当前累计回撤与近期盈亏。
   - 输出：`RegimeMemo`（包含 `regime_assessment`, `recommended_equity_band: [min_w, max_w]`, `defensive_bias`）。
3. **Role 3 — Bull Advocate vs Bear Skeptic（2 轮红蓝对抗辩论，消除幻觉！）**：
   - **Round 1**：Bull 提出建议买入/保留的核心多头逻辑；Bear 针对候选股与现有持仓逐一提出反面风险（追高/接飞刀风险、高波动回撤、换手摩擦、市场下跌 Beta 风险），并明确指出任何缺乏数据支撑的假设。
   - **Round 2**：双方基于 Round 1 交锋进行针对性反驳与收敛，形成 `DebateSummary`（`high_conviction`, `contested`, `recommended_exits`）。
   - **确定性幻觉/事实核查器（`audit_citations`）**：自动扫描 Bull/Bear/PM 输出中的 `cited_facts: [{instrument, field, claimed_value}]`，与真实 `snapshot` 逐项比对，计算并落盘 **`hallucination_rate`** 与 `grounding_score`！
4. **Role 4 — Independent Risk Manager Agent（独立风控官）**：
   - 输入：账户权益、当前回撤、Regime 建议仓位区间、`DebateSummary`、组合经理草案（或与 PM 形成“提案 → 风控审查 → 终版执行”闭环）。
   - 推荐最清晰的工业级流程：**PM Draft → Risk Manager Governance → Final Binding Execution**：
     - PM 基于 `SignalMemo + RegimeMemo + DebateSummary` 提交草案订单 `draft_orders`；
     - Risk Manager 逐笔审查每条草案订单及组合级风控指标（单票权重、预估组合波动率、行业/相关性集中度、账户动态回撤阈值），输出：
       ```json
       {
         "portfolio_equity_cap": 0.70,
         "drawdown_regime_action": "NORMAL | TRIM_RISK | DEFENSIVE",
         "order_verdicts": [
           {"instrument": "SH600519", "action": "APPROVE | SCALE_DOWN | VETO", "approved_lots": 10, "risk_reason": "..."}
         ],
         "overall_risk_note": "..."
       }
       ```
     - 系统强制将 Risk Manager 的 `VETO` / `SCALE_DOWN` 生效为最终提交给 Qlib 的绑定指令（同时记录 `draft` 与 `final` 两套订单，支持事后量化计算**“风控官否决/减仓的每一笔交易，在后续 20 个交易日真实规避了多少亏损或错失了多少收益”**！这是一个会让答辩老师眼前一亮的杀手级实证指标！）。
5. **Role 5 — Portfolio Manager & Qlib Execution**：
   - 确定性 `validate_orders` → Qlib `SimulatorExecutor` 次日收盘撮合 → 现金/股数精确对账。

#### 4.2 彻底消除 v2 仓位混杂的 5 组交易对照实验
所有账户从相同初始资金（100 万元）、相同冻结因子信号、相同调仓日历、相同约束（单票上限 20% 或 25%、每手 100 股、相同费率）出发：
1. **`CSI300_BH`**：沪深 300 指数买入持有基准。
2. **`Fixed_Rank_Rule`**：改进后的机械排名策略（先测算可卖与目标持仓，**将单次换手上限合理分配给卖出与再买入**，不再出现 v2 中因卖出耗尽换手额度导致仓位归零的机械缺陷；持仓目标如 Top-5 等权）。
3. **`Exposure_Matched_Rule`（等敞口机械对照 — 核心归因基准！）**：
   - 在每个调仓日 $t$，读取 `Full_Agent_Team` 决策后的目标股票总仓位 $W_t^{\text{team}} \in [0, 1]$，严格按照冻结因子排名从高到低买入 Top-5 股票，使机械账户的总股票仓位精确匹配 $W_t^{\text{team}}$！
   - **归因公式**（直接写入报告表格与图解）：
     - $\Delta R_{\text{Total}} = R_{\text{Team}} - R_{\text{Fixed}}$
     - $\Delta R_{\text{Timing/Exposure}} = R_{\text{ExposureMatched}} - R_{\text{Fixed}}$（纯仓位择时与现金管理贡献）
     - $\Delta R_{\text{Selection/Execution}} = R_{\text{Team}} - R_{\text{ExposureMatched}}$（纯选股与换手控制贡献）
4. **`Single_Agent_PM`（单智能体消融组）**：仅保留 1 个 Portfolio Manager（无宏观分析师、无多空辩论、无独立风控官），直接检验“多智能体协作 + 辩论 + 风控”相对单 LLM 的真实增量价值与幻觉率下降幅度！
5. **`Full_Agent_Team`（完整 5 角色团队）**。

#### 4.3 `v3/stress_test.py` — 极端行情切片与费率敏感性压力测试
- **交易成本敏感性**：对全部冻结因子组合与交易账户，在 `1x`（买 0.05%/卖 0.15%）、`2x`（0.10%/0.30%）、`3x`（0.15%/0.45% + 10bps 额外滑点代理）下重跑 Qlib 回测，输出费率衰减曲线与盈亏平衡费率倍数。
- **极端行情子区间压力测试**（自动切片，不改模型参数）：
  - `2015_Crash` (`2015-06-12` – `2015-09-15`)
  - `2016_Circuit_Breaker` (`2016-01-04` – `2016-02-29`)
  - `2018_Bear` (`2018-01-29` – `2018-12-28`)
  - `2020_COVID_Shock` (`2020-01-20` – `2020-03-31`)

**Phase 4 验收门控**：
- `test_v3_agent_team.py` 证明：① 5 角色全链路闭环及 Qlib 现金/持仓 0 误差对账；② Risk Manager `VETO`/`SCALE_DOWN` 被强制执行且准确记录；③ `Exposure_Matched_Rule` 仓位偏差 `< 3%`（受限于整手与价格波动）；④ 幻觉核查器准确捕捉故意注入的错误排名引用。
- `test_v3_end_to_end_demo.py` 使用 `--provider demo` 完整跑通 `research → trade → stress → report → replay` 全流程，验证无模型回放 100% 匹配。

---

### Phase 5：严谨的真实 LLM 实证与消融实验执行

**目标**：使用真实大模型（通过配置指定的 `codex` / `openai` 及模型名，例如 `gpt-6.2-astra-ultra` 或可用最强推理模型；运行前确认 provider 连通性与预算）跑出完整、可复现、哈希锁定的归档证据 `results/v3-*`。

#### 5.1 完整实验矩阵（建议控制总调用规模在可承受范围内，同时达到顶会消融标准）

| 实验编号 | 实验名称 | 时间切分 | 对照组与核心对比 | 产出目录 |
| :--- | :--- | :--- | :--- | :--- |
| **Exp-0 (保留)** | 反馈质量对照（原实验 A） | Dev 17–18 / Val 19 / Test 20 | `feedback` vs `blind` vs `shuffled` vs `random` vs `seed` | `results/first-run/`（原样保留） |
| **Exp-1 (核心主消融)** | **因子进化范式 5 路消融** | **W3**：Dev 2015–17 / Val 2018 / Test 2019–2020.09 (422 交易日) | ① `Seed_Rev5`（5 日反转）<br/>② `Random_AST`（同 DSL 21 预算随机搜索）<br/>③ `Linear_AutoResearch`（v2 线性无档案无辩论基线，同等 21 预算或 6 步对照）<br/>④ `Evo_NoMeta`（MAP-Elites + ReAct + Critic，关闭 Meta-Evolution，21 预算）<br/>⑤ `Evo_SelfImproving`（完整双层自进化 + Meta-Policy + 达尔文回滚，21 预算）<br/>⑥ `Evo_MultiFactor_Pool`（基于 ⑤ 冻结的正交多因子合成：EW & ICIR-Ridge） | `results/v3-w3-ablation/` |
| **Exp-2 (跨周期泛化)** | **多行情滚动泛化与极端压力测试** | **W1** (Test 2015–2016 股灾+熔断) & **W2** (Test 2017–2018 蓝筹+熊市) | 在 W1、W2 独立重跑 `Evo_SelfImproving` + `Evo_MultiFactor_Pool` vs `Seed_Rev5` & `Random_AST`，输出 3 窗口汇总表 + 极端子区间切片 + `1x/2x/3x` 成本敏感性 | `results/v3-w1-crash/`<br/>`results/v3-w2-shift/` |
| **Exp-3 (交易团队消融)** | **5 角色对抗辩论与风控闭环** | **W3 Test** (`2019-01-02` – `2020-09-24`，月度调仓共 **21 个决策日**，覆盖 2019 反弹 + 2020 疫情冲击) | 使用 Exp-1 冻结的 `Evo_MultiFactor_Pool` 信号，对比：<br/>① `CSI300_BH`<br/>② `Fixed_Rank_Rule`<br/>③ `Exposure_Matched_Rule`（等敞口归因）<br/>④ `Single_Agent_PM`（单 Agent 消融）<br/>⑤ `Full_Agent_Team`（5 角色 + 2 轮辩论 + 独立风控） | `results/v3-w3-trading/` |

> [!TIP]
> **Token 与时间预算护栏**：
> - 先用 `--provider demo` 在真实 `cn_data` 上跑通全部 3 个配置，测量 Qlib 计算耗时（通常每次全回测仅 1–3 秒，整个 demo 全矩阵 < 3 分钟）。
> - 在跑真实 LLM 前，计算精确调用次数：
>   - `Evo_SelfImproving`（21 预算 = 3 种子 + 6 代 × 3）：约 ~70–90 次短 JSON LLM 调用（支持中断续跑，`Journal` 自动复用已完成调用！）。
>   - `Full_Agent_Team`（21 个月度决策日 × 6–7 次调用/月）：约 ~130–145 次调用（含 ReAct 1–2 步、2 轮辩论、风控、PM）。
>   - `Single_Agent_PM`：21 次调用。
>   - 若单次调用预算紧张，可先完整跑通 **Exp-1 (W3) + Exp-3 (W3)**，再跑 **Exp-2 (W1 股灾熔断窗口，最有说服力的极端行情测试！)** 和 **W2**。绝不允许为了省事而伪造结果或混用 demo 数据冒充真实 LLM！

#### 5.2 自动案例抽取（严禁按收益事后挑选！）
在 `configs/v3_*.json` 中预先登记确定性案例抽取规则：
- **案例 1（自我进化与元策略修订全链）**：选取 `Evo_SelfImproving` 中第一次发生 `Critic REVISE` 或第一次 `Meta-Policy` 更新并产生正 `ΔFitness` 的版本，完整导出 ReAct 工具调用轨迹 → 质检员质疑 → 研究员 AST 修订 Diff → 开发/验证/测试三段表现。
- **案例 2（常规调仓多角色辩论与精确对账）**：沿用无偏规则（建仓后首个有卖出成交的调仓日，取首笔卖出），完整追踪 5 角色意见、引用核查结果、Qlib 成交与 0.00 元现金核对。
- **案例 3（极端波动风控干预案例）**：预定义规则——选取测试期内 `vol_label == "HIGH_VOL_STRESS"`（如 2020 年 2–3 月疫情冲击）下**首次发生 Risk Manager `VETO` 或 `SCALE_DOWN` 或仓位上限下调**的决策日，追踪风控理由及该决定随后 20 个交易日的真实事后表现（无论事后看对还是看错，如实汇报！）。

**Phase 5 验收门控**：
- 对每个 `results/v3-*` 目录运行独立无模型回放：
  ```bash
  factorlab-v3 replay --evidence results/v3-w3-ablation --output /tmp/verify-v3-ablation
  factorlab-v3 replay --evidence results/v3-w3-trading --output /tmp/verify-v3-trading
  ```
- 所有目录生成通过校验的 `verification.json`，零误差匹配！

---

### Phase 6：出版级可视化、中文课程论文重构与汇报材料

**目标**：产出可直接达到 95–99 分标准的最终论文 PDF、可复现仓库 README 与课堂汇报结构。

#### 6.1 出版级矢量图表（统一用 `matplotlib` 生成矢量 PDF 放入 `docs/期末论文/课程报告单栏版/figures/`）
1. `fig_architecture_v3.tex`（TikZ 矢量架构图）：清晰呈现 **Level-2 元自改进 + Level-1 MAP-Elites 进化 + 验证冻结闸门 + 5 角色交易团队 + Qlib 撮合**。
2. `fig_evolution_trajectory.pdf`：左图为各消融组随评估预算推进的 Dev Best Fitness 与 Archive Coverage 曲线（标注 Meta-Policy 更新/回滚节点）；右图为最终冻结因子在 **Train / Valid / Test** 三段的 Net IR 与 DSR 对比柱状图（直击过拟合检验！）。
3. `fig_quintile_and_decay.pdf`：左图为冻结多因子池的 **Q1–Q5 五分组累计净值与单调性柱状图**；右图为 1/3/5/10/20 日 RankIC 衰减曲线（与 5 日反转对比，直观展示抗衰减改进）。
4. `fig_trading_attribution.pdf`（双面板）：上面板为 5 个交易账户在 W3 样本外（标注 2020 疫情冲击灰影区间）的费后净值与相对沪深 300 超额净值；下面板为股票仓位轨迹 + **收益归因瀑布图（择时仓位贡献 vs 选股执行贡献）**。
5. `fig_stress_and_cost.pdf`：左图为 `1x / 2x / 3x` 交易费率敏感性夏普/IR 衰减曲线；右图为跨周期（W1 股灾熔断 / W2 风格切换 / W3 疫情冲击）超额收益热力图或分组柱状图。

#### 6.2 LaTeX 论文重构清单（`docs/期末论文/课程报告单栏版/`）
保留原论文严谨克制的学术文风，重构章节以 100% 对齐评分标准：
- **封面与元数据**：补充小组成员与分工入口（并在正文中设规范的**《小组成员分工表》**，直接满足通用要求）。
- **第 1 章 引言与动机**：结合原实验 A（反馈对照）与 v2 教训（熊市绝对收益误导诊断、线性搜索死胡同、仓位混杂），引出 v3 的三大核心研究问题（RQ1 双层自进化能否抗衰减并优于线性搜索；RQ2 元级自我改进的收益与过拟合风险边界；RQ3 五角色对抗辩论与独立风控在等敞口下能否创造净超额与降低幻觉）。
- **第 2 章 相关研究**：系统对标评分说明中的核心文献——`R&D-Agent-Quant (NeurIPS 2025)`、`AlphaAgent (KDD 2025)`、`TradingAgents (2024)`、`FinCon (NeurIPS 2024)`、`AlphaBench (ICLR 2026)`、`Darwin Gödel Machine (2025)`、`AlphaEvolve (2025)`、`Gödel Agent (ACL 2025)`，在 `refs.bib` 中补齐完整规范引用。
- **第 3 章 系统架构与实验设计**：完整给出因果 AST 语法、6 大 ReAct 工具、MAP-Elites 抗衰减适应度公式、Meta-Policy 达尔文回滚机制、5 角色对抗辩论与风控协议、以及 W1/W2/W3 切分与数据缺失审计。
- **第 4 章 实证结果与经济学分析**：
  - **4.1 因子进化五路消融（含 Train / Valid / Test 全三段表格 + DSR + 自助区间）**
  - **4.2 因子经济学解释与抗衰减验证（五分组单调性、IC 衰减曲线、正交多因子池相关性热力图与各入选因子的金融微结构原理解析）**
  - **4.3 元级自我改进的收益与风险评估（Meta-Policy 演化日志、达尔文回滚事件、In-Sample Overfitting Gap、Token 成本效益比）**
  - **4.4 跨周期泛化与极端行情/费率压力测试（2015 股灾、2016 熔断、2018 熊市、2020 疫情冲击、1x/2x/3x 费率）**
  - **4.5 五角色交易团队实证、等敞口归因与幻觉/风控审计（收益拆解表、幻觉率下降统计、风控官 Veto/Scale-Down 事后表现）**
  - **4.6 三个全链路透明案例分析（因子自进化、常规调仓对账、极端行情风控否决）**
- **第 5 章 结论、研究边界与局限性**：保持顶尖学术诚信（模型预训练记忆边界、收盘价撮合假设、盘口冲击未建模、多采样方差）。
- **附录 A：复现指南与证据索引** + **附录 B：完整 ReAct 与红蓝辩论推理日志节选** + **附录 C：小组成员分工说明**。
- 使用 `latexmk -xelatex` 编译出无警告/无表格溢出/无乱码的最终 PDF，并重新打包源码 ZIP。

#### 6.3 根目录 `README.md` 更新
- 提供清晰的一键复现路径（含助教 2 分钟 `--provider demo` 试跑命令、v3 无模型回放命令、旧版 v1/v2 回放命令、以及完整数据下载与指纹核对说明）。

---

### Phase 7：终审自动化核对与 95+ 评分签收

**目标**：用脚本而非肉眼确保代码、数据、论文 100% 一致，无任何低级失误。

1. **编写并运行一致性校验脚本 `scripts/verify_paper_numbers.py`**：
   - 自动抽取 `results/v3-*`、`results/first-run`、`results/autoresearch-v2` 中的关键指标，与论文 `.tex` 中的表格数值交叉比对，确保**零抄写错误**！
2. **全量回归测试**：
   ```bash
   export PYTHONHASHSEED=0
   python -m unittest discover -s tests -v
   ```
   确保原有 12 个测试模块 + 新增 9 个 v3 测试模块 **100% PASS**。
3. **最终评分说明逐项打勾验收（Rubric Sign-off）**：
   - [ ] **通用要求 1**：Qlib 集成 + 完整实盘指标（绝对 + 双基准超额 + IR + 夏普 + Sortino + Calmar + MDD + 换手 + 费率 + 五分组）。
   - [ ] **通用要求 2**：代码高度模块化、清晰 README、无硬编码、离线 demo 可跑、全部实验支持无模型确定性回放。
   - [ ] **通用要求 3**：所有实验严格切分并完整报告 **Train / Valid / Test** 三段结果，含冻结哈希锁与 DSR 多重检验校正。
   - [ ] **通用要求 4**：学术诚实，全面披露数据缺失、日历缺口、负面结果与自我改进风险，零抄袭零造假。
   - [ ] **通用要求 5**：每项策略改进与核心图表均有金融微结构/行为金融学原理解释，报告包含**小组成员分工表**。
   - [ ] **方向三 70–80 分**：5 角色 Agent Team 闭环接入 Qlib 模拟撮合，现金与持仓精确对账，消除仓位暴露混杂。
   - [ ] **方向三 80–90 分**：多轮红蓝军对抗辩论消除幻觉（含定量幻觉核查率）+ 真正多步 ReAct 6 工具动态调用 + 点时市场状态/宏观上下文 + 3 个深度推理与风控日志案例。
   - [ ] **方向三 90+ 分**：完整双层自主进化闭环（MAP-Elites + AlphaAgent 抗衰减 + 正交多因子合成 + Darwin Gödel Machine 元策略递归自改进与达尔文回滚）+ 跨周期极端行情与费率压力测试 + 自我改进收益与风险系统评估。

---

## 六、可直接交接给 `gpt 6.2 astra urtra` 的启动指令模板

可将本方案文件放入仓库（如 `docs/PLAN_V3_95PLUS.md`）后，直接向 `gpt 6.2 astra urtra` 发送以下指令开始分阶段执行：

```text
请严格按照 docs/PLAN_V3_95PLUS.md 中的《Factor-Feedback-Lab v3.0 95+ 改进重构与实证执行方案》开展工作。

强制执行规则：
1. 严格按 Phase 0 -> Phase 7 顺序推进；每完成一个 Phase，必须先运行该 Phase 的全部单元测试与验收门控并汇报实际输出，严禁跳过测试。
2. 绝对不要修改旧版 8 个被哈希锁定的源码文件（保证 results/first-run 与 results/autoresearch-v2 的旧回放和 12 个旧测试模块始终 100% 通过），所有新代码实现于 src/factorlab/v3/。
3. 严格执行零前视泄漏原则：任何开发期进化与 Meta-Evolution 不得读取 Valid/Test；冻结文件 frozen_v3.json 落盘前不得读取 Test。
4. 先用 --provider demo 在真实 Qlib 数据上跑通全链路与回放测试，再启动 Phase 5 的真实 LLM 实证实验；所有实验结果必须如实报告，严禁 cherry-pick 或伪造指标。
5. 现在请先执行 Phase 0（环境与数据勘测 + 运行旧测试与旧回放基线），完成后汇报 Phase 0 勘测结果并立即进入 Phase 1。
```
