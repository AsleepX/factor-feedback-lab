# 自主因子研究与交易决策 Agent

这个项目用沪深 300 日频历史行情研究两个问题：大模型能否利用反馈修改因子，以及它亲自提交的调仓指令能否在相同交易约束下改善组合表现。

| 实验 | Agent 实际决定什么 | 可核查的交付 |
| --- | --- | --- |
| 自主研究与交易 | 研究员编写和改写表达式，评审员选择诊断工具，组合经理指定证券、买卖方向和整数手数。Qlib 执行通过校验的指令。 | [实验协议](docs/AUTORESEARCH.md) · [配置](configs/autoresearch.json) · [研究代码](src/factorlab/program_research.py) · [订单执行](src/factorlab/order_execution.py) |
| 等预算反馈对照 | 在相同的候选机会下，比较真实反馈、错配反馈、无指标与随机搜索。由固定规则将选定的因子转换为订单。 | [实验协议](docs/PROTOCOL.md) · [首次模型实验](results/first-run/README.md) |

## v3 双层因子研究与交易团队

v3 先在开发集迭代因子和研究策略，再用验证集选出单因子与低相关组合。系统把候选档案、研究策略和组合权重写入带 SHA-256 的冻结文件。样本外运行使用同一冻结信号和月度交易日历，比较沪深 300 指数、固定排名、匹配目标仓位的排名规则、单个组合经理与完整团队。[执行方案](gemini_factor.md) · [实现与命令入口](src/factorlab/v3/cli.py)

### 助教快速复现

准备含 `calendars/day.txt`、`instruments/csi300.txt` 和 `features/` 的原始课程行情，设置下面的路径。建议使用 Python 3.12。三个关键数值依赖和 SciPy 版本与归档一致时，可以同时验证 v1、v2、v3。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e . pandas==2.2.3 numpy==2.5.3 scipy==1.18.1
export QLIB_DATA_DIR="/path/to/cn_data"
export PYTHONHASHSEED=0

factorlab-v3 run --config configs/v3_demo.json --provider demo --output runs/v3-demo
factorlab-v3 replay --evidence runs/v3-demo --output runs/verify-v3-demo
python -m unittest discover -s tests -v
```

小窗口 demo 使用课程行情和确定性角色响应，覆盖提案修订、策略更新、队内辩论、独立风控及费用压力测试。回放从日志读取已记录的响应，重算因子、下单、成交与净值。结果见输出目录的 `README.md`，核对结果见回放目录的 `verification.json`。仅核验安装与执行接口时，`python -m unittest discover -s tests -p test_v3_end_to_end_demo.py -v` 会自行创建小型 Qlib 测试行情。

助教可从以下固定版本获取与归档完全一致的课程行情。先验证下载文件的 SHA-256，再解压到数据目录。审计命令会继续核对历史成分文件和指数收盘价的指纹。[市场数据发布页](https://github.com/SunsetWolf/qlib_dataset/releases/tag/v2)

```bash
curl -fL https://github.com/SunsetWolf/qlib_dataset/releases/download/v2/qlib_data_cn_1d_latest.zip -o /tmp/factorlab-cn.zip
printf '%s  %s\n' 8a323fec32e1bd0c1662c1fc753ad033f190523e450936e63c9509796ea32e41 /tmp/factorlab-cn.zip | shasum -a 256 -c - && unzip /tmp/factorlab-cn.zip -d data/cn_data
export QLIB_DATA_DIR="$PWD/data/cn_data"
```

```bash
factorlab-v3 audit-data --config configs/v3_w3_main.json --output runs/v3-data-audit
python -m factorlab.replay --evidence results/first-run --output runs/verify-v1
factorlab-auto replay --evidence results/autoresearch-v2 --output runs/verify-v2
```

### 第三至第七阶段的代码入口

W1、W2、W3 是行情窗口。Phase 0–7 是工程与交付阶段。先对整个项目执行工程验收，再开始正式采样。验收使用合成行情测试、全部回归用例与 v1/v2 的既有归档，不需要模型账户。它核对既有归档锁定的八个源文件，重新执行两次历史回放，并为研究代码、配置、测试和发布工具记录 SHA-256。

```bash
python scripts/verify_v3_project.py --output runs/phase7-project.json
python scripts/verify_v3_project.py --check runs/phase7-project.json
```

为每个模型使用独立的新矩阵目录。传入工程收据后，矩阵会在第一次采样前写入 `project.json`，续跑时检查源码。已有样本的目录无法事后绑定。W3 交易须等同一模型的 W3 研究归档通过独立回放，再读取其冻结因子。每个完成的窗口都有独立的 `verification.json`。论文在八份正式归档全部回放后生成，构建器还会比对每一份归档与工程验收收据中的研究源码。

归档身份以每份 `manifest.json` 的 `project_sha256` 为准。分支历史中工程验收前的 Astra 和 DeepSeek 试跑保留在原提交中，例如 [DeepSeek 的两次窗口试跑](https://github.com/AsleepX/factor-feedback-lab/tree/ac13733/results/deepseek-v4.1-flash)。两模型正式比较从工程验收完成后重新采样。

```bash
python scripts/v3_matrix.py plan
python scripts/v3_matrix.py run --provider demo --output runs/v3-matrix-demo --jobs 3
python scripts/v3_matrix.py run --provider codex --model gpt-6.2-astra --reasoning-effort high --project-receipt runs/phase7-project.json --output runs/v3-matrix-real --jobs 3
python scripts/v3_matrix.py replay --output results --replay-output runs/verify-v3-published --jobs 3
```

每个实验内的模型响应、输入提示和修复尝试按调用保存。同一源码、配置和环境中断后可以沿用原目录恢复。如果研究策略或提示已修改，请使用新的输出目录。历史实验的源码、配置和归档可从它们所在的 Git 提交取回。

### 双模型实验

Astra 通过本机已登录的 Codex CLI 运行。DeepSeek 使用同一套研究与撮合代码，通过官方 OpenAI 兼容接口提交 JSON 请求。双模型正式运行均指定 `high`。DeepSeek V4.1 Flash 使用官方模型标识 `deepseek-flash`，后端版本见[模型说明](https://api-docs.deepseek.com/quick_start/pricing/)。选择和冻结均在各模型自己的窗口内进行。分别给两个模型指定新的输出目录。预登记预算为每模型 573–759 次逻辑调用，重试另计。论文将按模型分别报告实际调用次数与用量。

```bash
export OPENAI_BASE_URL=https://api.deepseek.com
# 通过本机的凭据管理工具向当前进程注入 DEEPSEEK_API_KEY。
OPENAI_API_KEY="$DEEPSEEK_API_KEY" python scripts/v3_matrix.py run --provider openai --model deepseek-flash --reasoning-effort high --project-receipt runs/phase7-project.json --output runs/v3-deepseek --jobs 3
```

### 实验命令

`research` 运行开发集进化与验证集冻结。`evaluate` 另行计算冻结策略的样本外结果与费用敏感性。`trade --frozen-from` 使用既有研究归档运行交易团队。`run` 按配置串联所有阶段。`stress` 重新撮合各档费率。每项运行使用独立输出目录，网络中断后以相同命令和目录重试，日志会复用已完成的请求。

```bash
factorlab-v3 evaluate --config configs/v3_w3_main.json --provider codex --model gpt-6.2-astra --reasoning-effort high --output runs/w3-ablation
factorlab-v3 trade --frozen-from runs/w3-ablation --provider codex --model gpt-6.2-astra --reasoning-effort high --output runs/w3-trading
factorlab-v3 run --config configs/v3_w1_crash.json --provider codex --model gpt-6.2-astra --reasoning-effort high --output runs/w1
factorlab-v3 run --config configs/v3_w2_shift.json --provider codex --model gpt-6.2-astra --reasoning-effort high --output runs/w2
```

已登录的 Codex CLI 可用于真实模型实验。`--provider openai` 支持通过环境变量 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 配置兼容端点，模型名称由 `--model` 传入。可选的 `--macro` 接受包含 `release_date` 的数值 CSV，按发布日期向后匹配，并把输入副本和摘要一同归档。

### 核对已归档的账户、图表与论文数值

账户核对器直接读取原始 Qlib 价格和复权因子，逐笔复算费用、非现金零碎股调整和日终资产，并检查三档成本、收益归因及风控干预的 20 日估值。Astra 的四份归档位于 `results/`，DeepSeek V4.1 Flash 的四份归档位于 `results/deepseek-v4.1-flash/`。跨模型表和 PDF 编译会核验八份独立回放记录。编译使用包含中文字体的 TeX Live、XeLaTeX 和 latexmk。

```bash
python scripts/verify_v3_accounts.py --trading results/v3-w3-trading --research results/v3-w3-ablation --data "$QLIB_DATA_DIR"
python scripts/v3_figures.py --research results/v3-w3-ablation --trading results/v3-w3-trading --cross-window results/v3-w1-crash --cross-window results/v3-w2-shift --output 'docs/期末论文/课程报告单栏版/figures' --format pdf
python scripts/verify_paper_numbers.py --write
python scripts/compare_v3_models.py --write
python scripts/verify_paper_numbers.py --check
python scripts/compare_v3_models.py --check
python scripts/build_v3_paper.py
```

## 期末论文与复现材料

[中文论文 PDF](docs/期末论文/基于沪深300的多智能体因子研究与调仓决策（课程报告单栏版）.pdf) · [可下载的 LaTeX 源码包](docs/期末论文/期末论文_课程报告单栏版_LaTeX源码.zip) · [逐章源码与编译说明](docs/期末论文/课程报告单栏版/README.md)

论文附录 B 逐步对照模型选择的诊断工具、收到的 RankIC 观测、实际改写的程序节点和验证期结果。正文另用一笔 400 手卖单核对决策时排名、成交与费用。补充实验固定原研究的入选因子和五日反转基线，在 2015、2016 两个年度分别回测。冻结因子在两年的费后夏普分别为 0.705、−0.237，基线分别为 0.495、−0.187。课程包两个年度收录 230、226 个日期。论文说明了日历缺口对结果的影响。[补充回测汇总与四条逐日净值](results/frozen-factor-extension)

按下文配置与原归档一致的环境和课程行情后，从仓库根目录复算补充实验。命令核对数据指纹，输出汇总及逐日净值。

```bash
export PYTHONHASHSEED=0
python scripts/check_frozen_factor.py --output runs/extra
diff -qr results/frozen-factor-extension runs/extra
```

## 自主研究结果与成交案例

研究员给出了三个可执行程序。它先用 20 日波动率缩放五日反转，再对反转分子做三日平滑，最后根据 10 日 RankIC 衰减尝试翻转方向。三版在验证期的费后夏普依次为 0.251、−0.079、−0.791，系统冻结了第一版。在统一的日频组合下，冻结因子的样本外夏普为 −0.213，低于五日反转的 0.116。[因子修改与研究报告](results/autoresearch-v2/README.md)

在另一项组合实验中，经理 Agent 与固定排名策略用同一冻结因子分别作出六次月度决策。在 2014 年上半年的 118 个交易日，两者区间费后收益分别为 +5.60% 和 −4.90%，日均股票仓位分别为 72.92% 和 38.91%。持股与现金敞口均有差异，单次历史模拟不足以确认稳定交易优势。[完整订单、费用和日净值](results/autoresearch-v2/portfolios.json)

2014 年 2 月 7 日，SH601238 持仓占 22.40%，截面排名从第 137 升至第 120，仍位列当时所持股票末位。组合经理提交卖出 400 手的指令。2 月 10 日 Qlib 以约 5.7214 元全部成交，成交金额 228,857.21 元，费用 343.29 元，持股从 40,000 股降至零。该笔按预先约定的日期和成交顺序抽取。[中文案例](results/autoresearch-v2/README.md#从指令到成交的逐笔案例) · [原始指令与成交对账](results/autoresearch-v2/trade-case.json)

## 运行自主研究实验

依照下文安装项目并设置 `QLIB_DATA_DIR`。使用已登录的 Codex CLI 时，从仓库根目录运行：

```bash
factorlab-auto run --provider codex --model gpt-6.1-sol --output runs/new-autoresearch
```

只想检查研究阶段，可把 `run` 换成 `research`。系统会保存每版假设、模型编写的可执行 Qlib 表达式、工具诊断和验证期冻结结果。随后用同一目录运行 `run` 会复用记录的调用，继续执行组合实验。支持用 `--provider openai --model 模型名` 切换到已配置的兼容服务。

复算已发布结果，使用课程数据并运行以下命令。回放读取归档响应，重新执行诊断、选型、下单和撮合，逐项比较日净值、交易账本和案例。

```bash
factorlab-auto replay --evidence results/autoresearch-v2 --output runs/autoresearch-replay
```

[本次独立回放的核对记录](results/autoresearch-v2/verification.json)

## 等预算反馈对照

在相同的候选预算下，同一大语言模型分饰评审员与研究员，尝试改进沪深 300 日频选股因子。实验改变模型看到的历史反馈，观察它会提出什么新公式，以及按验证集选出的公式在样本外能做到什么。四个搜索组各用 15 个候选位置，另加原始五日反转和五日平滑反转两条固定策略。

### 首次真实模型实验

三组大模型共调用 24 次，四个搜索组合计记录 60 个候选位置。2020 年 1 月 2 日至 9 月 24 日，共 179 个样本外交易日。真实反馈组日均双边换手 5.84%，费后夏普 0.347；无指标反馈组为 0.271，错配反馈组为 0.446，随机组为 0.644，固定五日反转为 0.763。准确反馈组在这一窗口换手最低，风险调整后收益仍落后于错配和随机搜索。只有一个时间窗口、一次模型采样，无法据此判定真实反馈有稳定优势。[完整结果、净值图与逐轮回放](results/first-run/README.md)

独立进程重新执行了 6 个组合，各自的 179 行净值、收益、费用、换手与 RankIC 均与归档一致。真实反馈组的一次调仓使用 2020 年 1 月 3 日收盘信号，在 1 月 6 日收盘产生 7 笔实际模拟成交，总费用 2,247.57 元。[复算校验](results/first-run/verification.json) · [调仓案例](results/first-run/trade-case.json)

### 对照实验入口

| 想了解什么 | 入口 |
| --- | --- |
| 各组能看到什么、如何防止前视、怎样计算净收益 | [实验协议与论文对照](docs/PROTOCOL.md) |
| 样本区间、预算、持股数、初始资金、费率 | [可执行实验配置](configs/course.json) |
| 如何定义因子、调用两名 Agent、选出赢家 | [公式](src/factorlab/formula.py) · [模型接口](src/factorlab/provider.py) · [实验流程](src/factorlab/experiment.py) |
| 如何把公式变成订单、核对净值和实际成交 | [Qlib 回测模块](src/factorlab/market.py) · [成交时点回归测试](tests/test_market.py) |

### 整个项目怎样工作

| 步骤 | 做什么 | 留下什么证据 |
| --- | --- | --- |
| 1. 固定实验 | 读取沪深 300 历史成分、日频复权量价、时间切分和组合规则，对输入文件计算内容摘要。 | `manifest.json` 记录数据指纹、模型和代码版本。 |
| 2. 建立共同起点 | 为所有搜索组回测同样的三条公式。大模型组三个起点与随机组一致。 | 各组第一轮的公式和开发结果。 |
| 3. 评审并提案 | 评审员阅读分配到的历史，写出诊断和修改建议。研究员结合意见生成三个可执行公式。真实反馈组给正确数字，错配组在当轮转移整套指标，盲测组隐藏数字。随机组用程序从相同空间抽样。 | `reviews/` 的评审意见，`batches/` 的可见历史，`trials/` 的真实回测值。 |
| 4. 执行候选 | 校验只含历史算子的公式。用开发期 Qlib 回测产生新反馈。重复或无效的提案仍消耗位置。 | 每个候选的公式、运行状态、RankIC、换手率与扣费后表现。 |
| 5. 验证与冻结 | 每组选验证期费后夏普最高的候选；并列时先看换手，再看首次提案顺序。记录赢家以后才打开测试期。 | 带全体试验记录摘要的 `frozen.json`。 |
| 6. 测试与回放 | 以相同成交规则运行冻结公式。按日期对齐账户净值，比较六组表现，回看评审意见与实际提出的公式。 | 测试期日净值、指标表、净值图、逐轮案例。 |

第一轮三个固定起点占用预算。从第二轮开始，每个大模型组有四次评审和四次批量提案。大模型决定研究哪些因子，Qlib 根据截面排名产生结构化订单并模拟成交。费用采用固定费率；盘口冲击和策略容量留作后续研究。

### 一次可以核查的失败尝试

真实反馈组在开发期观察到，五日反转的 RankIC 为 0.0292，费后夏普为 −0.893。第二轮评审建议将信号做三日平滑，猜想这样能减少交易。研究员提交该公式后，日均双边换手从 **13.37% 上升到 15.89%**，RankIC 降至 0.0264。第三轮评审据此修正了先前的判断，转而建议调整换仓规则。这项建议超出了实验允许的因子修改范围，执行策略保持固定。[第二轮评审](results/first-run/reviews/feedback/02.json) · [候选与实测指标](results/first-run/trials/feedback/02.json) · [第三轮评审](results/first-run/reviews/feedback/03.json)

## 在本机运行

使用 Python 3.12，在本仓库根目录运行。Linux、macOS 或 Windows 的 WSL 可以使用实验目录锁。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export PYTHONHASHSEED=0
export TQDM_DISABLE=1
export QLIB_DATA_DIR="/path/to/cn_data"
python -m unittest discover -s tests -v
```

数据目录应包含 `calendars/day.txt`、`instruments/csi300.txt` 和 `features/`。课程版采用原始课程包解压后的 `cn_data`，以 2017–2018 年作开发期、2019 年作验证期、2020-01-02 至 2020-09-24 作独立测试期。本次使用的课程 ZIP 的 SHA-256 为 `8a323fec32e1bd0c1662c1fc753ad033f190523e450936e63c9509796ea32e41`，实际读取的行情与成分文件指纹另存于运行清单。若仅希望运行自己的实验，可按 Qlib 仓库的数据准备说明获取社区维护的中国股票数据，并选择对应可用日期。不同快照的价格修订与历史成分可能改变结果。[Qlib 数据准备](https://github.com/microsoft/qlib#data-preparation)

**复算已发布的结果**时，无需调用模型。下列命令会校验数据指纹，按保存的验证值重选各组赢家，在本地重新执行样本外订单，并逐日核对净值、收益、换手和费用。

```bash
python -m factorlab.replay --evidence results/first-run --output runs/replay
```

输出的 `verification.json` 记录核对结果，`trade-case.json` 给出真实反馈组调仓时的信号日、成交日、方向与费用。完整模拟成交表 `feedback-orders.csv` 保存在本地复算目录。

**从头重新提案**时，以下命令使用已登录的 Codex CLI 运行两名角色的真实模型调用。研究阶段只向后端发送候选表达式、该组允许看到的开发期统计及评审文本。行情在本机处理。

```bash
factorlab search --provider codex --model gpt-6.1-sol --output runs/my-experiment
factorlab test   --provider codex --model gpt-6.1-sol --output runs/my-experiment
```

也可以用一个命令 `factorlab run` 依次完成以上两步。OpenAI 兼容后端使用 `--provider openai --model 模型名`；按所用服务配置 `OPENAI_BASE_URL` 与 `OPENAI_API_KEY`。没有模型额度时，运行下列命令可用确定性提案器练习整个流程，报告会标记“规则演示模式”。

```bash
factorlab run --provider demo --output runs/offline-demo
```

每次成功的调用与完成的批次都会落盘。网络中断后，使用原命令和输出目录恢复。模型、配置、输入数据或核心源码改变时，应使用新的实验目录。模型服务可能随时间更新，即使同一模型标识，再次采样也可能生成不同公式。

## 一周交付与小组分工

| 时间 | 主要责任 | 验收方式 |
| --- | --- | --- |
| 第 1 天 | 数据与回测 | 核对历史成分、日期边界，验证首笔成交严格晚于信号日。 |
| 第 2 天 | 因子实现 | 用固定反转和平滑反转跑出净值，核对扣费收益和账户余额。 |
| 第 3 天 | Agent 实现 | 从一次真实评审追踪到下一批提案，检查盲测和错配条件。 |
| 第 4 天 | 实验设计 | 跑完等预算搜索，逐一核对无效、重复和有效提案，保存测试前快照。 |
| 第 5 天 | 实证分析 | 在冻结公式上出具测试指标和逐日净值，解释与简单规则的差异。 |
| 第 6 天 | 独立复现 | 第二位同学按文档复算选择结果、净值和一笔实际调仓。 |
| 第 7 天 | 课程汇报 | 用同一轮的真实与错配反馈做演示，呈现失败案例、限制和每位成员实际贡献。 |

后续简历版最有价值的扩展是先登记新的检验区间，再在多个起始因子、多个模型采样和滚动时间窗口上重复。单一窗口与小预算给出的是一次可复核的观察。
