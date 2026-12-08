# v3.0 工程验收与复核说明

项目在正式采样前先冻结全部研究源码、配置与测试套件。本版本交付 **DeepSeek V4.1 Flash (`deepseek-flash`, `reasoning_effort=high`)** 的完整四归档（W1/W2/W3 三窗口因子研究与消融 + W3 五账户交易闭环），全部支持零模型调用独立回放。

## 采样时点验收收据与答辩目录规范化说明

- **正式采样验收收据**：[verification-receipt-sampling.json](verification-receipt-sampling.json)（SHA-256 `9558f4a626be2a44b433c32d4e470da3338c4995ea29203f4c0a598c060df91a`），封存于提交 `62116f9`。该收据记录全部 **121 项单元测试通过**、v1/v2 两项旧归档回放一致、0 次真实模型调用，并锁定 26 份参与实验清单校验的核心源码文件。
- **离线全矩阵演示回放**：[verification-demo-replay.json](verification-demo-replay.json) 记录四项离线 `demo` 归档的零模型回放校验结果。
- **答辩版目录规范化声明**：为符合课程项目提交规范，答辩整理阶段仅对文档命名、结果范围与展示材料进行了规范化整理（`gemini_factor.md` → `docs/V3_ARCHITECTURE_DESIGN.md`、`docs/phase7-*` → 规范命名、收敛聚焦至 DeepSeek V4.1 Flash 完整四归档、新增 `presentation/` 展示交付包并重写 `README.md`）。**`src/factorlab/` 下的全部 26 份核心源码、`configs/` 下的全部 6 份配置文件，以及各正式实验归档目录内的所有证据文件均保持逐字节不变**，确保所有零模型独立回放 100% 通过。

| 验收维度 | 实现与验证依据 |
| --- | --- |
| 旧版兼容 | [工程核验器](../scripts/verify_v3_project.py) 核对旧归档锁定的 8 份源码，重新运行 v1 与 v2 回放并比对原始凭据。 |
| 表达式与统计 | [表达式测试](../tests/test_v3_dsl.py) 检查逐日成分、历史预热与原生 Qlib 对照；[指标测试](../tests/test_v3_metrics.py) 核对收益实现日、双基准、RankIC、DSR 及配对区块自助法。 |
| 诊断与市场状态 | [诊断测试](../tests/test_v3_diagnostics.py) 校验 ReAct 观测锚点与受限意图分母；[市场状态测试](../tests/test_v3_regime.py) 检查未来扰动不变性及按发布日对齐宏观数据。 |
| 进化、元策略与冻结 | [进化与元策略测试](../tests/test_v3_evo_and_meta.py) 检验 MAP-Elites 网格、质检修订与达尔文回滚；[因子池](../tests/test_v3_factor_pool.py) 与[切分门控](../tests/test_v3_split_gate.py) 验证先冻结后开测试集。 |
| 交易团队与撮合 | [角色与引文测试](../tests/test_v3_agent_team.py)、[执行测试](../tests/test_v3_execution.py) 和[独立账本核验](../scripts/verify_v3_accounts.py) 覆盖多空辩论、约束性风控、等敞口偏差及 Qlib 精确对账。 |
| 正式矩阵与回放 | [矩阵执行器](../scripts/v3_matrix.py) 管理三窗口研究与 W3 五账户交易的并行运行与零模型独立回放。 |

## 助教复核命令

配置 Python 3.12 依赖并设置 `QLIB_DATA_DIR` 与 `PYTHONHASHSEED=0` 后，在仓库根目录执行：

```bash
# 1. 运行全部 121 项单元测试与 v1/v2 旧归档回放，生成当前目录的工程校验收据
python scripts/verify_v3_project.py --output runs/project-verification.json

# 2. 零模型独立回放 DeepSeek V4.1 Flash 的全部四份正式归档
python scripts/v3_matrix.py replay --output results/deepseek-v4.1-flash --replay-output runs/verify-deepseek --jobs 3

# 3. 从原始 Qlib 收盘价与复权因子核对 W3 五账户净值、三档费率与风控裁决
python scripts/verify_v3_accounts.py \
  --research results/deepseek-v4.1-flash/v3-w3-ablation \
  --trading results/deepseek-v4.1-flash/v3-w3-trading \
  --data "$QLIB_DATA_DIR"
```
