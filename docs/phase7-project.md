# v3.0 工程验收

项目先冻结实现、配置和测试。本轮交付 DeepSeek Flash high 的代码、三窗口研究结果、W3 五账户交易及独立回放归档。每份正式研究、交易和回放记录绑定同一份[工程验收收据](phase7-project-verification.json)。W1、W2、W3 分别代表行情窗口。

2026 年 12 月 8 日，提交 `62116f9` 的全部 121 项测试及两项旧版回放通过。收据覆盖 83 份工程文件，其中 26 份参与实验清单的源码校验。工程验收调用真实模型 0 次。正式实验清单须记录同一收据标识 `9558f4a626be2a44b433c32d4e470da3338c4995ea29203f4c0a598c060df91a`。

| 阶段 | 实现与验收依据 |
| --- | --- |
| 0　旧版兼容 | [工程核验器](../scripts/verify_v3_project.py) 核对旧归档锁定的 8 份源码，用课程行情重新运行 v1 和 v2 并比较原始回放凭据。 |
| 1　数据与统计 | [表达式测试](../tests/test_v3_dsl.py) 检查逐日成分、历史预热与原生 Qlib 对照。[指标测试](../tests/test_v3_metrics.py) 核对收益实现日、双基准、RankIC、DSR 及配对区块自助法。 |
| 2　诊断与市场状态 | [诊断](../tests/test_v3_diagnostics.py) 校验工具观测、排名意向与成交分母。[市场状态](../tests/test_v3_regime.py) 检查未来行情扰动及按发布日期对齐宏观数据。 |
| 3　搜索、策略与冻结 | [进化与元策略](../tests/test_v3_evo_and_meta.py) 检验网格选择、提案修订和回滚。[因子池](../tests/test_v3_factor_pool.py) 与[切分门控](../tests/test_v3_split_gate.py) 检验验证期选型、冻结与首次打开测试集的顺序。 |
| 4　交易团队与撮合 | [角色与引文](../tests/test_v3_agent_team.py)、[交易执行](../tests/test_v3_execution.py)和[独立账本核验](../scripts/verify_v3_accounts.py)覆盖部分辩论、约束性风控、目标仓位偏差、实际成交与费用。 |
| 5　正式实验入口 | [矩阵执行器](../scripts/v3_matrix.py) 启动三个独立窗口；W3 研究回放通过后才启动同模型的交易。使用新目录及项目收据登记每一批正式采样。 |
| 6　出版工具 | [图表](../scripts/v3_figures.py)、[论文数值核验](../scripts/verify_paper_numbers.py)和[双模型比较](../scripts/compare_v3_models.py)读取归档生成表图。[构建器](../scripts/build_v3_paper.py)使用同一份源码快照编译 PDF 并打包 ZIP。 |
| 7　工程回归与最终核对 | 工程收据包含全部通过的用例数、旧版回放结果和文件哈希。[矩阵测试](../tests/test_v3_matrix.py)覆盖旧样本、错误收据和代码变更。本轮实验交付另核对 DeepSeek 的四份正式回放、五个账户和三档费用。 |

## 复核顺序

1. 安装仓库依赖，设置 `QLIB_DATA_DIR`，运行 `python scripts/verify_v3_project.py --output runs/phase7-project.json`。完整回归使用合成行情和既有历史证据，工程验收无需模型凭据。
2. 运行 `python scripts/verify_v3_project.py --check docs/phase7-project-verification.json`。在[项目首页](../README.md)的 DeepSeek 采样命令中指定该收据和 `high` 推理设置，每个窗口独立冻结其候选与交易信号。
3. 从 [DeepSeek 结果目录](../results/deepseek-v4.1-flash/)按窗口独立回放，核对五个账户和三档费用。单模型交付以模型身份、工程摘要、冻结来源、逐日净值和成交账本为验收依据。
