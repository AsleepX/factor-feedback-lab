# 因子研究 Agent 实验报告

本次实验使用大语言模型 `gpt-6.1-sol` 生成候选公式。

## 实验设置

| 区间 | 起止日期 |
|---|---|
| 开发 | 2017-01-03 至 2018-12-28 |
| 验证 | 2019-01-02 至 2019-12-31 |
| 样本外测试 | 2020-01-02 至 2020-09-24 |

每个搜索组计划提出 5 轮候选，每轮 3 个。

各搜索组从同一批种子公式开始。真实反馈组获得候选的开发期指标，打乱反馈组在同一轮内重排指标与公式的对应关系，无指标组只获得历史公式和运行状态。随机组从相同的公式空间抽样。

候选仅按验证集费后夏普选优，夏普相同时取日均换手较低者。选定的公式冻结后，再分别计算测试期净值。

## 样本外组合表现

| 组别 | 验证夏普 | 测试 RankIC | 费后年化收益 | 测试费后夏普 | 最大回撤 | 日均换手 |
|---|---:|---:|---:|---:|---:|---:|
| 无指标反馈 (`blind`) | 1.84 | -0.0016 | 3.35% | 0.27 | -28.60% | 10.65% |
| 真实反馈 (`feedback`) | 1.65 | -0.0042 | 6.14% | 0.35 | -28.27% | 5.84% |
| 打乱反馈 (`shuffled`) | 1.62 | -0.0076 | 9.88% | 0.45 | -25.57% | 7.47% |
| 随机搜索 (`random`) | 1.90 | -0.0015 | 14.05% | 0.64 | -15.64% | 11.66% |
| 原始五日反转 (`seed`) | 1.35 | 0.0356 | 20.60% | 0.76 | -23.11% | 31.16% |
| 平滑五日反转 (`smooth5`) | 1.27 | 0.0298 | 6.18% | 0.35 | -20.80% | 31.58% |

年化收益按 252 个交易日复利折算。夏普使用日费后收益，最大回撤以负值表示。短区间的年化读数对起止日期敏感。

本次测试期真实反馈组的费后夏普差值为相对无指标反馈组 +0.076，相对打乱反馈组 -0.098，相对随机搜索组 -0.297，相对平滑五日反转组 -0.002。

![各组样本外费后净值](nav.png)

### 各组选定的公式

- 无指标反馈　`{"kind": "momentum", "window": 60, "smooth": 5, "lag": 10}`
- 真实反馈　`{"kind": "momentum", "window": 60, "smooth": 20, "lag": 0}`
- 打乱反馈　`{"kind": "momentum", "window": 60, "smooth": 10, "lag": 0}`
- 随机搜索　`{"kind": "reversal", "window": 32, "smooth": 16, "lag": 9}`
- 原始五日反转　`{"kind": "reversal", "window": 5, "smooth": 1, "lag": 0}`
- 平滑五日反转　`{"kind": "reversal", "window": 5, "smooth": 5, "lag": 0}`

## 实际搜索预算

| 组别 | 全部尝试 | 有效 | 非法 | 重复 | 错误 |
|---|---:|---:|---:|---:|---:|
| 无指标反馈 | 15 | 15 | 0 | 0 | 0 |
| 真实反馈 | 15 | 15 | 0 | 0 | 0 |
| 打乱反馈 | 15 | 15 | 0 | 0 | 0 |
| 随机搜索 | 15 | 15 | 0 | 0 | 0 |

### 模型调用与 token 用量

| 组别 | 评审调用 | 提案调用 | 输入 token | 输出 token | 总 token | 有总量记录的调用 |
|---|---:|---:|---:|---:|---:|---:|
| 无指标反馈 | 4 | 4 | 87750 | 617 | 88367 | 8/8 |
| 真实反馈 | 4 | 4 | 90605 | 569 | 91174 | 8/8 |
| 打乱反馈 | 4 | 4 | 90638 | 636 | 91274 | 8/8 |
| 随机搜索 | 0 | 0 | 0 | 0 | 0 | 0/0 |

有调用缺少某类用量时，对应列显示“—”。

## 前两轮实验回放

### 真实反馈

以下各取同组前两轮中第一条有效提案。每轮的开发期指标均来自该候选自己的回测。

- 第 1 轮，公式 `{"kind": "reversal", "window": 5, "smooth": 1, "lag": 0}`，开发期 RankIC 0.0292，日均换手 13.37%。
- 第 2 轮，公式 `{"kind": "reversal", "window": 5, "smooth": 3, "lag": 0}`，开发期 RankIC 0.0264，日均换手 15.89%。

第 2 轮评审意见原文

> The five-day reversal signal has positive RankIC but negative net return and Sharpe, so its ranking ability has not translated into profitable implementation. Trading costs may contribute, but gross returns and cost attribution are absent. Test increasing reversal smoothing from one to three days to reduce trading driven by short-lived price noise, and compare turnover and net performance.

<details><summary>查看第 2 轮实际收到的历史记录</summary>

以下指标保留传入时与公式的对应关系。

```json
[
  {
    "round": 1,
    "formula": {
      "kind": "reversal",
      "window": 5,
      "smooth": 1,
      "lag": 0
    },
    "metrics": {
      "rank_ic": 0.029153,
      "turnover": 0.133742,
      "annual_return": -0.180298,
      "sharpe": -0.89307,
      "max_drawdown": -0.371445
    }
  },
  {
    "round": 1,
    "formula": {
      "kind": "momentum",
      "window": 20
    },
    "metrics": {
      "rank_ic": -0.012513,
      "turnover": 0.272242,
      "annual_return": -0.165172,
      "sharpe": -0.67542,
      "max_drawdown": -0.417008
    }
  },
  {
    "round": 1,
    "formula": {
      "kind": "low_volatility",
      "window": 20
    },
    "metrics": {
      "rank_ic": 0.00965,
      "turnover": 0.141929,
      "annual_return": -0.157757,
      "sharpe": -1.473881,
      "max_drawdown": -0.34624
    }
  }
]
```

</details>

### 打乱反馈

以下各取同组前两轮中第一条有效提案。每轮的开发期指标均来自该候选自己的回测。

- 第 1 轮，公式 `{"kind": "reversal", "window": 5, "smooth": 1, "lag": 0}`，开发期 RankIC 0.0292，日均换手 13.37%。
- 第 2 轮，公式 `{"kind": "low_volatility", "window": 40, "smooth": 20, "lag": 0}`，开发期 RankIC 0.0148，日均换手 4.49%。

第 2 轮评审意见原文

> The 20-day low-volatility factor has the highest RankIC, yet its net annual return is negative, so predictive ranking has not translated into profitable implementation. Fees may contribute, but gross returns and fee attribution are absent. Test a no-trade band that retains holdings through small rank changes to reduce turnover while preserving the low-volatility exposure.

<details><summary>查看第 2 轮实际收到的历史记录</summary>

以下指标保留传入时与公式的对应关系。

```json
[
  {
    "round": 1,
    "formula": {
      "kind": "reversal",
      "window": 5,
      "smooth": 1,
      "lag": 0
    },
    "metrics": {
      "rank_ic": -0.012513,
      "turnover": 0.272242,
      "annual_return": -0.165172,
      "sharpe": -0.67542,
      "max_drawdown": -0.417008
    }
  },
  {
    "round": 1,
    "formula": {
      "kind": "momentum",
      "window": 20
    },
    "metrics": {
      "rank_ic": 0.00965,
      "turnover": 0.141929,
      "annual_return": -0.157757,
      "sharpe": -1.473881,
      "max_drawdown": -0.34624
    }
  },
  {
    "round": 1,
    "formula": {
      "kind": "low_volatility",
      "window": 20
    },
    "metrics": {
      "rank_ic": 0.029153,
      "turnover": 0.133742,
      "annual_return": -0.180298,
      "sharpe": -0.89307,
      "max_drawdown": -0.371445
    }
  }
]
```

</details>

### 无指标反馈

以下各取同组前两轮中第一条有效提案。每轮的开发期指标均来自该候选自己的回测。

- 第 1 轮，公式 `{"kind": "reversal", "window": 5, "smooth": 1, "lag": 0}`，开发期 RankIC 0.0292，日均换手 13.37%。
- 第 2 轮，公式 `{"kind": "reversal", "window": 5, "smooth": 3, "lag": 1}`，开发期 RankIC 0.0211，日均换手 17.22%。

第 2 轮评审意见原文

> The supplied formulas cover reversal, momentum, and low volatility, but no outcome data is available to assess predictive power or performance after fees. The five-day reversal signal has no lag and minimal smoothing, which may expose it to short-lived price noise. Test a one-day lag to examine whether the reversal hypothesis persists beyond the most recent price move.

<details><summary>查看第 2 轮实际收到的历史记录</summary>

以下指标保留传入时与公式的对应关系。

```json
[
  {
    "round": 1,
    "formula": {
      "kind": "reversal",
      "window": 5,
      "smooth": 1,
      "lag": 0
    }
  },
  {
    "round": 1,
    "formula": {
      "kind": "momentum",
      "window": 20
    }
  },
  {
    "round": 1,
    "formula": {
      "kind": "low_volatility",
      "window": 20
    }
  }
]
```

</details>

原始记录见 [全部指标](summary.json)、[逐条实验记录](trials.json)、[冻结的公式](frozen.json)。
