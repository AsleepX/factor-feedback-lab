"""Daily close-to-close diagnostics. Rates are decimals; annualization uses 252 sessions."""

from __future__ import annotations

from math import exp, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

SESSIONS = 252
_NORMAL = NormalDist()


def _number(value):
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _ratio(numerator, denominator):
    if pd.isna(denominator) or abs(denominator) <= 1e-14:
        return None
    return _number(numerator / denominator)


def _dated(series):
    return {str(date.date() if isinstance(date, pd.Timestamp) else date): _number(value)
            for date, value in series.items()}


def _check_calendar(frame):
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Expected an ordered, unique trading calendar")
    if isinstance(frame, pd.DataFrame) and frame.columns.has_duplicates:
        raise ValueError("Duplicate instrument or metric columns")


def _wide(frame):
    _check_calendar(frame)
    return frame.astype(float).replace([np.inf, -np.inf], np.nan)


def _daily_ic(scores, labels):
    scores, labels = scores.align(labels, join="inner")
    eligible = scores.notna() & labels.notna()
    x = scores.where(eligible).rank(axis=1)
    y = labels.where(eligible).rank(axis=1)
    x = x.sub(x.mean(axis=1), axis=0)
    y = y.sub(y.mean(axis=1), axis=0)
    norm = ((x * x).sum(axis=1) * (y * y).sum(axis=1)) ** 0.5
    return ((x * y).sum(axis=1) / norm.where(norm > 0)).clip(-1, 1)


def _ic_summary(ic):
    mean, std = ic.mean(), ic.std()
    return {"n_days": int(ic.count()), "rank_ic": _number(mean), "rank_ic_std": _number(std),
            "rank_icir": _ratio(mean, std), "rank_icir_ann": _ratio(sqrt(SESSIONS) * mean, std)}


def _newey_west_t(series, lags=5):
    """Intercept-only HAC t-statistic, using a Bartlett kernel and market-session lags."""
    n = series.count()
    if n < 2:
        return None
    centered = (series - series.mean()).to_numpy()
    covariance_sum = np.nansum(centered * centered)
    width = min(lags, len(series) - 1)
    for lag in range(1, width + 1):
        pairs = centered[lag:] * centered[:-lag]
        covariance_sum += 2 * (1 - lag / (width + 1)) * np.nansum(pairs)
    return _ratio(series.mean() * n, sqrt(max(0.0, covariance_sum)))


def compute_signal_metrics(scores_df, close_df, horizons=(1, 3, 5, 10, 20)):
    """Score at t, enter at close t+1, measure to close t+1+h within this split."""
    scores, close = _wide(scores_df), _wide(close_df)
    if not scores.empty:
        close = close.loc[scores.index[0]:scores.index[-1]]
        scores = scores.reindex(close.index)
    entry = close.shift(-1)
    horizons = tuple(horizons)
    if any(type(h) is not int or h < 1 for h in horizons):
        raise ValueError("Horizons must be positive integer session counts")
    decay, summary = {}, {}
    for h in dict.fromkeys((1, *horizons)):
        label = close.shift(-1 - h).div(entry.where(entry > 0)) - 1
        ic = _daily_ic(scores, label.replace([np.inf, -np.inf], np.nan))
        decay[str(h)] = _ic_summary(ic)
        if h == 1:
            summary = {**decay["1"], "ic_win_rate": _number((ic.dropna() > 0).mean()),
                       "ic_t_stat_nw": _newey_west_t(ic), "daily_rank_ic": _dated(ic)}
    return {**summary, "decay_curve": decay}


def _wealth(series):
    return (1 + series).cumprod()


def _annual(series):
    if series.empty:
        return None
    return _number(np.prod(1 + series) ** (SESSIONS / len(series)) - 1)


def _drawdown(wealth):
    return _number((wealth.div(wealth.cummax().clip(lower=1)) - 1).min())


def _sharpe(returns):
    return _ratio(returns.mean() * sqrt(SESSIONS), returns.std(ddof=1))


def compute_quintile_metrics(scores_df, next_ret_df, n_groups=5):
    """Form portfolios on signal-date ranks before applying forward-return availability.

    Equal scores receive the same midrank. Days lacking any group's observed return
    are omitted from all group comparisons. Return labels are indexed by signal
    date t and measure close t+1 to close t+2. The input indices together must
    cover both execution dates. Wealth starts at the first included entry close
    and is updated only at the corresponding realized exit closes.
    """
    if type(n_groups) is not int or n_groups < 2:
        raise ValueError("At least two groups are required")
    scores, labels = _wide(scores_df), _wide(next_ret_df)
    calendar = scores.index.union(labels.index)
    labels = labels.reindex(index=scores.index, columns=scores.columns)
    ranks = scores.rank(axis=1, method="average")
    counts = scores.count(axis=1)
    buckets = np.floor((ranks - 0.5).div(counts.where(counts >= n_groups), axis=0) * n_groups)
    grouped = pd.DataFrame({f"Q{i + 1}": labels.where(buckets.eq(i)).mean(axis=1)
                            for i in range(n_groups)})
    returns = grouped.dropna(how="any")
    wealth = _wealth(returns)
    if not returns.empty:
        pos = calendar.get_indexer(returns.index)
        if (pos + 2 >= len(calendar)).any():
            raise ValueError("Quintile return labels need the t+2 realization close in the supplied calendar")
        wealth.index = calendar.take(pos + 2)
        base = pd.DataFrame(1.0, index=calendar.take([pos[0] + 1]), columns=returns.columns)
        wealth = pd.concat([base, wealth])
    annual = [_annual(returns[q]) for q in returns]
    annual_series = pd.Series(annual, dtype=float)
    monotonicity = None
    if annual_series.nunique() > 1 and annual_series.notna().all():
        monotonicity = _number(annual_series.rank().corr(pd.Series(range(n_groups))))
    long_short = returns.iloc[:, -1] - returns.iloc[:, 0]
    mid = (n_groups - 1) // 2
    return {"n_days": len(returns), "dropped_days": len(scores) - len(returns),
            "q_mean_daily_returns": [_number(x) for x in returns.mean()],
            "q_annual_returns": annual, "q_sharpe": [_sharpe(returns[q]) for q in returns],
            "q_nav": {q: _dated(wealth[q]) for q in returns},
            "long_short_annual": _annual(long_short), "long_short_sharpe": _sharpe(long_short),
            "monotonicity_spearman": monotonicity,
            "top_vs_mid_spread": _number(annual_series.iloc[-1] - annual_series.iloc[mid]),
            "mid_vs_bot_spread": _number(annual_series.iloc[mid] - annual_series.iloc[0])}


def _relative(returns, benchmark):
    if benchmark is None:
        return None
    _check_calendar(benchmark)
    bench = benchmark.reindex(returns.index).astype(float)
    # A split that opens in cash may not have an in-split previous index close.
    if pd.isna(bench.iloc[0]) and returns.iloc[0] == 0:
        returns, bench = returns.iloc[1:], bench.iloc[1:]
    if len(bench) < 2 or not np.isfinite(bench).all() or (bench <= -1).any():
        return None
    active = returns - bench
    relative_nav = _wealth(returns) / _wealth(bench)
    beta = _ratio(returns.cov(bench), bench.var())
    return {"n_days": len(bench), "benchmark_period_return": _number(_wealth(bench).iloc[-1] - 1),
            "excess_period_return": _number(relative_nav.iloc[-1] - 1),
            "excess_annual_return": _number(relative_nav.iloc[-1] ** (SESSIONS / len(bench)) - 1),
            "tracking_error": _number(active.std() * sqrt(SESSIONS)), "information_ratio": _sharpe(active),
            "excess_max_drawdown": _drawdown(relative_nav), "beta": beta,
            "annual_alpha": None if beta is None else _number(SESSIONS * (returns.mean() - beta * bench.mean())),
            "active_win_rate": _number((active > 0).mean())}


def compute_portfolio_metrics(nav_df, benchmark_ret=None, ew_benchmark_ret=None):
    """Absolute net metrics and geometric excess wealth versus each named benchmark.

    Sharpe, information ratio and annual alpha use arithmetic daily returns and
    a zero risk-free rate. Fee drag is the annualized mean daily fee fraction.
    """
    _check_calendar(nav_df)
    r = nav_df["net_return"].astype(float)
    if r.empty or not np.isfinite(r).all() or (r < -1).any():
        raise ValueError("Expected complete, finite daily net returns >= -1")
    nav = _wealth(r)
    dd, annual = _drawdown(nav), _annual(r)
    if "exposure" in nav_df:
        exposure = nav_df["exposure"]
    elif {"cash_cny", "equity_cny"} <= set(nav_df):
        exposure = 1 - nav_df.cash_cny.div(nav_df.equity_cny.where(nav_df.equity_cny > 0))
    else:
        exposure = pd.Series(dtype=float)
    benchmarks = {"SH000300": _relative(r, benchmark_ret), "CSI300_EW": _relative(r, ew_benchmark_ret)}
    return {"n_days": len(r), "period_return": _number(nav.iloc[-1] - 1), "annual_return": annual,
            "annual_vol": _number(r.std() * sqrt(SESSIONS)), "sharpe": _sharpe(r),
            "sortino": _ratio(r.mean() * sqrt(SESSIONS), sqrt(r.clip(upper=0).pow(2).mean())),
            "calmar": _ratio(annual, abs(dd)) if annual is not None else None, "max_drawdown": dd,
            "turnover": _number(nav_df["turnover"].mean()) if "turnover" in nav_df else None,
            "annual_fee_drag": _number(SESSIONS * nav_df["cost"].mean()) if "cost" in nav_df else None,
            "avg_exposure": _number(exposure.mean()), "win_day_rate": _number((r > 0).mean()),
            "benchmarks": benchmarks, "information_ratio": (benchmarks["SH000300"] or {}).get("information_ratio")}


def deflated_sharpe_ratio(returns, n_trials, *, trial_sharpe_std=None):
    """Bailey & López de Prado (2014), doi:10.3905/jpm.2014.40.5.094.

    Use dispersion of *daily* Sharpe ratios across trials when supplied. With
    only one series, use the independent Gaussian null's SE 1/sqrt(T-1).
    Results are probabilities conditional on the stated number of independent trials.
    """
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if trial_sharpe_std is not None and (not np.isfinite(trial_sharpe_std) or trial_sharpe_std < 0):
        raise ValueError("trial_sharpe_std must be finite and non-negative")
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1:
        raise ValueError("Expected a daily return series")
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 4 or values.std(ddof=1) < 1e-14:
        return None
    sharpe = values.mean() / values.std(ddof=1)
    standardized = (values - values.mean()) / values.std(ddof=0)
    skew, kurtosis = np.mean(standardized ** 3), np.mean(standardized ** 4)
    benchmark = 0.0
    if n_trials > 1:
        dispersion = 1 / sqrt(n - 1) if trial_sharpe_std is None else trial_sharpe_std
        benchmark = dispersion * ((1 - np.euler_gamma) * _NORMAL.inv_cdf(1 - 1 / n_trials)
                                  + np.euler_gamma * _NORMAL.inv_cdf(1 - 1 / (n_trials * exp(1))))
    variance_factor = 1 - skew * sharpe + 0.25 * (kurtosis - 1) * sharpe ** 2
    if variance_factor <= 0:
        return None
    return _NORMAL.cdf((sharpe - benchmark) * sqrt((n - 1) / variance_factor))


def paired_block_bootstrap(ret_a, ret_b, block_size=10, n_resamples=10000, seed=20261208):
    """Circular moving-block intervals and centered, two-sided tests of equality."""
    if isinstance(ret_a, pd.Series) and isinstance(ret_b, pd.Series):
        _check_calendar(ret_a)
        _check_calendar(ret_b)
        if not ret_a.index.equals(ret_b.index):
            raise ValueError("Paired returns require the same trading dates")
    a, b = np.asarray(ret_a, dtype=float), np.asarray(ret_b, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or len(a) < 2 or not np.isfinite([a, b]).all():
        raise ValueError("Expected two complete, equally long daily return series")
    if type(block_size) is not int or not 1 <= block_size <= len(a) or type(n_resamples) is not int or n_resamples < 1:
        raise ValueError("Invalid block size or resample count")
    rng = np.random.default_rng(seed)
    n = len(a)
    blocks = (n + block_size - 1) // block_size
    means, sharpes = [], []
    observed_mean = float((a - b).mean() * 10000)
    sr_a, sr_b = _sharpe(a), _sharpe(b)
    observed_sr = None if sr_a is None or sr_b is None else sr_a - sr_b
    for offset in range(0, n_resamples, 128):
        starts = rng.integers(0, n, size=(min(128, n_resamples - offset), blocks, 1))
        ix = ((starts + np.arange(block_size)) % n).reshape(len(starts), -1)[:, :n]
        left, right = a[ix], b[ix]
        means.extend((left - right).mean(axis=1) * 10000)
        sa, sb = left.std(axis=1, ddof=1), right.std(axis=1, ddof=1)
        ok = (sa > 1e-14) & (sb > 1e-14)
        sharpes.extend(sqrt(SESSIONS) * (left.mean(axis=1)[ok] / sa[ok] - right.mean(axis=1)[ok] / sb[ok]))

    def interval(observed, draws):
        if observed is None or not draws:
            return {"estimate": None, "ci95": None, "p_value": None, "n_valid": len(draws)}
        samples = np.asarray(draws)
        p = (1 + np.sum(np.abs(samples - observed) >= abs(observed))) / (1 + len(draws))
        return {"estimate": float(observed), "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
                "p_value": float(p), "n_valid": len(draws)}

    return {"n_days": n, "block_size": block_size, "n_resamples": n_resamples, "seed": seed,
            "mean_diff_bps": interval(observed_mean, means), "sharpe_diff": interval(observed_sr, sharpes)}
