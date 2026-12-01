"""Point-in-time factor scoring and a fee-inclusive Qlib TopkDropout backtest."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.backtest import backtest, get_exchange
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
from qlib.data import D

from .formula import compile_formula


def _next_close_returns(close: pd.DataFrame) -> pd.DataFrame:
    # close is aligned to the market calendar inside one split. Missing prices
    # stay missing rather than advancing to a security's next tradable date.
    return close.shift(-2).div(close.shift(-1)).sub(1)


def _daily_rank_ic(score: pd.DataFrame, label: pd.DataFrame) -> pd.Series:
    score, label = score.align(label, join="inner")
    valid = score.notna() & label.notna()
    x = score.where(valid).rank(axis=1)
    y = label.where(valid).rank(axis=1)
    return x.corrwith(y, axis=1).rename("rank_ic")


def _summarize(nav: pd.DataFrame, ic: pd.Series) -> dict[str, float]:
    if ic.dropna().empty:
        raise ValueError("No day has a valid cross-sectional RankIC in this period.")
    daily_return = nav["net_return"]
    running_peak = nav["nav"].cummax().clip(lower=1)
    volatility = daily_return.std(ddof=1)
    return {
        "rank_ic": float(ic.mean()),
        "turnover": float(nav["turnover"].mean()),
        "annual_return": float(nav["nav"].iloc[-1] ** (252 / len(nav)) - 1),
        "sharpe": float(daily_return.mean() / volatility * np.sqrt(252)) if volatility > 0 else 0.0,
        "max_drawdown": float(nav["nav"].div(running_peak).sub(1).min()),
    }


_FILL_COLUMNS = (
    "signal_date", "execution_date", "instrument", "side", "requested_amount",
    "filled_amount", "fill_price", "trade_value", "fee",
)


class _RecordedTopk(TopkDropoutStrategy):
    """Capture actual executor results without changing the Qlib strategy."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fills = []

    def generate_trade_decision(self, execute_result=None):
        self.signal_date = self.trade_calendar.get_step_time(shift=1)[0]
        return super().generate_trade_decision(execute_result)

    def post_exe_step(self, execute_result):
        for order, value, fee, price in execute_result:
            self.fills.append((
                self.signal_date, order.start_time, order.stock_id,
                "buy" if order.direction == order.BUY else "sell",
                order.amount, order.deal_amount, price, value, fee,
            ))


def _write_csv(frame, path, *, index=True):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=index, date_format="%Y-%m-%d")


class Market:
    """Use adjusted daily prices, historical constituents, and a fixed trading rule.

    Each split starts in cash. An available score at t close first trades at t+1
    close. The one-day RankIC label spans t+1 close to t+2 close. By default
    Qlib invests 95% of available cash, skips suspended/price-limited trades,
    and simulates a common 9.5% limit proxy for CSI300 constituents.
    """

    def __init__(
        self, data_dir, market="csi300", *, topk=30, n_drop=5,
        open_cost=0.0005, close_cost=0.0015, min_cost=5.0, account=10_000_000.0,
    ):
        data_dir = Path(data_dir).expanduser().resolve()
        if not (data_dir / "calendars" / "day.txt").is_file():
            data_dir = data_dir / "cn_data"
        if not (data_dir / "calendars" / "day.txt").is_file():
            raise FileNotFoundError(f"Qlib daily calendar missing at {data_dir}")
        if not (data_dir / "instruments" / f"{market}.txt").is_file():
            raise FileNotFoundError(f"Qlib instrument universe {market!r} missing at {data_dir}")
        if not 1 <= n_drop <= topk or account <= 0 or min(open_cost, close_cost, min_cost) < 0:
            raise ValueError("Invalid portfolio size, dropout count, cash or fees.")
        self.data_dir = data_dir
        self.market = market
        self.topk = topk
        self.n_drop = n_drop
        self.account = account
        self.fees = dict(open_cost=open_cost, close_cost=close_cost, min_cost=min_cost)
        qlib.init(provider_uri=str(data_dir), region="cn", kernels=1, logging_level=logging.ERROR)
        self.calendar = pd.DatetimeIndex(D.calendar(freq="day"))
        self.universe = D.instruments(market=market)
        self._periods = {}
        self._results = {}

    def _period(self, start, end):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if start < self.calendar[0] or end > self.calendar[-1] or start > end:
            raise ValueError(f"Dates {start.date()}–{end.date()} fall outside the price calendar or are reversed.")
        days = self.calendar[(self.calendar >= start) & (self.calendar <= end)]
        if len(days) < 3:
            raise ValueError("At least three trading dates are required for a forward RankIC label.")
        # Qlib needs one later *calendar entry* to delimit the final bar.
        if days[-1] >= pd.Timestamp(D.calendar(freq="day", future=True)[-1]):
            raise ValueError("The last execution day needs a following Qlib calendar entry. End one session earlier.")
        key = (days[0], days[-1])
        if key not in self._periods:
            # Select signals against membership on the signal date. Retain full
            # quotes for former constituents so positions can still exit and mark.
            codes = D.list_instruments(self.universe, key[0], key[1], as_list=True)
            if not codes:
                raise ValueError("No index constituents in the requested period.")
            exchange = get_exchange(
                start_time=key[0], end_time=key[1], codes=codes, deal_price="close",
                limit_threshold=0.095, **self.fees,
            )
            close = exchange.quote_df["$close"].unstack("instrument").reindex(days)
            self._periods[key] = exchange, _next_close_returns(close)
        return days, self._periods[key]

    _compile = staticmethod(compile_formula)

    def evaluate(self, formula: dict, start: str, end: str, *, nav_path=None, fills_path=None) -> dict:
        """Evaluate a formula on a closed split; optionally save NAV and executed orders to CSV."""
        expression = self._compile(formula)
        days, (exchange, label) = self._period(start, end)
        key = (expression, days[0], days[-1])
        if key not in self._results or fills_path is not None:
            scores = D.features(self.universe, [expression], days[0], days[-1]).iloc[:, 0]
            scores = scores.replace([np.inf, -np.inf], np.nan).dropna()
            if scores.empty:
                raise ValueError(f"No finite scores for {expression}")
            ic = _daily_rank_ic(scores.unstack("instrument"), label)
            strategy_type = TopkDropoutStrategy if fills_path is None else _RecordedTopk
            strategy = strategy_type(signal=scores, topk=self.topk, n_drop=self.n_drop)
            executor = {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                        "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}
            portfolio, _ = backtest(
                # Skip a first-day pre-split signal lookup. Every recorded trade is
                # based on an in-split observation; all candidates start in cash.
                start_time=days[1], end_time=days[-1], strategy=strategy, executor=executor,
                benchmark=pd.Series(0.0, index=days), account=self.account,
                exchange_kwargs={"exchange": exchange},
            )
            raw = portfolio["1day"][0]
            if not pd.DatetimeIndex(raw.index).equals(days[1:]):
                raise RuntimeError("Qlib returned an incomplete backtest period.")
            nav = raw[["return", "cost", "turnover"]].rename(columns={"return": "gross_return"}).reindex(days)
            nav.iloc[0] = 0.0
            nav.index.name = "date"
            nav["net_return"] = nav["gross_return"] - nav["cost"]
            nav["nav"] = (1 + nav["net_return"]).cumprod()
            nav["rank_ic"] = ic
            if not np.allclose(nav["nav"].iloc[1:], raw["account"] / self.account, rtol=1e-8):
                raise RuntimeError("Net return series does not reconcile to Qlib account value.")
            self._results[key] = _summarize(nav, ic), nav
            if fills_path is not None:
                _write_csv(pd.DataFrame(strategy.fills, columns=_FILL_COLUMNS), fills_path, index=False)
        metrics, nav = self._results[key]
        if nav_path is not None:
            _write_csv(nav, nav_path)
        return dict(metrics)
