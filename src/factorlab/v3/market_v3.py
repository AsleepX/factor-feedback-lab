"""Closed-period point-in-time scores, coverage audits and Qlib execution."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
import pandas as pd
from qlib.backtest import backtest, get_exchange
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
from qlib.data import D

from factorlab.market import Market
from .dsl import FIELDS, evaluate_frame, to_qlib_expr


class MarketV3(Market):
    """Scores use the signal date's historical members; all frames have date rows and stock columns."""

    def __init__(self, data_dir, market="csi300", *, allowed_fields=FIELDS, cost_multiplier=1.0,
                 extra_slippage_bps=0.0, **portfolio):
        super().__init__(data_dir, market, **portfolio)
        self.allowed_fields = tuple(allowed_fields)
        if not self.allowed_fields or not set(self.allowed_fields) <= set(FIELDS) | {"vwap"}:
            raise ValueError("invalid factor field whitelist")
        if not math.isfinite(cost_multiplier) or cost_multiplier <= 0:
            raise ValueError("cost multiplier must be positive and finite")
        if not 0 <= extra_slippage_bps < 10000:
            raise ValueError("slippage must be in [0, 10000) bps per side")
        self.fees = {k: v * cost_multiplier for k, v in self.fees.items()}
        slippage = extra_slippage_bps / 10000
        self.deal_price = (f"$close*{1+slippage}", f"$close*{1-slippage}") if slippage else "close"
        self.spans = pd.read_csv(self.data_dir / "instruments" / f"{market}.txt", sep=r"\s+",
                                 names=["code", "start", "end"], parse_dates=["start", "end"])

    def _dates(self, start, end, warmup=0):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if start > end or start < self.calendar[0] or end > self.calendar[-1]:
            raise ValueError("invalid or unavailable market date range")
        if type(warmup) is not int or warmup < 0:
            raise ValueError("warmup must be a nonnegative session count")
        first, stop = self.calendar.searchsorted(start), self.calendar.searchsorted(end, side="right")
        if first >= stop:
            raise ValueError("range contains no trading dates")
        return self.calendar[max(0, first - warmup):stop].rename("date")

    def _prices(self, code, field, start_pos, size):
        """Read only requested observations from Qlib's little-endian daily feature file."""
        out = np.full(size, np.nan, dtype=np.float32)
        path = self.data_dir / "features" / code.lower() / f"{field}.day.bin"
        if not path.is_file():
            return out
        with path.open("rb") as stream:
            header = np.fromfile(stream, dtype="<f4", count=1)
            if not len(header):
                raise ValueError(f"missing Qlib feature start index in {path.name}")
            offset = int(header[0])
            left = max(start_pos, offset)
            count = start_pos + size - left
            if count > 0:
                stream.seek(4 * (1 + left - offset))
                raw = np.fromfile(stream, dtype="<f4", count=count)
                out[left - start_pos:left - start_pos + len(raw)] = raw
        return out

    @lru_cache(maxsize=4)
    def load_panel(self, start, end, warmup=120):
        """Return (field frames, boolean membership, SH000300 close). Includes preceding warmup sessions.

        Fields contain unmasked stock observations for valid exit marks and rolling history.
        All three outputs end at the last trading day <= end. An absent index has all NaN closes.
        Returned frames are cached and should be treated as read-only.
        """
        dates = self._dates(start, end, warmup)
        spans = self.spans[(self.spans.start <= dates[-1]) & (self.spans.end >= dates[0])]
        codes = sorted(spans.code.unique())
        if not codes:
            raise ValueError("no historical members on requested dates")
        membership = pd.DataFrame(False, index=dates, columns=codes)
        for code, begin, finish in spans.itertuples(index=False, name=None):
            membership.loc[begin:finish, code] = True
        pos = self.calendar.get_loc(dates[0])
        fields = {}
        for field in dict.fromkeys([*self.allowed_fields, "close", "volume", "change"]):
            fields[field] = pd.DataFrame({c: self._prices(c, field, pos, len(dates)) for c in codes}, index=dates)
        index_close = pd.Series(self._prices("SH000300", "close", pos, len(dates)), index=dates, name="SH000300")
        return fields, membership, index_close

    def compute_scores(self, tree, start, end):
        """Compute date × stock scores on [start,end], keeping only then-members with observed close."""
        dates = self._dates(start, end)
        expr = to_qlib_expr(tree, self.allowed_fields)
        fields, members, _ = self.load_panel(start, end)
        if expr is None:
            scores = evaluate_frame(tree, fields, members & fields["close"].notna(), self.allowed_fields)
        else:
            # Both paths observe the same 120 pre-split sessions before slicing.
            series = D.features(list(members.columns), [expr], members.index[0], dates[-1]).iloc[:, 0]
            scores = series.unstack("instrument").reindex(index=members.index, columns=members.columns)
        return scores.replace([np.inf, -np.inf], np.nan).where(members & fields["close"].notna()).loc[dates]

    def benchmarks(self, start, end):
        """Daily index and PIT equal-weight close returns. Split opens at NAV=1 on its first close.

        EW uses prior-close constituents with observed prices on both dates. Index returns are
        unavailable (None) if any in-split index close is missing, and never replaced by the EW series.
        """
        dates = self._dates(start, end)
        fields, members, index_close = self.load_panel(start, end)
        index_close = index_close.loc[dates].astype(float)
        index_ret = None
        if index_close.gt(0).all():
            index_ret = index_close.pct_change(fill_method=None)
            index_ret.iloc[0] = 0.0
        ret = fields["close"].astype(float).pct_change(fill_method=None)
        ew = ret.where(members.shift(1, fill_value=False)).mean(axis=1).loc[dates].rename("CSI300_EW")
        ew.iloc[0] = 0.0
        return index_ret, ew

    def audit_split_coverage(self, start, end):
        """Count missing historical member-days, separating absent files from bar gaps.

        Suspension proxy counts missing bars in existing close files. Limit touches use the
        same +/-9.5% adjusted close change proxy as the exchange, restricted to observed changes.
        Neither statistic is an order rejection rate.
        """
        fields, members, index_close = self.load_panel(start, end, warmup=0)
        dates = members.index
        missing = members & fields["close"].isna()
        absent = [s for s in members if not (self.data_dir / "features" / s.lower() / "close.day.bin").is_file()]
        scheduled = int(members.sum().sum())
        missing_days = int(missing.sum().sum())
        absent_days = int(members[absent].sum().sum())
        observed_change = fields["change"].where(members)
        observed_count = int(observed_change.count().sum())
        gaps = dates.to_series().diff().dt.days.dropna()
        return {
            "start": str(dates[0].date()), "end": str(dates[-1].date()), "trading_days": len(dates),
            "scheduled_member_days": scheduled, "missing_close_days": missing_days,
            "missing_close_symbols": sorted(members.columns[missing.any()]),
            "missing_file_symbols": absent, "missing_file_member_days": absent_days,
            "suspension_proxy_rate": (missing_days - absent_days) / scheduled,
            "limit_touch_rate": int(observed_change.abs().ge(.095).sum().sum()) / observed_count if observed_count else None,
            "max_calendar_gap_days": int(gaps.max()) if len(gaps) else 0,
            "max_gap_before": str(gaps.idxmax().date()) if len(gaps) else None,
            "csi300_index_available": bool(index_close.gt(0).all()),
            "index_missing_days": int(index_close.isna().sum()),
        }

    @lru_cache(maxsize=3)
    def exchange(self, start, end):
        dates = self._dates(start, end)
        codes = sorted(self.spans.loc[(self.spans.start <= dates[-1]) &
                                      (self.spans.end >= dates[0]), "code"].unique())
        return get_exchange(start_time=dates[0], end_time=dates[-1], codes=codes,
                            limit_threshold=.095, deal_price=self.deal_price, **self.fees)

    def backtest_scores(self, scores, start, end):
        """Qlib daily TopkDropout on supplied scores. First in-split trade at t+1 close.

        Returns gross_return, cost, turnover, cash_cny, equity_cny, exposure, net_return and
        nav indexed by trading date. The first day starts in cash with a zero return.
        """
        dates = self._dates(start, end)
        if len(dates) < 2:
            raise ValueError("at least two sessions required for trading")
        fields, members, _ = self.load_panel(start, end)
        usable = members.loc[dates] & fields["close"].loc[dates].notna()
        signal = scores.reindex(index=dates, columns=members.columns).where(usable)
        signal = signal.replace([np.inf, -np.inf], np.nan).rename_axis(index="datetime", columns="instrument").stack()
        if signal.empty:
            raise ValueError("no finite eligible signals for Qlib")
        strategy = TopkDropoutStrategy(signal=signal, topk=self.topk, n_drop=self.n_drop)
        executor = {"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                    "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}
        portfolio, _ = backtest(start_time=dates[1], end_time=dates[-1], strategy=strategy, executor=executor,
                                benchmark=pd.Series(0.0, index=dates), account=self.account,
                                exchange_kwargs={"exchange": self.exchange(start, end)})
        raw = portfolio["1day"][0]
        if not raw.index.equals(dates[1:]):
            raise RuntimeError("incomplete Qlib daily NAV series")
        nav = raw[["return", "cost", "turnover", "cash", "account"]].rename(columns={
            "return": "gross_return", "cash": "cash_cny", "account": "equity_cny"}).reindex(dates)
        nav.iloc[0] = [0., 0., 0., self.account, self.account]
        nav["exposure"] = 1 - nav.cash_cny / nav.equity_cny
        nav["net_return"] = nav.gross_return - nav.cost
        nav["nav"] = (1 + nav.net_return).cumprod()
        if not np.allclose(nav.nav, nav.equity_cny / self.account, rtol=1e-8, atol=1e-12):
            raise RuntimeError("Qlib account reconciliation failed")
        return nav
