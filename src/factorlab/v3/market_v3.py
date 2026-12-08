"""Closed-period point-in-time scores, coverage audits and Qlib execution."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import math

import numpy as np
import pandas as pd
from qlib.backtest import backtest
from qlib.backtest.exchange import Exchange
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
from qlib.data import D

from factorlab.experiment import digest
from factorlab.market import Market
from .dsl import FIELDS, evaluate_frame, history_sessions, to_qlib_expr


class _DailyLotExchange(Exchange):
    """Keep real-share lot rounding independent of gaps elsewhere in the quote panel."""

    def get_quote_from_qlib(self):
        super().get_quote_from_qlib()
        # Qlib 0.9.7 normally disables lot rounding for *all* dates/instruments if
        # any adjusted close has no factor. Set the mode before its quote index
        # is built, blocking only that security on that day. Keep its close for NAV.
        self.trade_w_adj_price = False
        factor = self.quote_df["$factor"]
        invalid = ~np.isfinite(factor) | factor.le(0)
        self.quote_df.loc[invalid, ["limit_buy", "limit_sell"]] = True
        if (invalid & self.quote_df["$close"].notna()).any():
            self.logger.warning("v3 retains real-share lots and blocks both sides only on rows with an invalid factor.")


class _AuditedTopk(TopkDropoutStrategy):
    """Observe Qlib's top/bottom rank candidates, submitted orders and actual fills.

    Qlib 0.9.7 screens tradability before creating orders, including checking every
    held name before testing whether it was selected for sale. Reconstruct the
    *selected* names from the original signal and opening book to exclude those
    unselected holdings. Only the unmodified parent generates trading instructions.
    """

    reasons = ("missing_close", "missing_quote", "invalid_factor", "limit_up", "limit_down", "other")
    counts = ("buy_candidates", "sell_candidates", "submitted_orders", "zero_size_orders",
              "filled_orders", "partial_orders",
              *(f"filtered_{r}" for r in reasons), *(f"unfilled_{r}" for r in reasons))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.method_buy, self.method_sell, self.only_tradable, self.forbid_all_trade_at_limit) != (
                "top", "bottom", False, True):
            raise ValueError("Topk candidate audit requires the registered deterministic top/bottom strategy")
        self.daily = {}

    def _candidates(self):
        signal = self.signal.get_signal(*self.trade_calendar.get_step_time(shift=1))
        if signal is None:
            return set()
        if isinstance(signal, pd.DataFrame):
            signal = signal.iloc[:, 0]
        held = signal.reindex(self.trade_position.get_stock_list()).sort_values(ascending=False).index
        entrants = signal[~signal.index.isin(held)].sort_values(ascending=False).index
        today = entrants[:self.n_drop + self.topk - len(held)]
        ranked = signal.reindex(held.union(today)).sort_values(ascending=False).index
        sells = held[held.isin(ranked[-self.n_drop:])]
        buys = today[:len(sells) + self.topk - len(held)]
        return {(c, 0) for c in sells} | {(c, 1) for c in buys}

    def _restriction(self, code, day):
        quotes = self.trade_exchange.quote_df
        key = (code, day)
        if key not in quotes.index:
            return "missing_quote"
        if pd.isna(quotes.at[key, "$close"]):
            return "missing_close"
        factor = quotes.at[key, "$factor"]
        if not np.isfinite(factor) or factor <= 0:
            return "invalid_factor"
        if quotes.at[key, "limit_buy"]:
            return "limit_up"
        if quotes.at[key, "limit_sell"]:
            return "limit_down"
        return "other"

    def generate_trade_decision(self, execute_result=None):
        candidates = self._candidates()
        decision = super().generate_trade_decision(execute_result)
        day = self.trade_calendar.get_step_time()[0].normalize()
        orders = decision.get_decision()
        submitted = {(o.stock_id, int(o.direction)) for o in orders}
        if len(submitted) != len(orders) or not submitted <= candidates:
            raise RuntimeError("Observed Qlib orders diverged from the registered Topk candidate rule")
        counts = dict.fromkeys(self.counts, 0)
        counts["buy_candidates"] = sum(side == 1 for _, side in candidates)
        counts["sell_candidates"] = len(candidates) - counts["buy_candidates"]
        counts["submitted_orders"] = len(orders)
        for code, _ in candidates - submitted:
            counts["filtered_" + self._restriction(code, day)] += 1
        self.daily[day] = counts
        self._execution_day = day
        return decision

    def post_exe_step(self, execute_result):
        day = self._execution_day
        counts = self.daily[day]
        if len(execute_result) != counts["submitted_orders"]:
            raise RuntimeError("Qlib execution results do not cover submitted Topk orders")
        for order, _, _, _ in execute_result:
            if order.amount <= 0:
                counts["zero_size_orders"] += 1
            elif order.deal_amount <= 0:
                counts["unfilled_" + self._restriction(order.stock_id, day)] += 1
            elif math.isclose(order.deal_amount, order.amount, rel_tol=1e-8, abs_tol=1e-8):
                counts["filled_orders"] += 1
            else:
                counts["partial_orders"] += 1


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
        required = history_sessions(tree, self.allowed_fields)
        fields, members, _ = self.load_panel(start, end)
        target = (members & fields["close"].notna()).loc[dates]
        if expr is None:
            if required is None:
                # Both pandas and Qlib initialize adjusted EWM at the first
                # observation. Replay the full past, including historic members
                # used by a cross-section nested inside an EMA.
                fields, members, _ = self.load_panel(self.calendar[0], end, warmup=0)
            elif required > 120:
                fields, members, _ = self.load_panel(start, end, warmup=required)
            scores = evaluate_frame(tree, fields, members & fields["close"].notna(), self.allowed_fields)
        else:
            # Native Qlib extends each finite operator recursively. Its default
            # EMA extension is finite, so explicitly set the common inception.
            query_start = self.calendar[0] if required is None else dates[0]
            series = D.features(list(target.columns), [expr], query_start, dates[-1]).iloc[:, 0]
            scores = series.unstack("instrument")
        return scores.reindex_like(target).replace([np.inf, -np.inf], np.nan).where(target)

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
        factor_gaps = {"exchange_observed_closes": int(fields["close"].notna().sum().sum()),
                       "member_observed_closes": int((members & fields["close"].notna()).sum().sum()),
                       "exchange_invalid_factor_on_observed_close": 0,
                       "member_invalid_factor_on_observed_close": 0}
        first = self.calendar.get_loc(dates[0])
        for code in members:
            factors = self._prices(code, "factor", first, len(dates))
            bad = fields["close"][code].notna().to_numpy() & (~np.isfinite(factors) | (factors <= 0))
            factor_gaps["exchange_invalid_factor_on_observed_close"] += int(bad.sum())
            factor_gaps["member_invalid_factor_on_observed_close"] += int((bad & members[code].to_numpy()).sum())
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
            "execution_adjustment_coverage": factor_gaps,
        }

    @lru_cache(maxsize=3)
    def exchange(self, start, end):
        dates = self._dates(start, end)
        codes = sorted(self.spans.loc[(self.spans.start <= dates[-1]) &
                                      (self.spans.end >= dates[0]), "code"].unique())
        return _DailyLotExchange(start_time=dates[0], end_time=dates[-1], codes=codes,
                                 limit_threshold=.095, deal_price=self.deal_price, trade_unit=100, **self.fees)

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
        strategy = _AuditedTopk(signal=signal, topk=self.topk, n_drop=self.n_drop)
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
        audit = pd.DataFrame.from_dict(strategy.daily, orient="index")
        if not audit.index.equals(dates[1:]):
            raise RuntimeError("incomplete Topk order audit calendar")
        return nav.join(audit.reindex(dates, fill_value=0).add_prefix("topk_"))

    def input_digest(self, start, end):
        """Hash observable history through the stage's last session, one quote series at a time.

        Native and hybrid rolling expressions can use observations from before the split
        or a stock's admission. Cross-sectional operators additionally depend on prior
        constituents. Future entrants and the eventual end of an open membership are hidden.
        """
        split_dates = self._dates(start, end)
        first, last = self.calendar[0], split_dates[-1]
        dates = self.calendar[:self.calendar.get_loc(last) + 1]
        spans = self.spans.loc[(self.spans.start <= last) & (self.spans.end >= first)]
        membership = sorted((code, max(first, begin).date().isoformat(), min(last, finish).date().isoformat())
                            for code, begin, finish in spans.itertuples(index=False, name=None))
        # These are Qlib Exchange's base quote fields, including lot-size adjustment and limit checks.
        fields = sorted(set(self.allowed_fields) | {"close", "change", "factor", "volume"})
        header = {"format": "v3-stage-market-history-1",
                  "stage": [pd.Timestamp(start).date().isoformat(), pd.Timestamp(end).date().isoformat()],
                  "sessions": len(dates), "membership": membership, "fields": fields,
                  "benchmark": ["SH000300", "close"]}
        h = hashlib.sha256(digest(header).encode("ascii"))
        h.update(dates.to_numpy(dtype="datetime64[D]").astype("<i8").tobytes())
        for code in sorted(spans.code.unique()):
            for field in fields:
                h.update(self._prices(code, field, 0, len(dates)).astype("<f4", copy=False).tobytes())
        h.update(self._prices("SH000300", "close", 0, len(dates)).astype("<f4", copy=False).tobytes())
        return h.hexdigest()
