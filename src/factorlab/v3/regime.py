"""Point-in-time market and optional release-dated macro context for trading agents."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _finite(value):
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _fraction(mask, available):
    count = int(available.sum())
    return float((mask & available).sum() / count) if count else None


class MarketRegimeAnalyzer:
    """The index trend uses a 2% MA buffer and 20-day return confirmation.

    Volatility bands are the bottom 25% and top 20% of the trailing distribution
    of 20-session annualized volatility. A classification needs 60 observations.
    Breadth, dispersion and limit counts use the historical members on the as-of
    date. Never forward-fill a missing market price.
    """

    def __init__(self, market, macro_csv_path=None):
        self.market = market
        self.macro = None
        if macro_csv_path is not None:
            macro = pd.read_csv(Path(macro_csv_path))
            if "release_date" not in macro or len(macro.columns) < 2:
                raise ValueError("Macro CSV needs release_date and numeric indicator columns")
            dates = pd.to_datetime(macro.pop("release_date"), format="%Y-%m-%d", errors="raise")
            if dates.isna().any() or dates.duplicated().any():
                raise ValueError("Macro CSV requires unique nonmissing release dates")
            macro = macro.apply(pd.to_numeric, errors="raise").set_axis(dates)
            if np.isinf(macro.to_numpy(dtype=float)).any():
                raise ValueError("Macro indicators must be finite or missing")
            self.macro = macro.sort_index()

    def snapshot(self, as_of_date):
        as_of = pd.Timestamp(as_of_date).normalize()
        calendar = self.market.calendar
        i = int(calendar.searchsorted(as_of, side="right")) - 1
        if i < 0 or as_of > calendar[-1]:
            raise ValueError("as_of_date outside the available trading calendar")
        day = calendar[i]
        # 252 volatility observations require 252+19 daily returns and one extra close.
        fields, members, index_close = self.market.load_panel(day, day, warmup=271)
        members = members.loc[:day]
        close = fields["close"].loc[:day].astype(float)
        volume = fields["volume"].loc[:day].astype(float)
        index_close = index_close.loc[:day].astype(float)
        index_close = index_close.where(index_close > 0)
        member = members.loc[day]
        index_returns = {w: _finite(index_close.pct_change(w, fill_method=None).iloc[-1])
                         for w in (5, 20, 60)}
        ma20 = index_close.rolling(20).mean().iloc[-1]
        ma60 = index_close.rolling(60).mean().iloc[-1]
        ratio = _finite(ma20 / ma60)
        trend = "INSUFFICIENT_HISTORY"
        if ratio is not None and index_returns[20] is not None:
            trend = "RANGE"
            if ratio > 1.02 and index_returns[20] > 0:
                trend = "BULL_TREND"
            elif ratio < 0.98 and index_returns[20] < 0:
                trend = "BEAR_TREND"

        vol = index_close.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)
        history = vol.tail(252).dropna()
        vol_today = _finite(vol.iloc[-1])
        percentile, vol_label = None, "INSUFFICIENT_HISTORY"
        if vol_today is not None and len(history) >= 60:
            # Midpoint percentile leaves a constant volatility history in the normal band.
            percentile = float(((history < vol_today).sum() + 0.5 * (history == vol_today).sum()) / len(history))
            vol_label = ("HIGH_VOL_STRESS" if percentile >= 0.80 else
                         "LOW_VOL" if percentile <= 0.25 else "NORMAL_VOL")

        ma = close.rolling(20).mean().iloc[-1]
        last = close.loc[day]
        changes = fields["change"].loc[day].where(member)
        if "amount" in fields:
            amount = fields["amount"].loc[:day]
            volume_basis = "reported_amount"
        else:
            amount = close * volume
            volume_basis = "adjusted_close_x_adjusted_volume_proxy"
        totals = amount.where(members).sum(axis=1, min_count=1)
        average = totals.rolling(20).mean().iloc[-1]
        snapshot = {
            "as_of_date": day.date().isoformat(),
            **{f"index_ret_{w}d": value for w, value in index_returns.items()},
            "ma20_vs_ma60_ratio": ratio, "trend_label": trend,
            "market_vol_20d_ann": vol_today, "vol_percentile_252d": percentile,
            "vol_percentile_n": len(history), "vol_label": vol_label,
            "breadth_above_ma20": _fraction(last > ma, member & last.notna() & ma.notna()),
            "cs_return_dispersion_5d": _finite(close.pct_change(5, fill_method=None).iloc[-1].where(member).std()),
            "volume_ratio_20d": _finite(totals.iloc[-1] / average) if average > 0 else None,
            "volume_ratio_basis": volume_basis,
            "limit_down_pct": _fraction(changes <= -0.095, changes.notna()),
            "limit_up_pct": _fraction(changes >= 0.095, changes.notna()),
            "macro_source": "market_microstructure_only",
        }
        if self.macro is not None:
            released = self.macro.loc[:day]
            indicators, releases = {}, {}
            for name in released:
                values = released[name].dropna()
                if not values.empty:
                    indicators[name] = float(values.iloc[-1])
                    releases[name] = values.index[-1].date().isoformat()
            snapshot.update(macro_source="frozen_release_dated_csv", macro_indicators=indicators,
                            macro_release_dates=releases)
        return snapshot
