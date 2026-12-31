"""The tear sheet's tables: the views an investor expects beside the metrics.

Pure functions of daily net returns, for the dashboard (`report.metrics` has the figures):
- `calendar_returns` and `monthly_returns` compound by calendar year and month;
- `trailing_returns`: the annualized return over the last whole years;
- `drawdown_episodes`: the deepest falls, each with its peak, trough and recovery;
- `rolling_risk`: volatility and Sharpe ratio over a trailing window;
- `effective_holdings`: 1 / sum w_i^2, the number of equal positions as concentrated;
- `trailing_exceptions`: VaR exceptions over a trailing window (Basel counts 250 days);
- `return_bins`: a histogram whose end bins hold the tails.

They describe what happened. None of them is a test, and none is in research/PLAN.md.
"""

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from portfolio_lab.report import metrics

__all__ = [
    "YEAR",
    "calendar_returns",
    "drawdown_episodes",
    "effective_holdings",
    "monthly_returns",
    "return_bins",
    "rolling_risk",
    "trailing_exceptions",
    "trailing_returns",
]

YEAR = "Year"  # the last column of `monthly_returns`


def calendar_returns(net: pd.DataFrame) -> pd.DataFrame:
    """The compounded return of each column by calendar year; a year only partly covered gives
    the return of its days in the data."""
    days = _days(net)
    return (1 + net).groupby(days.year).prod() - 1


def monthly_returns(net: pd.Series) -> pd.DataFrame:
    """The compounded return by year (rows) and month (columns 1 to 12), and the YEAR's; a
    month with no day in the data is NaN."""
    days = _days(net)
    whole = calendar_returns(net.to_frame()).iloc[:, 0]
    out = pd.DataFrame(index=whole.index, columns=[*range(1, 13), YEAR], dtype=float)
    for month in sorted(set(days.month)):  # assigned by year: one without the month stays NaN
        out[month] = calendar_returns(net.loc[days.month == month].to_frame()).iloc[:, 0]
    out[YEAR] = whole
    return out.rename_axis(index=None, columns=None)


def trailing_returns(net: pd.DataFrame, years: Sequence[int] = (1, 3, 5, 10)) -> pd.DataFrame:
    """The annualized return over the last 12 x n calendar months, one row per n in `years`;
    NaN where the data do not cover them all. Assumes the first and last months are whole."""
    months = _days(net).to_period("M")
    covered = months.nunique()
    rows = {}
    for n in years:
        inside = months > months[-1] - 12 * n
        total = (1 + net.loc[inside]).prod() ** (1 / n) - 1
        rows[n] = total if covered >= 12 * n else total * math.nan
    return pd.DataFrame(rows).T


def drawdown_episodes(net: pd.Series, top: int = 5) -> pd.DataFrame:
    """The `top` deepest falls below an earlier peak, deepest first:
    - `depth`: the lowest close below the peak, negative;
    - `peak`: the day of that peak, NaT if the fall starts on the first day;
    - `trough`: the day of the lowest close;
    - `recovered`: the first day back at the peak, NaT if not yet;
    - `days`: the trading days spent below the peak.
    """
    days = _days(net)
    depth = metrics.drawdowns(net).to_numpy(dtype=float)
    under = depth < 0
    edges = np.diff(np.concatenate([[False], under, [False]]).astype(int))
    rows = []
    starts, stops = np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()
    for a, b in zip(starts, stops, strict=True):
        rows.append(
            {
                "depth": depth[a:b].min(),
                "peak": days[a - 1] if a else pd.NaT,
                "trough": days[a + int(depth[a:b].argmin())],
                "recovered": days[b] if b < len(days) else pd.NaT,
                "days": b - a,
            }
        )
    table = pd.DataFrame(rows, columns=["depth", "peak", "trough", "recovered", "days"])
    return table.sort_values("depth", kind="stable").head(top).reset_index(drop=True)


def rolling_risk(
    net: pd.DataFrame, rf: pd.Series, *, window: int = metrics.TRADING_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The annualized volatility and the Sharpe ratio (daily, as `metrics.sharpe`) of each
    trailing `window` of days, indexed by its last day."""
    days = _days(net)
    if len(net) < window:
        raise ValueError(f"rolling risk needs at least {window} days, got {len(net)}")
    year = math.sqrt(metrics.TRADING_DAYS)
    vol, sharpe = {}, {}
    for name in net.columns:
        r = net[name].to_numpy(dtype=float)
        excess = np.lib.stride_tricks.sliding_window_view(r - rf.to_numpy(dtype=float), window)
        vol[name] = np.lib.stride_tricks.sliding_window_view(r, window).std(axis=1, ddof=1) * year
        sharpe[name] = excess.mean(axis=1) / excess.std(axis=1, ddof=1) * year
    index = days[window - 1 :]
    return pd.DataFrame(vol, index=index), pd.DataFrame(sharpe, index=index)


def effective_holdings(weights: pd.DataFrame) -> pd.Series:
    """1 / sum of squared weights, by row: N for N equal positions, 1 for a single one."""
    return 1 / (weights**2).sum(axis=1)


def trailing_exceptions(exceptions: pd.Series, window: int = 250) -> pd.Series:
    """How many of the last `window` days were exceptions, by the window's last day; empty if
    the data are shorter."""
    days = _days(exceptions)
    total = np.concatenate([[0], np.cumsum(exceptions.to_numpy(dtype=int))])
    counts = total[window:] - total[:-window] if len(days) >= window else total[:0]
    return pd.Series(counts, index=days[window - 1 :], name="exceptions")


def return_bins(net: pd.Series, width: float = 0.0025, limit: float = 0.04) -> pd.DataFrame:
    """The days whose return falls in each bin [low, high) of `width` from -`limit` to `limit`;
    the first and last bins also hold every return beyond them."""
    _days(net)
    half = round(limit / width)
    place = np.floor(np.round(net.to_numpy(dtype=float) / width, 9)).astype(int)
    counts = np.bincount(np.clip(place, -half, half - 1) + half, minlength=2 * half)
    low = np.arange(-half, half) * width
    return pd.DataFrame({"low": low, "high": low + width, "days": counts})


def _days(net: pd.Series | pd.DataFrame) -> pd.DatetimeIndex:
    if len(net) == 0:
        raise ValueError("the returns need at least one day")
    return pd.DatetimeIndex(net.index)
