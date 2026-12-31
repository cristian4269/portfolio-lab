"""The tear sheet's tables (report/tearsheet.py), each against values worked out by hand."""

import math

import numpy as np
import pandas as pd
import pytest

from portfolio_lab.report import metrics
from portfolio_lab.report import tearsheet as ts


def daily(values, start="2020-01-01") -> pd.Series:
    return pd.Series(
        values, index=pd.bdate_range(start, periods=len(values)), dtype=float, name="a"
    )


def at(pairs: dict[str, float]) -> pd.Series:
    return pd.Series(pairs.values(), index=pd.DatetimeIndex(pairs), dtype=float, name="a")


TWO_YEARS = at(
    {"2020-11-30": 0.1, "2020-12-01": 0.1, "2020-12-31": -0.5, "2021-01-04": 0.2, "2021-03-01": 0.5}
)


def test_calendar_years_compound():
    out = ts.calendar_returns(TWO_YEARS.to_frame())
    assert list(out.index) == [2020, 2021]
    np.testing.assert_allclose(out["a"], [1.1 * 1.1 * 0.5 - 1, 1.2 * 1.5 - 1])


def test_monthly_returns_leave_out_the_months_without_data():
    out = ts.monthly_returns(TWO_YEARS)
    assert list(out.columns) == [*range(1, 13), ts.YEAR]
    assert out.loc[2020, 11] == pytest.approx(0.1)
    assert out.loc[2020, 12] == pytest.approx(1.1 * 0.5 - 1)
    assert out.loc[2021, 1] == pytest.approx(0.2) and out.loc[2021, 3] == pytest.approx(0.5)
    assert int(out.drop(columns=ts.YEAR).notna().sum().sum()) == 4
    np.testing.assert_allclose(
        out[ts.YEAR], ts.calendar_returns(TWO_YEARS.to_frame())["a"], rtol=1e-15
    )


def test_trailing_returns_are_annualized_over_whole_months():
    days = pd.bdate_range("2018-01-01", "2020-12-31")
    r = pd.DataFrame({"a": 0.0}, index=days)
    r.loc["2019-06-03", "a"] = 0.21  # inside the last two years, not the last one
    r.loc["2020-12-31", "a"] = 0.10
    out = ts.trailing_returns(r, years=(1, 2, 3, 5))
    assert list(out.index) == [1, 2, 3, 5]
    assert out.loc[1, "a"] == pytest.approx(0.10)
    assert out.loc[2, "a"] == pytest.approx(math.sqrt(1.21 * 1.1) - 1)
    assert out.loc[3, "a"] == pytest.approx((1.21 * 1.1) ** (1 / 3) - 1)
    assert math.isnan(out.loc[5, "a"])  # three years of data say nothing of five


def test_drawdown_episodes_by_hand():
    #        peak  -10%   back up      -50%  -> 0.55   +20%: still below
    r = daily([0.1, -0.1, 1 / 0.9 - 1, -0.5, 0.2])
    out = ts.drawdown_episodes(r)
    assert list(out.columns) == ["depth", "peak", "trough", "recovered", "days"]
    np.testing.assert_allclose(out["depth"], [-0.5, -0.1])
    first, second = out.iloc[0], out.iloc[1]
    assert (first["peak"], first["trough"]) == (r.index[2], r.index[3])
    assert pd.isna(first["recovered"]) and first["days"] == 2
    assert (second["peak"], second["trough"]) == (r.index[0], r.index[1])
    assert second["recovered"] == r.index[2] and second["days"] == 1
    assert out["depth"].min() == pytest.approx(metrics.max_drawdown(r))


def test_a_drawdown_from_the_first_day_has_no_earlier_peak():
    out = ts.drawdown_episodes(daily([-0.2, 0.1]))
    assert pd.isna(out.loc[0, "peak"]) and out.loc[0, "trough"] == pd.Timestamp("2020-01-01")


def test_episodes_keep_the_deepest_and_may_be_none():
    r = daily([-0.01, 0.02, -0.03, 0.04, -0.02, 0.03])
    np.testing.assert_allclose(ts.drawdown_episodes(r, top=2)["depth"], [-0.03, -0.02])
    assert ts.drawdown_episodes(daily([0.01, 0.02])).empty


def test_rolling_risk_equals_the_metrics_of_each_window():
    rng = np.random.default_rng(3)
    r = pd.DataFrame(rng.normal(0.0005, 0.01, (60, 2)), columns=["a", "b"])
    r.index = pd.bdate_range("2020-01-01", periods=60)
    rf = pd.Series(0.0001, index=r.index)
    vol, sharpe = ts.rolling_risk(r, rf, window=20)
    assert vol.index.equals(r.index[19:]) and sharpe.index.equals(vol.index)
    last = r.iloc[-20:]
    for c in r:
        assert vol[c].iloc[-1] == pytest.approx(
            metrics.annualized_vol(last[c], periods_per_year=252)
        )
        assert sharpe[c].iloc[-1] == pytest.approx(
            metrics.sharpe(last[c], rf.iloc[-20:], periods_per_year=252)
        )
    with pytest.raises(ValueError, match="20 days"):
        ts.rolling_risk(r.iloc[:19], rf.iloc[:19], window=20)


def test_effective_holdings():
    w = pd.DataFrame([[0.25] * 4, [1.0, 0, 0, 0], [0.5, 0.5, 0, 0]])
    np.testing.assert_allclose(ts.effective_holdings(w), [4, 1, 2])


def test_exceptions_over_a_trailing_year():
    flags = daily([1, 0, 0, 1, 1]).astype(bool)
    out = ts.trailing_exceptions(flags, window=3)
    assert out.tolist() == [1, 1, 2] and out.index.equals(flags.index[2:])
    assert ts.trailing_exceptions(flags, window=6).empty


def test_return_bins_hold_every_day_once():
    r = daily([-0.031, -0.004, 0.0, 0.001, 0.0049, 0.005, 0.5])
    out = ts.return_bins(r, width=0.005, limit=0.03)
    assert out["days"].sum() == len(r)
    by_low = out.set_index(out["low"].round(3))["days"]
    assert by_low[-0.005] == 1 and by_low[0.0] == 3 and by_low[0.005] == 1
    assert by_low.iloc[0] == 1 and by_low.iloc[-1] == 1  # the tails fold into the end bins
    np.testing.assert_allclose(out["high"] - out["low"], 0.005)


@pytest.mark.parametrize(
    "call", [ts.monthly_returns, ts.drawdown_episodes, ts.return_bins, ts.trailing_exceptions]
)
def test_an_empty_series_is_refused(call):
    with pytest.raises(ValueError, match="at least one day"):
        call(daily([]))
