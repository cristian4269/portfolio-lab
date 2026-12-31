"""What the dashboard's modules share: names and formats, the controls' `Choice`, the cached
data and the small pieces every tab uses."""

import os
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from portfolio_lab import dashboard as db
from portfolio_lab import study
from portfolio_lab.report import tearsheet as ts
from portfolio_lab.report.palette import Theme
from portfolio_lab.risk import backtest as bt
from portfolio_lab.risk import var

DATA_ENV = "PORTFOLIO_LAB_APP_DATA"
REPO = "https://github.com/cristian4269/portfolio-lab"
REPORT = f"{REPO}/blob/main/research/REPORT.md"
NOTE = f"{REPO}/blob/main/docs/research-note.pdf"
PLAN = f"{REPO}/blob/prereg-v1/research/PLAN.md"  # as frozen by the tag
AUTHOR = "[Cristian Ciorba](https://www.linkedin.com/in/cristian-ciorba-6a70b0381)"
VIEWS = {"USD": "USD", "CAD": "CAD", "CAD_HEDGED": "CAD hedged"}
VIEW_NAMES = {
    "USD": "USD investor",
    "CAD": "Canadian investor, unhedged",
    "CAD_HEDGED": "Canadian investor, hedged",
}
TABS = ["Overview", "Performance", "Risk", "Holdings", "Factors", "Stress", "About"]
HOLDOUT, WHOLE, CUSTOM = "Holdout", "All", "Custom"
PERIODS = {"1Y": 1, "3Y": 3, "5Y": 5, "10Y": 10}  # the last years, ending with the data
BENCHMARK_LABELS = {db.MARKET: "US market", study.BENCHMARK: "1/N"}
BENCHMARK_NAMES = {db.MARKET: "Fama-French market", study.BENCHMARK: "1/N"}
TEST_SIZE = 0.05  # REPORT §8 counts a model as passing a test at 5%
CACHE = {"max_entries": 32, "ttl": 3600}  # a bounded cache: the host has little memory
TOP_HOLDINGS = 7  # the palette's adjacent-pair slots; the rest fold into one neutral band
HEATMAP_YEARS = 20  # the latest ones: a longer grid would not fit a screen
SPARK = 60  # points of a sparkline
METHODS = {
    "historical": "Historical",
    "normal": "Normal",
    "cornish_fisher": "Cornish-Fisher",
    "fhs": "Filtered historical (EWMA)",
}
SCENARIOS = {
    "gfc": "Financial crisis, Sep-Nov 2008",
    "covid": "COVID crash, Feb-Mar 2020",
    "rates": "Rate shock, 2022",
}
SCENARIOS_SHORT = {"gfc": "2008 crisis", "covid": "COVID, 2020", "rates": "Rates, 2022"}
SHOCKS = {
    "market": "US market falls 20%",
    "momentum": "Momentum factor falls 35%",
    "rates": "Canadian 10-year yield rises 200 bp",
    "cad_up": "CAD gains 10% on the USD",
    "cad_down": "CAD loses 10% on the USD",
}
TERMS = {
    "alpha": "Alpha (annual)",
    "Mkt-RF": "Market",
    "SMB": "Size",
    "HML": "Value",
    "RMW": "Profitability",
    "CMA": "Investment",
    "Mom": "Momentum",
    "fx": "USD/CAD",
    "dy": "CAD 10-year yield",
}


def percent(places: int) -> Callable[[float], str]:
    return lambda v: minus(f"{v:.{places}%}")


def number(places: int) -> Callable[[float], str]:
    return lambda v: minus(f"{v:,.{places}f}")


def minus(text: str) -> str:
    """A true minus sign, as the charts draw it."""
    return text.replace("-", "−")


METRICS = {  # column: (label, format)
    "cagr": ("Annual return", percent(1)),
    "annualized_vol": ("Volatility", percent(1)),
    "sharpe_monthly": ("Sharpe (monthly)", number(2)),
    "sharpe": ("Sharpe (daily)", number(2)),
    "sortino": ("Sortino", number(2)),
    "max_drawdown": ("Max drawdown", percent(1)),
    "max_drawdown_duration": ("Longest drawdown (days)", number(0)),
    "calmar": ("Calmar", number(2)),
    "cvar_95_daily": ("CVaR 95% (daily)", percent(2)),
    "tracking_error": ("Tracking error", percent(1)),
    "information_ratio": ("Information ratio", number(2)),
    "annual_turnover": ("Turnover a year", percent(0)),
    "annual_cost": ("Cost a year", percent(2)),
    "months": ("Months", number(0)),
}
LEAGUE = {  # the overview's table: short heads, so every column fits beside the map
    "sharpe_monthly": "Sharpe",
    "cagr": "Return",
    "annualized_vol": "Vol.",
    "max_drawdown": "Drawdown",
}


@dataclass(frozen=True)
class Choice:
    """What the controls selected, shared by every tab."""

    folder: str
    view: str
    charted: list[str]
    focus: str
    start: pd.Timestamp
    end: pd.Timestamp
    cost: float
    labels: dict[str, str]  # the charted strategies' names on the charts
    colors: dict[str, str]  # by those names
    theme: Theme

    @property
    def focus_color(self) -> str:
        return self.colors[self.labels[self.focus]]

    def label(self, name: object) -> str:
        """A strategy's name: short if it is charted, in full if not."""
        return self.labels.get(str(name)) or db.display_name(str(name))


def short_names(names: list[str]) -> dict[str, str]:
    """Each strategy's family ("Min variance"), or its full name where two share a family."""
    full = {n: db.display_name(n) for n in names}
    family = {n: text.split(" · ")[0] for n, text in full.items()}
    alone = Counter(family.values())
    return {n: family[n] if alone[family[n]] == 1 else full[n] for n in names}


# --- data, cached -----------------------------------------------------------------------------


def data_folder() -> Path:
    return Path(os.environ.get(DATA_ENV) or Path(__file__).parent / "data")


@st.cache_resource(show_spinner="Loading the data")
def bundle(folder: str) -> db.Bundle:
    """The bundle, read once and shared by every session: its frames are read-only, so no
    session can change the data another one sees."""
    return db.read(Path(folder))


def primary(b: db.Bundle) -> list[str]:
    """1/N and the primary pair of the bundle's estimator: the charts' default."""
    names = [study.BENCHMARK, *study.primary(str(b.design["value"]["estimator"]))]
    return [n for n in names if n in b.strategies] or b.strategies[: db.MAX_CHARTED]


@st.cache_data(show_spinner=False, **CACHE)
def nets(folder: str, view: str, cost: float) -> pd.DataFrame:
    return db.net(bundle(folder), view, cost)


@st.cache_data(show_spinner=False, **CACHE)
def risk_over_time(
    folder: str,
    view: str,
    names: tuple[str, ...],
    cost: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling volatility and Sharpe on the selected days; each window reaches back before the
    first one, into the history, where there is any."""
    net = nets(folder, view, cost)[list(names)]
    net = net.loc[net.index <= end]
    vol, sharpe = ts.rolling_risk(net, bundle(folder).returns[view][db.RF].reindex(net.index))
    return vol.loc[vol.index >= start], sharpe.loc[sharpe.index >= start]


@st.cache_data(show_spinner=False, **CACHE)
def performance(
    folder: str,
    view: str,
    names: tuple[str, ...],
    cost: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    benchmark: str,
) -> pd.DataFrame:
    b = bundle(folder)
    return db.performance(
        b, view, list(names), cost_bps=cost, start=start, end=end, benchmark=benchmark
    )


@st.cache_data(show_spinner="Backtesting the VaR", **CACHE)
def var_backtest(
    folder: str,
    view: str,
    name: str,
    cost: float,
    method: str,
    level: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.Series]:
    series = nets(folder, view, cost)[name]
    return db.var_backtest(series, method=method, level=level, start=start, end=end)


@st.cache_data(show_spinner="Comparing the VaR models", **CACHE)
def var_comparison(
    folder: str, view: str, name: str, cost: float, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Every model's backtest at every level (`backtest.report`), on the days `var_backtest`
    uses: nothing after `end` is read."""
    series = nets(folder, view, cost)[name]
    return bt.report(series.loc[series.index <= end], window=study.VAR_WINDOW, start=start)


@st.cache_data(show_spinner="Estimating the betas", **CACHE)
def betas(
    folder: str,
    view: str,
    names: tuple[str, ...],
    cost: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    return db.betas(bundle(folder), view, list(names), cost_bps=cost, start=start, end=end)


@st.cache_data(show_spinner="Estimating the rolling betas", **CACHE)
def rolling(
    folder: str, view: str, name: str, cost: float, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    return db.rolling_betas(bundle(folder), view, name, cost_bps=cost, start=start, end=end)


@st.cache_data(show_spinner=False, **CACHE)
def stress_outcomes(folder: str, view: str, names: tuple[str, ...], cost: float) -> pd.DataFrame:
    return db.realized(bundle(folder), view, list(names), cost_bps=cost)


# --- shared pieces -----------------------------------------------------------------------------


def shown(names: pd.Index | list[str]) -> list[str]:
    """Strategy names as the page shows them."""
    return [db.display_name(str(n)) for n in names]


def table(frame: pd.DataFrame, formats: Mapping[str, Callable], **kwargs: object) -> None:
    """A table with every row in view and each listed column in its format."""
    known = {c: f for c, f in formats.items() if c in frame.columns}
    st.dataframe(frame.style.format(known, na_rep="–"), **{"height": "content", **kwargs})


def signed(value: float) -> str:
    """A signed difference to 3 places."""
    return minus(f"{value:+.3f}")


def day(value: object) -> str:
    """A date as YYYY-MM-DD, whether it comes as a timestamp or a string."""
    return str(pd.Timestamp(str(value)).date())


def selected(c: Choice, names: list[str]) -> pd.DataFrame:
    """The net returns of `names` on the selected days, under their shown names."""
    net = nets(c.folder, c.view, c.cost)
    out = net.loc[(net.index >= c.start) & (net.index <= c.end), names]
    return out.set_axis([c.label(n) for n in names], axis=1)


def figures(c: Choice, names: list[str], benchmark: str = study.BENCHMARK) -> pd.DataFrame:
    return performance(c.folder, c.view, tuple(names), c.cost, c.start, c.end, benchmark)


def level_control(key: str) -> float:
    return float(
        st.segmented_control(
            "VaR level",
            var.LEVELS,
            format_func=lambda x: f"{x:.0%}",
            default=var.LEVELS[-1],
            required=True,
            key=key,
            persist_state="session",
        )
    )


def primary_tests(b: db.Bundle) -> pd.DataFrame:
    tests = b.tables["tests"]
    rows = tests.loc[tests["family"] == "primary"].copy()
    rows["label"] = [
        f"{db.display_name(s).split(' · ')[0]} · {v}"
        for s, v in zip(rows["strategy"], rows["view"], strict=True)
    ]
    return rows
