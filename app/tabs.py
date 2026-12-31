"""The dashboard's tabs, one function each (`overview` to `about`), in the page's order.

Each draws from the bundle and the controls' `Choice`; only the open one runs."""

import charts
import pandas as pd
import streamlit as st
from common import (
    AUTHOR,
    BENCHMARK_LABELS,
    BENCHMARK_NAMES,
    HEATMAP_YEARS,
    LEAGUE,
    METHODS,
    METRICS,
    NOTE,
    PLAN,
    REPO,
    REPORT,
    SCENARIOS,
    SCENARIOS_SHORT,
    SHOCKS,
    SPARK,
    TERMS,
    TEST_SIZE,
    TOP_HOLDINGS,
    VIEW_NAMES,
    Choice,
    betas,
    day,
    figures,
    level_control,
    minus,
    nets,
    number,
    percent,
    primary_tests,
    risk_over_time,
    rolling,
    selected,
    short_names,
    shown,
    signed,
    stress_outcomes,
    table,
    var_backtest,
    var_comparison,
)

from portfolio_lab import dashboard as db
from portfolio_lab import study
from portfolio_lab.config import HOLDOUT_START
from portfolio_lab.report import metrics as mt
from portfolio_lab.report import tearsheet as ts
from portfolio_lab.report.palette import INDUSTRY_NAMES
from portfolio_lab.risk import backtest as bt
from portfolio_lab.risk import var
from portfolio_lab.stress import historical as hs

# --- overview ----------------------------------------------------------------------------------


def overview(b: db.Bundle, c: Choice) -> None:
    headline(c)
    left, right = st.columns([3, 2])
    with left, st.container(border=True, height="stretch"):
        st.subheader("Growth of $1, net of costs")
        growth_chart(c)
    with right, st.container(border=True, height="stretch"):
        registered(b, c)
    everyone = figures(c, b.strategies)
    left, right = st.columns([5, 6])
    with left, st.container(border=True, height="stretch"):
        st.subheader("Return against risk")
        points = pd.DataFrame(
            {
                "name": [c.label(n) for n in everyone.index],
                "vol": everyone["annualized_vol"].to_numpy(),
                "cagr": everyone["cagr"].to_numpy(),
                "sharpe": everyone["sharpe"].to_numpy(),
            }
        )
        returns = b.returns[c.view]
        market = returns.loc[(returns.index >= c.start) & (returns.index <= c.end)]
        year = mt.TRADING_DAYS
        points.loc[len(points)] = [
            charts.MARKET_NAME,
            mt.annualized_vol(market[db.MARKET], periods_per_year=year),
            mt.cagr(market[db.MARKET], periods_per_year=year),
            mt.sharpe(market[db.MARKET], market[db.RF], periods_per_year=year),
        ]
        st.altair_chart(charts.risk_map(points, c.colors, c.theme), theme=None)
        st.caption(
            f"All {len(everyone)} strategies and the US market, which pays no costs here. The gray "
            "dots are the strategies not charted: hover to name them."
        )
    with right, st.container(border=True, height="stretch"):
        st.subheader(f"All {len(everyone)} strategies")
        league = everyone[list(LEAGUE)].sort_values("sharpe_monthly", ascending=False)
        league = league.rename(columns=LEAGUE)
        league.index = pd.Index(shown(league.index), name="Strategy")
        table(league, {label: METRICS[k][1] for k, label in LEAGUE.items()}, height=430)
        st.caption(
            "Sorted by Sharpe ratio, which describes these months and is no ranking of skill: "
            f"after correcting for the number of comparisons, [none of them differs from 1/N]"
            f"({REPORT}#7-exploratory-results-and-the-luck-benchmark)."
        )


def headline(c: Choice) -> None:
    """The focus strategy's key figures against 1/N, each with its path."""
    name, base = db.display_name(c.focus), study.BENCHMARK
    both = figures(c, list(dict.fromkeys([c.focus, base])))
    mine, theirs = both.loc[c.focus], both.loc[base]
    net = selected(c, [c.focus]).iloc[:, 0]
    grown = (1 + net).cumprod()
    base_grown = (1 + selected(c, [base]).iloc[:, 0]).prod()
    vol, sharpe = risk_over_time(c.folder, c.view, (c.focus,), c.cost, c.start, c.end)
    against = c.focus != base

    def spark(path: pd.Series) -> list[float]:
        step = max(1, len(path) // SPARK)
        return path.iloc[::-step].iloc[::-1].tolist()

    def tile(label: str, value: str, gap: float, text: str, path: pd.Series, tip: str) -> None:
        flat = not against or text.lstrip("+−").strip("0.% $pt") == ""
        st.metric(
            label,
            value,
            delta=(minus(text) if against else None),
            delta_color="blue",
            delta_arrow="off" if flat else "up" if gap > 0 else "down",
            delta_description="vs 1/N" if against else None,
            chart_data=spark(path),
            chart_type="line",
            border=True,
            help=tip,
        )

    st.markdown(
        f"**{name}**"
        + (" against 1/N" if against else ", the benchmark")
        + f" · {VIEW_NAMES[c.view]} · {c.start:%b %Y} to {c.end:%b %Y} · {c.cost:g} bp a side"
    )
    pct = percent(1)
    with st.container(horizontal=True, gap="xsmall", key="figures"):
        gap = grown.iloc[-1] - base_grown
        tile(
            "Value of $1",
            f"${grown.iloc[-1]:,.2f}",
            gap,
            f"{gap:+.2f}",
            grown,
            "What $1 invested on the first day became, after costs.",
        )
        gap = mine["cagr"] - theirs["cagr"]
        tile(
            "Annual return",
            pct(mine["cagr"]),
            gap,
            f"{100 * gap:+.1f} pt",
            grown.pct_change(252).dropna() if len(grown) > 300 else grown,
            "The compound return a year. The line is the return over each trailing year.",
        )
        gap = mine["annualized_vol"] - theirs["annualized_vol"]
        tile(
            "Volatility",
            pct(mine["annualized_vol"]),
            gap,
            f"{100 * gap:+.1f} pt",
            vol.iloc[:, 0],
            "How much returns vary, a year. Lower is calmer. The line is the "
            "volatility of each trailing year.",
        )
        gap = mine["sharpe_monthly"] - theirs["sharpe_monthly"]
        tile(
            "Sharpe ratio",
            number(2)(mine["sharpe_monthly"]),
            gap,
            f"{gap:+.2f}",
            sharpe.iloc[:, 0],
            "Return above the risk-free rate for each unit of risk, from "
            "monthly returns as in the study. The line is each trailing year's, from daily ones.",
        )
        gap = mine["max_drawdown"] - theirs["max_drawdown"]
        tile(
            "Max drawdown",
            pct(mine["max_drawdown"]),
            gap,
            f"{100 * gap:+.1f} pt",
            db.drawdowns(net.to_frame()).iloc[:, 0],
            "The deepest fall from a peak.",
        )


def growth_chart(c: Choice) -> None:
    picked = selected(c, c.charted)
    log = st.toggle("Log scale", value=len(picked) / 252 > 25, key="log", persist_state="session")
    growth = db.thin(db.growth(picked), "last")
    chart = charts.lines(
        growth, c.colors, c.theme, y_title="Value of $1", y_format="$,.2f", log=log, height=440
    )
    st.altair_chart(chart, theme=None)


def registered(b: db.Bundle, c: Choice) -> None:
    """The four pre-registered tests, as they ran once on the holdout: they do not move with
    the controls, and the page says so."""
    rows = primary_tests(b)
    holm = rows["holm_primary"]
    holm_text = (
        f"every Holm-adjusted p is {holm.iloc[0]:.2f}"
        if holm.min() == holm.max()
        else f"Holm-adjusted p from {holm.min():.2f} to {holm.max():.2f}"
    )
    zero = (rows["ci_low"] <= 0) & (rows["ci_high"] >= 0)
    intervals = (
        "every 95% interval contains zero"
        if zero.all()
        else f"{int(zero.sum())} of the {len(rows)} 95% intervals contain zero"
    )
    st.subheader("The pre-registered result")
    st.badge("Run once on the holdout · fixed", icon=":material/lock:")
    st.altair_chart(charts.forest(rows, c.theme), theme=None)
    st.markdown(
        f"Annual Sharpe ratio differences against 1/N run from {signed(rows['diff'].min())} to "
        f"{signed(rows['diff'].max())}; {intervals}, and {holm_text}."
    )
    st.caption(
        f"Holdout {pd.Timestamp(HOLDOUT_START):%b %Y} to "
        f"{pd.Timestamp(str(b.design['value']['end'])):%b %Y}, {b.design['value']['cost_bps']} bp "
        f"a side, as fixed in [research/PLAN.md]({PLAN}). The tests could detect only large "
        "differences, so this does not show that the strategies are equal."
    )
    if c.view not in study.TESTED_VIEWS:
        st.caption(
            "The hedged view has no test: its excess return is the USD one (research/PLAN.md §2)."
        )
    with st.expander("The registered table"):
        out = pd.DataFrame(
            {
                "Test": rows["label"],
                "Difference": rows["diff"],
                "95% from": rows["ci_low"],
                "95% to": rows["ci_high"],
                "p": rows["p"],
                "Holm p": rows["holm_primary"],
                "Block (months)": rows["block"],
            }
        )
        formats = {col: number(3) for col in out.columns[1:]} | {"Block (months)": number(0)}
        table(out, formats, hide_index=True)


# --- performance -------------------------------------------------------------------------------


def performance(b: db.Bundle, c: Choice) -> None:
    picked = selected(c, c.charted)
    focus = selected(c, [c.focus]).iloc[:, 0]
    name = c.label(c.focus)
    with st.container(border=True):
        st.subheader("Calendar years")
        years = ts.calendar_returns(picked)
        st.altair_chart(charts.year_bars(years, c.colors, c.theme), theme=None)
        if c.end.month < 12:
            st.caption(f"{c.end.year} runs through {c.end:%B} only.")
    with st.container(border=True):
        st.subheader(f"Monthly returns, {name} (%)")
        months = ts.monthly_returns(focus).tail(HEATMAP_YEARS)
        st.altair_chart(charts.heatmap(months, c.theme), theme=None)
        if len(ts.calendar_returns(focus.to_frame())) > HEATMAP_YEARS:
            st.caption(f"The latest {HEATMAP_YEARS} years of the selected period.")
    with st.container(border=True):
        st.subheader("Drawdowns")
        drawn = db.thin(db.drawdowns(picked), "min")
        chart = charts.lines(
            drawn, c.colors, c.theme, y_title="Below the running peak", y_format=".0%", ends=False
        )
        st.altair_chart(chart, theme=None)
    vol, sharpe = risk_over_time(c.folder, c.view, tuple(c.charted), c.cost, c.start, c.end)
    left, right = st.columns(2)
    for place, title, frame, unit in (
        (left, "Volatility over the past year", vol, ".0%"),
        (right, "Sharpe ratio over the past year", sharpe, ".1f"),
    ):
        with place, st.container(border=True, height="stretch"):
            st.subheader(title)
            path = db.thin(frame.set_axis([c.label(n) for n in frame.columns], axis=1), "last")
            chart = charts.lines(
                path, c.colors, c.theme,
                y_title="252 days, annualized", y_format=unit, height=260, ends=False,
            )  # fmt: skip
            st.altair_chart(chart, theme=None)
    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        metrics_section(b, c)
    with right:
        with st.container(border=True):
            trailing_section(c, picked)
        with st.container(border=True, height="stretch"):
            falls_section(focus, name)


def trailing_section(c: Choice, picked: pd.DataFrame) -> None:
    st.subheader("Return over the last years")
    trailing = ts.trailing_returns(picked)
    labels = [f"{n} year{'s' if n > 1 else ''}" for n in trailing.index]
    trailing.index = pd.Index(labels, name="Last")
    trailing.loc["Whole period"] = figures(c, c.charted)["cagr"].to_numpy()
    table(trailing, dict.fromkeys(trailing.columns, percent(1)))
    st.caption(f"Annualized, to {c.end:%B %Y}. A dash: the period selected is shorter.")


def falls_section(focus: pd.Series, name: str) -> None:
    st.subheader(f"Worst falls, {name}")
    falls = ts.drawdown_episodes(focus)
    out = pd.DataFrame(
        {
            "Depth": falls["depth"],
            "Peak": [_month(d, "At the start") for d in falls["peak"]],
            "Low": [_month(d, "") for d in falls["trough"]],
            "Recovered": [_month(d, "Not yet") for d in falls["recovered"]],
            "Days": falls["days"],
        }
    )
    table(out, {"Depth": percent(1), "Days": number(0)}, hide_index=True)
    st.caption("From daily closes. Days are trading days below the earlier peak.")


def _month(day: pd.Timestamp, missing: str) -> str:
    return missing if pd.isna(day) else f"{day:%b %Y}"


def metrics_section(b: db.Bundle, c: Choice) -> None:
    st.subheader("Every metric")
    benchmark = st.segmented_control(
        "Tracking error against",
        list(BENCHMARK_LABELS),
        format_func=BENCHMARK_LABELS.__getitem__,
        default=db.MARKET,
        required=True,
        key="benchmark",
        persist_state="session",
    )
    values = figures(c, c.charted, str(benchmark))[list(METRICS)]
    out = values.set_axis([label for label, _ in METRICS.values()], axis=1).T
    out = out.set_axis([c.label(n) for n in values.index], axis=1).rename_axis("Metric")
    style = out.style
    for label, show in METRICS.values():
        style = style.format(show, subset=(label, slice(None)), na_rep="–")
    st.dataframe(style, height="content")
    st.download_button(
        f"Download all {len(b.strategies)} strategies (CSV)",
        lambda: figures(c, b.strategies, str(benchmark)).to_csv().encode(),
        file_name=f"portfolio-lab-metrics-{c.view}-{day(c.start)}-{day(c.end)}.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )
    st.caption(
        f"Daily net returns at {c.cost:g} bp a side. Sharpe (monthly) is the study's measure: "
        "monthly excess returns, annualized by the square root of 12. Tracking error and "
        f"information ratio are against the {BENCHMARK_NAMES[str(benchmark)]}."
    )


# --- risk --------------------------------------------------------------------------------------


def risk(c: Choice) -> None:
    name = db.display_name(c.focus)
    compared = st.container(border=True)  # above the controls, filled once the dates work
    with st.container(horizontal=True, vertical_alignment="bottom"):
        method = st.segmented_control(
            "Model",
            list(METHODS),
            format_func=METHODS.__getitem__,
            default="fhs",
            required=True,
            key="method",
            persist_state="session",
        )
        level = level_control("level")
    where = (c.folder, c.view, c.focus, c.cost, str(method))
    try:
        path, row = var_backtest(*where, level, c.start, c.end)
    except ValueError as err:
        st.info(f"Choose later months: {err}.")
        return
    with compared:
        comparison_section(c)
    with st.container(border=True):
        st.subheader(f"{name}: losses against the {level:.0%} VaR")
        with st.container(horizontal=True):
            st.metric(f"Exceptions ({row['expected']:.0f} expected)", f"{int(row['exceptions'])}")
            st.metric("Kupiec p (exact)", f"{row['kupiec_exact_p']:.2f}")
            st.metric("Independence p", f"{row['independence_p']:.2f}")
            st.metric("Conditional coverage p", f"{row['cc_p']:.2f}")
        chart = charts.var_chart(
            path, c.focus_color, c.theme, label=f"Loss limit (-VaR {level:.0%})"
        )
        st.altair_chart(chart, theme=None)
        st.caption(
            f"Each dot is an exception: a day whose loss went past that day's {level:.0%} VaR, "
            f"forecast from the {study.VAR_WINDOW} days before. Kupiec tests how many there are, "
            "Christoffersen whether they cluster (independence), and conditional coverage both. A "
            "p below 0.05 rejects the model."
        )
    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        basel_section(c, where)
    with right, st.container(border=True, height="stretch"):
        st.subheader("Daily returns and the tail")
        net = selected(c, [c.focus]).iloc[:, 0]
        tail = {f"VaR {x:.0%}": -var.var_es(net, x).var for x in var.LEVELS}
        chart = charts.histogram(ts.return_bins(net), tail, c.theme, c.focus_color)
        st.altair_chart(chart, theme=None)
        shortfall = var.var_es(net, 0.99).es
        st.caption(
            f"Over the whole period: one day in 20 lost more than {_flat(tail['VaR 95%'])}, and "
            f"one in 100 more than {_flat(tail['VaR 99%'])}, with an average loss of "
            f"{shortfall:.2%} on those worst days (the expected shortfall). The end bars hold "
            "every day beyond ±4%."
        )
    last = path.iloc[-1]
    st.markdown(
        f"**Latest forecast.** On {path.index[-1].date()}, the {level:.0%} VaR was "
        f"**{last['var']:.2%}** of the portfolio, and the expected shortfall beyond it "
        f"**{last['es']:.2%}**. Expected shortfall is not backtested in this study."
    )


def _flat(ret: float) -> str:
    return f"{abs(ret):.2%}"


def comparison_section(c: Choice) -> None:
    """Every VaR model at both levels, so the default model at one level is not read alone."""
    compared = var_comparison(c.folder, c.view, c.focus, c.cost, c.start, c.end)
    st.subheader(f"The four VaR models compared, {db.display_name(c.focus)}")
    passing = []
    for level, rows in compared.groupby(level="level"):
        good = rows.index.get_level_values("method")[rows["cc_p"] > TEST_SIZE]
        passing.append(f"At {level:.0%}: {', '.join(METHODS[m] for m in good) or 'none'}.")
    st.markdown("**Models that pass conditional coverage at 5%.** " + " ".join(passing))
    levels = compared.index.get_level_values("level")
    p = number(3)
    table(
        pd.DataFrame(
            {
                "VaR level": [f"{x:.0%}" for x in levels],
                "Model": [METHODS[m] for m in compared.index.get_level_values("method")],
                "Exceptions": compared["exceptions"].to_numpy(),
                "Expected": compared["expected"].to_numpy(),
                "Kupiec p (exact)": compared["kupiec_exact_p"].to_numpy(),
                "Independence p": compared["independence_p"].to_numpy(),
                "Conditional coverage p": compared["cc_p"].to_numpy(),
                "Basel, last 250 days": [
                    z if isinstance(z, str) else "n/a" for z in compared["basel"]
                ],
            }
        ),
        {"Exceptions": number(0), "Expected": number(0)}
        | dict.fromkeys(("Kupiec p (exact)", "Independence p", "Conditional coverage p"), p),
        hide_index=True,
    )
    st.caption(
        "Descriptive, at the current settings; the study's six series are in "
        f"[REPORT §8]({REPORT}#8-risk-model-validation-var-backtests-and-stress). A p below 0.05 "
        "rejects the model. The Basel zone is defined at 99% only."
    )


def basel_section(c: Choice, where: tuple) -> None:
    """The Basel count through time, since the zone at the end says little about the rest."""
    st.subheader("The Basel traffic light through time")
    path, _ = var_backtest(*where, bt.BASEL_LEVEL, c.start, c.end)
    counts = ts.trailing_exceptions(path["exception"], bt.BASEL_DAYS)
    if counts.empty:
        st.info(f"The Basel zone needs {bt.BASEL_DAYS} days of forecasts.")
        return
    st.altair_chart(
        charts.zones(db.thin(counts.to_frame(), "last").iloc[:, 0], c.theme, c.focus_color),
        theme=None,
    )
    shares = bt.basel_zones(path["exception"], bt.BASEL_LEVEL).value_counts(normalize=True)
    spent = ", ".join(f"{shares.get(z, 0):.0%} {z}" for z in ("green", "yellow", "red"))
    st.caption(
        f"99% VaR exceptions of the {METHODS[where[-1]]} model over each trailing 250 "
        f"days. Time in each zone: {spent}."
    )


# --- holdings ----------------------------------------------------------------------------------


def holdings(b: db.Bundle, c: Choice) -> None:
    name = c.label(c.focus)
    held = db.holdings(b, c.view, c.focus, top=TOP_HOLDINGS, start=c.start, end=c.end)
    colors = list(c.theme.series[: min(len(held.columns), TOP_HOLDINGS)])
    if db.OTHER in held.columns:
        colors = colors[: len(held.columns) - 1] + [c.theme.rest]
    with st.container(border=True):
        st.subheader(f"What {name} held")
        labels = held.rename(columns=lambda n: INDUSTRY_NAMES.get(str(n), str(n)))
        st.altair_chart(charts.stack(labels, colors, c.theme), theme=None)
        st.caption(
            "The target weights set at each monthly rebalance and held until the next one (they "
            f"drift with prices in between). The {TOP_HOLDINGS} largest industries on average are "
            "shown, the rest in one band."
        )
    left, right = st.columns([2, 3])
    with left, st.container(border=True, height="stretch"):
        weights = b.weights.xs((c.view, c.focus), level=["view", "strategy"])
        weights = weights.loc[weights.index <= c.end]
        last = weights.iloc[-1].sort_values(ascending=False)
        last = last[last > 0.0005].rename(index=INDUSTRY_NAMES)
        st.subheader(f"Latest weights, {day(weights.index[-1])}")
        st.altair_chart(charts.ranked(last, c.theme, c.focus_color), theme=None)
        if len(last) < weights.shape[1]:
            st.caption(f"It held none of the other {weights.shape[1] - len(last)} industries.")
    with right, st.container(border=True, height="stretch"):
        st.subheader("How spread out the money is")
        spread = {}
        for n in c.charted:
            w = b.weights.xs((c.view, n), level=["view", "strategy"])
            w = w.loc[(w.index >= c.start) & (w.index <= c.end)]
            spread[c.label(n)] = ts.effective_holdings(w)
        chart = charts.lines(
            pd.DataFrame(spread), c.colors, c.theme, y_title="Effective industries", y_format=".0f"
        )
        st.altair_chart(chart, theme=None)
        costs = figures(c, c.charted)
        turnover = ", ".join(f"{c.label(n)} {t:.0%}" for n, t in costs["annual_turnover"].items())
        st.caption(
            "The number of equal-sized positions that would be as concentrated: 12 is an even "
            f"split, 1 a single industry. Turnover a year: {turnover}."
        )


# --- factors -----------------------------------------------------------------------------------


def factors(c: Choice) -> None:
    try:
        fits = betas(c.folder, c.view, tuple(c.charted), c.cost, c.start, c.end)
    except ValueError as err:
        st.info(f"No factor regression for these months: {err}.")
        return
    coef, tstat = db.beta_table(fits)
    with st.container(border=True):
        st.subheader("What drives the returns")
        terms = [t for t in coef.columns if t not in ("alpha", "dy")]
        rows = pd.DataFrame(
            [
                {
                    "factor": TERMS[t],
                    "strategy": c.label(n),
                    "beta": fits.loc[(n, t), "coef"],
                    "low": fits.loc[(n, t), "coef"] - 1.96 * fits.loc[(n, t), "se"],
                    "high": fits.loc[(n, t), "coef"] + 1.96 * fits.loc[(n, t), "se"],
                }
                for t in terms
                for n in c.charted
            ]
        )
        st.altair_chart(charts.exposures(rows, c.colors, c.theme), theme=None)
        fit = fits.xs("alpha", level="term")
        r2 = ", ".join(f"{c.label(n)} {r:.2f}" for n, r in fit["r2"].items())
        st.caption(
            "Each strategy's sensitivity to a factor, holding the others fixed, with its 95% "
            "interval: a market beta of 0.7 means a 10% market rise goes with a 7% gain. Share of "
            f"the weekly variation explained (R²): {r2}."
        )
    with st.container(border=True):
        st.subheader("Factor betas")
        index = pd.Index([c.label(n) for n in coef.index], name="Strategy")
        table(
            coef.rename(columns=TERMS).set_axis(index),
            {TERMS["alpha"]: percent(1)}
            | {TERMS[t]: number(2) for t in coef.columns if t != "alpha"},
        )
        cad = ""
        if c.view == "CAD":
            cad = "The CAD view adds the USD/CAD return" + (
                " and the change in the Canadian 10-year yield (a beta of −1.6 is a 1.6% loss for "
                "a rise of one point). "
                if "dy" in coef.columns
                else "; the daily 10-year yield starts in 2001, so it is left out of this window. "
            )
        st.caption(
            "Weekly excess returns (Wednesday to Wednesday) on the Fama-French five factors and "
            f"momentum. {cad}{int(fit['nobs'].iloc[0])} weeks, {day(fit['start'].iloc[0])} to "
            f"{day(fit['end'].iloc[0])}."
        )
        with st.expander("t-statistics (Newey-West)"):
            table(
                tstat.rename(columns=TERMS).set_axis(index),
                {TERMS[t]: number(1) for t in tstat.columns},
            )
    with st.container(border=True):
        st.subheader("Rolling betas, 252 days")
        skipped = ("alpha", "dy") if c.view == "CAD" else ("alpha", "fx", "dy")
        term = st.selectbox(
            "Factor",
            [t for t in TERMS if t not in skipped],
            format_func=TERMS.__getitem__,
            key=f"factor_{c.view == 'CAD'}",
            persist_state="session",
        )
        frame = pd.DataFrame(
            {
                c.label(n): rolling(c.folder, c.view, n, c.cost, c.start, c.end)[term]
                for n in c.charted
            }
        )
        chart = charts.lines(
            db.thin(frame, "last"), c.colors, c.theme, y_title=f"{TERMS[term]} beta", y_format=".2f"
        )
        st.altair_chart(chart, theme=None)
        st.caption(
            "Daily regressions over each trailing year, a description rather than a forecast."
        )


# --- stress ------------------------------------------------------------------------------------


def stress(b: db.Bundle, c: Choice) -> None:
    all_nets = nets(c.folder, c.view, c.cost)
    covered = [s for s in SCENARIOS if db.scenario_days(all_nets.index, hs.SCENARIOS[s]).any()]
    if not covered:
        st.info("The data hold none of the registered stress windows.")
        return
    st.caption(
        "The crises and the shocks were fixed in advance, so they do not follow the period chosen "
        "in the controls."
    )
    outcomes = stress_outcomes(c.folder, c.view, tuple(c.charted), c.cost)
    replay, shocks = b.tables["stress"], b.tables["shocks"]
    replay = replay.loc[replay["view"] == c.view]
    tested = c.view in study.TESTED_VIEWS
    places = st.columns(2) if tested else [st.container()]
    with places[0], st.container(border=True, height="stretch"):
        st.subheader("What each strategy went through")
        rows = pd.DataFrame(
            [
                {
                    "scenario": SCENARIOS_SHORT[s],
                    "strategy": c.label(n),
                    "value": outcomes.loc[(s, n), "pnl"],
                }
                for s in covered
                for n in c.charted
            ]
        )
        st.altair_chart(charts.scenario_bars(rows, c.colors, c.theme), theme=None)
        st.caption(
            f"The return over each window, as each traded through it, at {c.cost:g} bp a side."
        )
    if tested:
        with places[1], st.container(border=True, height="stretch"):
            st.subheader("If the final holdings met them again")
            held = list(dict.fromkeys(replay["portfolio"]))
            names = short_names(held)
            rows = pd.DataFrame(
                {
                    "scenario": [SCENARIOS_SHORT[s] for s in replay["scenario"]],
                    "strategy": [names[n] for n in replay["portfolio"]],
                    "value": replay["pnl"].to_numpy(),
                }
            )
            # The charted colors where all three are charted, else the registry's order.
            charted = all(n in c.labels for n in held)
            colors = {
                names[n]: c.colors[c.labels[n]] if charted else c.theme.series[i]
                for i, n in enumerate(held)
            }
            st.altair_chart(charts.scenario_bars(rows, colors, c.theme), theme=None)
            st.caption(
                "Registered and fixed: the weights held on the holdout's last day (August 2026), "
                "bought before the window and held through it, with no trades or costs."
            )
    with st.container(border=True):
        st.subheader("Day by day")
        scenario = st.segmented_control(
            "Scenario",
            covered,
            format_func=SCENARIOS.__getitem__,
            default=covered[0],
            required=True,
            key="scenario",
            persist_state="session",
        )
        s = hs.SCENARIOS[scenario]
        st.caption(s.note)
        window = all_nets.loc[db.scenario_days(all_nets.index, s), c.charted]
        window = window.set_axis([c.label(n) for n in window.columns], axis=1)
        chart = charts.lines(
            db.growth(window), c.colors, c.theme,
            y_title="Value of $1", y_format="$,.2f", x_format="%b %d",
        )  # fmt: skip
        st.altair_chart(chart, theme=None)
        realized = outcomes.xs(scenario, level="scenario")
        out = pd.DataFrame(
            {
                "Return": realized["pnl"].to_numpy(),
                "Max drawdown": realized["max_drawdown"].to_numpy(),
                "Worst day": realized["worst_day"].to_numpy(),
                "On": [day(d) for d in realized["worst_date"]],
                "Days": realized["days"].to_numpy(),
            },
            index=pd.Index([c.label(n) for n in realized.index], name="Strategy"),
        )
        table(
            out,
            dict.fromkeys(("Return", "Max drawdown", "Worst day"), percent(1))
            | {"Days": number(0)},
        )
    if tested:
        with st.container(border=True):
            shocks_section(shocks.loc[(shocks["view"] == c.view) & (shocks["span"] == "holdout")])


def shocks_section(rows: pd.DataFrame) -> None:
    st.subheader("If one thing moved")
    names = short_names(list(dict.fromkeys(rows["asset"])))
    cells = [
        f"{percent(1)(r)} ± {100 * e:.1f}" for r, e in zip(rows["pnl"], rows["pnl_se"], strict=True)
    ]
    grid = pd.DataFrame(
        {
            "Shock": [SHOCKS.get(s, s) for s in rows["shock"]],
            "Portfolio": [names[n] for n in rows["asset"]],
            "cell": cells,
        }
    )
    wide = grid.pivot_table(index="Shock", columns="Portfolio", values="cell", aggfunc="first")
    order = dict.fromkeys(grid["Shock"]), dict.fromkeys(grid["Portfolio"])
    wide = wide.loc[list(order[0]), list(order[1])].rename_axis(columns=None)
    st.dataframe(wide, height="content")
    st.caption(
        "Registered and fixed: the return ± one standard error. One factor moves, the others stay "
        "put, and each portfolio responds by its weekly beta over the holdout. A 10% gain of the "
        "CAD is a 9.1% fall of the USD (1/1.10 − 1), which is what the beta multiplies."
    )


# --- about -------------------------------------------------------------------------------------


def about(b: db.Bundle, c: Choice) -> None:
    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.subheader("What this is")
        st.markdown(
            'A replication and extension of DeMiguel, Garlappi and Uppal (2009), "Optimal versus '
            'naive diversification", for a Canadian investor. Long-only minimum variance and equal '
            "risk contribution (ERC) portfolios on the 12 Fama-French industries are compared with "
            "1/N after transaction costs, out of sample, for a USD investor and a Canadian "
            "investor who holds the same assets unhedged or hedged.\n\n"
            "- **Pre-registered.** The tests, the estimator rule and the holdout (January 2011 to "
            f"August 2026) were fixed in [research/PLAN.md]({PLAN}), tagged before any holdout "
            "number existed. The holdout ran once.\n"
            "- **Backtest.** Monthly rebalancing on the last trading day, traded at the next "
            "close, 5 bp per side by default. Covariances use Ledoit-Wolf shrinkage over 252 "
            "days.\n"
            "- **Test.** Ledoit and Wolf's (2008) bootstrap of the Sharpe ratio difference against "
            "1/N, with Holm's correction over the four primary tests.\n"
            "- **Everything outside the registered panels is descriptive.** Other dates, costs "
            "and strategies show what happened, not what the test found.\n\n"
            f"By {AUTHOR}, Finance student at HEC Montréal. The full results are in the "
            f"[report]({REPORT}), in short in the [two-page note]({NOTE}), and the code is "
            f"[on GitHub]({REPO})."
        )
    with right, st.container(border=True, height="stretch"):
        st.subheader("The words used here")
        st.markdown(
            "- **1/N:** the same amount in each of the 12 industries, reset every month.\n"
            "- **Minimum variance:** the mix with the lowest estimated risk.\n"
            "- **ERC:** each industry adds the same share of the portfolio's risk.\n"
            "- **LW identity:** Ledoit and Wolf's way to steady the risk estimates.\n"
            "- **Holdout:** the years set aside, and not looked at, until the plan was frozen.\n"
            "- **Sharpe ratio:** return above the risk-free rate for each unit of risk.\n"
            "- **Drawdown:** the fall from the last peak.\n"
            "- **VaR 99%:** a loss that should be passed on one day in 100.\n"
            "- **Expected shortfall:** the average loss on the days past the VaR.\n"
            "- **bp:** a basis point, 0.01%. 5 bp a side costs 5 cents per $100 traded."
        )
    with st.container(border=True):
        st.subheader("Data")
        st.markdown(
            "- Kenneth R. French Data Library: the 12 industry portfolios and the Fama-French "
            "factors, daily (https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
            "data_library.html). Copyright Eugene F. Fama and Kenneth R. French.\n"
            "- USD/CAD: Board of Governors of the Federal Reserve System (US), H.10 release, noon "
            "buying rates in New York (public domain), retrieved via FRED (DEXCAUS) and changed "
            "from levels to daily returns.\n"
            "- Canadian rates: adapted from Statistics Canada, Table 10-10-0122-01, and the Bank "
            "of Canada (Valet API), changed from levels in percent to daily returns and changes. "
            "This does not constitute an endorsement by Statistics Canada of this product."
        )
        design = b.design["value"]
        if c.charted:
            st.download_button(
                "Download the charted strategies' daily net returns (CSV)",
                lambda: selected(c, c.charted).to_csv(index_label="day").encode(),
                file_name=f"portfolio-lab-returns-{c.view}.csv",
                mime="text/csv",
                icon=":material/download:",
                on_click="ignore",
            )
        st.caption(
            f"Data through {design['end']}; {design['strategies']} strategies; primary estimator "
            f"{design['estimator']}. A research exercise, not investment advice."
        )
