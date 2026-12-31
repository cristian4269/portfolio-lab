"""The dashboard app (app/streamlit_app.py) end to end, on a synthetic bundle: no network, no
real data (blueprint Step 8: an `AppTest` smoke test)."""

import dataclasses
import re
import shutil
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_study import SMALL, synthetic_inputs

from portfolio_lab import dashboard as db
from portfolio_lab import study
from portfolio_lab.construct import strategy as st
from portfolio_lab.risk import backtest as bt
from portfolio_lab.risk import factors as fa
from portfolio_lab.risk import var
from portfolio_lab.stress import hypothetical as hy

streamlit_testing = pytest.importorskip("streamlit.testing.v1")

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
END = "2022-12-31"
FIRST_YIELD = "2013-01-02"


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A bundle of the primary three on synthetic data, with the registered tables that the
    study itself writes for the same data."""
    inputs = synthetic_inputs(start="2007-01-01", end="2022-12-30", n=3, seed=1)
    group = [st.equal_weight(), st.min_variance("lw_identity"), st.erc("lw_identity")]
    bundle = db.build(
        inputs, end=END, estimator="lw_identity", allow_holdout=True, strategies=group
    )
    tables = study.run(
        inputs,
        period="holdout",
        end=END,
        estimator="lw_identity",
        allow_holdout=True,
        settings=SMALL,
        strategies=group,
    )
    copies = {
        f"holdout/{t}.csv": tables[t].to_csv(lineterminator="\n").encode()
        for t in db.HOLDOUT_TABLES
    }
    factors = bundle.factors.copy()  # the yield starts late, as the real one does (2001)
    factors.loc[factors.index < pd.Timestamp(FIRST_YIELD), fa.DY] = np.nan
    path = tmp_path_factory.mktemp("bundle")
    db.write(dataclasses.replace(bundle, factors=factors), path, copies=copies)
    return path


def opened(folder, monkeypatch, tab: str = "Overview", **link: str):
    """The page as a link opens it: on `tab`, with the settings in `link`."""
    monkeypatch.setenv("PORTFOLIO_LAB_APP_DATA", str(folder))
    at = streamlit_testing.AppTest.from_file(str(APP), default_timeout=120)
    for key, value in {"tab": tab, **link}.items():
        at.query_params[key] = value
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


@pytest.fixture
def app(folder, monkeypatch):
    return opened(folder, monkeypatch)


def table(at, column: str) -> pd.DataFrame:
    """The first table on the open tab with this column."""
    return next(d.value for d in at.dataframe if column in d.value.columns)


def metrics(at) -> pd.DataFrame:
    """The Performance tab's metrics, one row each, by strategy."""
    return next(d.value for d in at.dataframe if d.value.index.name == "Metric")


def texts(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


TAB_HEADINGS = {
    "Overview": ["Growth of $1", "pre-registered", "Return against risk", "All 3 strategies"],
    "Performance": ["Calendar years", "Monthly returns", "Drawdowns", "Every metric", "Worst"],
    "Risk": ["VaR models compared", "Basel traffic light", "Daily returns"],
    "Holdings": ["What Min variance held", "Latest weights", "How spread out"],
    "Factors": ["What drives", "Factor betas", "Rolling betas"],
    "Stress": ["went through", "final holdings", "Day by day", "If one thing moved"],
    "About": ["What this is", "The words used here", "Data"],
}


@pytest.mark.parametrize("tab", TAB_HEADINGS)
def test_every_tab_renders_under_the_answer(folder, monkeypatch, tab):
    at = opened(folder, monkeypatch, tab)
    assert [t.label for t in at.tabs] == list(TAB_HEADINGS)
    headings = texts(at.subheader)
    for part in TAB_HEADINGS[tab]:
        assert part in headings, part
    assert any("registered test" in m.value for m in at.markdown)  # the verdict, on every tab


@pytest.mark.parametrize("tab", [t for t in TAB_HEADINGS if t != "About"])
def test_every_tab_takes_the_awkward_settings(folder, monkeypatch, tab):
    """One strategy, the benchmark as the focus, the shortest and the longest periods, and the
    hedged view, which has no registered tables."""
    for link in (
        {"period": "1Y", "view": "CAD"},
        {"period": "All", "view": "CAD hedged", "cost": "50"},
        {"charted": "1/N"},
        {"focus": "1/N", "period": "3Y"},
    ):
        opened(folder, monkeypatch, tab, **link)


def test_the_cost_slider_changes_the_metrics(folder, monkeypatch):
    at = opened(folder, monkeypatch, "Performance")
    before = metrics(at).loc["Annual return"]
    at.slider(key="cost").set_value(30).run()
    assert not at.exception
    assert (metrics(at).loc["Annual return"] < before).all()


def test_the_key_figures_are_the_metrics_table(folder, monkeypatch, app):
    at = opened(folder, monkeypatch, "Performance")
    held = metrics(at)
    mine, base = held["Min variance"], held["1/N"]
    shown = {m.label: (m.value, m.delta) for m in app.metric}
    minus = str.maketrans("-", "−")
    assert shown["Annual return"][0] == f"{mine['Annual return']:.1%}".translate(minus)
    gap = 100 * (mine["Volatility"] - base["Volatility"])
    assert shown["Volatility"] == (
        f"{mine['Volatility']:.1%}",
        f"{gap:+.1f} pt".translate(minus),
    )
    assert shown["Max drawdown"][0] == f"{mine['Max drawdown']:.1%}".translate(minus)


def test_the_focus_on_the_benchmark_shows_no_difference(folder, monkeypatch):
    at = opened(folder, monkeypatch, focus="1/N")
    assert len(at.metric) == 5 and not any(m.delta for m in at.metric)


def test_at_most_three_strategies_are_charted(app):
    assert app.multiselect(key="charted").proto.max_selections == db.MAX_CHARTED
    assert list(app.multiselect(key="charted").value) == [
        s.name for s in study.strategies()[:1]
    ] + list(study.primary("lw_identity"))


def test_two_strategies_of_a_family_keep_their_full_names():
    names = ["min variance (lw_identity, 252d)", "min variance (sample, 252d)", "1/N"]
    assert list(common.short_names(names).values()) == [
        "Min variance · LW identity",
        "Min variance · sample",
        "1/N",
    ]
    assert list(common.short_names(names[1:]).values()) == ["Min variance", "1/N"]


def test_the_hedged_view_says_it_has_no_test(folder, monkeypatch):
    at = opened(folder, monkeypatch, view="CAD hedged")
    assert "no test" in texts(at.caption)


def test_a_period_counts_back_from_the_end(folder, monkeypatch):
    at = opened(folder, monkeypatch, period="3Y")
    assert any("Jan 2020 to Dec 2022" in m.value for m in at.markdown)
    years = opened(folder, monkeypatch, "Performance", period="3Y")
    trailing = next(d.value for d in years.dataframe if d.value.index.name == "Last")
    assert trailing.loc["5 years"].isna().all()
    np.testing.assert_allclose(trailing.loc["3 years"], trailing.loc["Whole period"], rtol=0.05)
    # (the synthetic calendar has 261 days a year, and the whole period is annualized by 252)


def custom(folder, monkeypatch, tab: str, first: int, last: int):
    months = db.months(db.read(folder), "USD")  # the slider's values, before its format_func
    at = opened(folder, monkeypatch, tab, period="Custom")
    at.select_slider(key="months_USD").set_range(months[first], months[last]).run()
    assert not at.exception
    return at


def test_months_without_a_forecast_say_so(folder, monkeypatch):
    at = custom(folder, monkeypatch, "Risk", 0, 13)
    assert "Choose later months" in texts(at.info)  # VaR needs 500 days


def test_less_than_a_year_asks_for_more(folder, monkeypatch):
    assert "at least 12 months" in texts(custom(folder, monkeypatch, "Overview", 40, 45).info)


def test_no_strategy_asks_for_one(app):
    app.multiselect(key="charted").set_value([]).run()
    assert not app.exception
    assert "at least one strategy" in texts(app.info)


def test_the_one_over_n_benchmark_renders(folder, monkeypatch):
    at = opened(folder, monkeypatch, "Performance")
    at.segmented_control(key="benchmark").set_value(study.BENCHMARK).run()
    assert not at.exception
    assert metrics(at).loc["Tracking error", "1/N"] == 0.0


def test_cad_factors_leave_out_the_yield_before_it_starts(folder, monkeypatch):
    at = opened(folder, monkeypatch, "Factors", view="CAD")  # months from 2011
    factors = next(c.value for c in at.caption if "left out of this window" in c.value)
    assert "00:00:00" not in factors  # the sample's dates, as days


def test_a_damaged_bundle_shows_an_error_not_a_traceback(folder, tmp_path, monkeypatch):
    broken = tmp_path / "broken"
    shutil.copytree(folder, broken)
    (broken / "returns_USD.csv.gz").write_bytes(b"not gzip")
    at = opened(broken, monkeypatch)
    assert "could not be read" in texts(at.error)


# --- the links ---


def test_the_header_links_to_the_author_the_code_and_the_report(app):
    urls = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["urls"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    linkedin = re.search(r"\[LinkedIn\]\((\S+)\)", readme).group(1)
    byline = next(m.value for m in app.markdown if m.value.startswith("By "))
    assert f"[Cristian Ciorba]({linkedin})" in byline
    assert f"[Code]({urls['Repository']})" in byline
    assert f"[Report]({urls['Report']})" in byline
    assert "/docs/research-note.pdf)" in byline
    assert (ROOT / "docs" / "research-note.pdf").exists()


def test_the_about_tab_links_to_the_code_the_report_and_the_frozen_plan(folder, monkeypatch):
    at = opened(folder, monkeypatch, "About")
    repo = "https://github.com/cristian4269/portfolio-lab"
    for url in (
        f"({repo})",
        f"({repo}/blob/main/research/REPORT.md)",
        f"({repo}/blob/prereg-v1/research/PLAN.md)",
    ):
        assert url in texts(at.markdown), url


# --- risk ---


def test_the_risk_tab_compares_every_model_at_both_levels(folder, monkeypatch):
    at = opened(folder, monkeypatch, "Risk", focus="1/N")
    compared = table(at, "Basel, last 250 days")
    assert list(compared["VaR level"]) == ["95%"] * 4 + ["99%"] * 4
    assert compared["Model"].nunique() == len(var.METHODS)
    net = db.net(db.read(folder), "USD", 5.0)[study.BENCHMARK]
    theirs = bt.report(net, window=study.VAR_WINDOW, start="2011-01-01")
    for mine, column in {
        "Exceptions": "exceptions",
        "Expected": "expected",
        "Kupiec p (exact)": "kupiec_exact_p",
        "Independence p": "independence_p",
        "Conditional coverage p": "cc_p",
    }.items():
        np.testing.assert_allclose(compared[mine], theirs[column], rtol=1e-12, err_msg=mine)
    assert list(compared["Basel, last 250 days"][:4]) == ["n/a"] * 4  # defined at 99% only
    assert list(compared["Basel, last 250 days"][4:]) == list(theirs["basel"][4:])


def test_the_comparison_follows_the_focus_but_not_the_var_level(folder, monkeypatch):
    at = opened(folder, monkeypatch, "Risk")
    before = table(at, "Basel, last 250 days")
    at.segmented_control(key="level").set_value(0.95).run()
    pd.testing.assert_frame_equal(table(at, "Basel, last 250 days"), before)
    at.selectbox(key="focus").set_value(study.BENCHMARK).run()
    assert not at.exception
    assert not table(at, "Basel, last 250 days").equals(before)


def test_the_comparison_agrees_with_the_report(monkeypatch):
    """On the committed bundle, 1/N in USD over the holdout is one of the six series behind
    REPORT §8's table, so each rate is inside its range, and a model that passes a test in all
    six series, or in none, does the same here."""
    at = opened(ROOT / "app" / "data", monkeypatch, "Risk", focus="1/N")
    compared = table(at, "Basel, last 250 days").set_index(["VaR level", "Model"])
    report = (ROOT / "research" / "REPORT.md").read_text(encoding="utf-8")
    checked = 0
    for line in report.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        model = {"Filtered historical (EWMA 0.94)": "Filtered historical (EWMA)"}.get(
            cells[0], cells[0]
        )
        if len(cells) != 7 or model not in set(compared.index.get_level_values("Model")):
            continue
        for level, (rate, *counts) in (("95%", cells[1:4]), ("99%", cells[4:7])):
            row = compared.loc[(level, model)]
            low, high = (float(x) for x in rate.rstrip("%").split("-"))
            here = round(
                100 * row["Exceptions"] / (row["Expected"] / (1 - float(level[:2]) / 100)), 1
            )
            assert low <= here <= high, (level, model)
            for count, p in zip(
                counts, ("Kupiec p (exact)", "Conditional coverage p"), strict=True
            ):
                passed = int(count.split(" of ")[0])
                if passed in (0, 6):
                    assert (row[p] > 0.05) == (passed == 6), (level, model, p)
            checked += 1
    assert checked == 8
    verdict = next(m.value for m in at.markdown if "conditional coverage at 5%" in m.value)
    assert "At 95%: Filtered historical (EWMA)." in verdict
    assert "At 99%: none." in verdict


def test_the_basel_time_in_each_zone_agrees_with_the_report(monkeypatch):
    """REPORT §8 gives the normal model's share of red windows as 7-28% over the six series."""
    at = opened(ROOT / "app" / "data", monkeypatch, "Risk", focus="1/N")
    at.segmented_control(key="method").set_value("normal").run()
    red = next(re.search(r"(\d+)% red", c.value) for c in at.caption if "Time in each" in c.value)
    assert 7 <= int(red.group(1)) <= 28


# --- stress ---


def test_stress_dates_are_days(folder, monkeypatch):
    days = table(opened(folder, monkeypatch, "Stress"), "On")["On"]
    assert days.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()


def test_every_shock_is_in_words_with_its_registered_return(folder, monkeypatch):
    at = opened(folder, monkeypatch, "Stress", view="CAD")  # the view with all five shocks
    grid = next(d.value for d in at.dataframe if d.value.index.name == "Shock")
    assert set(common.SHOCKS) == set(hy.SHOCKS)
    assert list(grid.index) == [common.SHOCKS[s] for s in hy.SHOCKS]  # no code name: cad_up
    held = db.read(folder).tables["shocks"]
    rows = held.loc[(held["view"] == "CAD") & (held["span"] == "holdout")]
    assert grid.size == len(rows) == 15
    first = rows.iloc[0]
    assert grid.iloc[0, 0] == f"{first['pnl']:.1%} ± {100 * first['pnl_se']:.1f}".replace("-", "−")


def test_the_replay_says_it_has_no_costs(folder, monkeypatch):
    at = opened(folder, monkeypatch, "Stress")
    replay = next(c.value for c in at.caption if "bought before the window" in c.value)
    assert "no trades or costs" in replay and "bp" not in replay


# --- the chart helpers ---------------------------------------------------------------------------

sys.path.insert(0, str(APP.parent))
import charts  # noqa: E402  (the app's own modules, beside it)
import common  # noqa: E402


def test_end_labels_that_would_collide_are_dropped():
    last = pd.DataFrame({"strategy": ["a", "b", "c"], "value": [6.49, 6.15, 4.65]})
    plotted = pd.Series([0.9, 6.6])
    assert charts._clear_labels(last, plotted, log=False) == ["a", "c"]
    assert charts._clear_labels(last.iloc[[0, 2]], plotted, log=False) == ["a", "c"]


def test_labels_use_a_true_minus_sign():
    assert charts._format(6.49, "$,.2f") == "$6.49"
    assert charts._format(-0.01, ".0%") == "−1.0%"
    assert charts._format(-0.5, ".2f") == "−0.50"


def test_the_theme_follows_streamlit():
    assert charts.theme("dark").surface == "#1a1a19"
    assert charts.theme("light").surface == charts.theme(None).surface == "#fcfcfb"


def test_strategies_show_readable_names(app):
    assert app.multiselect(key="charted").format_func("min variance (lw_identity, 252d)") == (
        "Min variance · LW identity"
    )
    assert "Min variance · LW identity" in table(app, "Sharpe").index


@pytest.mark.parametrize("values", [[-0.1, -0.2], [0.1, 0.2], [-0.1, 0.2]])
def test_no_chart_has_a_layer_without_data(values):
    """Streamlit draws nothing at all of a chart with an empty layer."""
    rows = pd.DataFrame({"scenario": ["a", "a"], "strategy": ["x", "y"], "value": values})
    chart = charts.scenario_bars(rows, {"x": "#000", "y": "#111"}, charts.theme("light"))
    calm = pd.DataFrame(
        {"return": 0.0, "var": 0.01, "es": 0.02, "exception": False},
        index=pd.bdate_range("2020-01-01", periods=5),
    )
    for one in (chart, charts.var_chart(calm, "#000", charts.theme("light"), label="limit")):
        assert all(one.to_dict(validate=True)["datasets"].values())


def test_the_heatmap_prints_no_negative_zero():
    grid = pd.DataFrame([[-0.0001] * 13], index=[2020])
    cells = [
        r
        for d in charts.heatmap(grid, charts.theme("dark")).to_dict()["datasets"].values()
        for r in d
    ]
    assert {r["text"] for r in cells} == {"0.0"}


def test_the_forest_plot_marks_zero_plainly():
    rows = pd.DataFrame(
        {
            "label": ["Min variance · USD", "ERC · USD"],
            "diff": [-0.04, 0.01],
            "ci_low": [-0.3, -0.07],
            "ci_high": [0.2, 0.09],
            "p": [0.77, 0.79],
            "holm_primary": [1.0, 1.0],
        }
    )
    spec = charts.forest(rows, charts.theme("light")).to_dict(validate=True)
    assert len(spec["layer"]) == 3  # the zero line, the intervals, the estimates
    assert "datum.value == 0 ? '0'" in str(spec)
