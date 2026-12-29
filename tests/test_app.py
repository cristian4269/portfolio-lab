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


@pytest.fixture
def app(folder, monkeypatch):
    monkeypatch.setenv("PORTFOLIO_LAB_APP_DATA", str(folder))
    at = streamlit_testing.AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def metrics(at) -> pd.DataFrame:
    """The Performance tab's metrics table (the registered table comes first on the page)."""
    return next(d.value for d in at.dataframe if "CAGR" in d.value.columns)


def cagr(at) -> pd.Series:
    return metrics(at)["CAGR"]


def test_every_tab_renders(app):
    assert [t.label for t in app.tabs] == ["Performance", "Risk", "Factors", "Stress", "About"]
    assert any("registered test" in m.value for m in app.markdown)  # the verdict, up top
    assert any("VaR" in h.value for h in app.subheader)
    assert any("Factor betas" in h.value for h in app.subheader)
    assert any("stress" in h.value.lower() for h in app.subheader)
    assert len(app.metric) == 4  # the VaR backtest


def comparison(at) -> pd.DataFrame:
    """The Risk tab's table of every VaR model at both levels."""
    return next(d.value for d in at.dataframe if "Basel, last 250 days" in d.value.columns)


def test_the_header_links_to_the_author_the_code_and_the_report(app):
    urls = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["urls"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    linkedin = re.search(r"\[LinkedIn\]\((\S+)\)", readme).group(1)
    byline = next(m.value for m in app.markdown if m.value.startswith("By "))
    assert f"[Cristian Ciorba]({linkedin})" in byline
    assert f"[Code]({urls['Repository']})" in byline
    assert f"[Report]({urls['Report']})" in byline


def test_the_about_tab_links_to_the_code_the_report_and_the_frozen_plan(app):
    about = "\n".join(e.value for kind in (app.tabs[4].markdown, app.tabs[4].caption) for e in kind)
    repo = "https://github.com/cristian4269/portfolio-lab"
    for url in (
        f"({repo})",
        f"({repo}/blob/main/research/REPORT.md)",
        f"({repo}/blob/prereg-v1/research/PLAN.md)",
    ):
        assert url in about, url


def test_the_risk_tab_compares_every_model_at_both_levels(app, folder):
    table = comparison(app)
    assert list(table["VaR level"]) == ["95%"] * 4 + ["99%"] * 4
    assert table["Model"].nunique() == len(var.METHODS)
    net = db.net(db.read(folder), "USD", 5.0)[study.BENCHMARK]
    theirs = bt.report(net, window=study.VAR_WINDOW, start="2011-01-01")
    for mine, column in {
        "Exceptions": "exceptions",
        "Expected": "expected",
        "Kupiec p (exact)": "kupiec_exact_p",
        "Independence p": "independence_p",
        "Conditional coverage p": "cc_p",
    }.items():
        np.testing.assert_allclose(table[mine], theirs[column], rtol=1e-12, err_msg=mine)
    assert list(table["Basel, last 250 days"][:4]) == ["n/a"] * 4  # defined at 99% only
    assert list(table["Basel, last 250 days"][4:]) == list(theirs["basel"][4:])


def test_the_comparison_follows_the_strategy_but_not_the_var_level(app):
    before = comparison(app)
    app.segmented_control(key="level").set_value(0.95).run()
    pd.testing.assert_frame_equal(comparison(app), before)
    app.selectbox(key="risk_strategy").set_value(study.primary("lw_identity")[0]).run()
    assert not app.exception
    assert not comparison(app).equals(before)


def test_the_comparison_agrees_with_the_report(monkeypatch):
    """On the committed bundle the page opens on 1/N, USD, over the holdout: one of the six
    series behind REPORT §8's table, so each rate is inside its range, and a model that passes
    a test in all six series, or in none, does the same here."""
    monkeypatch.setenv("PORTFOLIO_LAB_APP_DATA", str(ROOT / "app" / "data"))
    at = streamlit_testing.AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    table = comparison(at).set_index(["VaR level", "Model"])
    report = (ROOT / "research" / "REPORT.md").read_text(encoding="utf-8")
    checked = 0
    for line in report.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        model = {"Filtered historical (EWMA 0.94)": "Filtered historical (EWMA)"}.get(
            cells[0], cells[0]
        )
        if len(cells) != 7 or model not in set(table.index.get_level_values("Model")):
            continue
        for level, (rate, *counts) in (("95%", cells[1:4]), ("99%", cells[4:7])):
            row = table.loc[(level, model)]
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


def test_the_cost_slider_changes_the_metrics(app):
    at_5bp = cagr(app)
    app.slider(key="cost").set_value(30).run()
    assert not app.exception
    assert (cagr(app) < at_5bp).all()


def test_at_most_three_strategies_are_charted(app):
    assert app.multiselect(key="charted").proto.max_selections == db.MAX_CHARTED
    assert list(app.multiselect(key="charted").value) == [
        s.name for s in study.strategies()[:1]
    ] + list(study.primary("lw_identity"))


def test_every_view_renders(app):
    for label in ("CAD", "CAD_HEDGED"):
        app.segmented_control(key="view").set_value(label).run()
        assert not app.exception, label
    assert any("no test" in c.value for c in app.caption)  # the hedged view's registered tests


def test_months_without_a_forecast_say_so(app, folder):
    months = db.months(db.read(folder), "USD")  # the slider's values, before its format_func
    app.select_slider(key="months_USD").set_range(months[0], months[13]).run()
    assert not app.exception
    assert any("Choose later months" in i.value for i in app.info)  # VaR needs 500 days


def test_less_than_a_year_asks_for_more(app, folder):
    months = db.months(db.read(folder), "USD")
    app.select_slider(key="months_USD").set_range(months[40], months[45]).run()
    assert not app.exception
    assert any("at least 12 months" in i.value for i in app.info)


def test_no_strategy_asks_for_one(app):
    app.multiselect(key="charted").set_value([]).run()
    assert not app.exception
    assert any("at least one strategy" in i.value for i in app.info)


def test_the_one_over_n_benchmark_renders(app):
    app.segmented_control(key="benchmark").set_value(study.BENCHMARK).run()
    assert not app.exception
    assert metrics(app).loc[study.BENCHMARK, "Tracking error"] == 0.0


def test_cad_factors_leave_out_the_yield_before_it_starts(app):
    app.segmented_control(key="view").set_value("CAD").run()  # months from 2011
    assert not app.exception
    factors = next(c.value for c in app.caption if "left out of this window" in c.value)
    assert "00:00:00" not in factors  # the sample's dates, as days


def test_holdings_are_drawn(app):
    assert any(h.value == "Holdings" for h in app.subheader)


def test_a_damaged_bundle_shows_an_error_not_a_traceback(folder, tmp_path, monkeypatch):
    broken = tmp_path / "broken"
    shutil.copytree(folder, broken)
    (broken / "returns_USD.csv.gz").write_bytes(b"not gzip")
    monkeypatch.setenv("PORTFOLIO_LAB_APP_DATA", str(broken))
    at = streamlit_testing.AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("could not be read" in e.value for e in at.error)


# --- the chart helpers ---------------------------------------------------------------------------

sys.path.insert(0, str(APP.parent))
import charts  # noqa: E402  (the app's own module, beside it)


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
    assert "Min variance · LW identity" in metrics(app).index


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
