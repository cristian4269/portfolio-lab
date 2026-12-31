"""portfolio-lab's dashboard (blueprint Step 8, plans/step-8-plan.md).

Run from the repository root: `uv run --group app streamlit run app/streamlit_app.py`.

It reads the bundle that `portfolio-lab reproduce --dashboard` wrote into app/data/
(`PORTFOLIO_LAB_APP_DATA` points elsewhere, as the tests do) and computes everything else with
the library's pure functions. It never loads the raw data or opens the holdout itself.

The page is laid out as a portfolio tear sheet: the answer in one line, an overview, then one tab
per question. The registered result never changes with the controls; everything else follows
them. One strategy, the focus, is followed across the tabs. Only the open tab is computed, and
the settings live in the page's link, so a view can be shared.
"""

import charts
import pandas as pd
import streamlit as st
import tabs
from common import (
    AUTHOR,
    CUSTOM,
    HOLDOUT,
    NOTE,
    PERIODS,
    REPO,
    REPORT,
    TABS,
    VIEWS,
    WHOLE,
    Choice,
    bundle,
    data_folder,
    primary,
    primary_tests,
    short_names,
)

from portfolio_lab import dashboard as db
from portfolio_lab import study
from portfolio_lab.config import HOLDOUT_START
from portfolio_lab.report.palette import Theme

STYLE = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 2.75rem; padding-bottom: 3rem; }
.st-key-figures > div { flex: 1 1 8.5rem !important; min-width: 8.5rem !important; }
.st-key-figures [data-testid="stMetric"] { padding-left: 0.7rem; padding-right: 0.6rem; }
.st-key-figures [data-testid="stMetricValue"] { font-variant-numeric: proportional-nums; }
[data-testid="stTabs"] [role="tab"] p { font-weight: 500; }
</style>
"""


# --- the header --------------------------------------------------------------------------------


def header(b: db.Bundle) -> None:
    """The question, its answer and the way to the author, on every tab."""
    rows = primary_tests(b)
    rejected = int(rows["reject_primary"].astype(bool).sum())
    verdict = (
        "No registered test rejects"
        if rejected == 0
        else f"{rejected} of the {len(rows)} registered tests reject"
    )
    answer = "Not detectably." if rejected == 0 else "In part."
    st.title("Does optimizing a portfolio beat an equal split?")
    st.markdown(
        f"**{answer}** {verdict}: minimum variance and equal risk contribution (ERC) against 1/N, "
        f"after costs, over {int(rows['months'].iloc[0])} months that were set aside in advance."
    )
    st.markdown(f"By {AUTHOR} · [Two-page note]({NOTE}) · [Report]({REPORT}) · [Code]({REPO})")


# --- the page ----------------------------------------------------------------------------------


def controls(b: db.Bundle, folder: str, t: Theme) -> Choice:
    with st.sidebar:
        view = st.segmented_control(
            "Investor",
            list(VIEWS),
            format_func=VIEWS.__getitem__,
            default="USD",
            required=True,
            key="view",
            bind="query-params",
            help="USD: a US investor. CAD: a Canadian investor holding the same US assets, "
            "unhedged or with the currency hedged.",
        )
        charted = st.multiselect(
            f"Strategies, up to {db.MAX_CHARTED}",
            b.strategies,
            default=primary(b),
            format_func=db.display_name,
            max_selections=db.MAX_CHARTED,
            key="charted",
            bind="query-params",
        )
        others = [n for n in charted if n != study.BENCHMARK]
        focus = st.selectbox(
            "Focus",
            charted,
            index=charted.index(others[0]) if others else 0,
            format_func=db.display_name,
            key="focus",
            bind="query-params",
            disabled=not charted,
            help="The strategy that the key figures, the monthly returns, the VaR and the holdings "
            "follow.",
        )
        months = list(db.months(b, view))
        period = st.segmented_control(
            "Period",
            [HOLDOUT, *PERIODS, WHOLE, CUSTOM],
            default=HOLDOUT,
            required=True,
            key="period",
            bind="query-params",
            help="Holdout: January 2011 on, the months of the registered test. The years count "
            "back from the end of the data.",
        )
        first, last = months[0], months[-1]
        if period == HOLDOUT:
            first = max(pd.Period(HOLDOUT_START, "M"), months[0])
        elif period in PERIODS:
            first = max(last - 12 * PERIODS[period] + 1, months[0])
        elif period == CUSTOM:
            first, last = st.select_slider(
                "Months",
                options=months,
                value=(max(pd.Period(HOLDOUT_START, "M"), months[0]), last),
                format_func=lambda p: p.strftime("%b %Y"),
                key=f"months_{view}",
            )
        cost = float(
            st.slider(
                "Trading cost (bp a side)", 0, 50, int(db.COST_BPS), key="cost",
                bind="query-params",
            )
        )  # fmt: skip
        st.caption("The registered result stays fixed. Everything else follows these controls.")
    slots = db.slots(charted, st.session_state.get("slots", {}))
    st.session_state["slots"] = slots
    labels = short_names(charted)
    return Choice(
        folder=folder,
        view=str(view),
        charted=charted,
        focus=str(focus) if charted else "",
        start=first.start_time,
        end=last.end_time,
        cost=cost,
        labels=labels,
        colors={labels[n]: t.series[s] for n, s in slots.items()},
        theme=t,
    )


def main() -> None:
    st.set_page_config(
        page_title="portfolio-lab: does optimization beat 1/N?",
        page_icon=":material/donut_small:",
        layout="wide",
    )
    st.html(STYLE)
    folder = str(data_folder())
    try:
        b = bundle(folder)
    except (OSError, ValueError) as err:  # a missing or damaged bundle: say so, no traceback
        st.error(f"The dashboard's data could not be read: {err}")
        st.stop()
    c = controls(b, folder, charts.theme(getattr(st.context.theme, "type", None)))
    header(b)

    months = (c.end.year - c.start.year) * 12 + c.end.month - c.start.month + 1
    problem = None
    if not c.charted:
        problem = "Choose at least one strategy in the controls."
    elif months < db.MIN_MONTHS:
        problem = f"Choose at least {db.MIN_MONTHS} months: annual figures need a full year."
    pages = dict(zip(TABS, st.tabs(TABS, key="tab", bind="query-params"), strict=True))
    show = {
        "Overview": lambda: tabs.overview(b, c),
        "Performance": lambda: tabs.performance(b, c),
        "Risk": lambda: tabs.risk(c),
        "Holdings": lambda: tabs.holdings(b, c),
        "Factors": lambda: tabs.factors(c),
        "Stress": lambda: tabs.stress(b, c),
    }
    for name, page in pages.items():
        if not page.open:
            continue
        with page:
            if name == "About":
                tabs.about(b, c)
            elif problem:
                st.info(problem)
            else:
                if c.start < pd.Timestamp(HOLDOUT_START) and name not in ("Stress",):
                    st.caption(
                        "The months before January 2011 were used to design the study; the "
                        "registered test covers January 2011 to August 2026."
                    )
                show[name]()


main()
