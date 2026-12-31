"""The dashboard's Altair charts, in the palette of `portfolio_lab.report.palette`.

The dataviz skill's specs: 2 px lines with round joins, 8 px end dots with a 2 px surface ring,
solid hairline grids, a legend whenever two or more series are drawn, direct end labels only
where they do not collide, and a crosshair whose tooltip lists every series at that day. Text is
in ink tokens, never in a series color.
"""

import altair as alt
import numpy as np
import pandas as pd

from portfolio_lab import dashboard as db
from portfolio_lab.report.palette import THEMES, Theme
from portfolio_lab.report.tearsheet import YEAR

FONT = '"IBM Plex Sans", sans-serif'
HEIGHT = 300
MARKET_NAME = "US market"
LABEL_GAP = 16  # px between two end labels, about one line of 12 px text


def theme(mode: str | None) -> Theme:
    """The palette for Streamlit's current theme (light unless it says dark)."""
    return THEMES["dark" if mode == "dark" else "light"]


def lines(
    frame: pd.DataFrame,
    colors: dict[str, str],
    t: Theme,
    *,
    y_title: str,
    y_format: str,
    log: bool = False,
    x_format: str = "%Y",
    height: int = HEIGHT,
    ends: bool = True,
) -> alt.LayerChart:
    """One line per column of `frame` (its index the days), colored by `colors`; `x_format`
    labels the days (years by default, "%b %d" for a window of weeks). `ends` prints the last
    values, for lines that end apart: where they meet, a label would not say whose it is."""
    names = [str(c) for c in frame.columns]
    keys = {n: f"s{i}" for i, n in enumerate(names)}  # names hold dots, which Vega reads as paths
    wide = frame.set_axis([keys[n] for n in names], axis=1).rename_axis("day").reset_index()
    long = wide.melt("day", var_name="key", value_name="value")
    long["strategy"] = long["key"].map({k: n for n, k in keys.items()})

    color = alt.Color(
        "strategy:N",
        scale=alt.Scale(domain=names, range=[colors[n] for n in names]),
        legend=alt.Legend(title=None, orient="bottom", columns=3, symbolType="stroke"),
    )
    scale = alt.Scale(type="log", nice=False) if log else alt.Scale(zero=False)
    x = alt.X(
        "day:T", title=None, axis=alt.Axis(format=x_format, labelOverlap=True, labelSeparation=8)
    )
    y = alt.Y("value:Q", title=y_title, scale=scale, axis=alt.Axis(format=y_format, tickCount=6))
    hover = alt.selection_point(
        fields=["day"], nearest=True, on="pointermove", empty=False, clear="pointerout"
    )

    drawn = alt.Chart(long).mark_line(strokeWidth=2, strokeJoin="round", strokeCap="round")
    drawn = drawn.encode(x=x, y=y, color=color)
    tooltip = [alt.Tooltip("day:T", title="Day", format="%b %d, %Y")]
    tooltip += [alt.Tooltip(f"{keys[n]}:Q", title=n, format=y_format) for n in names]
    rule = (
        alt.Chart(wide)
        .mark_rule(color=t.secondary, strokeWidth=1)
        .encode(
            x="day:T", opacity=alt.condition(hover, alt.value(1), alt.value(0)), tooltip=tooltip
        )
        .add_params(hover)
    )
    dot = dict(filled=True, size=64, stroke=t.surface, strokeWidth=2, opacity=1)
    points = alt.Chart(long).mark_point(**dot).encode(x=x, y=y, color=color)
    points = points.transform_filter(hover)

    last = long.loc[long["day"] == long["day"].max()]
    dots = alt.Chart(last).mark_point(**dot).encode(x=x, y=y, color=color)
    labelled = last.loc[
        last["strategy"].isin(_clear_labels(last, long["value"], log, height))
    ].copy()
    labelled["text"] = [_format(v, y_format) for v in labelled["value"]]
    labels = alt.Chart(labelled).mark_text(align="left", dx=8, color=t.ink, fontSize=12)
    labels = labels.encode(x=x, y=y, text="text:N")

    layers = [drawn, rule, points, *([dots, labels] if ends else [])]
    return _finish(alt.layer(*layers).properties(height=height), t, right=64 if ends else 8)


def var_chart(path: pd.DataFrame, color: str, t: Theme, *, label: str) -> alt.LayerChart:
    """A strategy's daily returns (a muted 1 px line) above its rolling loss limit, -VaR (a 2 px
    line in the strategy's color), with each exception, a loss past the VaR, as an ink dot."""
    drawn = db.thin(pd.DataFrame({"r": path["return"], "v": -path["var"]}), "min")
    span = len(path) / len(drawn)  # 1 for days; about 5 when thinned to weeks, 21 to months
    first = "Daily return" if span == 1 else f"Worst day of each {'week' if span < 10 else 'month'}"
    names = {"r": first, "v": label}
    long = drawn.rename_axis("day").reset_index().melt("day", var_name="key", value_name="value")
    long["series"] = long["key"].map(names)
    domain = list(names.values())
    x = alt.X("day:T", title=None, axis=alt.Axis(format="%Y", labelOverlap=True, labelSeparation=8))
    y = alt.Y("value:Q", title="Daily return", axis=alt.Axis(format=".0%"))
    lines_ = (
        alt.Chart(long)
        .mark_line(strokeJoin="round", strokeCap="round")
        .encode(
            x=x,
            y=y,
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=domain, range=[t.muted, color]),
                legend=alt.Legend(title=None, orient="bottom", columns=3, symbolType="stroke"),
            ),
            strokeWidth=alt.StrokeWidth(
                "series:N", scale=alt.Scale(domain=domain, range=[1, 2]), legend=None
            ),
        )
    )
    hits = path.loc[path["exception"]].rename_axis("day").reset_index()
    dots = (
        alt.Chart(hits)
        .mark_point(filled=True, size=64, color=t.ink, stroke=t.surface, strokeWidth=2, opacity=1)
        .encode(
            x="day:T",
            y=alt.Y("return:Q"),
            tooltip=[
                alt.Tooltip("day:T", title="Exception", format="%b %d, %Y"),
                alt.Tooltip("return:Q", title="Return", format=".2%"),
                alt.Tooltip("var:Q", title="VaR", format=".2%"),
            ],
        )
    )
    return _finish(_layers(lines_, (dots, hits)).properties(height=HEIGHT), t, right=8)


def stack(frame: pd.DataFrame, colors: list[str], t: Theme) -> alt.LayerChart:
    """Target weights by trade date as stacked bands, each held until the next trade, in the
    columns' order (largest first; slots 1-7 pass the validator on adjacent pairs, which is all
    a stack shows), a 1 px surface gap between bands, and a tooltip with every band."""
    names = [str(c) for c in frame.columns]
    keys = {n: f"s{i}" for i, n in enumerate(names)}
    wide = frame.set_axis([keys[n] for n in names], axis=1).rename_axis("day").reset_index()
    long = wide.melt("day", var_name="key", value_name="value")
    long["industry"] = long["key"].map({k: n for n, k in keys.items()})
    long["order"] = long["key"].map({k: i for i, k in enumerate(keys.values())})
    x = alt.X("day:T", title=None, axis=alt.Axis(format="%Y", labelOverlap=True, labelSeparation=8))
    bands = (
        alt.Chart(long)
        .mark_area(interpolate="step-after", stroke=t.surface, strokeWidth=1)
        .encode(
            x=x,
            y=alt.Y(
                "value:Q",
                stack="zero",
                title="Weight",
                axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[0, 1], nice=False),
            ),
            color=alt.Color(
                "industry:N",
                scale=alt.Scale(domain=names, range=colors),
                legend=alt.Legend(title=None, orient="bottom", columns=2, symbolType="square"),
                sort=names,
            ),
            order=alt.Order("order:Q"),
        )
    )
    hover = alt.selection_point(
        fields=["day"], nearest=True, on="pointermove", empty=False, clear="pointerout"
    )
    tooltip = [alt.Tooltip("day:T", title="Traded", format="%b %d, %Y")]
    tooltip += [alt.Tooltip(f"{keys[n]}:Q", title=n, format=".1%") for n in names]
    rule = (
        alt.Chart(wide)
        .mark_rule(color=t.secondary, strokeWidth=1)
        .encode(
            x="day:T", opacity=alt.condition(hover, alt.value(1), alt.value(0)), tooltip=tooltip
        )
        .add_params(hover)
    )
    return _finish(alt.layer(bands, rule).properties(height=HEIGHT + 90), t, right=8)


def forest(rows: pd.DataFrame, t: Theme) -> alt.LayerChart:
    """The registered tests as a forest plot: each test's Sharpe ratio difference against 1/N
    (an ink dot) and its 95% interval (a line), against a zero line. One neutral series, so
    no legend; the labels name each test, and the tooltip gives its numbers."""
    data = rows[["label", "diff", "ci_low", "ci_high", "p", "holm_primary"]].reset_index(drop=True)
    y = alt.Y(
        "label:N",
        title=None,
        sort=None,
        axis=alt.Axis(labelLimit=0, ticks=False, domain=False, labelPadding=8),
    )
    axis = alt.Axis(  # signed ticks, and a plain 0 at the line every test is judged against
        title="Sharpe ratio difference against 1/N",
        labelExpr="datum.value == 0 ? '0' : format(datum.value, '+.1f')",
    )
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=t.axis, strokeWidth=1)
    zero = zero.encode(x=alt.X("x:Q", axis=axis))
    spans = alt.Chart(data).mark_rule(color=t.secondary, strokeWidth=2, strokeCap="round")
    spans = spans.encode(y=y, x=alt.X("ci_low:Q", axis=axis), x2="ci_high:Q")
    dots = (
        alt.Chart(data)
        .mark_point(filled=True, size=80, color=t.ink, stroke=t.surface, strokeWidth=2, opacity=1)
        .encode(
            y=y,
            x=alt.X("diff:Q", axis=axis),
            tooltip=[
                alt.Tooltip("label:N", title="Test"),
                alt.Tooltip("diff:Q", title="Difference", format="+.3f"),
                alt.Tooltip("ci_low:Q", title="95% CI low", format="+.3f"),
                alt.Tooltip("ci_high:Q", title="95% CI high", format="+.3f"),
                alt.Tooltip("holm_primary:Q", title="Holm p", format=".2f"),
            ],
        )
    )
    height = 36 * len(data) + 8
    return _finish(alt.layer(zero, spans, dots).properties(height=height), t)


def year_bars(table: pd.DataFrame, colors: dict[str, str], t: Theme) -> alt.LayerChart:
    """Calendar-year returns as grouped columns, one color per strategy, from a zero line."""
    names = [str(c) for c in table.columns]
    long = table.rename_axis("year").reset_index().melt("year", var_name="strategy")
    long["year"] = long["year"].astype(str)
    few = len(table) <= 20  # beyond that the columns are too thin to round or to space
    x = alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True, ticks=False))
    bars = (
        alt.Chart(long)
        .mark_bar(cornerRadiusEnd=3 if few else 0, stroke=t.surface, strokeWidth=1 if few else 0)
        .encode(
            x=x,
            xOffset=alt.XOffset("strategy:N", scale=alt.Scale(domain=names)),
            y=alt.Y("value:Q", title="Return in the year", axis=alt.Axis(format=".0%")),
            color=_named(names, colors, "square"),
            tooltip=[
                alt.Tooltip("year:O", title="Year"),
                alt.Tooltip("strategy:N", title="Strategy"),
                alt.Tooltip("value:Q", title="Return", format=".1%"),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color=t.axis).encode(y="y:Q")
    return _finish(alt.layer(bars, zero).properties(height=HEIGHT), t, right=8)


def heatmap(table: pd.DataFrame, t: Theme, limit: float = 0.08) -> alt.LayerChart:
    """Monthly returns by year, newest first: red for a loss, blue for a gain, a neutral at
    zero, full strength from `limit` on, and every value printed in its cell. The year's total
    sits apart, without a fill, since it is on another scale."""
    head = [pd.Timestamp(2000, m, 1).strftime("%b") for m in range(1, 13)]
    wide = table.set_axis([*head, YEAR], axis=1).rename_axis("year").reset_index()
    long = wide.melt("year", var_name="month").dropna()
    tenths = [round(100 * v, 1) + 0.0 for v in long["value"]]  # + 0.0: no "−0.0"
    long["text"] = [f"{v:.1f}".replace("-", "−") for v in tenths]
    strong = 0.8 * limit
    long["ink"] = ["#ffffff" if abs(v) > strong else t.ink for v in long["value"]]
    long.loc[long["month"] == YEAR, "ink"] = t.ink
    order = sorted(table.index, reverse=True)
    x = alt.X(
        "month:O", sort=[*head, YEAR], title=None,
        axis=alt.Axis(orient="top", labelAngle=0, ticks=False, domain=False),
    )  # fmt: skip
    y = alt.Y("year:O", sort=order, title=None, axis=alt.Axis(ticks=False, domain=False))
    tooltip = [
        alt.Tooltip("month:O", title="Month"),
        alt.Tooltip("year:O", title="Year"),
        alt.Tooltip("value:Q", title="Return", format=".2%"),
    ]
    low, zero, high = t.diverging
    scale = alt.Scale(
        domain=[-limit, 0, limit], range=[low, zero, high], clamp=True, interpolate="lab"
    )
    cells = (
        alt.Chart(long.loc[long["month"] != YEAR])
        .mark_rect(stroke=t.surface, strokeWidth=2, cornerRadius=3)
        .encode(x=x, y=y, color=alt.Color("value:Q", scale=scale, legend=None), tooltip=tooltip)
    )
    text = alt.Chart(long).mark_text(fontSize=11)
    text = text.encode(x=x, y=y, text="text:N", color=alt.Color("ink:N", scale=None))
    text = text.encode(tooltip=tooltip)
    chart = alt.layer(cells, text).resolve_scale(color="independent")
    return _finish(chart.properties(height=26 * len(table) + 20), t, right=4)


def risk_map(points: pd.DataFrame, colors: dict[str, str], t: Theme) -> alt.LayerChart:
    """Every strategy by volatility and return: the charted ones in their color with their
    name, the rest in one neutral. `points` has the columns name, vol, cagr and sharpe; a
    name in neither (the market) is an ink diamond."""
    axis = alt.Axis(format=".0%", tickCount=6)
    x = alt.X("vol:Q", title="Volatility", scale=alt.Scale(zero=False, padding=24), axis=axis)
    y = alt.Y("cagr:Q", title="Annual return", scale=alt.Scale(zero=False, padding=24), axis=axis)
    tooltip = [
        alt.Tooltip("name:N", title="Strategy"),
        alt.Tooltip("cagr:Q", title="Annual return", format=".1%"),
        alt.Tooltip("vol:Q", title="Volatility", format=".1%"),
        alt.Tooltip("sharpe:Q", title="Sharpe (daily)", format=".2f"),
    ]
    ring = dict(filled=True, stroke=t.surface, strokeWidth=2, opacity=1)

    def dots(rows: pd.DataFrame, **mark: object) -> alt.Chart:
        return alt.Chart(rows).mark_point(**{**ring, **mark}).encode(x=x, y=y, tooltip=tooltip)

    charted = points.loc[points["name"].isin(colors)]
    market = points.loc[points["name"] == MARKET_NAME]
    rest = points.loc[~points["name"].isin([*colors, MARKET_NAME])]
    names = [str(n) for n in charted["name"]]
    fill = alt.Color(
        "name:N", legend=None, scale=alt.Scale(domain=names, range=[colors[n] for n in names])
    )
    named = pd.concat([charted, market])
    labels = alt.Chart(named).mark_text(align="left", dx=10, color=t.ink, fontSize=12)
    chart = _layers(
        (dots(rest, size=70, color=t.muted), rest),
        (dots(market, size=130, color=t.ink, shape="diamond"), market),
        dots(charted, size=150).encode(color=fill),
        labels.encode(x=x, y=y, text="name:N"),
    )
    return _finish(chart.properties(height=HEIGHT + 60), t, right=70)


def histogram(bins: pd.DataFrame, marks: dict[str, float], t: Theme, color: str) -> alt.LayerChart:
    """Days by daily return, with a dashed line at each of `marks`, named at its top."""
    bars = (
        alt.Chart(bins)
        .mark_bar(color=color, stroke=t.surface, strokeWidth=1)
        .encode(
            x=alt.X(
                "low:Q",
                bin="binned",
                title="Daily return",
                axis=alt.Axis(format=".0%", tickCount=9),
            ),
            x2="high:Q",
            y=alt.Y("days:Q", title="Days"),
            tooltip=[
                alt.Tooltip("low:Q", title="From", format=".2%"),
                alt.Tooltip("high:Q", title="To", format=".2%"),
                alt.Tooltip("days:Q", title="Days"),
            ],
        )
    )
    rows = pd.DataFrame({"at": marks.values(), "text": marks.keys()})
    rules = alt.Chart(rows).mark_rule(color=t.secondary, strokeWidth=1.5, strokeDash=[6, 4])
    names = []  # the outer name to the left of its line, the others to the right
    for i, align in enumerate(["right"] + ["left"] * (len(rows) - 1)):
        row = rows.sort_values("at").iloc[[i]]
        text = alt.Chart(row).mark_text(
            align=align, dx=-6 if align == "right" else 6, color=t.ink, fontSize=12
        )
        names.append(text.encode(x="at:Q", y=alt.value(8), text="text:N"))
    chart = alt.layer(bars, rules.encode(x="at:Q"), *names)
    return _finish(chart.properties(height=HEIGHT), t, right=8)


def zones(counts: pd.Series, t: Theme, color: str) -> alt.LayerChart:
    """Exceptions over the last 250 days, against the counts where the Basel zone turns yellow
    (5) and red (10)."""
    frame = counts.rename("n").rename_axis("day").reset_index()
    x = alt.X("day:T", title=None, axis=alt.Axis(format="%Y", labelOverlap=True, labelSeparation=8))
    top = max(11, int(counts.max()) + 1)
    y = alt.Y(
        "n:Q", title="Exceptions in 250 days", scale=alt.Scale(domain=[0, top]),
        axis=alt.Axis(tickMinStep=1),
    )  # fmt: skip
    line = alt.Chart(frame).mark_line(interpolate="step-after", strokeWidth=2, color=color)
    line = line.encode(
        x=x, y=y, tooltip=[alt.Tooltip("day:T", title="Year to", format="%b %d, %Y"), "n:Q"]
    )
    limits = pd.DataFrame({"n": [5, 10], "text": ["Yellow from 5", "Red from 10"]})
    rules = alt.Chart(limits).mark_rule(color=t.secondary, strokeWidth=1.5, strokeDash=[6, 4])
    names = alt.Chart(limits).mark_text(
        align="left", baseline="bottom", dx=4, dy=-3, color=t.ink, fontSize=12
    )
    names = names.encode(x=alt.value(0), y="n:Q", text="text:N")
    return _finish(alt.layer(rules.encode(y=y), line, names).properties(height=HEIGHT), t, right=8)


def ranked(values: pd.Series, t: Theme, color: str) -> alt.LayerChart:
    """One bar per name, largest first, with its share at the tip."""
    rows = values.rename("value").rename_axis("name").reset_index()
    rows["text"] = [f"{v:.1%}" for v in rows["value"]]
    y = alt.Y("name:N", sort=None, title=None, axis=alt.Axis(ticks=False, labelLimit=0))
    x = alt.X("value:Q", title=None, axis=None)
    bars = alt.Chart(rows).mark_bar(color=color, cornerRadiusEnd=4, height={"band": 0.62})
    bars = bars.encode(x=x, y=y, tooltip=["name:N", alt.Tooltip("value:Q", format=".2%")])
    text = alt.Chart(rows).mark_text(align="left", dx=6, color=t.ink, fontSize=12)
    chart = alt.layer(bars, text.encode(x=x, y=y, text="text:N"))
    return _finish(chart.properties(height=26 * len(rows) + 10), t, right=48)


def exposures(rows: pd.DataFrame, colors: dict[str, str], t: Theme) -> alt.LayerChart:
    """Each factor beta with its 95% interval, the strategies side by side. `rows` has the
    columns factor, strategy, beta, low and high."""
    names = list(dict.fromkeys(rows["strategy"]))
    y = alt.Y("factor:N", sort=None, title=None, axis=alt.Axis(ticks=False, labelLimit=0))
    offset = alt.YOffset("strategy:N", scale=alt.Scale(domain=names))
    axis = alt.Axis(format=".1f", tickMinStep=0.1, tickCount=8)
    color = _named(names, colors, "circle")
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=t.muted)
    zero = zero.encode(x=alt.X("x:Q", axis=axis))
    spans = alt.Chart(rows).mark_rule(strokeWidth=2, strokeCap="round")
    spans = spans.encode(
        y=y, yOffset=offset, x=alt.X("low:Q", title="Beta", axis=axis), x2="high:Q", color=color
    )
    dots = alt.Chart(rows).mark_point(
        filled=True, size=80, stroke=t.surface, strokeWidth=2, opacity=1
    )
    dots = dots.encode(
        y=y, yOffset=offset, x=alt.X("beta:Q", title="Beta", axis=axis), color=color,
        tooltip=[
            alt.Tooltip("strategy:N", title="Strategy"),
            alt.Tooltip("factor:N", title="Factor"),
            alt.Tooltip("beta:Q", title="Beta", format=".2f"),
            alt.Tooltip("low:Q", title="95% from", format=".2f"),
            alt.Tooltip("high:Q", title="95% to", format=".2f"),
        ],
    )  # fmt: skip
    height = rows["factor"].nunique() * (16 * len(names) + 14)
    return _finish(alt.layer(zero, spans, dots).properties(height=height), t, right=8)


def scenario_bars(rows: pd.DataFrame, colors: dict[str, str], t: Theme) -> alt.LayerChart:
    """The return through each stress window, the strategies side by side, with the value at
    each tip. `rows` has the columns scenario, strategy and value."""
    names = list(dict.fromkeys(rows["strategy"]))
    data = rows.copy()
    data["text"] = [f"{v:.1%}".replace("-", "−") for v in data["value"]]
    y = alt.Y(
        "scenario:N", sort=None, title=None, axis=alt.Axis(ticks=False, domain=False, labelLimit=0)
    )
    offset = alt.YOffset("strategy:N", scale=alt.Scale(domain=names))
    pad = 0.3 * float(np.ptp([0.0, *data["value"]]))
    domain = [min(0.0, data["value"].min()) - pad, max(0.0, data["value"].max()) + pad]
    x = alt.X("value:Q", title=None, axis=None, scale=alt.Scale(domain=domain))
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4, stroke=t.surface, strokeWidth=2)
    bars = bars.encode(
        y=y, yOffset=offset, x=x, color=_named(names, colors, "square"),
        tooltip=["scenario:N", "strategy:N", alt.Tooltip("value:Q", format=".1%")],
    )  # fmt: skip
    ink = dict(color=t.ink, fontSize=12)
    loss = data["value"] < 0
    tips = dict(y=y, yOffset=offset, x=x, text="text:N")
    losses = alt.Chart(data[loss]).mark_text(align="right", dx=-6, **ink).encode(**tips)
    gains = alt.Chart(data[~loss]).mark_text(align="left", dx=6, **ink).encode(**tips)
    zero = alt.Chart(pd.DataFrame({"value": [0.0]})).mark_rule(color=t.axis).encode(x=x)
    height = data["scenario"].nunique() * (26 * len(names) + 18)
    chart = _layers(bars, zero, (losses, data[loss]), (gains, data[~loss]))
    return _finish(chart.properties(height=height), t, right=8)


def _layers(*parts: alt.Chart | tuple[alt.Chart, pd.DataFrame]) -> alt.LayerChart:
    """The parts drawn over each other, without any whose rows (given beside it) are none:
    Streamlit cannot draw a layer with no data, and would leave the whole chart blank."""
    kept = [p for p in parts if not isinstance(p, tuple) or len(p[1])]
    return alt.layer(*(p[0] if isinstance(p, tuple) else p for p in kept))


def _named(names: list[str], colors: dict[str, str], symbol: str) -> alt.Color:
    """A strategy's color, with the legend under the chart."""
    return alt.Color(
        "strategy:N",
        scale=alt.Scale(domain=names, range=[colors[n] for n in names]),
        legend=alt.Legend(title=None, orient="bottom", symbolType=symbol, symbolStrokeWidth=0),
    )


def _clear_labels(
    last: pd.DataFrame, plotted: pd.Series, log: bool, height: int = HEIGHT
) -> list[str]:
    """The series whose end labels sit at least LABEL_GAP apart (an approximate pixel scale
    from the range of every plotted value), keeping the highest first; the rest rely on the
    legend and the tooltip rather than labels nudged away from their lines."""

    def scaled(v: np.ndarray) -> np.ndarray:
        return np.log(v) if log else v

    every = scaled(plotted.to_numpy(float))
    span = float(every.max() - every.min()) or 1.0
    px = scaled(last["value"].to_numpy(float)) / span * height * 0.8  # about the plot height
    kept: list[str] = []
    placed: list[float] = []
    for i in np.argsort(-px):
        if all(abs(px[i] - p) >= LABEL_GAP for p in placed):
            kept.append(str(last["strategy"].iloc[i]))
            placed.append(float(px[i]))
    return kept


def _format(value: float, spec: str) -> str:
    """An end label in the axis's style (a true minus sign, as Vega draws one)."""
    if spec.startswith("$"):
        text = f"${value:,.2f}"
    elif spec.endswith("%"):
        text = f"{value:.1%}"
    else:
        text = f"{value:,.2f}"
    return text.replace("-", "−")


def _finish(chart: alt.LayerChart, t: Theme, right: int = 64) -> alt.LayerChart:
    """The shared chrome; `right` leaves room for end labels where a chart has them."""
    return (
        chart.configure(background=t.surface, font=FONT, padding={"right": right, "left": 4})
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=t.grid,
            gridWidth=1,
            domainColor=t.axis,
            tickColor=t.axis,
            labelColor=t.secondary,
            titleColor=t.secondary,
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight="normal",
        )
        .configure_legend(labelColor=t.ink, labelFontSize=12, labelLimit=0, symbolStrokeWidth=2)
    )
