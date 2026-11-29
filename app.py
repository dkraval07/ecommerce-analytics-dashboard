"""Streamlit dashboard for the e-commerce analytics project.

Wires the three pipeline modules together:

* ``src.data_cleaning`` - raw CSV -> cleaned ``sales_df`` / ``returns_df``
  (dedupe, mixed dates, Guest IDs, returns separation).
* ``src.analysis``      - KPIs, trends, return rates, channel/region/payment
  breakdowns and RFM segmentation.
* ``src.forecasting``   - backtested monthly net-revenue forecast.

Run from the repository root::

    streamlit run app.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import analysis, config, data_cleaning, forecasting

logger = logging.getLogger(__name__)
config.setup_logging()

st.set_page_config(page_title="E-commerce Analytics", page_icon="📊", layout="wide")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
METRIC_OPTIONS: dict[str, str] = {
    "Net revenue": "net_revenue",
    "Orders": "orders",
    "Active customers (excl. Guest)": "active_customers",
    "Average order value": "avg_order_value",
    "Units sold": "units",
}

SEGMENT_COLORS: dict[str, str] = {
    config.SEG_CHAMPIONS: "#2e7d32",
    config.SEG_LOYAL: "#66bb6a",
    config.SEG_POTENTIAL: "#29b6f6",
    config.SEG_NEW: "#7e57c2",
    config.SEG_NEEDS_ATTENTION: "#ffca28",
    config.SEG_AT_RISK: "#ffa726",
    config.SEG_CANT_LOSE: "#ef5350",
    config.SEG_ABOUT_TO_SLEEP: "#bdbdbd",
    config.SEG_HIBERNATING: "#78909c",
}

SEGMENT_ACTIONS: dict[str, str] = {
    config.SEG_CHAMPIONS: "Reward and recruit: early access, loyalty perks, referral asks.",
    config.SEG_LOYAL: "Upsell and cross-sell; invite into a loyalty programme.",
    config.SEG_POTENTIAL: "Build the repeat habit: bundles, replenishment reminders.",
    config.SEG_NEW: "Onboard well: welcome series and a second-purchase incentive.",
    config.SEG_NEEDS_ATTENTION: "Re-engage before they lapse: personalised offers on past categories.",
    config.SEG_AT_RISK: "Win-back campaign with a time-limited incentive; ask for feedback.",
    config.SEG_CANT_LOSE: "High-touch outreach: they were frequent buyers and have gone quiet.",
    config.SEG_ABOUT_TO_SLEEP: "Low-cost reactivation (email/SMS); avoid deep discounts.",
    config.SEG_HIBERNATING: "Cheap reactivation tests; suppress from paid media if no response.",
}

PCT_COLUMNS: frozenset[str] = frozenset(
    {
        "discount_rate",
        "order_return_rate",
        "unit_return_rate",
        "value_return_rate",
        "revenue_share",
        "customer_share",
        "new_customer_share",
        "active_customer_share",
        "mom_growth",
        "yoy_growth",
        "roi",
        "mape",
    }
)
COUNT_COLUMNS: frozenset[str] = frozenset(
    {
        "sales_orders",
        "return_orders",
        "units_sold",
        "units_returned",
        "named_customers",
        "customers",
        "frequency",
        "recency_days",
        "orders",
        "units",
        "active_customers",
        "new_customers",
        "returning_customers",
        "n_origins",
        "r_score",
        "f_score",
        "m_score",
    }
)
DECIMAL_COLUMNS: frozenset[str] = frozenset(
    {
        "relative_mae",
        "roas",
        "cac",
        "avg_order_value",
        "revenue_per_named_customer",
        "avg_frequency",
        "avg_monetary",
        "avg_recency_days",
    }
)

NOTE_WARNING_KEYWORDS: tuple[str, ...] = ("structural break", "disagree", "systematically")


# --------------------------------------------------------------------------- #
# Data models
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Filters:
    """Sidebar filter selections (hashable, so usable as a cache key)."""

    start: date
    end: date
    regions: tuple[str, ...]
    categories: tuple[str, ...]
    channels: tuple[str, ...]


@dataclass(frozen=True)
class FilteredView:
    """Everything the dashboard needs for one filter selection."""

    sales: pd.DataFrame
    returns: pd.DataFrame
    kpis: dict[str, Any]
    prev_kpis: dict[str, Any] | None
    trend: pd.DataFrame
    activity: pd.DataFrame
    category_returns: pd.DataFrame
    product_returns: pd.DataFrame
    regional: pd.DataFrame
    payment: pd.DataFrame
    rfm: pd.DataFrame | None
    rfm_summary: pd.DataFrame | None


# --------------------------------------------------------------------------- #
# Data loading & filtering
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading and cleaning data…")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load the dataset, running the project's cleaning pipeline when raw data exists.

    Returns:
        Tuple ``(sales_df, returns_df, source_description)``.

    Raises:
        FileNotFoundError: If neither the raw CSV nor the cleaned CSVs exist.
    """
    if config.RAW_ORDERS_PATH.exists():
        raw = data_cleaning.load_raw_data()
        sales, returns = data_cleaning.clean_orders(raw)
        return sales, returns, "raw CSV cleaned in memory by src.data_cleaning"
    sales, returns = analysis.load_clean_data()
    return sales, returns, "pre-cleaned CSVs from data/processed"


def apply_filters(df: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Filter a sales/returns dataframe by date range, region, category and channel.

    Args:
        df: Cleaned sales or returns rows.
        f: Active filter selections.

    Returns:
        The filtered rows.
    """
    dates = df[config.COL_ORDER_DATE]
    mask = (
        (dates >= pd.Timestamp(f.start))
        & (dates < pd.Timestamp(f.end) + pd.Timedelta(days=1))
        & df[config.COL_REGION].isin(f.regions)
        & df[config.COL_CATEGORY].isin(f.categories)
        & df[config.COL_CHANNEL].isin(f.channels)
    )
    return df.loc[mask]


def previous_window(f: Filters, data_start: date) -> tuple[date, date] | None:
    """Return the equal-length period immediately before the selected range.

    Args:
        f: Active filter selections.
        data_start: First date present in the data.

    Returns:
        ``(start, end)`` of the previous period, or None if it would start
        before the data does.
    """
    length = (f.end - f.start).days + 1
    prev_end = f.start - timedelta(days=1)
    prev_start = prev_end - timedelta(days=length - 1)
    return (prev_start, prev_end) if prev_start >= data_start else None


@st.cache_data(show_spinner="Computing analytics…", max_entries=20)
def build_view(f: Filters) -> FilteredView | None:
    """Run every analysis for one filter selection.

    Args:
        f: Active filter selections.

    Returns:
        A :class:`FilteredView`, or None if no sales match the filters.
    """
    sales_all, returns_all, _ = load_data()
    sales, returns = apply_filters(sales_all, f), apply_filters(returns_all, f)
    if sales.empty:
        return None

    prev_kpis = None
    window = previous_window(f, sales_all[config.COL_ORDER_DATE].min().date())
    if window:
        prev_f = Filters(window[0], window[1], f.regions, f.categories, f.channels)
        prev_sales, prev_returns = apply_filters(sales_all, prev_f), apply_filters(returns_all, prev_f)
        if not prev_sales.empty:
            prev_kpis = analysis.compute_kpis(prev_sales, prev_returns)

    has_named = bool((sales[config.COL_CUSTOMER_ID] != config.GUEST_ID).any())
    rfm: pd.DataFrame | None = None
    rfm_summary: pd.DataFrame | None = None
    if has_named:
        snapshot = pd.Timestamp(f.end) + pd.Timedelta(days=1)
        rfm, rfm_summary = analysis.rfm_segmentation(sales, snapshot_date=snapshot)

    return FilteredView(
        sales=sales,
        returns=returns,
        kpis=analysis.compute_kpis(sales, returns),
        prev_kpis=prev_kpis,
        trend=analysis.monthly_revenue_trend(sales, returns),
        activity=analysis.monthly_customer_activity(sales) if has_named else pd.DataFrame(),
        category_returns=analysis.category_return_rates(sales, returns),
        product_returns=analysis.product_return_rates(sales, returns),
        regional=analysis.regional_breakdown(sales, returns),
        payment=analysis.payment_breakdown(sales, returns),
        rfm=rfm,
        rfm_summary=rfm_summary,
    )


@st.cache_data(show_spinner="Backtesting forecast models…", max_entries=20)
def build_forecast(
    regions: tuple[str, ...],
    categories: tuple[str, ...],
    channels: tuple[str, ...],
    horizon: int,
) -> tuple[forecasting.ForecastResult | None, str | None]:
    """Forecast net revenue for the selected segment over the full date history.

    The segment's monthly series is aligned to the full dataset's month range
    (zeros where the segment had no orders) so the forecast always starts right
    after the last complete month of the whole dataset.

    Args:
        regions: Selected regions.
        categories: Selected categories.
        channels: Selected acquisition channels.
        horizon: Months to forecast.

    Returns:
        Tuple ``(result, error_message)``; exactly one is None.
    """
    sales_all, _, _ = load_data()
    first, last = sales_all[config.COL_ORDER_DATE].min().date(), sales_all[config.COL_ORDER_DATE].max().date()
    segment = apply_filters(sales_all, Filters(first, last, regions, categories, channels))
    if segment.empty:
        return None, "No sales match the current region / category / channel filters."

    full_history = forecasting.build_monthly_series(sales_all)  # drops a partial final month
    monthly = (
        segment.set_index(config.COL_ORDER_DATE)[config.COL_NET_REVENUE]
        .resample("MS")
        .sum()
        .reindex(full_history.index, fill_value=0.0)
        .astype(float)
    )
    monthly.name = config.COL_NET_REVENUE
    dropped_partial = not forecasting.is_last_month_complete(sales_all)
    try:
        result = forecasting.forecast_series(monthly, horizon=horizon, dropped_partial=dropped_partial)
    except ValueError as exc:
        return None, str(exc)
    return result, None


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def fmt_num(x: float, decimals: int = 0) -> str:
    """Format a number with thousands separators ('n/a' for NaN)."""
    return "n/a" if x is None or pd.isna(x) else f"{x:,.{decimals}f}"


def fmt_pct(x: float, decimals: int = 1) -> str:
    """Format a fraction as a percentage ('n/a' for NaN)."""
    return "n/a" if x is None or pd.isna(x) else f"{x:.{decimals}%}"


def pct_change_label(current: float, previous: float | None) -> str | None:
    """Return a signed percentage-change label, or None if it is undefined."""
    if previous is None or pd.isna(previous) or previous == 0:
        return None
    return f"{current / previous - 1:+.1%}"


def show_table(df: pd.DataFrame, key: str | None = None) -> None:
    """Render a dataframe with readable labels and number formats.

    Rate columns (fractions) are shown as percentages, counts as integers,
    named decimal columns with two decimals and other floats rounded.

    Args:
        df: Dataframe to display.
        key: Optional Streamlit element key.
    """
    out = df.copy()
    cfg: dict[str, Any] = {}
    for col in out.columns:
        label = col.replace("_", " ").title()
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            cfg[col] = st.column_config.DateColumn(label, format="YYYY-MM-DD")
        elif col in PCT_COLUMNS:
            out[col] = out[col] * 100
            cfg[col] = st.column_config.NumberColumn(label, format="%.1f%%")
        elif col in COUNT_COLUMNS:
            cfg[col] = st.column_config.NumberColumn(label, format="%d")
        elif col in DECIMAL_COLUMNS:
            cfg[col] = st.column_config.NumberColumn(label, format="%.2f")
        elif pd.api.types.is_float_dtype(out[col]):
            cfg[col] = st.column_config.NumberColumn(label, format="%.0f")
        else:
            cfg[col] = st.column_config.Column(label)
    st.dataframe(out, column_config=cfg, hide_index=True, key=key)


def style_fig(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply the shared layout to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left"),
        height=height,
        margin=dict(l=10, r=10, t=70, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def _reset_filters(first: date, last: date, regions: list[str], categories: list[str], channels: list[str]) -> None:
    """Callback: restore every sidebar filter to its default."""
    st.session_state["f_dates"] = (first, last)
    st.session_state["f_regions"] = regions
    st.session_state["f_categories"] = categories
    st.session_state["f_channels"] = channels


def render_sidebar(sales: pd.DataFrame, returns: pd.DataFrame, source: str) -> Filters:
    """Render the sidebar and return the active filters.

    Stops the script with a message if the selection is incomplete.

    Args:
        sales: Full cleaned sales data (provides filter options).
        returns: Full cleaned returns data (for the optional CSV export).
        source: Description of where the data came from.

    Returns:
        The active :class:`Filters`.
    """
    first, last = sales[config.COL_ORDER_DATE].min().date(), sales[config.COL_ORDER_DATE].max().date()
    all_regions = sorted(sales[config.COL_REGION].dropna().unique())
    all_categories = sorted(sales[config.COL_CATEGORY].dropna().unique())
    all_channels = sorted(sales[config.COL_CHANNEL].dropna().unique())

    st.sidebar.header("Filters")
    picked = st.sidebar.date_input(
        "Date range", value=(first, last), min_value=first, max_value=last, key="f_dates"
    )
    regions = st.sidebar.multiselect("Region", all_regions, default=all_regions, key="f_regions")
    categories = st.sidebar.multiselect("Category", all_categories, default=all_categories, key="f_categories")
    channels = st.sidebar.multiselect("Acquisition channel", all_channels, default=all_channels, key="f_channels")
    st.sidebar.button(
        "Reset filters",
        on_click=_reset_filters,
        args=(first, last, all_regions, all_categories, all_channels),
    )

    st.sidebar.divider()
    st.sidebar.caption(f"Data source: {source}")
    st.sidebar.caption(f"{len(sales):,} sales rows · {len(returns):,} return rows")
    if st.sidebar.button("Reload data"):
        st.cache_data.clear()
        st.rerun()
    if st.sidebar.button("Save cleaned CSVs to data/processed"):
        data_cleaning.save_outputs(sales, returns)
        st.sidebar.success("Saved sales_clean.csv and returns_clean.csv")

    if not (isinstance(picked, (tuple, list)) and len(picked) == 2):
        st.info("Select both a start and an end date in the sidebar.")
        st.stop()
    if not (regions and categories and channels):
        st.warning("Select at least one value for Region, Category and Acquisition channel.")
        st.stop()
    return Filters(picked[0], picked[1], tuple(regions), tuple(categories), tuple(channels))


# --------------------------------------------------------------------------- #
# KPI cards
# --------------------------------------------------------------------------- #
def render_kpis(view: FilteredView) -> None:
    """Render the four headline KPI cards with period-over-period deltas."""
    k, p = view.kpis, view.prev_kpis
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Net Revenue",
        fmt_num(k["net_sales_revenue"]),
        delta=pct_change_label(k["net_sales_revenue"], p["net_sales_revenue"] if p else None),
        help=(
            "Revenue from sales (quantity > 0) after discounts, before refunds. "
            f"Refunded value: {fmt_num(k['refund_value'])}; net after returns: "
            f"{fmt_num(k['net_revenue_after_returns'])}."
        ),
    )
    c2.metric(
        "Total Orders",
        fmt_num(k["sales_orders"]),
        delta=pct_change_label(k["sales_orders"], p["sales_orders"] if p else None),
        help="Distinct sales orders (returns excluded).",
    )
    c3.metric(
        "Average Order Value",
        fmt_num(k["avg_order_value"], 2),
        delta=pct_change_label(k["avg_order_value"], p["avg_order_value"] if p else None),
        help="Net sales revenue divided by sales orders.",
    )
    rr_delta = None
    if p and not pd.isna(p["order_return_rate"]):
        rr_delta = f"{(k['order_return_rate'] - p['order_return_rate']) * 100:+.2f} pp"
    c4.metric(
        "Return Rate",
        fmt_pct(k["order_return_rate"], 2),
        delta=rr_delta,
        delta_color="inverse",
        help=(
            "Return rows ÷ sales rows. By units: "
            f"{fmt_pct(k['unit_return_rate'], 2)}; by value: {fmt_pct(k['value_return_rate'], 2)}."
        ),
    )
    context = (
        "Deltas compare with the previous period of equal length."
        if p
        else "No earlier period of equal length in the data, so no deltas are shown."
    )
    st.caption(
        f"{context} Discount rate {fmt_pct(k['discount_rate'])} · "
        f"Guest orders {fmt_num(k['guest_orders'])} ({fmt_pct(k['guest_revenue_share'])} of revenue) · "
        f"Active customers (last {k['active_customers_window_days']} days): "
        f"{fmt_num(k['active_customers'])} of {fmt_num(k['named_customers'])} "
        f"({fmt_pct(k['active_customer_share'])})."
    )


# --------------------------------------------------------------------------- #
# Tab 1: Revenue & Trends
# --------------------------------------------------------------------------- #
def fig_metric_trend(trend: pd.DataFrame, column: str, label: str, overlay_prior_year: bool) -> go.Figure:
    """Monthly bars for one metric with a 3-month average and optional prior-year line."""
    y = trend[column]
    fig = go.Figure()
    fig.add_bar(x=trend.index, y=y, name=label, marker_color="#4C78A8")
    fig.add_scatter(
        x=trend.index, y=y.rolling(3).mean(), name="3-month average", mode="lines", line=dict(color="#F58518", width=3)
    )
    if overlay_prior_year:
        fig.add_scatter(
            x=trend.index, y=y.shift(12), name="Same month last year", mode="lines", line=dict(color="#888", dash="dash")
        )
    fig.update_layout(hovermode="x unified")
    return style_fig(fig, f"Monthly {label.lower()}")


def fig_growth(trend: pd.DataFrame) -> go.Figure:
    """Month-over-month growth bars with a year-over-year line (percent)."""
    mom = trend["mom_growth"] * 100
    fig = go.Figure()
    fig.add_bar(
        x=trend.index,
        y=mom,
        name="Month-over-month",
        marker_color=np.where(mom.fillna(0) >= 0, "#2e7d32", "#c62828"),
    )
    fig.add_scatter(x=trend.index, y=trend["yoy_growth"] * 100, name="Year-over-year", mode="lines", line=dict(color="#555"))
    fig.update_yaxes(ticksuffix="%")
    fig.update_layout(hovermode="x unified")
    return style_fig(fig, "Net revenue growth", height=340)


def fig_customer_activity(activity: pd.DataFrame) -> go.Figure:
    """Stacked bars of returning vs new active customers per month."""
    fig = go.Figure()
    fig.add_bar(x=activity.index, y=activity["returning_customers"], name="Returning", marker_color="#4C78A8")
    fig.add_bar(x=activity.index, y=activity["new_customers"], name="New", marker_color="#F58518")
    fig.update_layout(barmode="stack", hovermode="x unified")
    return style_fig(fig, "Active customers: new vs returning (excl. Guest)", height=340)


def fig_revenue_and_return_rate(df: pd.DataFrame, x_col: str, title: str) -> go.Figure:
    """Revenue-after-returns bars with the value return rate on a secondary axis."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=df[x_col], y=df["net_revenue_after_returns"], name="Net revenue after returns", marker_color="#4C78A8")
    fig.add_scatter(
        x=df[x_col],
        y=df["value_return_rate"] * 100,
        name="Return rate (by value)",
        mode="lines+markers",
        line=dict(color="#c62828"),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Net revenue", secondary_y=False)
    fig.update_yaxes(title_text="Return rate", ticksuffix="%", rangemode="tozero", secondary_y=True)
    return style_fig(fig, title, height=340)


def render_trends_tab(view: FilteredView) -> None:
    """Render the Revenue & Trends tab."""
    trend = view.trend
    c1, c2 = st.columns([3, 1])
    label = c1.selectbox("Metric", list(METRIC_OPTIONS), key="trend_metric")
    overlay = c2.checkbox("Overlay previous year", key="trend_overlay", help="Needs 13+ months in the selected range.")
    column = METRIC_OPTIONS[label]
    st.plotly_chart(fig_metric_trend(trend, column, label, overlay), key="chart_metric_trend")

    if len(trend) >= 2:
        latest, peak = trend["net_revenue"].iloc[-1], trend["net_revenue"].max()
        peak_month = trend["net_revenue"].idxmax()
        st.caption(
            f"Latest month ({trend.index[-1]:%b %Y}) net revenue is {fmt_num(latest)}, "
            f"{pct_change_label(latest, peak) or 'n/a'} vs the peak month ({peak_month:%b %Y}, {fmt_num(peak)}). "
            "Months at the edge of a custom date range may be partial."
        )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(fig_growth(trend), key="chart_growth")
    with right:
        if view.activity.empty:
            st.info("No identified (non-Guest) customers in this selection.")
        else:
            st.plotly_chart(fig_customer_activity(view.activity), key="chart_activity")
            new_share = view.activity["new_customer_share"].iloc[-1]
            st.caption(
                f"New customers were {fmt_pct(new_share)} of active customers in the latest month "
                f"({int(view.activity['new_customers'].iloc[-1])} new). A falling active-customer count "
                "with few new customers points to an acquisition problem, not a pricing problem."
            )

    st.subheader("Acquisition channels")
    channels = sorted(view.sales[config.COL_CHANNEL].unique())
    with st.expander("Channel ROI inputs (optional)"):
        st.caption(
            "The dataset has no marketing spend. Enter total spend per channel for the selected period to compute "
            "ROAS, ROI and CAC (revenue-based; no cost of goods). A value of 0 means 'not provided'."
        )
        cols = st.columns(min(len(channels), 5))
        spend = {
            ch: cols[i % len(cols)].number_input(
                ch,
                min_value=0.0,
                value=float((config.CHANNEL_SPEND or {}).get(ch, 0.0)),
                step=1000.0,
                key=f"spend_{ch}",
            )
            for i, ch in enumerate(channels)
        }
    spend_cfg = {ch: v for ch, v in spend.items() if v > 0} or None
    channel_df = analysis.channel_performance(view.sales, view.returns, spend_cfg)

    cl, cr = st.columns(2)
    with cl:
        st.plotly_chart(
            fig_revenue_and_return_rate(channel_df, config.COL_CHANNEL, "Revenue and return rate by channel"),
            key="chart_channel",
        )
    with cr:
        fig = px.bar(
            channel_df.sort_values("revenue_per_named_customer", ascending=False),
            x=config.COL_CHANNEL,
            y="revenue_per_named_customer",
            text_auto=".0f",
            color_discrete_sequence=["#72B7B2"],
        )
        fig.update_yaxes(title_text="Revenue per identified customer")
        fig.update_xaxes(title_text=None)
        st.plotly_chart(style_fig(fig, "Customer value by channel", height=340), key="chart_channel_value")
    show_table(channel_df, key="table_channel")
    if spend_cfg is None:
        st.caption("Spend, ROAS, ROI and CAC are blank until channel spend is entered above.")

    st.subheader("Regions and payment methods")
    rl, rr = st.columns(2)
    with rl:
        st.plotly_chart(
            fig_revenue_and_return_rate(view.regional, config.COL_REGION, "Revenue and return rate by region"),
            key="chart_region",
        )
        with st.expander("Region table"):
            show_table(view.regional, key="table_region")
    with rr:
        st.plotly_chart(
            fig_revenue_and_return_rate(view.payment, config.COL_PAYMENT_METHOD, "Revenue and return rate by payment method"),
            key="chart_payment",
        )
        with st.expander("Payment method table"):
            show_table(view.payment, key="table_payment")


# --------------------------------------------------------------------------- #
# Tab 2: Product & Return Analysis
# --------------------------------------------------------------------------- #
def fig_return_rate_bar(df: pd.DataFrame, label_col: str, title: str, overall: float, height: int = 380) -> go.Figure:
    """Horizontal bars of order return rate (percent) with an overall reference line."""
    data = df.assign(rate_pct=df["order_return_rate"] * 100).sort_values("rate_pct")
    fig = px.bar(
        data,
        x="rate_pct",
        y=label_col,
        orientation="h",
        text_auto=".1f",
        hover_data={"return_orders": True, "sales_orders": True, "refund_value": ":,.0f", "rate_pct": False},
        color_discrete_sequence=["#E45756"],
    )
    fig.add_vline(x=overall * 100, line_dash="dash", line_color="#555", annotation_text="Overall", annotation_position="top")
    fig.update_xaxes(title_text="Return rate (% of sales order lines)", ticksuffix="%")
    fig.update_yaxes(title_text=None)
    return style_fig(fig, title, height=height)


def fig_product_bubble(df: pd.DataFrame) -> go.Figure:
    """Products by revenue vs return rate, sized by units sold."""
    data = df.assign(rate_pct=df["order_return_rate"] * 100)
    fig = px.scatter(
        data,
        x="net_sales_revenue",
        y="rate_pct",
        size="units_sold",
        color=config.COL_CATEGORY,
        hover_name=config.COL_PRODUCT_NAME,
        hover_data={"return_orders": True, "sales_orders": True, "rate_pct": ":.2f", "units_sold": False},
        size_max=40,
    )
    fig.update_xaxes(title_text="Net sales revenue")
    fig.update_yaxes(title_text="Return rate", ticksuffix="%", rangemode="tozero")
    return style_fig(fig, "Products: revenue vs return rate (bubble = units sold)")


def fig_return_trend(trend: pd.DataFrame) -> go.Figure:
    """Monthly refund value (bars) and value return rate (line)."""
    rate = (trend["refund_value"] / trend["net_revenue"].replace(0, np.nan)) * 100
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=trend.index, y=trend["refund_value"], name="Refund value", marker_color="#E45756")
    fig.add_scatter(x=trend.index, y=rate, name="Return rate (by value)", mode="lines+markers", line=dict(color="#333"), secondary_y=True)
    fig.update_yaxes(title_text="Refund value", secondary_y=False)
    fig.update_yaxes(title_text="Return rate", ticksuffix="%", rangemode="tozero", secondary_y=True)
    fig.update_layout(hovermode="x unified")
    return style_fig(fig, "Monthly refunds and return rate", height=340)


def render_returns_tab(view: FilteredView) -> None:
    """Render the Product & Return Analysis tab."""
    n_returns = len(view.returns)
    if n_returns == 0:
        st.info("There are no returns in the current selection.")
        return
    if n_returns < 30:
        st.warning(f"Only {n_returns} return rows in this selection, so rates below are very noisy.")

    overall = view.kpis["order_return_rate"]
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            fig_return_rate_bar(view.category_returns, config.COL_CATEGORY, "Return rate by category", overall, 340),
            key="chart_cat_returns",
        )
    with right:
        st.plotly_chart(fig_product_bubble(view.product_returns), key="chart_product_bubble")

    st.plotly_chart(
        fig_return_rate_bar(
            view.product_returns, config.COL_PRODUCT_NAME, "Return rate by product", overall, height=max(360, 34 * len(view.product_returns))
        ),
        key="chart_product_returns",
    )
    if "refund_value" in view.trend:
        st.plotly_chart(fig_return_trend(view.trend), key="chart_return_trend")

    worst = view.product_returns.iloc[0]
    st.caption(
        f"Highest return rate: {worst[config.COL_PRODUCT_NAME]} at {fmt_pct(worst['order_return_rate'])} "
        f"({int(worst['return_orders'])} returns on {int(worst['sales_orders'])} sales) vs {fmt_pct(overall)} overall. "
        "With few returns per product, small gaps between rates are often noise; check the counts before acting."
    )
    st.subheader("Product return table")
    show_table(view.product_returns, key="table_product_returns")
    with st.expander("Category table"):
        show_table(view.category_returns, key="table_category_returns")


# --------------------------------------------------------------------------- #
# Tab 3: Customer RFM Segments
# --------------------------------------------------------------------------- #
def fig_segment_shares(summary: pd.DataFrame) -> go.Figure:
    """Grouped bars comparing each segment's share of customers and of revenue."""
    fig = go.Figure()
    fig.add_bar(x=summary[config.COL_SEGMENT], y=summary["customer_share"] * 100, name="% of customers", marker_color="#4C78A8")
    fig.add_bar(x=summary[config.COL_SEGMENT], y=summary["revenue_share"] * 100, name="% of revenue", marker_color="#F58518")
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%")
    return style_fig(fig, "Share of customers vs share of revenue")


def fig_segment_treemap(summary: pd.DataFrame) -> go.Figure:
    """Treemap of customer counts per segment."""
    fig = px.treemap(
        summary,
        path=[config.COL_SEGMENT],
        values="customers",
        color=config.COL_SEGMENT,
        color_discrete_map=SEGMENT_COLORS,
        custom_data=["revenue_share", "avg_recency_days"],
    )
    fig.update_traces(
        texttemplate="%{label}<br>%{value:,} customers",
        hovertemplate="%{label}<br>%{value:,} customers<br>%{customdata[0]:.1%} of revenue<br>"
        "avg recency %{customdata[1]:.0f} days<extra></extra>",
    )
    return style_fig(fig, "Customers by segment")


def fig_rfm_scatter(rfm: pd.DataFrame) -> go.Figure:
    """Customers by recency vs total spend, coloured by segment."""
    fig = px.scatter(
        rfm,
        x=config.COL_RECENCY,
        y=config.COL_MONETARY,
        color=config.COL_SEGMENT,
        color_discrete_map=SEGMENT_COLORS,
        hover_data={config.COL_CUSTOMER_ID: True, config.COL_FREQUENCY: True, config.COL_RFM_SCORE: True},
        opacity=0.7,
        category_orders={config.COL_SEGMENT: config.RFM_SEGMENT_ORDER},
    )
    fig.update_xaxes(title_text="Recency (days since last order)")
    fig.update_yaxes(title_text="Total net revenue")
    return style_fig(fig, "Customers: recency vs spend", height=440)


def render_rfm_tab(view: FilteredView) -> None:
    """Render the Customer RFM Segments tab."""
    if view.rfm is None or view.rfm_summary is None:
        st.info("No identified (non-Guest) customers in this selection, so RFM cannot be computed.")
        return
    rfm, summary = view.rfm, view.rfm_summary
    guest_rows = int((view.sales[config.COL_CUSTOMER_ID] == config.GUEST_ID).sum())
    st.caption(
        f"{len(rfm):,} identified customers segmented. {guest_rows:,} Guest order rows are excluded. "
        "Scores are relative (quintiles), not absolute thresholds."
    )
    champs = summary.loc[summary[config.COL_SEGMENT] == config.SEG_CHAMPIONS]
    if not champs.empty:
        row = champs.iloc[0]
        st.info(
            f"Champions are {fmt_pct(row['customer_share'])} of customers and {fmt_pct(row['revenue_share'])} of revenue, "
            f"but their average recency is {row['avg_recency_days']:.0f} days. Because scoring is relative, a high "
            "recency score here can still mean a customer has been inactive for months."
        )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(fig_segment_shares(summary), key="chart_rfm_shares")
    with right:
        st.plotly_chart(fig_segment_treemap(summary), key="chart_rfm_treemap")
    st.plotly_chart(fig_rfm_scatter(rfm), key="chart_rfm_scatter")

    st.subheader("Segment summary")
    show_table(summary, key="table_rfm_summary")
    with st.expander("Recommended actions by segment"):
        playbook = pd.DataFrame({"segment": list(SEGMENT_ACTIONS), "recommended action": list(SEGMENT_ACTIONS.values())})
        st.dataframe(playbook, hide_index=True)

    st.subheader("Customer explorer")
    chosen = st.multiselect("Segments", config.RFM_SEGMENT_ORDER, default=config.RFM_SEGMENT_ORDER, key="rfm_segments")
    subset = rfm[rfm[config.COL_SEGMENT].isin(chosen)].sort_values(config.COL_MONETARY, ascending=False)
    cols = [
        config.COL_CUSTOMER_ID,
        config.COL_SEGMENT,
        config.COL_RFM_SCORE,
        config.COL_RECENCY,
        config.COL_FREQUENCY,
        config.COL_MONETARY,
        config.COL_LAST_ORDER,
    ]
    show_table(subset[cols], key="table_rfm_customers")
    st.download_button(
        "Download customer segments (CSV)",
        data=subset[cols].to_csv(index=False).encode("utf-8"),
        file_name="rfm_segments.csv",
        mime="text/csv",
    )


# --------------------------------------------------------------------------- #
# Tab 4: Revenue Forecast
# --------------------------------------------------------------------------- #
def fig_forecast(result: forecasting.ForecastResult, show_candidates: bool, history_months: int = 24) -> go.Figure:
    """Actuals, forecast, prediction interval and (optionally) every candidate model."""
    hist = result.history.iloc[-history_months:]
    fc = result.forecast
    last_x, last_y = hist.index[-1], float(hist.iloc[-1])
    x_fc = [last_x, *fc["month"]]
    level = int(round(config.FORECAST_INTERVAL_LEVEL * 100))

    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist.values, name="Actual", mode="lines+markers", line=dict(color="#4C78A8"))
    fig.add_scatter(
        x=x_fc, y=[last_y, *fc["upper"]], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"
    )
    fig.add_scatter(
        x=x_fc,
        y=[last_y, *fc["lower"]],
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(245,133,24,0.2)",
        name=f"{level}% interval",
        hoverinfo="skip",
    )
    if show_candidates:
        for name in result.candidates.columns:
            if name == result.model_name:
                continue
            fig.add_scatter(
                x=x_fc,
                y=[last_y, *result.candidates[name]],
                name=name,
                mode="lines",
                line=dict(width=1.5, dash="dot"),
            )
    fig.add_scatter(
        x=x_fc,
        y=[last_y, *fc["forecast"]],
        name=f"Forecast ({result.model_name})",
        mode="lines+markers",
        line=dict(color="#F58518", width=3, dash="dash"),
    )
    fig.update_yaxes(title_text="Net revenue", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    return style_fig(fig, "Monthly net revenue: actual and forecast", height=440)


def render_forecast_tab(filters: Filters) -> None:
    """Render the Revenue Forecast tab."""
    st.caption(
        "The forecast uses the Region / Category / Channel filters but always the full date history "
        "(the models need a long window), and ignores the date-range filter."
    )
    c1, c2 = st.columns([1, 1])
    horizon = c1.slider("Months to forecast", 1, 6, config.FORECAST_HORIZON, key="fc_horizon")
    show_candidates = c2.checkbox("Show every candidate model", value=False, key="fc_candidates")

    result, error = build_forecast(filters.regions, filters.categories, filters.channels, horizon)
    if result is None:
        st.warning(error or "The forecast could not be produced.")
        return

    fc = result.forecast
    total = float(fc["forecast"].sum())
    recent_total = float(result.history.iloc[-horizon:].sum())
    m1, m2, m3 = st.columns(3)
    m1.metric(
        f"Forecast total, next {horizon} months",
        fmt_num(total),
        delta=pct_change_label(total, recent_total),
        help=f"Compared with the last {horizon} actual months ({fmt_num(recent_total)}).",
    )
    m2.metric("Latest actual month", fmt_num(float(result.history.iloc[-1])), help=f"{result.history.index[-1]:%B %Y}")
    best = result.scores.iloc[0]
    m3.metric("Selected model", result.model_name, help=f"Lowest backtest MAE ({fmt_num(best['mae'])} per month).")

    st.plotly_chart(fig_forecast(result, show_candidates), key="chart_forecast")

    for note in result.notes:
        (st.warning if any(k in note for k in NOTE_WARNING_KEYWORDS) else st.info)(note)

    st.subheader("Forecast by month")
    table = fc.assign(month=fc["month"].dt.strftime("%b %Y"))
    show_table(table, key="table_forecast")

    st.subheader("Model comparison")
    descriptions = {m.name: m.description for m in forecasting.MODEL_REGISTRY}
    comparison = result.scores[["model", "mae", "relative_mae", "bias", "n_origins"]].copy()
    comparison.insert(1, "description", comparison["model"].map(descriptions))
    comparison["next_months_total"] = comparison["model"].map(result.candidates.sum())
    show_table(comparison, key="table_model_comparison")
    st.caption(
        "MAE is the average monthly error in 3-month-ahead backtests. relative_mae below 1 means the model beat the "
        "flat benchmark. Positive bias means it over-forecast on average."
    )
    with st.expander("How this forecast works"):
        st.markdown(
            "- Net revenue (sales only) is aggregated by month; an incomplete final month is dropped.\n"
            "- Each candidate is scored with a rolling-origin backtest; the lowest-MAE model is used.\n"
            "- A flat run-rate benchmark is always a candidate, so a complex model is only used if it truly beats it.\n"
            "- Interval widths come from that model's own historical backtest errors."
        )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    """Assemble the dashboard."""
    st.title("📊 E-commerce Analytics")

    try:
        sales_all, returns_all, source = load_data()
    except FileNotFoundError as exc:
        st.error(f"{exc}\n\nPlace raw_ecommerce_orders.csv in data/raw/ or run `python -m src.data_cleaning`.")
        st.stop()

    filters = render_sidebar(sales_all, returns_all, source)
    st.caption(
        f"{filters.start:%d %b %Y} to {filters.end:%d %b %Y} · {len(filters.regions)} region(s) · "
        f"{len(filters.categories)} categor{'y' if len(filters.categories) == 1 else 'ies'} · "
        f"{len(filters.channels)} channel(s)"
    )

    view = build_view(filters)
    if view is None:
        st.warning("No orders match the current filters. Widen the date range or select more segments.")
        st.stop()

    render_kpis(view)
    tab_trends, tab_returns, tab_rfm, tab_forecast = st.tabs(
        ["Revenue & Trends", "Product & Return Analysis", "Customer RFM Segments", "Revenue Forecast"]
    )
    with tab_trends:
        render_trends_tab(view)
    with tab_returns:
        render_returns_tab(view)
    with tab_rfm:
        render_rfm_tab(view)
    with tab_forecast:
        render_forecast_tab(filters)


if __name__ == "__main__":
    main()
