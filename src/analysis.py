"""Business analytics for the cleaned e-commerce data.

All functions are pure (dataframes in, dataframes/dicts out) so they can be
reused by the Streamlit app, notebooks and tests. Conventions:

* ``sales_df`` holds rows with quantity > 0 and drives all net-revenue figures.
* ``returns_df`` holds rows with quantity < 0 and drives return metrics.
  Its ``net_revenue`` is negative; refund values are reported as positive numbers.
* Every rate/growth column is a fraction (``0.05`` means 5%).
* ``'Guest'`` revenue is included in revenue metrics but excluded from every
  customer-level metric (customer counts, revenue per customer, RFM).

Run as a script from the repository root::

    python -m src.analysis
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Loading & helpers
# --------------------------------------------------------------------------- #
def load_clean_data(
    sales_path: Path = config.SALES_PATH,
    returns_path: Path = config.RETURNS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the cleaned sales and returns CSVs produced by ``data_cleaning``.

    Args:
        sales_path: Path to the cleaned sales CSV.
        returns_path: Path to the cleaned returns CSV.

    Returns:
        Tuple ``(sales_df, returns_df)`` with ``order_date`` as datetime.

    Raises:
        FileNotFoundError: If either file is missing (run the cleaning step first).
    """
    for path in (sales_path, returns_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m src.data_cleaning` first.")
    sales_df = pd.read_csv(sales_path, parse_dates=[config.COL_ORDER_DATE])
    returns_df = pd.read_csv(returns_path, parse_dates=[config.COL_ORDER_DATE])
    logger.info("Loaded %d sales rows and %d return rows", len(sales_df), len(returns_df))
    return sales_df, returns_df


def _named(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows belonging to identified (non-Guest) customers."""
    return df.loc[df[config.COL_CUSTOMER_ID] != config.GUEST_ID]


def _ratio(numerator: pd.Series | float, denominator: pd.Series | float) -> pd.Series | float:
    """Divide, returning NaN instead of inf/error when the denominator is zero.

    Supports Series / Series, Series / scalar and scalar / scalar.
    """
    if isinstance(denominator, pd.Series):
        return numerator / denominator.replace(0, np.nan)
    if isinstance(numerator, pd.Series):
        return numerator / denominator if denominator else numerator * np.nan
    return float(numerator) / denominator if denominator else float("nan")


def _month_start(dates: pd.Series) -> pd.Series:
    """Truncate timestamps to the first day of their month."""
    return dates.dt.to_period("M").dt.to_timestamp()


# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
def compute_kpis(sales_df: pd.DataFrame, returns_df: pd.DataFrame) -> dict[str, Any]:
    """Compute headline business KPIs.

    Return rates are measured against sold volume: ``order_return_rate`` is
    return rows / sales rows, ``unit_return_rate`` is units returned / units
    sold and ``value_return_rate`` is refund value / net sales revenue.

    Args:
        sales_df: Cleaned sales rows (quantity > 0).
        returns_df: Cleaned return rows (quantity < 0).

    Returns:
        Dictionary of KPI name to value (dates as ISO strings).
    """
    named = _named(sales_df)
    gross = float(sales_df[config.COL_GROSS_REVENUE].sum())
    discounts = float(sales_df[config.COL_DISCOUNT_AMOUNT].sum())
    net_sales = float(sales_df[config.COL_NET_REVENUE].sum())
    refund_value = float(-returns_df[config.COL_NET_REVENUE].sum()) + 0.0  # avoids -0.0
    sales_orders = int(sales_df[config.COL_ORDER_ID].nunique())
    return_orders = int(returns_df[config.COL_ORDER_ID].nunique())
    units_sold = int(sales_df[config.COL_QUANTITY].sum())
    units_returned = int(-returns_df[config.COL_QUANTITY].sum())
    named_customers = int(named[config.COL_CUSTOMER_ID].nunique())

    period_end = sales_df[config.COL_ORDER_DATE].max()
    cutoff = period_end - pd.Timedelta(days=config.ACTIVE_WINDOW_DAYS)
    last_order = named.groupby(config.COL_CUSTOMER_ID)[config.COL_ORDER_DATE].max()
    active_recent = int((last_order > cutoff).sum())

    return {
        "period_start": sales_df[config.COL_ORDER_DATE].min().date().isoformat(),
        "period_end": period_end.date().isoformat(),
        "gross_revenue": gross,
        "total_discounts": discounts,
        "net_sales_revenue": net_sales,
        "refund_value": refund_value,
        "net_revenue_after_returns": net_sales - refund_value,
        "discount_rate": _ratio(discounts, gross),
        "sales_orders": sales_orders,
        "return_orders": return_orders,
        "units_sold": units_sold,
        "units_returned": units_returned,
        "order_return_rate": _ratio(return_orders, sales_orders),
        "unit_return_rate": _ratio(units_returned, units_sold),
        "value_return_rate": _ratio(refund_value, net_sales),
        "avg_order_value": _ratio(net_sales, sales_orders),
        "named_customers": named_customers,
        "guest_orders": int((sales_df[config.COL_CUSTOMER_ID] == config.GUEST_ID).sum()),
        "guest_revenue_share": _ratio(
            float(sales_df.loc[sales_df[config.COL_CUSTOMER_ID] == config.GUEST_ID, config.COL_NET_REVENUE].sum()),
            net_sales,
        ),
        "orders_per_named_customer": _ratio(len(named), named_customers),
        "revenue_per_named_customer": _ratio(float(named[config.COL_NET_REVENUE].sum()), named_customers),
        "active_customers_window_days": config.ACTIVE_WINDOW_DAYS,
        "active_customers": active_recent,
        "active_customer_share": _ratio(active_recent, named_customers),
    }


# --------------------------------------------------------------------------- #
# Time trends
# --------------------------------------------------------------------------- #
def monthly_revenue_trend(
    sales_df: pd.DataFrame, returns_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Build the monthly revenue trend with growth rates.

    Months with no orders are kept (as zeros) so growth rates are not computed
    across gaps.

    Args:
        sales_df: Cleaned sales rows.
        returns_df: Optional cleaned returns; adds refund and net-after-returns columns.

    Returns:
        DataFrame indexed by month start with net/gross revenue, orders, units,
        active (non-Guest) customers, AOV, month-over-month growth,
        year-over-year growth and a 3-month rolling average.
    """
    df = sales_df.assign(month=_month_start(sales_df[config.COL_ORDER_DATE]))
    monthly = df.groupby("month").agg(
        net_revenue=(config.COL_NET_REVENUE, "sum"),
        gross_revenue=(config.COL_GROSS_REVENUE, "sum"),
        orders=(config.COL_ORDER_ID, "nunique"),
        units=(config.COL_QUANTITY, "sum"),
    )
    monthly["active_customers"] = _named(df).groupby("month")[config.COL_CUSTOMER_ID].nunique()

    if returns_df is not None and not returns_df.empty:
        ret = returns_df.assign(month=_month_start(returns_df[config.COL_ORDER_DATE]))
        monthly["refund_value"] = -ret.groupby("month")[config.COL_NET_REVENUE].sum()

    full_index = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS", name="month")
    monthly = monthly.reindex(full_index).fillna(0.0)
    if "refund_value" in monthly:
        monthly["net_revenue_after_returns"] = monthly["net_revenue"] - monthly["refund_value"]

    monthly["avg_order_value"] = _ratio(monthly["net_revenue"], monthly["orders"])
    monthly["mom_growth"] = monthly["net_revenue"].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    monthly["yoy_growth"] = monthly["net_revenue"].pct_change(12, fill_method=None).replace([np.inf, -np.inf], np.nan)
    monthly["net_revenue_3m_avg"] = monthly["net_revenue"].rolling(3).mean()
    return monthly


def monthly_customer_activity(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Split each month's active (non-Guest) customers into new vs returning.

    A customer is "new" in the month of their first order. This shows whether a
    revenue trend is driven by acquisition or by existing-customer activity.

    Args:
        sales_df: Cleaned sales rows.

    Returns:
        DataFrame indexed by month with active, new and returning customer counts.
    """
    named = _named(sales_df).assign(month=lambda d: _month_start(d[config.COL_ORDER_DATE]))
    first_month = named.groupby(config.COL_CUSTOMER_ID)["month"].min()
    active = named.groupby("month")[config.COL_CUSTOMER_ID].nunique().rename("active_customers")
    new = first_month.value_counts().rename("new_customers")
    out = pd.concat([active, new], axis=1).fillna(0).astype(int).sort_index()
    out["returning_customers"] = out["active_customers"] - out["new_customers"]
    out["new_customer_share"] = _ratio(out["new_customers"], out["active_customers"])
    out.index.name = "month"
    return out


# --------------------------------------------------------------------------- #
# Segment summaries (shared by returns / channel / region / payment)
# --------------------------------------------------------------------------- #
def _segment_summary(
    sales_df: pd.DataFrame, returns_df: pd.DataFrame, by: str | list[str]
) -> pd.DataFrame:
    """Summarise sales and returns for any grouping.

    Args:
        sales_df: Cleaned sales rows.
        returns_df: Cleaned return rows.
        by: Column name(s) to group by.

    Returns:
        DataFrame (one row per group) with volume, revenue, discount, customer
        and return metrics. Customer-based columns exclude Guest.
    """
    keys = [by] if isinstance(by, str) else list(by)
    sales = sales_df.groupby(keys).agg(
        sales_orders=(config.COL_ORDER_ID, "count"),
        units_sold=(config.COL_QUANTITY, "sum"),
        gross_revenue=(config.COL_GROSS_REVENUE, "sum"),
        discount_amount=(config.COL_DISCOUNT_AMOUNT, "sum"),
        net_sales_revenue=(config.COL_NET_REVENUE, "sum"),
    )
    named = _named(sales_df)
    named_stats = named.groupby(keys).agg(
        named_customers=(config.COL_CUSTOMER_ID, "nunique"),
        named_net_revenue=(config.COL_NET_REVENUE, "sum"),
    )
    returns = (
        returns_df.assign(
            units_returned=-returns_df[config.COL_QUANTITY],
            refund_value=-returns_df[config.COL_NET_REVENUE],
        )
        .groupby(keys)
        .agg(
            return_orders=(config.COL_ORDER_ID, "count"),
            units_returned=("units_returned", "sum"),
            refund_value=("refund_value", "sum"),
        )
    )

    out = sales.join(named_stats).join(returns).fillna(0.0)
    out["net_revenue_after_returns"] = out["net_sales_revenue"] - out["refund_value"]
    out["revenue_share"] = _ratio(out["net_sales_revenue"], out["net_sales_revenue"].sum())
    out["avg_order_value"] = _ratio(out["net_sales_revenue"], out["sales_orders"])
    out["discount_rate"] = _ratio(out["discount_amount"], out["gross_revenue"])
    out["order_return_rate"] = _ratio(out["return_orders"], out["sales_orders"])
    out["unit_return_rate"] = _ratio(out["units_returned"], out["units_sold"])
    out["value_return_rate"] = _ratio(out["refund_value"], out["net_sales_revenue"])
    out["revenue_per_named_customer"] = _ratio(out["named_net_revenue"], out["named_customers"])
    int_cols = ["sales_orders", "units_sold", "named_customers", "return_orders", "units_returned"]
    out[int_cols] = out[int_cols].astype(int)
    return out.reset_index()


# --------------------------------------------------------------------------- #
# Returns
# --------------------------------------------------------------------------- #
_RETURN_COLUMNS = [
    "sales_orders",
    "return_orders",
    "units_sold",
    "units_returned",
    "net_sales_revenue",
    "refund_value",
    "order_return_rate",
    "unit_return_rate",
    "value_return_rate",
]


def category_return_rates(sales_df: pd.DataFrame, returns_df: pd.DataFrame) -> pd.DataFrame:
    """Return metrics by product category, highest return rate first.

    Args:
        sales_df: Cleaned sales rows.
        returns_df: Cleaned return rows.

    Returns:
        One row per category with sold/returned volumes and return rates.
    """
    summary = _segment_summary(sales_df, returns_df, config.COL_CATEGORY)
    cols = [config.COL_CATEGORY, *_RETURN_COLUMNS]
    return summary[cols].sort_values("order_return_rate", ascending=False).reset_index(drop=True)


def product_return_rates(sales_df: pd.DataFrame, returns_df: pd.DataFrame) -> pd.DataFrame:
    """Return metrics by product, highest return rate first.

    Args:
        sales_df: Cleaned sales rows.
        returns_df: Cleaned return rows.

    Returns:
        One row per product with sold/returned volumes and return rates.
    """
    keys = [config.COL_PRODUCT_ID, config.COL_PRODUCT_NAME, config.COL_CATEGORY]
    summary = _segment_summary(sales_df, returns_df, keys)
    return summary[[*keys, *_RETURN_COLUMNS]].sort_values("order_return_rate", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Channel, region, payment
# --------------------------------------------------------------------------- #
def channel_performance(
    sales_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    channel_spend: Mapping[str, float] | None = config.CHANNEL_SPEND,
) -> pd.DataFrame:
    """Evaluate acquisition channels on revenue quality and, if provided, ROI.

    The dataset has no marketing spend. Without ``channel_spend`` the spend-based
    columns (``spend``, ``roas``, ``roi``, ``cac``) are NaN and only revenue-quality metrics are meaningful. When spend is given:

    * ``roas`` = net revenue after returns / spend
    * ``roi`` = (net revenue after returns - spend) / spend  (revenue-based; no COGS)
    * ``cac`` = spend / identified (non-Guest) customers

    Args:
        sales_df: Cleaned sales rows.
        returns_df: Cleaned return rows.
        channel_spend: Optional mapping of channel name to total spend.

    Returns:
        One row per channel, sorted by net revenue after returns (descending).
    """
    out = _segment_summary(sales_df, returns_df, config.COL_CHANNEL)
    out["spend"] = np.nan
    if channel_spend:
        unknown = set(channel_spend) - set(out[config.COL_CHANNEL])
        if unknown:
            logger.warning("channel_spend has unknown channels (ignored): %s", sorted(unknown))
        missing = set(out[config.COL_CHANNEL]) - set(channel_spend)
        if missing:
            logger.warning("No spend provided for channels (ROI left blank): %s", sorted(missing))
        out["spend"] = out[config.COL_CHANNEL].map(channel_spend).astype(float)
    else:
        logger.info("No channel spend configured: ROI/ROAS/CAC are unavailable (NaN).")

    spend = out["spend"].where(out["spend"] > 0)
    out["roas"] = out["net_revenue_after_returns"] / spend
    out["roi"] = (out["net_revenue_after_returns"] - spend) / spend
    out["cac"] = spend / out["named_customers"].replace(0, np.nan)
    keep = [
        config.COL_CHANNEL,
        "named_customers",
        "sales_orders",
        "net_sales_revenue",
        "refund_value",
        "net_revenue_after_returns",
        "revenue_share",
        "avg_order_value",
        "revenue_per_named_customer",
        "discount_rate",
        "order_return_rate",
        "value_return_rate",
        "spend",
        "roas",
        "roi",
        "cac",
    ]
    return out[keep].sort_values("net_revenue_after_returns", ascending=False).reset_index(drop=True)


def _breakdown(sales_df: pd.DataFrame, returns_df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Revenue, AOV, discount and return breakdown for one dimension."""
    out = _segment_summary(sales_df, returns_df, column)
    keep = [
        column,
        "sales_orders",
        "named_customers",
        "net_sales_revenue",
        "refund_value",
        "net_revenue_after_returns",
        "revenue_share",
        "avg_order_value",
        "discount_rate",
        "order_return_rate",
        "value_return_rate",
    ]
    return out[keep].sort_values("net_sales_revenue", ascending=False).reset_index(drop=True)


def regional_breakdown(sales_df: pd.DataFrame, returns_df: pd.DataFrame) -> pd.DataFrame:
    """Revenue and return breakdown by region (highest revenue first).

    Args:
        sales_df: Cleaned sales rows.
        returns_df: Cleaned return rows.
    """
    return _breakdown(sales_df, returns_df, config.COL_REGION)


def payment_breakdown(sales_df: pd.DataFrame, returns_df: pd.DataFrame) -> pd.DataFrame:
    """Revenue and return breakdown by payment method (highest revenue first).

    Args:
        sales_df: Cleaned sales rows.
        returns_df: Cleaned return rows.
    """
    return _breakdown(sales_df, returns_df, config.COL_PAYMENT_METHOD)


# --------------------------------------------------------------------------- #
# RFM segmentation
# --------------------------------------------------------------------------- #
def compute_rfm(sales_df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compute raw recency / frequency / monetary values per customer.

    'Guest' rows are excluded. Recency is measured in days from the snapshot
    date (default: one day after the last order in the data) so it is
    reproducible regardless of when the code runs.

    Args:
        sales_df: Cleaned sales rows.
        snapshot_date: Reference date for recency.

    Returns:
        One row per identified customer with last order date, recency_days,
        frequency (distinct orders) and monetary (net revenue).

    Raises:
        ValueError: If no identified customers exist.
    """
    named = _named(sales_df)
    if named.empty:
        raise ValueError("No identified (non-Guest) customers available for RFM.")
    snapshot = snapshot_date or (sales_df[config.COL_ORDER_DATE].max().normalize() + pd.Timedelta(days=1))
    rfm = named.groupby(config.COL_CUSTOMER_ID).agg(
        **{
            config.COL_LAST_ORDER: (config.COL_ORDER_DATE, "max"),
            config.COL_FREQUENCY: (config.COL_ORDER_ID, "nunique"),
            config.COL_MONETARY: (config.COL_NET_REVENUE, "sum"),
        }
    )
    rfm[config.COL_RECENCY] = (snapshot - rfm[config.COL_LAST_ORDER]).dt.days
    return rfm.reset_index()


def _quantile_scores(values: pd.Series, tiebreak: pd.Series, n_bins: int) -> pd.Series:
    """Score values 1..n_bins (higher is better) into equal-sized groups.

    Ties are broken deterministically by ``tiebreak`` (then by row order), so
    heavily tied metrics such as order frequency still split into equal bins.

    Args:
        values: Metric where higher means better.
        tiebreak: Secondary metric where higher means better.
        n_bins: Number of score buckets.

    Returns:
        Integer scores aligned with ``values``.
    """
    order = np.lexsort((tiebreak.to_numpy(), values.to_numpy()))
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(len(values))
    return pd.Series(ranks * n_bins // len(values) + 1, index=values.index)


def assign_rfm_segment(r: pd.Series, f: pd.Series) -> pd.Series:
    """Map recency and frequency scores (1-5) to named customer segments.

    Args:
        r: Recency scores (5 = most recent).
        f: Frequency scores (5 = most frequent).

    Returns:
        Segment label per customer.
    """
    conditions = [
        (r >= 4) & (f >= 4),
        (r >= 3) & (f >= 4),
        (r >= 4) & (f >= 2),
        (r >= 4),
        (r == 3),
        (r == 2) & (f >= 3),
        (r == 2),
        (r == 1) & (f >= 4),
        (r == 1),
    ]
    labels = [
        config.SEG_CHAMPIONS,
        config.SEG_LOYAL,
        config.SEG_POTENTIAL,
        config.SEG_NEW,
        config.SEG_NEEDS_ATTENTION,
        config.SEG_AT_RISK,
        config.SEG_ABOUT_TO_SLEEP,
        config.SEG_CANT_LOSE,
        config.SEG_HIBERNATING,
    ]
    return pd.Series(np.select(conditions, labels, default="Unclassified"), index=r.index)


def score_rfm(rfm: pd.DataFrame, n_bins: int = config.RFM_BINS) -> pd.DataFrame:
    """Add R/F/M scores, a combined score and a named segment to RFM values.

    Scores are relative (quantile-based): the best 20% of customers on each
    dimension get a 5. Segments use recency and frequency scores.

    Args:
        rfm: Output of :func:`compute_rfm`.
        n_bins: Number of score buckets (default 5; segment rules assume 5).

    Returns:
        Copy of ``rfm`` with score and segment columns.
    """
    out = rfm.copy()
    out[config.COL_R_SCORE] = _quantile_scores(-out[config.COL_RECENCY], out[config.COL_MONETARY], n_bins)
    out[config.COL_F_SCORE] = _quantile_scores(out[config.COL_FREQUENCY], out[config.COL_MONETARY], n_bins)
    out[config.COL_M_SCORE] = _quantile_scores(out[config.COL_MONETARY], out[config.COL_FREQUENCY], n_bins)
    out[config.COL_RFM_SCORE] = (
        out[config.COL_R_SCORE].astype(str) + out[config.COL_F_SCORE].astype(str) + out[config.COL_M_SCORE].astype(str)
    )
    out[config.COL_SEGMENT] = assign_rfm_segment(out[config.COL_R_SCORE], out[config.COL_F_SCORE])
    return out


def summarise_rfm_segments(rfm_scored: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scored RFM customers into a per-segment summary.

    Args:
        rfm_scored: Output of :func:`score_rfm`.

    Returns:
        One row per segment (in business-priority order) with customer count and
        share, average R/F/M values, total revenue and revenue share.
    """
    summary = rfm_scored.groupby(config.COL_SEGMENT).agg(
        customers=(config.COL_CUSTOMER_ID, "count"),
        avg_recency_days=(config.COL_RECENCY, "mean"),
        avg_frequency=(config.COL_FREQUENCY, "mean"),
        avg_monetary=(config.COL_MONETARY, "mean"),
        total_monetary=(config.COL_MONETARY, "sum"),
    )
    summary["customer_share"] = summary["customers"] / summary["customers"].sum()
    summary["revenue_share"] = summary["total_monetary"] / summary["total_monetary"].sum()
    order = [s for s in config.RFM_SEGMENT_ORDER if s in summary.index]
    order += [s for s in summary.index if s not in order]
    return summary.loc[order].reset_index()


def rfm_segmentation(
    sales_df: pd.DataFrame,
    snapshot_date: pd.Timestamp | None = None,
    n_bins: int = config.RFM_BINS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full RFM workflow (non-Guest customers only).

    Args:
        sales_df: Cleaned sales rows.
        snapshot_date: Optional recency reference date.
        n_bins: Number of score buckets.

    Returns:
        Tuple ``(customer_level_rfm, segment_summary)``.
    """
    scored = score_rfm(compute_rfm(sales_df, snapshot_date), n_bins)
    summary = summarise_rfm_segments(scored)
    logger.info("RFM segmentation complete: %d customers in %d segments", len(scored), len(summary))
    return scored, summary


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_all_analyses(
    sales_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    channel_spend: Mapping[str, float] | None = config.CHANNEL_SPEND,
) -> dict[str, Any]:
    """Run every analysis and collect the results.

    Args:
        sales_df: Cleaned sales rows.
        returns_df: Cleaned return rows.
        channel_spend: Optional marketing spend per channel.

    Returns:
        Dictionary with keys ``kpis`` (dict) and DataFrames ``monthly_trend``,
        ``customer_activity``, ``category_returns``, ``product_returns``,
        ``channel_performance``, ``regional``, ``payment``, ``rfm`` and
        ``rfm_summary``.
    """
    rfm, rfm_summary = rfm_segmentation(sales_df)
    return {
        "kpis": compute_kpis(sales_df, returns_df),
        "monthly_trend": monthly_revenue_trend(sales_df, returns_df),
        "customer_activity": monthly_customer_activity(sales_df),
        "category_returns": category_return_rates(sales_df, returns_df),
        "product_returns": product_return_rates(sales_df, returns_df),
        "channel_performance": channel_performance(sales_df, returns_df, channel_spend),
        "regional": regional_breakdown(sales_df, returns_df),
        "payment": payment_breakdown(sales_df, returns_df),
        "rfm": rfm,
        "rfm_summary": rfm_summary,
    }


def save_analysis_outputs(results: dict[str, Any], out_dir: Path = config.ANALYSIS_DIR) -> None:
    """Write analysis results to ``out_dir`` (DataFrames as CSV, KPIs as JSON).

    Args:
        results: Output of :func:`run_all_analyses`.
        out_dir: Destination directory (created if needed).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, value in results.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(out_dir / f"{name}.csv", index=name == "monthly_trend" or name == "customer_activity")
        else:
            (out_dir / f"{name}.json").write_text(json.dumps(value, indent=2, default=float))
    logger.info("Saved %d analysis outputs to %s", len(results), out_dir)


if __name__ == "__main__":
    config.setup_logging()
    sales, returns = load_clean_data()
    analysis = run_all_analyses(sales, returns)
    save_analysis_outputs(analysis)
    for key, val in analysis["kpis"].items():
        logger.info("KPI | %-28s %s", key, f"{val:,.4f}" if isinstance(val, float) else val)
    logger.info("RFM segments:\n%s", analysis["rfm_summary"].round(3).to_string(index=False))
