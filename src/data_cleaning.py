"""Cleaning pipeline for the raw e-commerce orders dataset.

Rules applied (in order):
    1. Validate schema and normalise string columns.
    2. Deduplicate on ``order_id`` (keep first occurrence).
    3. Parse ``order_date`` with mixed formats, day-first.
    4. Fill blank ``customer_id`` with ``'Guest'`` (revenue preserved).
    5. Drop zero-quantity rows (neither a sale nor a return).
    6. Compute gross / discount / net revenue.
    7. Split into ``sales_df`` (quantity > 0) and ``returns_df`` (quantity < 0).

Run as a script from the repository root::

    python -m src.data_cleaning
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src import config

logger = logging.getLogger(__name__)


def validate_schema(df: pd.DataFrame) -> None:
    """Ensure all required raw columns are present.

    Args:
        df: Dataframe to validate.

    Raises:
        ValueError: If any required column is missing.
    """
    missing = [c for c in config.RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def load_raw_data(path: Path = config.RAW_ORDERS_PATH) -> pd.DataFrame:
    """Load the raw orders CSV and validate that all expected columns exist.

    Args:
        path: Location of the raw CSV file.

    Returns:
        The raw dataframe, untouched.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If required columns are missing.
    """
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    # Read everything as text; types are enforced explicitly during cleaning so
    # malformed values are logged rather than silently coerced at load time.
    df = pd.read_csv(path, dtype=str)
    logger.info("Loaded %d rows x %d columns from %s", df.shape[0], df.shape[1], path)
    validate_schema(df)
    return df


def normalise_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace on string columns and turn empty strings into NaN.

    Args:
        df: Input dataframe.

    Returns:
        A copy with cleaned string columns.
    """
    out = df.copy()
    for col in config.STRING_COLUMNS:
        cleaned = out[col].astype("object").where(out[col].notna(), None)
        cleaned = cleaned.map(lambda v: v.strip() if isinstance(v, str) else v)
        out[col] = cleaned.replace("", None).astype("object")
        out[col] = out[col].where(out[col].notna(), other=pd.NA)
    return out


def cast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Cast quantity, unit price and discount to numeric types.

    Rows whose numeric fields cannot be parsed are dropped and logged, since
    revenue cannot be computed for them.

    Args:
        df: Input dataframe.

    Returns:
        A copy with numeric columns cast.
    """
    out = df.copy()
    numeric_cols = [config.COL_QUANTITY, config.COL_UNIT_PRICE, config.COL_DISCOUNT_PCT]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    bad = out[numeric_cols].isna().any(axis=1)
    if bad.any():
        logger.warning("Dropping %d rows with unparseable numeric values", int(bad.sum()))
        out = out.loc[~bad].copy()

    out[config.COL_QUANTITY] = out[config.COL_QUANTITY].astype(int)
    return out


def deduplicate_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate ``order_id`` rows, keeping the first occurrence.

    Args:
        df: Input dataframe.

    Returns:
        Deduplicated dataframe (index reset).
    """
    before = len(df)
    out = df.drop_duplicates(subset=config.COL_ORDER_ID, keep="first").reset_index(drop=True)
    logger.info("Removed %d duplicate order_id rows (%d remain)", before - len(out), len(out))
    return out


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse ``order_date`` handling mixed YYYY-MM-DD and DD/MM/YYYY formats.

    Applying ``pd.to_datetime(format='mixed', dayfirst=True)`` to the whole
    column would also swap day and month on ISO strings (``2025-03-07`` would
    become 7 March -> ``2025-07-03``). To avoid this, ISO ``YYYY-MM-DD`` values
    are parsed strictly first, and the project rule (``format='mixed'``,
    ``dayfirst=True``) is applied only to the remaining DD/MM/YYYY values.

    Rows with unparseable dates are dropped and logged.

    Args:
        df: Input dataframe with a string ``order_date`` column.

    Returns:
        A copy with ``order_date`` as ``datetime64``.
    """
    out = df.copy()
    raw = out[config.COL_ORDER_DATE].astype("object").map(
        lambda v: v.strip() if isinstance(v, str) else v
    )
    is_iso = raw.astype("string").str.match(config.ISO_DATE_REGEX).fillna(False).astype(bool)

    parsed = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    if is_iso.any():
        parsed.loc[is_iso] = pd.to_datetime(raw[is_iso], format="%Y-%m-%d", errors="coerce")
    if (~is_iso).any():
        parsed.loc[~is_iso] = pd.to_datetime(
            raw[~is_iso],
            format=config.DATE_FORMAT,
            dayfirst=config.DATE_DAYFIRST,
            errors="coerce",
        )
    out[config.COL_ORDER_DATE] = parsed

    bad = out[config.COL_ORDER_DATE].isna()
    if bad.any():
        logger.warning("Dropping %d rows with unparseable order_date", int(bad.sum()))
        out = out.loc[~bad].reset_index(drop=True)
    logger.info(
        "Parsed dates: %d ISO, %d day-first | range %s to %s",
        int(is_iso.sum()),
        int((~is_iso).sum()),
        out[config.COL_ORDER_DATE].min().date() if len(out) else None,
        out[config.COL_ORDER_DATE].max().date() if len(out) else None,
    )
    return out


def fill_guest_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Replace blank ``customer_id`` values with ``'Guest'``.

    Args:
        df: Input dataframe.

    Returns:
        A copy with no missing customer IDs.
    """
    out = df.copy()
    n_missing = int(out[config.COL_CUSTOMER_ID].isna().sum())
    out[config.COL_CUSTOMER_ID] = out[config.COL_CUSTOMER_ID].fillna(config.GUEST_ID)
    logger.info("Filled %d blank customer_id values with '%s'", n_missing, config.GUEST_ID)
    return out


def drop_zero_quantity(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with quantity == 0 (neither a sale nor a return).

    Args:
        df: Input dataframe.

    Returns:
        Dataframe without zero-quantity rows.
    """
    mask = df[config.COL_QUANTITY] == 0
    if mask.any():
        logger.warning("Dropping %d zero-quantity rows", int(mask.sum()))
    return df.loc[~mask].reset_index(drop=True)


def add_revenue_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add gross revenue, discount amount and net revenue columns.

    ``gross_revenue = quantity * unit_price``; ``net_revenue`` applies the
    discount. Values are negative for returns (negative quantity).

    Args:
        df: Input dataframe.

    Returns:
        A copy with the derived revenue columns, rounded to 2 decimals.
    """
    out = df.copy()
    gross = out[config.COL_QUANTITY] * out[config.COL_UNIT_PRICE]
    discount = gross * out[config.COL_DISCOUNT_PCT]
    out[config.COL_GROSS_REVENUE] = gross.round(2)
    out[config.COL_DISCOUNT_AMOUNT] = discount.round(2)
    out[config.COL_NET_REVENUE] = (gross - discount).round(2)
    return out


def split_sales_returns(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate sales (quantity > 0) from returns (quantity < 0).

    Args:
        df: Cleaned dataframe with no zero-quantity rows.

    Returns:
        Tuple ``(sales_df, returns_df)``.
    """
    sales_df = df.loc[df[config.COL_QUANTITY] > 0].reset_index(drop=True)
    returns_df = df.loc[df[config.COL_QUANTITY] < 0].reset_index(drop=True)
    logger.info("Split data: %d sales rows, %d return rows", len(sales_df), len(returns_df))
    return sales_df, returns_df


def clean_orders(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full cleaning pipeline on an in-memory raw dataframe.

    Args:
        raw_df: Raw orders dataframe (strings or native dtypes).

    Returns:
        Tuple ``(sales_df, returns_df)``.

    Raises:
        ValueError: If required columns are missing.
    """
    validate_schema(raw_df)
    df = normalise_strings(raw_df)
    df = cast_numeric(df)
    df = deduplicate_orders(df)
    df = parse_dates(df)
    df = fill_guest_customers(df)
    df = drop_zero_quantity(df)
    df = add_revenue_columns(df)
    return split_sales_returns(df)


def save_outputs(
    sales_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    sales_path: Path = config.SALES_PATH,
    returns_path: Path = config.RETURNS_PATH,
) -> None:
    """Persist cleaned sales and returns dataframes to CSV.

    Args:
        sales_df: Cleaned sales rows.
        returns_df: Cleaned return rows.
        sales_path: Destination for sales CSV.
        returns_path: Destination for returns CSV.
    """
    sales_path.parent.mkdir(parents=True, exist_ok=True)
    returns_path.parent.mkdir(parents=True, exist_ok=True)
    sales_df.to_csv(sales_path, index=False)
    returns_df.to_csv(returns_path, index=False)
    logger.info("Saved sales -> %s and returns -> %s", sales_path, returns_path)


def run_pipeline(
    raw_path: Path = config.RAW_ORDERS_PATH,
    sales_path: Path = config.SALES_PATH,
    returns_path: Path = config.RETURNS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, clean and save the dataset end to end.

    Args:
        raw_path: Raw CSV location.
        sales_path: Output path for cleaned sales.
        returns_path: Output path for cleaned returns.

    Returns:
        Tuple ``(sales_df, returns_df)``.
    """
    raw_df = load_raw_data(raw_path)
    sales_df, returns_df = clean_orders(raw_df)
    save_outputs(sales_df, returns_df, sales_path, returns_path)

    logger.info(
        "Net sales revenue: %.2f | Refunded value: %.2f | Guest rows in sales: %d",
        sales_df[config.COL_NET_REVENUE].sum(),
        returns_df[config.COL_NET_REVENUE].sum(),
        int((sales_df[config.COL_CUSTOMER_ID] == config.GUEST_ID).sum()),
    )
    return sales_df, returns_df


if __name__ == "__main__":
    config.setup_logging()
    run_pipeline()
