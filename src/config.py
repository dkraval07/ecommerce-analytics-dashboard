"""Central configuration for the e-commerce analytics project.

Holds file paths, column names, dataset constants, and logging setup so that
every other module shares a single source of truth.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
ANALYSIS_DIR: Final[Path] = PROCESSED_DATA_DIR / "analysis"

RAW_ORDERS_PATH: Final[Path] = RAW_DATA_DIR / "raw_ecommerce_orders.csv"
SALES_PATH: Final[Path] = PROCESSED_DATA_DIR / "sales_clean.csv"
RETURNS_PATH: Final[Path] = PROCESSED_DATA_DIR / "returns_clean.csv"
FORECAST_PATH: Final[Path] = PROCESSED_DATA_DIR / "forecast_net_revenue.csv"
BACKTEST_PATH: Final[Path] = PROCESSED_DATA_DIR / "forecast_backtest.csv"

# --------------------------------------------------------------------------- #
# Column names (raw)
# --------------------------------------------------------------------------- #
COL_ORDER_ID: Final[str] = "order_id"
COL_CUSTOMER_ID: Final[str] = "customer_id"
COL_ORDER_DATE: Final[str] = "order_date"
COL_PRODUCT_ID: Final[str] = "product_id"
COL_PRODUCT_NAME: Final[str] = "product_name"
COL_CATEGORY: Final[str] = "category"
COL_QUANTITY: Final[str] = "quantity"
COL_UNIT_PRICE: Final[str] = "unit_price"
COL_DISCOUNT_PCT: Final[str] = "discount_pct"
COL_CHANNEL: Final[str] = "acquisition_channel"
COL_REGION: Final[str] = "region"
COL_PAYMENT_METHOD: Final[str] = "payment_method"

RAW_COLUMNS: Final[list[str]] = [
    COL_ORDER_ID,
    COL_CUSTOMER_ID,
    COL_ORDER_DATE,
    COL_PRODUCT_ID,
    COL_PRODUCT_NAME,
    COL_CATEGORY,
    COL_QUANTITY,
    COL_UNIT_PRICE,
    COL_DISCOUNT_PCT,
    COL_CHANNEL,
    COL_REGION,
    COL_PAYMENT_METHOD,
]

STRING_COLUMNS: Final[list[str]] = [
    COL_ORDER_ID,
    COL_CUSTOMER_ID,
    COL_PRODUCT_ID,
    COL_PRODUCT_NAME,
    COL_CATEGORY,
    COL_CHANNEL,
    COL_REGION,
    COL_PAYMENT_METHOD,
]

# --------------------------------------------------------------------------- #
# Column names (derived)
# --------------------------------------------------------------------------- #
COL_GROSS_REVENUE: Final[str] = "gross_revenue"
COL_DISCOUNT_AMOUNT: Final[str] = "discount_amount"
COL_NET_REVENUE: Final[str] = "net_revenue"

# RFM columns
COL_LAST_ORDER: Final[str] = "last_order_date"
COL_RECENCY: Final[str] = "recency_days"
COL_FREQUENCY: Final[str] = "frequency"
COL_MONETARY: Final[str] = "monetary"
COL_R_SCORE: Final[str] = "r_score"
COL_F_SCORE: Final[str] = "f_score"
COL_M_SCORE: Final[str] = "m_score"
COL_RFM_SCORE: Final[str] = "rfm_score"
COL_SEGMENT: Final[str] = "segment"

# --------------------------------------------------------------------------- #
# Dataset rules
# --------------------------------------------------------------------------- #
GUEST_ID: Final[str] = "Guest"
DATE_FORMAT: Final[str] = "mixed"  # dataset mixes YYYY-MM-DD and DD/MM/YYYY
DATE_DAYFIRST: Final[bool] = True
ISO_DATE_REGEX: Final[str] = r"^\d{4}-\d{2}-\d{2}$"  # unambiguous YYYY-MM-DD

# --------------------------------------------------------------------------- #
# Analysis settings
# --------------------------------------------------------------------------- #
ACTIVE_WINDOW_DAYS: Final[int] = 90  # a customer is "active" if they ordered within this window
RFM_BINS: Final[int] = 5

SEG_CHAMPIONS: Final[str] = "Champions"
SEG_LOYAL: Final[str] = "Loyal Customers"
SEG_POTENTIAL: Final[str] = "Potential Loyalists"
SEG_NEW: Final[str] = "New Customers"
SEG_NEEDS_ATTENTION: Final[str] = "Need Attention"
SEG_AT_RISK: Final[str] = "At Risk"
SEG_ABOUT_TO_SLEEP: Final[str] = "About to Sleep"
SEG_CANT_LOSE: Final[str] = "Can't Lose Them"
SEG_HIBERNATING: Final[str] = "Hibernating"
RFM_SEGMENT_ORDER: Final[list[str]] = [
    SEG_CHAMPIONS,
    SEG_LOYAL,
    SEG_POTENTIAL,
    SEG_NEW,
    SEG_NEEDS_ATTENTION,
    SEG_AT_RISK,
    SEG_CANT_LOSE,
    SEG_ABOUT_TO_SLEEP,
    SEG_HIBERNATING,
]

# Marketing spend per acquisition channel, in the same currency as unit_price.
# The raw dataset contains NO spend data, so true channel ROI/ROAS/CAC cannot be
# computed until this is filled in, e.g.:
#   {"Paid Social": 120000.0, "Email": 15000.0, "Organic Search": 30000.0,
#    "Referral": 20000.0, "Direct": 0.0}
CHANNEL_SPEND: Final[Mapping[str, float] | None] = None

# --------------------------------------------------------------------------- #
# Forecasting settings
# --------------------------------------------------------------------------- #
FORECAST_HORIZON: Final[int] = 3  # months ahead
FORECAST_MIN_TRAIN_MONTHS: Final[int] = 24  # smallest training window in the backtest
FORECAST_SEASONAL_PERIOD: Final[int] = 12
FORECAST_INTERVAL_LEVEL: Final[float] = 0.80  # empirical prediction-interval coverage
PARTIAL_MONTH_TOLERANCE_DAYS: Final[int] = 3  # last month is "complete" if data ends this close to month-end

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
LOG_FORMAT: Final[str] = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once with a consistent console format.

    Safe to call multiple times; existing handlers are not duplicated.

    Args:
        level: Logging level for the root logger (default ``logging.INFO``).
    """
    root = logging.getLogger()
    if any(getattr(h, "_ecom_handler", False) for h in root.handlers):
        root.setLevel(level)
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
    handler._ecom_handler = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(level)
