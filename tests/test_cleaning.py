"""Unit tests for src/data_cleaning.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src import data_cleaning as dc  # noqa: E402


def make_row(**overrides: object) -> dict[str, object]:
    """Build a single valid raw order row, with optional overrides."""
    row: dict[str, object] = {
        "order_id": "ORD_1",
        "customer_id": "CUST_00001",
        "order_date": "2025-01-15",
        "product_id": "PROD_102",
        "product_name": "Smart Fitness Watch",
        "category": "Electronics",
        "quantity": 1,
        "unit_price": 100.0,
        "discount_pct": 0.0,
        "acquisition_channel": "Direct",
        "region": "South",
        "payment_method": "Credit Card",
    }
    row.update(overrides)
    return row


def make_df(*rows: dict[str, object]) -> pd.DataFrame:
    """Build a raw dataframe from row dicts."""
    return pd.DataFrame(list(rows))


# --------------------------------------------------------------------------- #
# Mixed dates
# --------------------------------------------------------------------------- #
class TestMixedDates:
    def test_iso_and_dayfirst_formats_parse(self) -> None:
        raw = make_df(
            make_row(order_id="A", order_date="2025-03-07"),
            make_row(order_id="B", order_date="10/12/2024"),
        )
        sales, _ = dc.clean_orders(raw)
        dates = dict(zip(sales["order_id"], sales["order_date"]))
        assert dates["A"] == pd.Timestamp("2025-03-07")
        # DD/MM/YYYY -> 10 December 2024, not October 12
        assert dates["B"] == pd.Timestamp("2024-12-10")

    def test_iso_date_not_swapped_by_dayfirst(self) -> None:
        raw = make_df(make_row(order_date="2026-09-04"))
        sales, _ = dc.clean_orders(raw)
        assert sales.loc[0, "order_date"] == pd.Timestamp("2026-09-04")

    def test_output_dtype_is_datetime(self) -> None:
        raw = make_df(make_row(order_date="25/12/2025"))
        sales, _ = dc.clean_orders(raw)
        assert pd.api.types.is_datetime64_any_dtype(sales["order_date"])

    def test_unparseable_dates_are_dropped(self) -> None:
        raw = make_df(
            make_row(order_id="A", order_date="2025-01-01"),
            make_row(order_id="B", order_date="not-a-date"),
        )
        sales, _ = dc.clean_orders(raw)
        assert list(sales["order_id"]) == ["A"]


# --------------------------------------------------------------------------- #
# Duplicates
# --------------------------------------------------------------------------- #
class TestDuplicates:
    def test_duplicates_removed_keep_first(self) -> None:
        raw = make_df(
            make_row(order_id="A", quantity=1, unit_price=10.0),
            make_row(order_id="A", quantity=5, unit_price=99.0),
            make_row(order_id="B"),
        )
        sales, _ = dc.clean_orders(raw)
        assert sales["order_id"].is_unique
        assert len(sales) == 2
        kept = sales.loc[sales["order_id"] == "A"].iloc[0]
        assert kept["quantity"] == 1
        assert kept["unit_price"] == 10.0

    def test_dedup_does_not_double_count_revenue(self) -> None:
        raw = make_df(
            make_row(order_id="A", quantity=2, unit_price=50.0),
            make_row(order_id="A", quantity=2, unit_price=50.0),
        )
        sales, _ = dc.clean_orders(raw)
        assert sales["net_revenue"].sum() == pytest.approx(100.0)

    def test_deduplicate_orders_directly(self) -> None:
        df = make_df(make_row(order_id="X"), make_row(order_id="X"), make_row(order_id="Y"))
        assert len(dc.deduplicate_orders(df)) == 2


# --------------------------------------------------------------------------- #
# Guest IDs
# --------------------------------------------------------------------------- #
class TestGuestIds:
    @pytest.mark.parametrize("blank", [None, "", "   ", float("nan")])
    def test_blank_customer_becomes_guest(self, blank: object) -> None:
        raw = make_df(make_row(order_id="A", customer_id=blank))
        sales, _ = dc.clean_orders(raw)
        assert sales.loc[0, "customer_id"] == config.GUEST_ID

    def test_guest_revenue_is_preserved(self) -> None:
        raw = make_df(
            make_row(order_id="A", customer_id=None, quantity=2, unit_price=40.0),
            make_row(order_id="B", customer_id="CUST_00002", quantity=1, unit_price=60.0),
        )
        sales, _ = dc.clean_orders(raw)
        assert len(sales) == 2
        assert sales["net_revenue"].sum() == pytest.approx(140.0)

    def test_no_missing_customer_ids_remain(self) -> None:
        raw = make_df(make_row(order_id="A", customer_id=None), make_row(order_id="B"),
                      make_row(order_id="C", customer_id=None, quantity=-1))
        sales, returns = dc.clean_orders(raw)
        assert not sales["customer_id"].isna().any()
        assert not returns["customer_id"].isna().any()

    def test_existing_ids_untouched(self) -> None:
        raw = make_df(make_row(customer_id="CUST_00042"))
        sales, _ = dc.clean_orders(raw)
        assert sales.loc[0, "customer_id"] == "CUST_00042"


# --------------------------------------------------------------------------- #
# Returns separation
# --------------------------------------------------------------------------- #
class TestReturnsSeparation:
    def test_negative_quantity_goes_to_returns(self) -> None:
        raw = make_df(
            make_row(order_id="A", quantity=3),
            make_row(order_id="B", quantity=-2),
        )
        sales, returns = dc.clean_orders(raw)
        assert list(sales["order_id"]) == ["A"]
        assert list(returns["order_id"]) == ["B"]

    def test_sales_only_positive_returns_only_negative(self) -> None:
        raw = make_df(
            *[make_row(order_id=f"S{i}", quantity=i + 1) for i in range(5)],
            *[make_row(order_id=f"R{i}", quantity=-(i + 1)) for i in range(3)],
        )
        sales, returns = dc.clean_orders(raw)
        assert (sales["quantity"] > 0).all()
        assert (returns["quantity"] < 0).all()
        assert len(sales) + len(returns) == 8

    def test_zero_quantity_rows_excluded_from_both(self) -> None:
        raw = make_df(make_row(order_id="A", quantity=0), make_row(order_id="B", quantity=1))
        sales, returns = dc.clean_orders(raw)
        assert list(sales["order_id"]) == ["B"]
        assert returns.empty

    def test_returns_do_not_reduce_sales_net_revenue(self) -> None:
        raw = make_df(
            make_row(order_id="A", quantity=2, unit_price=100.0),
            make_row(order_id="B", quantity=-1, unit_price=100.0),
        )
        sales, returns = dc.clean_orders(raw)
        assert sales["net_revenue"].sum() == pytest.approx(200.0)
        assert returns["net_revenue"].sum() == pytest.approx(-100.0)


# --------------------------------------------------------------------------- #
# Revenue, schema, persistence
# --------------------------------------------------------------------------- #
class TestRevenueAndIO:
    def test_net_revenue_applies_discount(self) -> None:
        raw = make_df(make_row(quantity=4, unit_price=89.99, discount_pct=0.15))
        sales, _ = dc.clean_orders(raw)
        assert sales.loc[0, "gross_revenue"] == pytest.approx(359.96)
        assert sales.loc[0, "net_revenue"] == pytest.approx(305.97, abs=0.01)

    def test_missing_column_raises(self) -> None:
        raw = make_df(make_row()).drop(columns=["region"])
        with pytest.raises(ValueError, match="region"):
            dc.clean_orders(raw)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            dc.load_raw_data(tmp_path / "nope.csv")

    def test_run_pipeline_writes_outputs(self, tmp_path: Path) -> None:
        raw_path = tmp_path / "raw.csv"
        make_df(
            make_row(order_id="A", customer_id=None, order_date="10/12/2024"),
            make_row(order_id="A"),
            make_row(order_id="B", quantity=-1),
        ).to_csv(raw_path, index=False)

        sales_path = tmp_path / "out" / "sales.csv"
        returns_path = tmp_path / "out" / "returns.csv"
        sales, returns = dc.run_pipeline(raw_path, sales_path, returns_path)

        assert sales_path.exists() and returns_path.exists()
        assert len(pd.read_csv(sales_path)) == len(sales) == 1
        assert len(pd.read_csv(returns_path)) == len(returns) == 1
