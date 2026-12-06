from __future__ import annotations

from pathlib import Path
import pandas as pd


REQUIRED_SCHEMAS = {
    "orders": ["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"],
    "customers": ["customer_id", "customer_state"],
    "items": ["order_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"],
    "reviews": ["order_id", "review_score"],
    "sellers": ["seller_id", "seller_state"],
    "products": ["product_id", "product_category_name"],
    "categories": ["product_category_name", "product_category_name_english"],
    "payments": ["order_id", "payment_sequential", "payment_type", "payment_value"],
}


class OlistData:
    """Validated, local pandas data contract. No review text is retained."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.tables = self._load()
        self._validate()
        self._build_analytical_tables()

    def _load(self) -> dict[str, pd.DataFrame]:
        names = {
            "orders": "olist_orders_dataset.csv",
            "customers": "olist_customers_dataset.csv",
            "items": "olist_order_items_dataset.csv",
            "reviews": "olist_order_reviews_dataset.csv",
            "sellers": "olist_sellers_dataset.csv",
            "products": "olist_products_dataset.csv",
            "categories": "product_category_name_translation.csv",
            "payments": "olist_order_payments_dataset.csv",
        }
        tables = {name: pd.read_csv(self.data_dir / filename) for name, filename in names.items()}
        # Text/timestamps in reviews are outside the analytical contract.
        tables["reviews"] = tables["reviews"][["order_id", "review_score"]].copy()
        return tables

    def _validate(self) -> None:
        for name, required in REQUIRED_SCHEMAS.items():
            if name not in self.tables:
                raise ValueError(f"Missing table: {name}")
            missing = set(required) - set(self.tables[name].columns)
            if missing:
                raise ValueError(f"{name} missing required columns: {sorted(missing)}")
        for name in ("orders", "items", "reviews"):
            if self.tables[name]["order_id"].isna().any():
                raise ValueError(f"Null order_id in {name}")

    def _build_analytical_tables(self) -> None:
        orders = self.tables["orders"].copy()
        for col in ("order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"):
            orders[col] = pd.to_datetime(orders[col], errors="coerce")

        items = self.tables["items"].copy()
        items["shipping_limit_date"] = pd.to_datetime(items["shipping_limit_date"], errors="coerce")
        customers = self.tables["customers"].copy()
        sellers = self.tables["sellers"].copy()
        products = self.tables["products"].merge(self.tables["categories"], on="product_category_name", how="left")

        order_items = items.merge(orders[["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]], on="order_id", how="left")
        order_items = order_items.merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left")
        order_items = order_items.merge(sellers[["seller_id", "seller_state"]], on="seller_id", how="left")
        order_items = order_items.merge(products[["product_id", "product_category_name_english"]], on="product_id", how="left")

        reviews = self.tables["reviews"].groupby("order_id", as_index=False)["review_score"].mean()
        descriptive = orders.merge(reviews, on="order_id", how="left").merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left")
        descriptive["bad_review"] = descriptive["review_score"] <= 2
        descriptive["delivery_days"] = (descriptive["order_delivered_customer_date"] - descriptive["order_purchase_timestamp"]).dt.total_seconds() / 86400
        descriptive["estimated_days"] = (descriptive["order_estimated_delivery_date"] - descriptive["order_purchase_timestamp"]).dt.total_seconds() / 86400

        self.descriptive = descriptive
        self.order_items = order_items
        self.master = self._build_master(descriptive, order_items)

    def _build_master(self, descriptive: pd.DataFrame, order_items: pd.DataFrame) -> pd.DataFrame:
        """One grounded row per order for general exploratory analysis.

        Every column here is derived in pandas so the agent never has to
        calculate a number itself. Item-level attributes (category, seller
        state) are summarised to the order's first item; monetary totals are
        summed across the order.
        """
        master = descriptive[[
            "order_id", "customer_state", "order_status", "order_purchase_timestamp",
            "order_delivered_customer_date", "order_estimated_delivery_date",
            "delivery_days", "estimated_days", "review_score", "bad_review",
        ]].copy()

        ts = master["order_purchase_timestamp"]
        master["purchase_month"] = ts.dt.strftime("%Y-%m")
        master["purchase_year"] = ts.dt.year
        delivered = master["order_delivered_customer_date"]
        estimated = master["order_estimated_delivery_date"]
        master["is_late"] = (delivered > estimated).where(delivered.notna() & estimated.notna())

        # Order-level monetary and composition aggregates.
        item_agg = order_items.groupby("order_id").agg(
            price_total=("price", "sum"),
            freight_total=("freight_value", "sum"),
            n_items=("product_id", "count"),
            n_sellers=("seller_id", "nunique"),
        )
        first_item = (
            order_items.sort_values(["order_id"])
            .drop_duplicates("order_id")
            .set_index("order_id")[["product_category_name_english", "seller_state"]]
            .rename(columns={"product_category_name_english": "category", "seller_state": "seller_state"})
        )

        payments = self.tables["payments"]
        pay_total = payments.groupby("order_id")["payment_value"].sum().rename("order_value")
        pay_primary = (
            payments.sort_values("payment_sequential")
            .drop_duplicates("order_id")
            .set_index("order_id")["payment_type"]
            .rename("payment_type")
        )

        master = (
            master.merge(item_agg, on="order_id", how="left")
            .merge(first_item, on="order_id", how="left")
            .merge(pay_total, on="order_id", how="left")
            .merge(pay_primary, on="order_id", how="left")
        )
        return master

    def historical_join(self) -> pd.DataFrame:
        """Historical descriptive data only; not valid shipping-time prediction data."""
        return self.descriptive
