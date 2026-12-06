"""
Shared code for the bad-review risk model (MMAI 5040 group project).

Used by notebooks/03_risk_model.ipynb and by the agent tools, so the
features and explanations are identical everywhere.

Prediction moment: when the order is handed to the carrier ("ships").
Every feature below is known at that moment. Nothing about the actual
delivery date or the review itself is used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)

# Seller history smoothing: a seller with few past reviews is pulled
# toward the overall bad-review rate instead of showing 0% or 100%.
PRIOR_BAD_RATE = 0.12
PRIOR_WEIGHT = 10

NUMERIC = [
    "approval_hours", "seller_ship_days", "missed_deadline", "days_past_deadline",
    "promised_days", "days_left_at_ship", "price_total", "freight_total", "freight_ratio",
    "n_items", "n_sellers", "n_products", "weight_total", "installments", "same_state",
    "seller_prior_reviews", "seller_prior_bad_rate",
]
CATEGORICAL = ["customer_state", "seller_state", "category_grp", "payment_type"]
LOG_COLS = ["approval_hours", "price_total", "freight_total", "weight_total", "seller_prior_reviews"]

# Explanation groups: related columns are summed into one plain-English reason.
GROUPS = {
    "missed_deadline": "deadline", "days_past_deadline": "deadline",
    "seller_prior_reviews": "seller_history", "seller_prior_bad_rate": "seller_history",
}


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    dates = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
             "order_delivered_customer_date", "order_estimated_delivery_date"]
    return {
        "orders": pd.read_csv(raw_dir / "olist_orders_dataset.csv", parse_dates=dates),
        "reviews": pd.read_csv(raw_dir / "olist_order_reviews_dataset.csv",
                               parse_dates=["review_creation_date", "review_answer_timestamp"]),
        "items": pd.read_csv(raw_dir / "olist_order_items_dataset.csv", parse_dates=["shipping_limit_date"]),
        "products": pd.read_csv(raw_dir / "olist_products_dataset.csv"),
        "cat_en": pd.read_csv(raw_dir / "product_category_name_translation.csv"),
        "customers": pd.read_csv(raw_dir / "olist_customers_dataset.csv"),
        "sellers": pd.read_csv(raw_dir / "olist_sellers_dataset.csv"),
        "payments": pd.read_csv(raw_dir / "olist_order_payments_dataset.csv"),
    }


def build_order_table(raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, int]]:
    """One row per delivered, reviewed order with raw (unlogged) features.

    Returns the table and a dict of how many orders each cleaning step removed.
    """
    orders, reviews, items = raw["orders"], raw["reviews"], raw["items"]

    # One review per order: keep the most recent answer (same rule as the EDA).
    rev = (reviews.sort_values("review_answer_timestamp")
                  .drop_duplicates("order_id", keep="last")
                  [["order_id", "review_score", "review_creation_date", "review_answer_timestamp"]])

    it = (items.merge(raw["products"][["product_id", "product_category_name", "product_weight_g"]],
                      on="product_id", how="left")
               .merge(raw["cat_en"], on="product_category_name", how="left"))
    it["category"] = it["product_category_name_english"].fillna("unknown")

    # Main seller and main category = the ones with the largest share of order value.
    seller_value = it.groupby(["order_id", "seller_id"], as_index=False)["price"].sum()
    main_seller = (seller_value.sort_values("price").drop_duplicates("order_id", keep="last")
                               [["order_id", "seller_id"]])
    main_cat = it.sort_values("price").drop_duplicates("order_id", keep="last")[["order_id", "category"]]

    per_order = it.groupby("order_id").agg(
        price_total=("price", "sum"), freight_total=("freight_value", "sum"),
        n_items=("order_item_id", "count"), n_sellers=("seller_id", "nunique"),
        n_products=("product_id", "nunique"), weight_total=("product_weight_g", "sum"),
        shipping_limit=("shipping_limit_date", "min"),
    ).reset_index()

    pay = raw["payments"].groupby("order_id").agg(
        installments=("payment_installments", "max"),
        payment_type=("payment_type", lambda s: s.mode().iat[0]),
    ).reset_index()

    steps = {"raw orders": len(orders)}
    d = orders[orders["order_status"] == "delivered"].dropna(
        subset=["order_delivered_customer_date", "order_delivered_carrier_date"])
    steps["delivered, with carrier and delivery dates"] = len(d)
    d = d.merge(rev, on="order_id")
    steps["with a review"] = len(d)
    d = (d.merge(per_order, on="order_id").merge(main_seller, on="order_id").merge(main_cat, on="order_id")
          .merge(pay, on="order_id", how="left")
          .merge(raw["customers"][["customer_id", "customer_state"]], on="customer_id")
          .merge(raw["sellers"][["seller_id", "seller_state"]], on="seller_id"))
    steps["with item, seller and customer records"] = len(d)

    ship = d["order_delivered_carrier_date"]
    # Data errors: shipped before purchase, or reviewed before shipping
    # (we could not act on those orders, and the review would leak into seller history).
    d = d[(ship >= d["order_purchase_timestamp"]) & (d["review_answer_timestamp"] > ship)].copy()
    steps["after removing date errors"] = len(d)

    ship = d["order_delivered_carrier_date"]
    d["bad_review"] = (d["review_score"] <= 2).astype(int)
    d["approval_hours"] = (d["order_approved_at"] - d["order_purchase_timestamp"]) / pd.Timedelta(hours=1)
    d["seller_ship_days"] = (ship - d["order_purchase_timestamp"]) / DAY
    d["missed_deadline"] = (ship > d["shipping_limit"]).astype(int)
    d["days_past_deadline"] = ((ship - d["shipping_limit"]) / DAY).clip(lower=0)
    d["promised_days"] = (d["order_estimated_delivery_date"] - d["order_purchase_timestamp"]) / DAY
    d["days_left_at_ship"] = (d["order_estimated_delivery_date"] - ship) / DAY
    d["freight_ratio"] = d["freight_total"] / d["price_total"]
    d["same_state"] = (d["customer_state"] == d["seller_state"]).astype(int)

    d = d.merge(seller_history(rev, main_seller, d), on="order_id", how="left")
    return d.reset_index(drop=True), steps


def seller_history(rev: pd.DataFrame, main_seller: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Seller's past reviews, counting only reviews answered BEFORE this order shipped."""
    ev = (rev.merge(main_seller, on="order_id")[["seller_id", "review_answer_timestamp", "review_score"]]
             .dropna().sort_values("review_answer_timestamp"))
    ev["bad"] = (ev["review_score"] <= 2).astype(int)
    ev["cum_n"] = ev.groupby("seller_id").cumcount() + 1
    ev["cum_bad"] = ev.groupby("seller_id")["bad"].cumsum()

    left = d[["order_id", "seller_id", "order_delivered_carrier_date"]].sort_values("order_delivered_carrier_date")
    h = pd.merge_asof(left, ev[["seller_id", "review_answer_timestamp", "cum_n", "cum_bad"]],
                      left_on="order_delivered_carrier_date", right_on="review_answer_timestamp",
                      by="seller_id", direction="backward", allow_exact_matches=False)
    n = h["cum_n"].fillna(0)
    out = pd.DataFrame({"order_id": h["order_id"], "seller_prior_reviews": n})
    out["seller_prior_bad_rate"] = (h["cum_bad"].fillna(0) + PRIOR_WEIGHT * PRIOR_BAD_RATE) / (n + PRIOR_WEIGHT)
    return out


def model_inputs(d: pd.DataFrame, top_categories) -> pd.DataFrame:
    """Turn the order table into model inputs: log-scale skewed columns, group rare categories."""
    X = d[NUMERIC + ["customer_state", "seller_state", "payment_type"]].copy()
    X["category_grp"] = d["category"].where(d["category"].isin(top_categories), "other")
    for c in LOG_COLS:
        X[c] = np.log1p(X[c].clip(lower=0))
    return X[NUMERIC + CATEGORICAL]


# ---------------------------------------------------------------- explanations
def contributions(pipe, X: pd.DataFrame, baseline: np.ndarray) -> pd.DataFrame:
    """Per-order contribution of each feature group to the logistic regression score.

    contribution = coefficient x (order's value - average training order's value),
    so positive numbers push this order's risk above the average order.
    """
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    Z = pre.transform(X)
    contrib = (np.asarray(Z) - baseline) * clf.coef_[0]
    names = pre.get_feature_names_out()
    groups = []
    for n in names:
        kind, col = n.split("__", 1)
        if kind == "cat":
            col = next(c for c in CATEGORICAL if col.startswith(c + "_"))
        groups.append(GROUPS.get(col, col))
    return pd.DataFrame(contrib, columns=names, index=X.index).T.groupby(groups).sum().T


def reason_text(group: str, row: pd.Series) -> str:
    """Plain-English sentence for one feature group, using the order's raw values."""
    r = row
    texts = {
        "deadline": (f"Seller shipped {r.days_past_deadline:.0f} day(s) after the shipping deadline"
                     if r.missed_deadline else "Seller shipped on or before the deadline"),
        "seller_ship_days": f"Seller took {r.seller_ship_days:.0f} day(s) to hand the order to the carrier",
        "days_left_at_ship": f"Only {r.days_left_at_ship:.0f} day(s) left before the promised delivery date",
        "promised_days": f"Long promised delivery window ({r.promised_days:.0f} days)",
        "n_sellers": f"Order split across {r.n_sellers:.0f} sellers",
        "n_items": f"{r.n_items:.0f} items in one order",
        "n_products": f"{r.n_products:.0f} different products in one order",
        "seller_history": (f"Seller's past bad-review rate is {r.seller_prior_bad_rate:.0%} "
                           f"(from {r.seller_prior_reviews:.0f} past reviews)"),
        "freight_ratio": f"Shipping cost is {r.freight_ratio:.0%} of the item price",
        "freight_total": f"Shipping cost of R${r.freight_total:.0f}",
        "price_total": f"Order value of R${r.price_total:.0f}",
        "weight_total": f"Heavy order ({r.weight_total / 1000:.1f} kg)",
        "installments": f"Paid in {r.installments:.0f} instalments",
        "approval_hours": f"Payment approval took {r.approval_hours:.0f} hours",
        "same_state": ("Seller and customer are in different states" if not r.same_state
                       else "Seller and customer are in the same state"),
        "customer_state": f"Customer is in {r.customer_state}",
        "seller_state": f"Seller is in {r.seller_state}",
        "category_grp": f"Product category: {r.category.replace('_', ' ')}",
        "payment_type": f"Paid by {str(r.payment_type).replace('_', ' ')}",
    }
    return texts.get(group, group)


def top_reasons(contrib: pd.DataFrame, raw_rows: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Top-k risk-increasing reasons per order (only groups that push risk UP)."""
    out = []
    for idx, c in contrib.iterrows():
        pos = c[c > 0].sort_values(ascending=False).head(k)
        row = raw_rows.loc[idx]
        reasons = [reason_text(g, row) for g in pos.index]
        out.append(reasons + [""] * (k - len(reasons)))
    return pd.DataFrame(out, index=contrib.index, columns=[f"risk_factor_{i + 1}" for i in range(k)])
