from __future__ import annotations


ALLOWED_DESCRIPTIVES = {"delivery_time_by_review", "delivery_time_by_state", "review_rate_by_category", "bad_review_rate_by_state"}


class AnalystTools:
    """Supporting descriptive and drafting tools.

    Prediction is handled by :class:`olist_agent.risk.RiskModel`; these are the
    secondary, non-predictive tools: fixed descriptive comparisons and a
    manager-gated outreach drafter that can never send or refund.
    """

    def __init__(self, data):
        self.data = data

    def describe(self, analysis: str, state: str | None = None, limit: int = 10) -> dict:
        if analysis not in ALLOWED_DESCRIPTIVES:
            return self._limitation("Unsupported descriptive analysis")
        if limit < 1 or limit > 50:
            return self._limitation("Limit must be between 1 and 50")
        df = self.data.historical_join()
        if state:
            df = df[df["customer_state"].str.upper() == state.upper()]

        if analysis == "delivery_time_by_review":
            grouped = df.dropna(subset=["delivery_days", "bad_review"]).groupby("bad_review", dropna=False)["delivery_days"].agg(["count", "mean", "median"])
            rows = [{"review_group": "bad (1-2)" if bool(idx) else "other (3-5)", "order_count": int(row["count"]), "mean_days": round(float(row["mean"]), 2), "median_days": round(float(row["median"]), 2)} for idx, row in grouped.iterrows()]
        elif analysis == "delivery_time_by_state":
            grouped = df.dropna(subset=["customer_state", "delivery_days"]).groupby("customer_state")["delivery_days"].agg(["count", "mean"])
            rows = [{"customer_state": idx, "order_count": int(row["count"]), "mean_days": round(float(row["mean"]), 2)} for idx, row in grouped.sort_values("mean", ascending=False).head(limit).iterrows()]
        elif analysis == "review_rate_by_category":
            base = self.data.order_items.drop_duplicates("order_id").merge(df[["order_id", "bad_review"]], on="order_id", how="left")
            grouped = base.dropna(subset=["product_category_name_english", "bad_review"]).groupby("product_category_name_english")["bad_review"].agg(["count", "mean"])
            rows = [{"category": idx, "order_count": int(row["count"]), "bad_review_rate": round(float(row["mean"]), 4)} for idx, row in grouped.sort_values("mean", ascending=False).head(limit).iterrows()]
        else:
            grouped = df.dropna(subset=["customer_state", "bad_review"]).groupby("customer_state")["bad_review"].agg(["count", "mean"])
            rows = [{"customer_state": idx, "order_count": int(row["count"]), "bad_review_rate": round(float(row["mean"]), 4)} for idx, row in grouped.sort_values("mean", ascending=False).head(limit).iterrows()]

        return {"ok": True, "tool": "describe", "analysis": analysis, "rows": rows, "source": ["Olist/olist_orders_dataset.csv", "Olist/olist_order_reviews_dataset.csv", "Olist/olist_customers_dataset.csv"]}

    def draft_outreach(self, order_id: str, tone: str = "apology") -> dict:
        if not isinstance(order_id, str) or not order_id.strip():
            return self._limitation("A valid order_id is required")
        if tone not in {"apology", "update", "voucher_offer"}:
            return self._limitation("Tone must be apology, update, or voucher_offer")
        record = self.data.descriptive[self.data.descriptive["order_id"] == order_id]
        if record.empty:
            return self._limitation("Order is not present in the local Olist records")
        text = {
            "apology": "Hello, we're sorry for the concern about your order. We are reviewing it and can share an update with you.",
            "update": "Hello, we're checking the status of your order and will provide a clear update after manager review.",
            "voucher_offer": "Hello, we understand the concern about your order. We would like to have a manager review whether a voucher is appropriate.",
        }[tone]
        return {"ok": True, "tool": "draft_outreach", "order_id": order_id, "draft": text, "approval_required": True, "send_permitted": False, "refund_permitted": False, "source": ["Olist/olist_orders_dataset.csv"]}

    @staticmethod
    def _limitation(message: str) -> dict:
        return {"ok": False, "limitation": message, "confidence": "not_available"}
