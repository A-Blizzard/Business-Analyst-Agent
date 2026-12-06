"""General exploratory-data-analysis engine over the Olist order master.

The agent is allowed to pick a dimension and a metric from the catalogues
below; the numbers are always computed here in pandas. This keeps the
prototype broad enough to answer open EDA questions across the business
while preserving the proposal's core guardrail: the model never calculates,
it only routes and narrates.
"""
from __future__ import annotations

import pandas as pd


# Dimension name -> (column, is_time, human label)
DIMENSIONS: dict[str, tuple[str, bool, str]] = {
    "customer_state": ("customer_state", False, "customer state"),
    "seller_state": ("seller_state", False, "seller state"),
    "category": ("category", False, "product category"),
    "order_status": ("order_status", False, "order status"),
    "payment_type": ("payment_type", False, "payment type"),
    "review_score": ("review_score", False, "review score"),
    "purchase_month": ("purchase_month", True, "month"),
    "purchase_year": ("purchase_year", True, "year"),
}

# Metric name -> (column, aggregation, is_rate, round, human label)
METRICS: dict[str, tuple[str | None, str, bool, int, str]] = {
    "order_count": (None, "size", False, 0, "number of orders"),
    "total_revenue": ("order_value", "sum", False, 2, "total revenue (BRL)"),
    "avg_order_value": ("order_value", "mean", False, 2, "average order value (BRL)"),
    "avg_delivery_days": ("delivery_days", "mean", False, 2, "average delivery days"),
    "avg_freight": ("freight_total", "mean", False, 2, "average freight (BRL)"),
    "avg_review_score": ("review_score", "mean", False, 2, "average review score"),
    "bad_review_rate": ("bad_review", "mean", True, 4, "bad review rate (1-2 stars)"),
    "late_delivery_rate": ("is_late", "mean", True, 4, "late delivery rate"),
    "avg_items": ("n_items", "mean", False, 2, "average items per order"),
}


class GeneralEDA:
    """Grounded group-by analytics over one order-level master frame."""

    MAX_TOP_N = 50

    def __init__(self, data):
        self.master = data.master

    def catalog(self) -> dict:
        return {
            "dimensions": {k: v[2] for k, v in DIMENSIONS.items()},
            "metrics": {k: v[4] for k, v in METRICS.items()},
        }

    def run(self, dimension: str, metric: str = "order_count", top_n: int = 10, order: str = "desc") -> dict:
        if dimension not in DIMENSIONS:
            return self._limitation(f"Unknown dimension '{dimension}'. Allowed: {sorted(DIMENSIONS)}")
        if metric not in METRICS:
            return self._limitation(f"Unknown metric '{metric}'. Allowed: {sorted(METRICS)}")
        if not isinstance(top_n, int) or isinstance(top_n, bool) or not 1 <= top_n <= self.MAX_TOP_N:
            return self._limitation(f"top_n must be an integer between 1 and {self.MAX_TOP_N}")

        col, is_time, dim_label = DIMENSIONS[dimension]
        value_col, agg, is_rate, ndigits, metric_label = METRICS[metric]

        df = self.master.dropna(subset=[col])
        if value_col is not None:
            df = df.dropna(subset=[value_col])
        if df.empty:
            return self._limitation("No rows available for this dimension/metric combination")

        grouped = df.groupby(col)
        if agg == "size":
            series = grouped.size()
        else:
            series = getattr(grouped[value_col], agg)()
        counts = grouped.size()

        frame = pd.DataFrame({"value": series, "n": counts}).reset_index()
        frame = frame.rename(columns={col: "group"})

        if is_time:
            frame = frame.sort_values("group")  # chronological
        else:
            frame = frame.sort_values("value", ascending=(order == "asc")).head(top_n)

        frame["value"] = frame["value"].round(ndigits)
        if ndigits == 0:
            frame["value"] = frame["value"].astype(int)

        rows = [
            {dimension: _clean(r.group), metric: _num(r.value), "order_count": int(r.n)}
            for r in frame.itertuples(index=False)
        ]

        chart = {
            "type": "line" if is_time else "bar",
            "labels": [str(r[dimension]) for r in rows],
            "values": [r[metric] for r in rows],
            "metric_label": metric_label,
            "dimension_label": dim_label,
            "is_rate": is_rate,
            "title": f"{metric_label.title()} by {dim_label}",
        }

        return {
            "ok": True,
            "tool": "general_eda",
            "dimension": dimension,
            "metric": metric,
            "rows": rows,
            "chart": chart,
            "summary": _summary(rows, dimension, metric, metric_label, dim_label, is_rate, is_time),
            "source": ["Olist order-level master (orders, items, payments, reviews, customers, sellers)"],
        }

    @staticmethod
    def _limitation(message: str) -> dict:
        return {"ok": False, "limitation": message, "confidence": "not_available"}


def _clean(value):
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _num(value):
    f = float(value)
    return int(f) if f.is_integer() else round(f, 4)


def _summary(rows, dimension, metric, metric_label, dim_label, is_rate, is_time) -> str:
    if not rows:
        return "No groups matched."
    top = rows[0]
    val = top[metric]
    shown = f"{val:.1%}" if is_rate else (f"{val:,}" if isinstance(val, int) else f"{val:,.2f}")
    lead = "earliest" if is_time else "highest"
    return (
        f"{metric_label.title()} by {dim_label}: {len(rows)} groups. "
        f"{lead.title()} shown is {top[dimension]} at {shown} (n={top['order_count']:,} orders)."
    )
