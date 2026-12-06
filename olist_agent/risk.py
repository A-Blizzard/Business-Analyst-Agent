"""Grounded accessors over the trained bad-review risk model (Max's baseline).

The agent is built around this predictive layer: a logistic-regression model
that scores each order's probability of a 1-2 star review at shipping time.
Every number here is read from the modelling workstream's exported artifacts
in ``risk_model/outputs/model/`` -- the agent never trains, rescales or
invents a score, and never exposes the evaluation-only ``actual_bad_review``
label.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# Evaluation-only columns that must never reach a user-facing answer.
LEAK_COLUMNS = ["actual_bad_review"]

# Friendly names for the logistic-regression feature groups / numeric columns.
NUMERIC_LABELS = {
    "seller_prior_bad_rate": "Seller's past bad-review rate",
    "seller_prior_reviews": "Seller's number of past reviews",
    "seller_ship_days": "Days the seller took to ship",
    "missed_deadline": "Seller missed the shipping deadline",
    "days_past_deadline": "Days shipped past the deadline",
    "promised_days": "Length of the promised delivery window",
    "days_left_at_ship": "Days left before the promised date at shipping",
    "freight_total": "Freight cost",
    "freight_ratio": "Freight as a share of item price",
    "price_total": "Order value",
    "n_items": "Items in the order",
    "n_sellers": "Sellers in the order",
    "n_products": "Distinct products in the order",
    "weight_total": "Order weight",
    "installments": "Payment instalments",
    "same_state": "Seller and customer in the same state",
    "approval_hours": "Hours to payment approval",
}
CAT_LABELS = {
    "customer_state": "Customer state",
    "seller_state": "Seller state",
    "category_grp": "Category",
    "payment_type": "Payment type",
}


def humanize_coefficient(name: str) -> str:
    """Turn a pipeline feature name (e.g. cat__customer_state_RJ) into prose."""
    kind, rest = name.split("__", 1) if "__" in name else ("num", name)
    if kind == "cat":
        for base, label in CAT_LABELS.items():
            if rest.startswith(base + "_"):
                value = rest[len(base) + 1:].replace("_", " ")
                return f"{label}: {value}"
        return rest.replace("_", " ")
    return NUMERIC_LABELS.get(rest, rest.replace("_", " "))


class RiskModel:
    """Read-only view of the exported risk-model results."""

    def __init__(self, base_dir: str | Path):
        self.base = Path(base_dir)
        self.model_dir = self.base / "outputs" / "model"
        self._loaded = False
        self.metrics: dict = {}
        self.scored = pd.DataFrame()       # user-facing: no leakage column
        self.capacity_curve = pd.DataFrame()
        self.comparison = pd.DataFrame()
        self.coefficients = pd.DataFrame()
        self.fairness = pd.DataFrame()
        self._load()

    # --------------------------------------------------------------- loading
    def _load(self) -> None:
        if not self.model_dir.exists():
            return
        try:
            scored = pd.read_csv(self.model_dir / "scored_test_orders.csv")
            # Strip evaluation-only labels before anything else can read them.
            self.scored = scored.drop(columns=[c for c in LEAK_COLUMNS if c in scored.columns])
            with open(self.model_dir / "test_metrics.json") as fh:
                self.metrics = json.load(fh)
            self.capacity_curve = pd.read_csv(self.model_dir / "capacity_curve_test.csv")
            self.comparison = pd.read_csv(self.model_dir / "model_comparison_validation.csv")
            self.coefficients = pd.read_csv(
                self.model_dir / "logistic_coefficients.csv", index_col=0
            )
            self.fairness = pd.read_csv(self.model_dir / "fairness_by_customer_state.csv")
            self._loaded = True
        except FileNotFoundError:
            self._loaded = False

    def available(self) -> bool:
        return self._loaded and not self.scored.empty

    def n_scored(self) -> int:
        return int(len(self.scored))

    # ----------------------------------------------------------------- tools
    def risk_list(self, capacity: int = 20) -> dict:
        """Rank the highest-risk orders within a contact capacity."""
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            return self._limitation("Capacity must be a positive integer (a number of orders to contact).")
        if not self.available():
            return self._limitation("No scored risk model is available; cannot rank orders or invent scores.")
        capacity = min(capacity, self.n_scored())

        cols = ["order_id", "risk_score", "risk_rank", "price_total",
                "customer_state", "seller_state", "category",
                "risk_factor_1", "risk_factor_2", "risk_factor_3"]
        cols = [c for c in cols if c in self.scored.columns]
        top = self.scored.sort_values("risk_rank").head(capacity)[cols]

        rows = []
        for r in top.itertuples(index=False):
            factors = [getattr(r, f) for f in ("risk_factor_1", "risk_factor_2", "risk_factor_3")
                       if hasattr(r, f) and isinstance(getattr(r, f), str) and getattr(r, f).strip()]
            rows.append({
                "order_id": r.order_id,
                "risk_score": round(float(r.risk_score), 4),
                "rank": int(r.risk_rank),
                "order_value_brl": round(float(r.price_total), 2),
                "customer_state": getattr(r, "customer_state", None),
                "top_factors": factors,
            })

        chart = {
            "type": "bar",
            "labels": [row["order_id"][:8] + "…" for row in rows[:20]],
            "values": [row["risk_score"] for row in rows[:20]],
            "metric_label": "model risk score",
            "dimension_label": "order",
            "is_rate": False,
            "title": f"Top {len(rows)} orders by predicted bad-review risk",
        }
        return {
            "ok": True, "tool": "risk_list", "capacity": capacity,
            "rows": rows, "chart": chart,
            "summary": (
                f"Ranked the {len(rows)} highest-risk open orders by the model's predicted "
                f"probability of a 1-2 star review. Highest risk is order {rows[0]['order_id'][:8]}… "
                f"at {rows[0]['risk_score']:.1%}. Every customer-facing action still needs manager approval."
            ),
            "source": ["risk_model/outputs/model/scored_test_orders.csv"],
        }

    def explain_order(self, order_id: str) -> dict:
        if not isinstance(order_id, str) or not order_id.strip():
            return self._limitation("A valid order_id is required to explain an order.")
        if not self.available():
            return self._limitation("No scored risk model is available.")
        match = self.scored[self.scored["order_id"] == order_id.strip()]
        if match.empty:
            return self._limitation("That order has no model score in the current scored set.")
        r = match.iloc[0]
        factors = [r[f] for f in ("risk_factor_1", "risk_factor_2", "risk_factor_3")
                   if f in match.columns and isinstance(r[f], str) and r[f].strip()]
        return {
            "ok": True, "tool": "explain_order", "order_id": order_id.strip(),
            "risk_score": round(float(r["risk_score"]), 4),
            "rank": int(r["risk_rank"]) if "risk_rank" in match.columns else None,
            "flagged_by_model": bool(r.get("flagged_by_model", False)),
            "top_factors": factors,
            "rows": [{"factor": f} for f in factors],
            "summary": (
                f"Order {order_id.strip()[:8]}… has a predicted bad-review risk of "
                f"{float(r['risk_score']):.1%}. The model's top factors: "
                + ("; ".join(factors) if factors else "none recorded")
                + ". These are the only reasons the model gives — no others are added."
            ),
            "source": ["risk_model/outputs/model/scored_test_orders.csv"],
        }

    def model_performance(self) -> dict:
        """H1 evidence: the model versus the missed-deadline rule at a fixed capacity."""
        if not self.metrics:
            return self._limitation("No model metrics are available.")
        m = self.metrics
        labels = ["Model precision", "Rule precision", "Model recall", "Rule recall"]
        values = [round(m["model_precision_at_K"], 4), round(m["rule_precision"], 4),
                  round(m["model_recall_at_K"], 4), round(m["rule_recall"], 4)]
        rows = [{"system": lab, "value": val} for lab, val in zip(labels, values)]
        chart = {
            "type": "bar", "labels": labels, "values": values,
            "metric_label": "precision / recall", "dimension_label": "system",
            "is_rate": True,
            "title": f"Model vs missed-deadline rule at {m['capacity_K']:,} contacts "
                     f"({m['capacity_share_of_orders']:.1%} of orders)",
        }
        guard = "passes" if m.get("guardrail_precision_at_least_rule") else "fails"
        return {
            "ok": True, "tool": "model_performance", "rows": rows, "chart": chart,
            "summary": (
                f"At {m['capacity_K']:,} contacts ({m['capacity_share_of_orders']:.1%} of orders), the "
                f"{m['model']} reaches {m['model_recall_at_K']:.1%} recall at {m['model_precision_at_K']:.1%} "
                f"precision, versus the missed-deadline rule's {m['rule_recall']:.1%} recall / "
                f"{m['rule_precision']:.1%} precision — catching {m['model_bad_reviews_reached']} vs "
                f"{m['rule_bad_reviews_reached']} bad reviews. ROC-AUC {m['roc_auc']:.2f}. "
                f"Precision guardrail {guard}."
            ),
            "source": ["risk_model/outputs/model/test_metrics.json"],
        }

    def capacity_curve_view(self) -> dict:
        """How many bad reviews are reached as the contact budget grows."""
        if self.capacity_curve.empty:
            return self._limitation("No capacity curve is available.")
        df = self.capacity_curve
        rows = [{"share_contacted": round(float(r.share_contacted), 3),
                 "contacts": int(r.contacts),
                 "bad_reviews_reached": int(r.bad_reviews_reached),
                 "precision": round(float(r.precision), 4),
                 "recall": round(float(r.recall), 4)} for r in df.itertuples(index=False)]
        chart = {
            "type": "line",
            "labels": [f"{int(r['share_contacted'] * 100)}%" for r in rows],
            "values": [r["recall"] for r in rows],
            "metric_label": "recall (share of bad reviews caught)",
            "dimension_label": "share of orders contacted",
            "is_rate": True,
            "title": "Recall vs share of orders contacted",
        }
        top = rows[-1]
        return {
            "ok": True, "tool": "capacity_curve", "rows": rows, "chart": chart,
            "summary": (
                f"As the contact budget grows the model catches more bad reviews: contacting "
                f"{int(top['share_contacted'] * 100)}% of orders reaches {top['recall']:.1%} of all bad "
                f"reviews at {top['precision']:.1%} precision. Precision falls as the budget widens."
            ),
            "source": ["risk_model/outputs/model/capacity_curve_test.csv"],
        }

    def risk_drivers(self, k: int = 12) -> dict:
        """Top global risk-increasing factors from the logistic-regression coefficients."""
        if self.coefficients.empty:
            return self._limitation("No model coefficients are available.")
        pos = self.coefficients[self.coefficients["coefficient"] > 0].sort_values("coefficient", ascending=False).head(k)
        rows = [{"factor": humanize_coefficient(idx), "coefficient": round(float(c), 4)}
                for idx, c in pos["coefficient"].items()]
        chart = {
            "type": "bar",
            "labels": [row["factor"] for row in rows],
            "values": [row["coefficient"] for row in rows],
            "metric_label": "model weight (log-odds)",
            "dimension_label": "risk factor",
            "is_rate": False,
            "title": "Top factors that raise predicted bad-review risk",
        }
        return {
            "ok": True, "tool": "risk_drivers", "rows": rows, "chart": chart,
            "summary": (
                "The factors that most increase predicted risk across all orders: "
                + ", ".join(row["factor"] for row in rows[:3])
                + ". These are global model weights, not the reasons for any single order."
            ),
            "source": ["risk_model/outputs/model/logistic_coefficients.csv"],
        }

    def fairness_view(self) -> dict:
        """Responsible-AI check: flag rate by customer state."""
        if self.fairness.empty:
            return self._limitation("No fairness breakdown is available.")
        df = self.fairness.sort_values("flag_rate", ascending=False)
        rows = [{"customer_state": r.customer_state,
                 "orders": int(r.orders),
                 "flag_rate": round(float(r.flag_rate), 4),
                 "bad_review_rate": round(float(r.bad_review_rate), 4),
                 "recall": round(float(r.recall), 4)} for r in df.itertuples(index=False)]
        chart = {
            "type": "bar",
            "labels": [row["customer_state"] for row in rows],
            "values": [row["flag_rate"] for row in rows],
            "metric_label": "share of orders flagged",
            "dimension_label": "customer state",
            "is_rate": True,
            "title": "Model flag rate by customer state",
        }
        hi, lo = rows[0], rows[-1]
        return {
            "ok": True, "tool": "fairness", "rows": rows, "chart": chart,
            "summary": (
                f"Flag rate varies by region: {hi['customer_state']} is flagged most ({hi['flag_rate']:.1%}) "
                f"and {lo['customer_state']} least ({lo['flag_rate']:.1%}). This is the responsible-AI check "
                f"for whether remote states are flagged unfairly; compare against each state's actual "
                f"bad-review rate before acting."
            ),
            "source": ["risk_model/outputs/model/fairness_by_customer_state.csv"],
        }

    @staticmethod
    def _limitation(message: str) -> dict:
        return {"ok": False, "limitation": message, "confidence": "not_available"}
