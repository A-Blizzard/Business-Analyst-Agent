# Predicting bad reviews at shipping time (MMAI 5040 group project)

Flags Olist orders likely to receive a 1-2 star review when they ship, so a manager can approve outreach
before the customer reviews.

## Setup

1. Python 3.10+ and `pip install -r requirements.txt` (Google Colab also works).
2. Download the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
   and unzip all CSVs into `data/raw/`.
3. Run the notebooks in order from the project root or the `notebooks/` folder.

No API keys or credentials are needed.

## Contents

| Path | What it does |
|---|---|
| `notebooks/01_eda.py` | First exploratory look at review scores |
| `notebooks/02_proposal_findings.ipynb` | Numbers and charts used in the proposal |
| `notebooks/03_risk_model.ipynb` | Risk model: features, time-based split, logistic regression vs random forest, test vs the missed-deadline rule, explanations, fairness check, exports |
| `src/risk_model.py` | Shared feature and explanation code (used by the notebook and the agent tools) |
| `outputs/model/` | Model results, charts, scored test orders, capacity curve, saved model |
| `data/processed/orders_model_table.csv` | Cleaned one-row-per-order table (created by notebook 03) |

## Risk model outputs for the team

- `outputs/model/scored_test_orders.csv`: one row per test order (May-Aug 2018) with `risk_score`, `risk_rank`,
  `flagged_by_model`, `flagged_by_rule`, `risk_factor_1..3` (plain English), `price_total`, and `actual_bad_review`
  (for evaluation only: the agent should not show it).
- `outputs/model/capacity_curve_test.csv`: contacts, bad reviews reached, precision and recall from 1% to 30% of orders contacted.
- `outputs/model/test_metrics.json`: headline test numbers.
- `outputs/model/fairness_by_customer_state.csv` and `fairness_options.csv`: flag rates by state, and the comparison of
  the current model, a model without `customer_state`, and a per-state contact quota.
- `outputs/model/risk_model.joblib`: dict with `pipeline`, `explainer`, `baseline`, `top_categories`. To score new orders:
  build features with `risk_model.build_order_table`, then `risk_model.model_inputs(df, bundle["top_categories"])`,
  then `bundle["pipeline"].predict_proba(...)`. Load it with the same scikit-learn version, or re-run notebook 03.

## Data source

Olist. *Brazilian E-Commerce Public Dataset by Olist.* Kaggle. CC BY-NC-SA 4.0.
