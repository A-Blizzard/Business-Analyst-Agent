# Data dictionary

## Source
The public Olist Brazilian e-commerce dataset: about 100,000 orders from 2016 to 2018 across
linked tables for orders, reviews, items, payments, customers, sellers and products. O-LIST
reads only local copies; no data leaves the machine.

## Scored orders (risk_model/outputs/model/scored_test_orders.csv)
One row per scored test order:
- order_id: the order.
- risk_score: model probability of a 1-2 star review (0 to 1).
- risk_rank: 1 is the highest-risk order.
- flagged_by_model / flagged_by_rule: whether the model, or the missed-deadline rule, would
  contact this order within the capacity.
- risk_factor_1..3: the model's top plain-English reasons for this order.
- price_total, freight_total, customer_state, seller_state, category: order context.
- actual_bad_review: the true outcome. This is evaluation-only and is dropped on load; the
  agent never sees or reports it, so it cannot "cheat" by reading the answer.

## Order master (general EDA)
One row per order with: customer_state, seller_state, category, order_status, payment_type,
review_score, bad_review, purchase_month, purchase_year, delivery_days, is_late, order_value,
price_total, freight_total, n_items, n_sellers. Monetary totals are summed per order; category
and seller state are taken from the order's first item (a prototype simplification).

## Key terms
- delivery_days: days from purchase to delivery to the customer.
- is_late: delivered after the estimated delivery date.
- order_value: total paid (sum of payment values for the order).
- bad_review_rate: share of orders with a 1 or 2 star review.
