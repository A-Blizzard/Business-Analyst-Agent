# How the risk model works

## Prediction moment
The model scores an order when it is handed to the carrier ("ships"). Every feature is known at
that moment; nothing about the actual delivery date or the review itself is used, to avoid
leakage. The target is a 1 or 2 star review (bad_review = 1).

## Models tried and chosen
Logistic regression (the explainable baseline) and random forest were both trained, using a
time-based split: train on the earliest orders, choose the model on a later validation window,
and test once on the most recent window (May to August 2018). On validation the models were
close, so logistic regression with C=0.01 was chosen for its explainability. The final model is
"Logistic regression (C=0.01)".

## Features
Numeric: approval_hours, seller_ship_days, missed_deadline, days_past_deadline, promised_days,
days_left_at_ship, price_total, freight_total, freight_ratio, n_items, n_sellers, n_products,
weight_total, installments, same_state, seller_prior_reviews, seller_prior_bad_rate.
Categorical: customer_state, seller_state, category_grp (rare categories grouped as "other"),
payment_type. Skewed numeric columns are log-scaled.

## Seller history (no leakage)
seller_prior_bad_rate and seller_prior_reviews count only reviews answered BEFORE the current
order shipped, joined with a backward as-of merge. A seller with few past reviews is smoothed
toward the overall bad-review rate (prior rate 0.12, weight 10) instead of showing 0% or 100%.

## Per-order explanations
For each order the model reports its top risk-increasing factors in plain English (for example
"Seller shipped 3 days after the deadline", "Order split across 2 sellers", "Seller's past
bad-review rate is 29% from 97 past reviews"). A factor's contribution is its coefficient times
the order's value minus the average training order's value, so positive factors push this order
above the average order. The explanation lists only factors the model used; it never adds a
reason the model did not give.

## Global risk drivers
Across all orders, the logistic-regression coefficients show which factors raise predicted risk
most: a higher seller past bad-review rate, higher freight cost, more sellers or items in one
order, longer seller shipping time, and certain customer states (for example RJ) increase risk;
being in the same state as the seller and some categories decrease it.
