# What O-LIST can and cannot do

## What you can ask
- Which orders to contact this week, or the top-N / top-X% highest-risk orders.
- Why a specific order is risky (give an order_id): the model's top factors for that order.
- How the model performs, and how it compares to the missed-deadline rule (hypothesis H1).
- How many bad reviews are caught as the contact budget widens (the capacity curve).
- What drives bad-review risk overall (the global model factors).
- Whether the model is fair across customer states.
- Draft an apology, status update or voucher offer for a specific order (manager approves).
- General business EDA: revenue, orders, delivery days, freight, review scores, bad-review
  rate and late-delivery rate, grouped by state, seller state, category, order status, payment
  type, review score, month or year.

## What it will not do
- It never sends a message, issues a refund, or changes any record or score.
- It never states a number it did not get from a tool or model output; numbers are computed,
  not guessed. If it cannot answer from the data it says so instead of inventing an answer.
- It does not add risk reasons the model did not produce.
- It does not reveal the evaluation-only true-outcome label.

## How answers are grounded
Numbers come from the risk model's exported results or from pandas queries over the Olist data.
Explanations of how things work come from the project's documentation. A language model only
phrases the answer conversationally; a check rejects any figure that does not trace back to the
underlying data.
