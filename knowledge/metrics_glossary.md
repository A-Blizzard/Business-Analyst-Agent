# Metrics and headline results

## Definitions
- Bad review: a review score of 1 or 2 stars.
- Contact capacity (K): how many orders the team can contact in a period. Metrics are reported
  at a fixed K so the model and the rule are compared at the same number of contacts.
- Precision at K: of the K orders contacted, the share that really get a bad review.
- Recall at K: of all bad reviews, the share the K contacts reach.
- ROC-AUC: ranking quality across all thresholds (0.5 is random, 1.0 is perfect).
- Average precision: area under the precision-recall curve.
- Guardrail: precision on contacted orders must stay at or above the missed-deadline rule's
  precision; otherwise the model is not worth using.

## Headline test results (May to August 2018, 25,034 orders)
At K = 1,923 contacts (7.7% of orders):
- Logistic regression: precision 28.5%, recall 22.2%, catching 548 of the bad reviews.
- Missed-deadline rule: precision 17.9%, recall 13.9%, catching 344 bad reviews.
- The model reaches ~60% more bad reviews than the rule at the same number of contacts.
- ROC-AUC 0.65, average precision 0.21. The precision guardrail passes.
- The test set had 2,468 bad reviews, a 9.9% bad-review rate.

## Capacity curve
As the contact budget grows the model catches more bad reviews but precision falls. Contacting
1% of orders gives ~45% precision and ~5% recall; 10% gives ~25% precision and ~26% recall;
30% gives ~16% precision and ~50% recall. The right budget depends on the value of a saved
review versus the cost of a contact and voucher.

## H1 conclusion
The model beats the missed-deadline rule on precision and recall at the same capacity, so H1
holds: the risk model is a better way to choose which orders to contact than the simple rule.
