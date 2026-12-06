# Fairness and responsible AI

## The check
Because customer_state is a model feature, the team checks whether some regions are flagged
more than others and whether that is justified by their actual bad-review rate.

## What the data shows
Flag rates vary by state. Rio de Janeiro (RJ) is flagged most, about 18%, and São Paulo (SP)
least, about 4.5%. RJ's actual bad-review rate (~12%) is higher than SP's (~9%), so part of the
gap reflects real risk, but RJ is flagged more than its bad-review rate alone would suggest.

## Options compared
- A. Current model (uses customer_state).
- B. Model without customer_state: similar overall precision and recall, more even across
  states, but lower recall in RJ.
- C. Current model with a per-state contact quota: raises recall in low-flagged states like SP
  at some cost to overall precision.
The choice is a business and ethics decision about how to balance overall accuracy against
even treatment across regions; the agent presents the trade-off rather than deciding it.

## Guardrails in the agent
- No order data is sent to any external service.
- The agent can draft outreach but never sends messages or issues refunds; a manager approves
  every customer-facing action.
- The evaluation-only actual outcome label is never exposed.
- Sensitivity analysis (voucher cost, contact cost, outreach success) must not be presented as
  proven causal outreach impact; the real effect is unknown because the data has no outreach.
