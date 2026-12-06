# Project goal and hypotheses

## Problem
Operations managers have many orders and many questions an analyst cannot answer instantly.
Bad reviews surface only after customers react. General LLMs do not fix this: given company
data they rewrite a fresh analysis each time and can state wrong numbers with confidence.
O-LIST is a constrained analyst agent for one business line: it flags orders likely to get a
1 or 2 star review at shipping time and prepares actions for a manager to approve.

## Objectives
- Business: help managers act on at-risk orders sooner, with routine answers on demand
  instead of waiting for reports.
- Analytics H1: a risk model beats the "contact orders whose seller missed the shipping
  deadline" rule at the same number of contacts.
- Analytics H2: a constrained agent completes routine analysis tasks more accurately and
  consistently than a general model, because every number comes from a tool, not the model.

## Why predict at shipping time
Olist emails the review survey on delivery or the estimated delivery date, so there is no time
to act afterwards. Predictions are made when an order ships. Only features known at shipping
are used; review text and post-shipping delivery outcomes are excluded to avoid leakage.

## Human in the loop
Every customer-facing action passes through the manager. The agent can draft an apology,
update or voucher offer, but it can never send a message or issue a refund.

## Responsible AI
No order data is sent to an outside API. The agent cites its sources, flags low confidence,
and can only describe risk factors the model actually produced. Flag rates are compared across
states to check that customers in remote regions are not flagged unfairly.
