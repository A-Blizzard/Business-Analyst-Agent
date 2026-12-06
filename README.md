# Business-Analyst-Agent

Operations managers have a lot of data and a lot of questions that cannot be answered or analyzed instantaneously by an
analyst. Problems like bad reviews surface only after customers react. General AI tools or frontier LLMs do not fix this
problem either; even when given company data, they write a new analysis each time and can state wrong numbers with
confidence. We propose a constrained analyst agent for one business line, starting with a use case that flags orders likely to
get a 1 or 2 star review and prepares actions for a manager to approve.



see this video tutorial on how our selected tts model works
https://www.youtube.com/watch?v=tl1wvZXlj0I

## Constrained Olist analyst implementation

A local-first analyst **built around the predictive bad-review risk model** (the modelling workstream's logistic-regression baseline). It flags the orders most likely to earn a 1–2★ review at shipping time, explains each flag in plain English, and shows how the model performs against the "seller missed the shipping deadline" rule (hypothesis H1). Ollama/Llama 3.2 is used only to route and narrate; every number comes from the model or a pandas tool — the model cannot query, mutate, send, or issue refunds (hypothesis H2).

A **general EDA engine** remains as a secondary capability for open questions across the business (revenue, delivery, reviews, categories, states, trends).

### The risk-model baseline

The trained model and its outputs live in `risk_model/` (unzipped from the modelling workstream). The agent reads the exported results — it does not retrain or rescale:

- `risk_model/outputs/model/scored_test_orders.csv` — one row per scored order with `risk_score`, `risk_rank`, `flagged_by_model/rule`, and `risk_factor_1..3` in plain English. The evaluation-only `actual_bad_review` label is dropped on load and **never** reaches an answer.
- `test_metrics.json`, `capacity_curve_test.csv`, `model_comparison_validation.csv`, `logistic_coefficients.csv`, `fairness_by_customer_state.csv` — the metrics, curves, drivers and fairness check the agent cites.
- `risk_model.joblib` — the saved pipeline (available for optional live scoring; the prototype uses the precomputed scores).

### Conversational layer (RAG + grounding guard)

Answers are phrased conversationally by a local LLM (Ollama / llama3.2) that reads two grounded sources and nothing else:

- **DATA** — the tool's exact result. The only place numbers may come from.
- **KNOWLEDGE** — documentation passages retrieved from `knowledge/*.md` (proposal, methodology, data dictionary, metrics glossary, fairness notes, agent guide). The only place "how / why" claims may come from.

This is a deliberate split: structured numbers stay with the tools (which *are* the retrieval step for figures); only unstructured knowledge is embedded. Retrieval uses local **Ollama embeddings** (`nomic-embed-text`) with in-memory cosine search, cached to `knowledge/.index.json`; if Ollama is down it falls back to a dependency-free TF-IDF score, so the knowledge path never hard-fails.

A **number guard** then checks the LLM's draft: every figure in it must trace back to the DATA (or retrieved passages / the question); any fabricated number is rejected and the answer falls back to the exact deterministic summary. That is the H2 grounding guarantee, enforced at generation time. Conversation history is kept per session for follow-ups ("why?", "what about RJ?"). When Ollama is off, the app serves the exact deterministic summaries instead.

### Web UI (O-LIST)

A minimal local chat UI: a near-black page, an `O-LIST` greeting, and a single text box. Answers render as grounded text plus a cited source, and a chart is drawn (self-contained canvas — no external scripts, no data leaves the machine) whenever the result has something to plot.

```sh
.venv/bin/python app.py      # then open http://127.0.0.1:5000
```

Ollama is optional: the server probes for it at startup and falls back to deterministic keyword routing when it is absent, so the demo runs instantly offline.

Try: *"Which orders should we contact this week?"*, *"How does the model compare to the missed-deadline rule?"*, *"What drives bad-review risk?"*, *"Is the model fair across states?"*, *"How many bad reviews do we catch at 10% contacted?"*.

### Setup

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
ollama serve             # optional — conversational narration + embeddings; app works without it
ollama pull llama3.2     # conversational narrator + routing
ollama pull nomic-embed-text   # semantic retrieval for the knowledge base (RAG)
.venv/bin/python demo.py
.venv/bin/python app.py
.venv/bin/python -m pytest -q
```

The data directory is `Olist/`. Source CSV review text and post-shipping delivery outcomes are not included in risk feature construction. Historical delivery/review joins are explicitly separated from shipping-time model inputs.

### Approved tools

**Predictive core** (`olist_agent/risk.py`, reads the baseline above):

- `risk_list(capacity)`: ranks the highest-risk orders within a contact budget (a count, or a `%` of scored orders), each with its top-3 plain-English factors. The proposal's #1 use case.
- `explain_order(order_id)`: the model's score and its top-3 factors for one order — only the reasons the model gives, nothing invented.
- `model_performance()`: H1 evidence — model vs the missed-deadline rule at the fixed capacity (precision, recall, ROC-AUC, guardrail).
- `capacity_curve()`: bad reviews reached / precision / recall as the contact budget widens from 1% to 30%.
- `risk_drivers()`: the global factors that most raise predicted risk (logistic-regression coefficients).
- `fairness()`: flag rate by customer state — the responsible-AI check.

**Secondary** (`olist_agent/tools.py`, `olist_agent/eda.py`):

- `general_eda(dimension, metric)`: grounded group-by analytics across the business. Dimensions: `customer_state`, `seller_state`, `category`, `order_status`, `payment_type`, `review_score`, `purchase_month`, `purchase_year`. Metrics: `order_count`, `total_revenue`, `avg_order_value`, `avg_delivery_days`, `avg_freight`, `avg_review_score`, `bad_review_rate`, `late_delivery_rate`, `avg_items`.
- `draft_outreach(order_id, tone)`: writes text without send or refund permission; manager approval is mandatory.

Anything that names no recognised risk intent, metric or dimension (including out-of-scope action requests) returns an explicit limitation rather than an invented number.

### Kokoro (optional)

Install the local Kokoro and soundfile dependencies separately if needed. The adapter receives only the approved, short spoken script and graceful TTS failure never blocks the text result:

```python
from olist_agent.agent import AnalystAgent, KokoroAdapter
agent = AnalystAgent(to_tools, kokoro=KokoroAdapter())
```

### Responsible use

- No external API receives order data or prompts.
- Ollama is local, but operator prompts and tool results stay on the machine.
- The agent cannot write files through a tool, change scores, send customer messages, or issue refunds.
- Every outreach draft remains `approval_required=True` and `send_permitted=False`.
- The evaluation-only `actual_bad_review` outcome label is dropped when the scored file loads and never reaches an answer, so the agent cannot "cheat" by reading the truth it is meant to predict.
- Flag rates vary by region (see `fairness()`); compare against each state's actual bad-review rate before acting, and do not present the sensitivity analysis as causal outreach impact.
