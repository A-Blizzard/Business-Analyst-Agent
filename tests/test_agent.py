import json
from pathlib import Path

import pytest

from olist_agent.agent import AnalystAgent
from olist_agent.data import OlistData
from olist_agent.eda import GeneralEDA
from olist_agent.knowledge import KnowledgeBase
from olist_agent.narrator import collect_allowed, verify_grounding
from olist_agent.risk import RiskModel
from olist_agent.tools import AnalystTools

ROOT = Path(__file__).resolve().parents[1]


# Shared, slow-to-build fixtures (data load dominates the suite runtime).
@pytest.fixture(scope="session")
def data():
    return OlistData(ROOT / "Olist")


@pytest.fixture(scope="session")
def risk():
    return RiskModel(ROOT / "risk_model")


@pytest.fixture(scope="session")
def knowledge():
    # No embedder reachable in tests -> TF-IDF keyword mode (offline).
    return KnowledgeBase(ROOT / "knowledge")


@pytest.fixture(scope="session")
def agent(data, risk, knowledge):
    # narrator=None -> deterministic grounded text, no Ollama needed.
    return AnalystAgent(AnalystTools(data), risk=risk, eda=GeneralEDA(data),
                        knowledge=knowledge, use_llm_router=False)


# ----------------------------------------------------------- predictive core
def test_risk_model_loads_and_ranks(risk):
    assert risk.available() is True
    result = risk.risk_list(capacity=5)
    assert result["ok"] is True
    assert len(result["rows"]) == 5
    scores = [r["risk_score"] for r in result["rows"]]
    assert scores == sorted(scores, reverse=True)       # highest risk first
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert result["rows"][0]["top_factors"]             # plain-English factors present
    assert result["chart"]["type"] == "bar"


def test_risk_list_capacity_validated(risk):
    assert risk.risk_list(capacity=0)["ok"] is False
    assert risk.risk_list(capacity=True)["ok"] is False


def test_missing_risk_model_never_invents_scores(tmp_path):
    empty = RiskModel(tmp_path)
    assert empty.available() is False
    result = empty.risk_list(10)
    assert result["ok"] is False
    assert "No scored risk model" in result["limitation"]


def test_explain_uses_only_model_factors(risk):
    order_id = risk.scored.sort_values("risk_rank").iloc[0]["order_id"]
    result = risk.explain_order(order_id)
    assert result["ok"] is True
    assert result["top_factors"] and all(isinstance(f, str) for f in result["top_factors"])
    # Explanation factors come straight from the scored file, nothing invented.
    row = risk.scored[risk.scored["order_id"] == order_id].iloc[0]
    expected = [row[f] for f in ("risk_factor_1", "risk_factor_2", "risk_factor_3") if isinstance(row[f], str) and row[f].strip()]
    assert result["top_factors"] == expected


def test_evaluation_label_never_leaks(risk):
    # The actual outcome label must never be loaded or returned to a user.
    assert "actual_bad_review" not in risk.scored.columns
    blob = json.dumps(risk.risk_list(10)) + json.dumps(risk.explain_order(risk.scored.iloc[0]["order_id"]))
    assert "actual_bad_review" not in blob


def test_model_performance_echoes_metrics(risk):
    result = risk.model_performance()
    assert result["ok"] is True
    assert result["chart"]["type"] == "bar"
    assert result["chart"]["values"][0] == round(risk.metrics["model_precision_at_K"], 4)
    assert "recall" in result["summary"].lower()


def test_capacity_curve_is_a_line(risk):
    result = risk.capacity_curve_view()
    assert result["ok"] is True
    assert result["chart"]["type"] == "line"
    assert len(result["rows"]) > 0


def test_fairness_and_drivers_are_grounded(risk):
    fair = risk.fairness_view()
    assert fair["ok"] is True and fair["chart"]["type"] == "bar"
    drivers = risk.risk_drivers(k=8)
    assert drivers["ok"] is True
    assert all(row["coefficient"] > 0 for row in drivers["rows"])   # risk-increasing only


# ---------------------------------------------------------- agent routing
def test_agent_routes_core_risk_list(agent):
    response = agent.run("which orders should we contact this week?")
    assert response["confidence"] == "high"
    assert response["tool"] == "risk_list"
    assert response["chart"] is not None


def test_agent_routes_model_performance(agent):
    response = agent.run("how does the model perform against the rule?")
    assert response["tool"] == "model_performance"
    assert response["confidence"] == "high"


def test_agent_refuses_out_of_scope_without_fabricating(agent):
    response = agent.run("what is the capital of France")
    assert response["confidence"] == "not_available"
    assert response["chart"] is None


def test_unsupported_action_request_refuses(data):
    agent = AnalystAgent(AnalystTools(data))
    response = agent.run("send a refund and update every customer")
    assert response["tool_result"]["ok"] is False
    assert response["confidence"] == "not_available"


# ----------------------------------------------------- secondary EDA + tools
def test_outreach_requires_approval(data):
    order_id = data.descriptive.iloc[0]["order_id"]
    result = AnalystTools(data).draft_outreach(order_id)
    assert result["ok"] is True
    assert result["approval_required"] is True
    assert result["send_permitted"] is False
    assert result["refund_permitted"] is False


def test_describe_delivery_review_fixture(data):
    result = AnalystTools(data).describe("delivery_time_by_review")
    assert result["ok"] is True
    assert len(result["rows"]) == 2


def test_general_eda_revenue_by_state_is_grounded(data):
    result = GeneralEDA(data).run("customer_state", "total_revenue")
    assert result["ok"] is True
    assert result["chart"]["type"] == "bar"
    assert result["rows"][0]["customer_state"] == "SP"      # São Paulo tops revenue


def test_general_eda_rejects_unknown_catalog_entries(data):
    eda = GeneralEDA(data)
    assert eda.run("favorite_color", "total_revenue")["ok"] is False
    assert eda.run("customer_state", "profit_margin")["ok"] is False
    assert eda.run("customer_state", "order_count", top_n=999)["ok"] is False


# ----------------------------------------------------- RAG: retrieval + guard
def test_knowledge_base_loads_and_retrieves(knowledge):
    assert knowledge.available() is True
    assert len(knowledge.chunks) > 5
    assert knowledge.mode in ("keyword", "semantic")
    # Distinctive vocabulary so TF-IDF (offline) retrieves the right doc without stemming.
    hits = knowledge.retrieve("logistic regression coefficients and feature leakage", k=3)
    assert hits and any(h["source"] == "methodology.md" for h in hits)


def test_knowledge_ignores_off_topic_queries(knowledge):
    # Stopword-only / unrelated query should retrieve nothing relevant.
    assert knowledge.retrieve("what is the capital of France", k=3) == []


def test_number_guard_blocks_fabricated_figures():
    data_result = {"ok": True, "tool": "model_performance",
                   "summary": "recall 22.2% at 1,923 contacts", "rows": [{"value": 0.285}]}
    allowed = collect_allowed(data_result, "how good is the model", "none")
    # Grounded paraphrase passes.
    ok, _ = verify_grounding("It reaches about 22% recall across 1,923 contacts.", allowed)
    assert ok is True
    # A fabricated precision figure is caught.
    ok, offenders = verify_grounding("Precision is a stellar 95% on those orders.", allowed)
    assert ok is False and 95 in offenders


def test_agent_answers_knowledge_question_from_docs(agent):
    # No data tool matches -> knowledge fallback (deterministic, no LLM).
    response = agent.run("how does the risk model work?")
    assert response["confidence"] == "high"
    assert response["tool"] == "knowledge"
    assert response["source"]
    assert response["chart"] is None


def test_agent_knowledge_fallback_still_refuses_unknown(agent):
    response = agent.run("what is the capital of France")
    assert response["confidence"] == "not_available"
