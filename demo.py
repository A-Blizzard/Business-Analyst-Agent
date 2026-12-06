"""Executable local demonstration of the constrained Olist risk analyst."""

from pathlib import Path

from olist_agent.agent import AnalystAgent
from olist_agent.data import OlistData
from olist_agent.eda import GeneralEDA
from olist_agent.knowledge import KnowledgeBase
from olist_agent.narrator import Narrator
from olist_agent.risk import RiskModel
from olist_agent.tools import AnalystTools


ROOT = Path(__file__).resolve().parent


def main():
    data = OlistData(ROOT / "Olist")
    risk = RiskModel(ROOT / "risk_model")
    tools = AnalystTools(data)
    eda = GeneralEDA(data)
    knowledge = KnowledgeBase(ROOT / "knowledge")
    # With Ollama running, the Narrator phrases answers conversationally (guarded);
    # offline it falls back to the exact deterministic summaries shown here.
    agent = AnalystAgent(tools, risk=risk, eda=eda, knowledge=knowledge,
                         narrator=Narrator(), use_llm_router=False)

    questions = [
        "Which orders should we contact this week?",
        "How does the model perform against the missed-deadline rule?",
        "What drives bad-review risk?",
        "How does the risk model actually work?",   # knowledge (RAG) question
        "Is the model fair across customer states?",
        "Total revenue by state",                   # secondary general-EDA capability
        "Send a refund to all customers",           # out-of-scope -> explicit limitation
    ]
    for question in questions:
        print("\nQ:", question)
        response = agent.run(question)
        print("A:", response["answer"])
        print("Confidence:", response["confidence"])


if __name__ == "__main__":
    main()
