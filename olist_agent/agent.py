from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import requests

from .eda import DIMENSIONS, METRICS


class AnalystAgent:
    """Local-first orchestration for the constrained bad-review risk analyst.

    The agent is built around the predictive risk model: it ranks at-risk
    orders, explains a model score, reports how the model performs against the
    missed-deadline rule, shows global risk drivers and the fairness check, and
    drafts (never sends) outreach. General EDA is a secondary fallback. The
    model only routes and narrates; every number comes from a pandas/model tool.
    """

    def __init__(self, tools, risk=None, eda=None, knowledge=None, narrator=None, ollama_url: str = "http://127.0.0.1:11434", model: str = "llama3.2:latest", kokoro=None, use_llm_router: bool = True):
        self.tools = tools
        self.risk = risk
        self.eda = eda
        self.knowledge = knowledge
        self.narrator = narrator
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.kokoro = kokoro
        self.use_llm_router = use_llm_router

    # ------------------------------------------------------------------ routing
    def route(self, question: str) -> dict:
        q = question.lower().strip()

        # 1. Explain a specific order (needs an order_id).
        if re.search(r"\b(explain|why|what drove|reasons? for)\b", q) and re.search(r"[a-f0-9]{16,}", q):
            return {"tool": "explain_order", "arguments": {"order_id": re.findall(r"[a-f0-9]{16,}", q)[0]}}

        # 2. Draft outreach for a specific order (never sends / refunds).
        if any(p in q for p in ("draft", "outreach", "apology", "voucher", "message")) or (any(p in q for p in ("refund", "send")) and re.search(r"[a-f0-9]{16,}", q)):
            matches = re.findall(r"[a-f0-9]{16,}", q)
            if matches:
                tone = "voucher_offer" if "voucher" in q else ("update" if "update" in q else "apology")
                return {"tool": "draft_outreach", "arguments": {"order_id": matches[0], "tone": tone}}
            return {"tool": "limitation", "arguments": {"message": "A specific order_id is required to draft outreach; the agent can draft but never sends messages or issues refunds."}}

        # 2b. Hard refusal: actions the agent must never take (no knowledge fallback).
        if re.search(r"\b(send|refund|refunds|cancel|delete|dispatch|deactivate|overwrite)\b", q) or "issue a refund" in q:
            return {"tool": "refuse", "arguments": {"message": "I can't send messages, issue refunds, or change any record — a manager approves every customer-facing action. I can draft outreach for a specific order (give me its order_id), rank at-risk orders, or analyse reviews and the model."}}

        # 3. Model performance / the H1 comparison against the rule.
        perf_terms = ("how good", "how accurate", "perform", "performance", "precision", "recall", "roc", "auc", "evaluat")
        compare_terms = ("compare", "against", "versus", "vs ", "beat", "better than")
        rule_terms = ("rule", "deadline", "baseline", "model")
        if any(p in q for p in perf_terms) or (any(c in q for c in compare_terms) and any(r in q for r in rule_terms)):
            return {"tool": "model_performance", "arguments": {}}

        # 4. Capacity / "how many bad reviews if we contact X".
        if ("capacity" in q or "how many bad reviews" in q or "catch" in q or
                (("contact" in q or "budget" in q) and re.search(r"\d+\s*%|\bpercent\b", q))):
            return {"tool": "capacity_curve", "arguments": {}}

        # 5. Fairness / responsible-AI check.
        if any(p in q for p in ("fair", "bias", "biased", "unfair", "by region", "flag rate", "across state")):
            return {"tool": "fairness", "arguments": {}}

        # 6. Global risk drivers.
        if any(p in q for p in ("what drives", "drives risk", "risk factor", "risk driver", "what makes an order risky", "top risk factor", "what predicts", "coefficient", "what increases risk", "most predictive", "biggest factor")):
            return {"tool": "risk_drivers", "arguments": {}}

        # 7. The core use case: which orders to contact / rank by risk.
        if any(p in q for p in ("risk list", "which orders", "contact", "rank orders", "flagged", "at risk", "at-risk", "who should we", "triage", "highest risk", "riskiest")):
            capacity = self._parse_capacity(q)
            return {"tool": "risk_list", "arguments": {"capacity": capacity}}

        # 7b. Explanatory / conceptual questions go to the knowledge base, not the EDA
        # engine (which would otherwise map a "why/how" question to an unrelated metric).
        if self.knowledge is not None and self._is_knowledge_question(q):
            return {"tool": "knowledge_q", "arguments": {}}

        # 8. Secondary: general EDA.
        if self.eda is not None:
            intent = None
            if self.use_llm_router:
                intent = self._llm_eda_route(question)
            if intent is None:
                intent = self._keyword_eda_route(q)
            if intent is not None:
                return intent

        return {"tool": "limitation", "arguments": {"message": "That request is outside the agent's scope. Ask which orders to contact, why an order is risky, how the model performs against the rule, what drives risk, whether it's fair by state, or a general question about orders, revenue, delivery or reviews."}}

    _KNOWLEDGE_PATTERNS = [
        r"\bwhy\b",
        r"how (does|do) (it|this|the model|o-?list|the agent|you)\b.*\b(work|works|grounded|decide|choose|know)\b",
        r"how are you\b", r"how is .*\bgrounded\b",
        r"\bexplain\b", r"what (does|do) .*\bmean\b",
        r"\bwhat is a\b", r"\bdefinition of\b", r"\bdefine\b",
        r"what can you do", r"what do you do", r"who are you", r"\bmethodology\b",
        r"tell me about", r"how were you (built|made|trained)",
    ]

    def _is_knowledge_question(self, q: str) -> bool:
        return any(re.search(p, q) for p in self._KNOWLEDGE_PATTERNS)

    def _parse_capacity(self, q: str) -> int:
        pct = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
        if pct and self.risk is not None and self.risk.available():
            return max(1, round(float(pct.group(1)) / 100 * self.risk.n_scored()))
        top = re.search(r"\btop\s+(\d{1,4})\b", q)
        if top:
            return int(top.group(1))
        num = re.search(r"\b(\d{1,4})\b", q)
        return int(num.group(1)) if num else 20

    def _keyword_eda_route(self, q: str) -> dict | None:
        dimension = self._match_dimension(q)
        metric = self._match_metric(q)
        if dimension is None and metric is None:
            return None
        if metric is None:
            metric = "order_count"
        if dimension is None:
            dimension = "purchase_month" if any(w in q for w in ("trend", "over time", "monthly", "per month")) else "customer_state"
        top_n = int(next(iter(re.findall(r"\btop\s+(\d{1,2})\b", q)), 10))
        order = "asc" if any(w in q for w in ("lowest", "worst", "least", "bottom", "fewest")) else "desc"
        return {"tool": "general_eda", "arguments": {"dimension": dimension, "metric": metric, "top_n": top_n, "order": order}}

    @staticmethod
    def _match_dimension(q: str) -> str | None:
        if re.search(r"\bby review score|per review score|across review|by rating level", q):
            return "review_score"
        if "seller" in q and "state" in q:
            return "seller_state"
        if any(w in q for w in ("monthly", "per month", "by month", "over time", "trend")):
            return "purchase_month"
        if any(w in q for w in ("yearly", "per year", "by year", "annual", "each year")):
            return "purchase_year"
        if any(w in q for w in ("category", "categories", "product type")):
            return "category"
        if "payment" in q or "boleto" in q or "credit card" in q:
            return "payment_type"
        if "status" in q:
            return "order_status"
        if "state" in q or "region" in q:
            return "customer_state"
        return None

    @staticmethod
    def _match_metric(q: str) -> str | None:
        if any(w in q for w in ("bad review", "1 or 2 star", "1-2 star", "negative review", "low rating", "poor review")):
            return "bad_review_rate"
        if any(w in q for w in ("late", "on time", "on-time", "missed deadline", "delay", "delayed")):
            return "late_delivery_rate"
        if any(w in q for w in ("revenue", "sales", "total value", "gross")):
            return "total_revenue"
        if any(w in q for w in ("average order value", "aov", "order value", "average spend", "avg spend")):
            return "avg_order_value"
        if any(w in q for w in ("delivery", "shipping time", "how long", "ship time", "lead time")):
            return "avg_delivery_days"
        if "freight" in q:
            return "avg_freight"
        if any(w in q for w in ("average review", "avg review", "mean review", "review score", "rating", "satisfaction")):
            return "avg_review_score"
        if any(w in q for w in ("items per order", "basket size", "items in")):
            return "avg_items"
        if any(w in q for w in ("how many orders", "number of orders", "order count", "order volume", "volume", "count of orders", "orders")):
            return "order_count"
        return None

    def _llm_eda_route(self, question: str) -> dict | None:
        dims = ", ".join(DIMENSIONS)
        mets = ", ".join(METRICS)
        prompt = (
            "You route a business question to a grounded analytics engine. "
            "Choose exactly one dimension to group by and one metric to compute. "
            f"Dimensions: {dims}. Metrics: {mets}. "
            "If the question cannot be answered with these, reply exactly {\"tool\":\"none\"}. "
            "Reply with ONLY compact JSON like {\"dimension\":\"customer_state\",\"metric\":\"total_revenue\"}. "
            f"Question: {question}"
        )
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False, "format": "json"},
                timeout=12,
            )
            response.raise_for_status()
            parsed = json.loads(response.json().get("response", ""))
        except Exception:
            return None
        if parsed.get("tool") == "none":
            return None
        dimension, metric = parsed.get("dimension"), parsed.get("metric", "order_count")
        if dimension not in DIMENSIONS or metric not in METRICS:
            return None
        return {"tool": "general_eda", "arguments": {"dimension": dimension, "metric": metric, "top_n": 10, "order": "desc"}}

    # -------------------------------------------------------------------- running
    _RISK_TOOLS = {"risk_list", "explain_order", "model_performance", "capacity_curve", "risk_drivers", "fairness"}
    _NARRATABLE = _RISK_TOOLS | {"general_eda", "describe", "knowledge"}

    def run(self, question: str, history: list | None = None) -> dict:
        intent = self.route(question)
        tool, args = intent["tool"], intent.get("arguments", {})

        # Retrieve supporting documentation for any question (hybrid context).
        passages = self.knowledge.retrieve(question, k=3) if self.knowledge is not None else []

        if tool in self._RISK_TOOLS and self.risk is not None:
            result = getattr(self.risk, _RISK_METHOD[tool])(**args)
        elif tool == "general_eda" and self.eda is not None:
            result = self.eda.run(**args)
        elif tool == "describe":
            result = self.tools.describe(**args)
        elif tool == "draft_outreach":
            result = self.tools.draft_outreach(**args)
        elif tool in self._RISK_TOOLS and self.risk is None:
            result = {"ok": False, "limitation": "The risk model is not loaded, so this prediction tool is unavailable.", "confidence": "not_available"}
        elif tool == "refuse":
            # A disallowed action: refuse firmly, never route to the knowledge base.
            result = {"ok": False, "limitation": args.get("message", "Out of scope"), "confidence": "not_available"}
        elif tool == "knowledge_q":
            # Explanatory question: answer from docs only (no data tool, no numbers).
            result = self._knowledge_result(passages) or {"ok": False, "limitation": "I don't have documentation on that yet.", "confidence": "not_available"}
        else:
            # No data tool matched: answer from the knowledge base if it has something relevant.
            result = self._knowledge_result(passages) or {"ok": False, "limitation": args.get("message", "Insufficient evidence"), "confidence": "not_available"}

        # Numbers for the narrator come only from a data tool, never from the knowledge path.
        data_result = result if (result.get("ok") and result.get("tool") != "knowledge") else None
        text, conversational = self._answer_text(question, result, data_result, passages, history)

        response = {
            "answer": text,
            "conversational": conversational,
            "tool": result.get("tool"),
            "tool_result": result,
            "chart": result.get("chart"),
            "rows": result.get("rows"),
            "source": result.get("source"),
            "doc_sources": [p["label"] for p in passages] if (result.get("ok")) else [],
            "confidence": "high" if result.get("ok") else "not_available",
            "limitations": [] if result.get("ok") else [result.get("limitation", "Insufficient evidence")],
            "spoken_script": self._spoken_script(text),
            "audio_path": None,
        }
        if self.kokoro:
            try:
                response["audio_path"] = self.kokoro.synthesize(response["spoken_script"])
            except Exception:
                response["audio_path"] = None
        return response

    def _knowledge_result(self, passages: list) -> dict | None:
        """Build a grounded answer from retrieved docs when no data tool fits."""
        if not passages:
            return None
        floor = 0.42 if (self.knowledge and self.knowledge.mode == "semantic") else 0.08
        if passages[0]["score"] < floor:
            return None
        top = passages[0]["text"]
        # A trimmed extractive summary is the deterministic fallback; the LLM makes it conversational.
        body = re.sub(r"^#+\s.*\n", "", top).strip()
        summary = " ".join(body.split())
        if len(summary) > 480:
            summary = summary[:480].rsplit(" ", 1)[0] + "…"
        return {"ok": True, "tool": "knowledge", "summary": summary, "rows": None, "chart": None,
                "source": sorted({p["source"] for p in passages})}

    def _answer_text(self, question, result, data_result, passages, history) -> tuple[str, bool]:
        if not result.get("ok"):
            return ("Limitation: " + result.get("limitation", "Insufficient evidence"), False)
        deterministic = self._deterministic_text(result)
        # Conversational narration (LLM), guarded; fall back to the exact summary on any failure.
        if self.narrator is not None and result.get("tool") in self._NARRATABLE:
            narr = self.narrator.narrate(question, data_result, passages, history)
            if narr.get("text"):
                return (narr["text"], True)
        return (deterministic, False)

    @staticmethod
    def _deterministic_text(result: dict) -> str:
        if result.get("tool") == "draft_outreach":
            return (f"Here is a draft for manager approval (nothing is sent, no refund is issued):\n\n"
                    f"“{result.get('draft', '')}”")
        if result.get("summary"):
            return result["summary"]
        return f"Approved {result.get('tool')} result with {len(result.get('rows') or [])} cited rows."

    def _spoken_script(self, text: str) -> str:
        sentence = re.split(r"(?<=[.!?])\s+", text.strip())
        return " ".join(sentence[:2])[:500]


_RISK_METHOD = {
    "risk_list": "risk_list",
    "explain_order": "explain_order",
    "model_performance": "model_performance",
    "capacity_curve": "capacity_curve_view",
    "risk_drivers": "risk_drivers",
    "fairness": "fairness_view",
}


class KokoroAdapter:
    """Optional local text-to-speech; text output never depends on it.

    The Kokoro pipeline (and its model) is loaded once on first use and
    reused, so only the first spoken reply pays the load cost. Each reply is
    written to a uniquely named file so the browser never plays a stale cache.
    """

    def __init__(self, voice: str = "af_heart", output_dir: str = "audio"):
        self.voice = voice
        self.output_dir = Path(output_dir)
        self._pipeline = None

    @staticmethod
    def available() -> bool:
        import importlib.util as u
        return bool(u.find_spec("kokoro") and u.find_spec("soundfile"))

    def _get_pipeline(self):
        if self._pipeline is None:
            from kokoro import KPipeline
            self._pipeline = KPipeline(lang_code="a")
        return self._pipeline

    def synthesize(self, script: str) -> str:
        if not script.strip():
            raise RuntimeError("Empty script")
        import soundfile as sf
        self.output_dir.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex[:12]
        output_path = self.output_dir / f"reply_{token}.wav"
        pipeline = self._get_pipeline()
        audio = pipeline(script, voice=self.voice)
        sf.write(output_path, next(iter(audio))[2], 24000)
        return str(output_path)
