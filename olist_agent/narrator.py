"""Conversational narration over grounded context, with a number guard.

A local LLM (Ollama / llama3.2) phrases the answer naturally from two sources:
the DATA block (the tool's exact result -- the only place numbers may come
from) and the KNOWLEDGE block (retrieved documentation -- the only place
"how/why" claims may come from). Before the draft is accepted, a guard checks
that every number in it traces back to the allowed context; if any figure is
fabricated, the draft is rejected and the caller falls back to the exact
deterministic summary. This preserves the project's H2 grounding guarantee.
"""
from __future__ import annotations

import json
import re

import requests

SYSTEM_PROMPT = (
    "You are O-LIST, a constrained operations analyst for an e-commerce team. "
    "Answer in a natural, conversational tone, briefly (2-4 sentences). Rules you must follow:\n"
    "1. Use ONLY numbers that appear in the DATA block. Never invent a number, never compute a "
    "new one, and do not state a figure the DATA does not contain.\n"
    "2. Base any explanation of how or why things work on the KNOWLEDGE block. If neither block "
    "supports a claim, say you don't have that information rather than guessing.\n"
    "3. You can draft outreach, but always note a manager approves it; you never send messages "
    "or issue refunds, and you never reveal the true review outcome label.\n"
    "Write like a helpful analyst talking to a manager, not like a report."
)

_NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(%?)")


def _parse_numbers(text: str) -> list[tuple[float, bool]]:
    out = []
    for raw, pct in _NUM_RE.findall(text):
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        out.append((val, pct == "%"))
    return out


def collect_allowed(*texts_or_objs) -> set[float]:
    """Every numeric value the reply is allowed to mention, with rate/percent twins."""
    allowed: set[float] = set()
    for item in texts_or_objs:
        blob = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False, default=str)
        for val, _pct in _parse_numbers(blob):
            allowed.add(round(val, 6))
            if 0 < val < 1:
                allowed.add(round(val * 100, 6))     # 0.285 -> 28.5
            if val > 1:
                allowed.add(round(val / 100, 6))      # 1923 -> 19.23 (harmless)
    return allowed


def _matches(candidate: float, allowed: set[float]) -> bool:
    for a in allowed:
        if abs(candidate - a) <= max(0.01, 0.02 * abs(a)):
            return True
    return False


def verify_grounding(text: str, allowed: set[float]) -> tuple[bool, list[float]]:
    """True if every number in `text` traces to `allowed` context. Returns offenders."""
    offenders = []
    for val, pct in _parse_numbers(text):
        candidates = {val}
        if pct:
            candidates.add(val / 100)
        else:
            candidates.add(val * 100)
            # Small counts/ordinals (top 3, 1-2 star, 2 sellers) are fine when not a percentage.
            if val <= 12 and float(val).is_integer():
                continue
            if 2000 <= val <= 2099 and float(val).is_integer():  # years
                continue
        if not any(_matches(c, allowed) for c in candidates):
            offenders.append(val)
    return (len(offenders) == 0, offenders)


def _compact(tool_result: dict | None) -> str:
    if not tool_result or not tool_result.get("ok"):
        return "none"
    keep = {k: v for k, v in tool_result.items() if k in (
        "tool", "summary", "capacity", "dimension", "metric", "order_id", "risk_score", "rank",
        "flagged_by_model", "top_factors")}
    rows = tool_result.get("rows")
    if isinstance(rows, list):
        keep["rows"] = rows[:15]
    return json.dumps(keep, ensure_ascii=False, default=str)


class Narrator:
    def __init__(self, ollama_url: str = "http://127.0.0.1:11434", model: str = "llama3.2:latest"):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model

    def available(self) -> bool:
        try:
            requests.get(f"{self.ollama_url}/api/tags", timeout=1.5).raise_for_status()
            return True
        except Exception:
            return False

    def narrate(self, question: str, tool_result: dict | None, passages: list[dict] | None, history: list[dict] | None = None) -> dict:
        """Return {text, used_llm, grounded}. text is None if the LLM path is unusable."""
        data_block = _compact(tool_result)
        know_block = "\n\n".join(f"[{p['label']}] {p['text']}" for p in (passages or [])) or "none"

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in (history or [])[-6:]:
            messages.append(turn)
        messages.append({"role": "user", "content": (
            f"Question: {question}\n\n"
            f"DATA (the only source of numbers):\n{data_block}\n\n"
            f"KNOWLEDGE (for how/why; do not take numbers you need for the answer from here "
            f"unless they are also in DATA):\n{know_block}"
        )})

        try:
            r = requests.post(
                f"{self.ollama_url}/api/chat",
                json={"model": self.model, "messages": messages, "stream": False},
                timeout=30,
            )
            r.raise_for_status()
            draft = (r.json().get("message", {}) or {}).get("content", "").strip()
        except Exception:
            return {"text": None, "used_llm": False, "grounded": False}

        if not draft:
            return {"text": None, "used_llm": False, "grounded": False}

        allowed = collect_allowed(tool_result or {}, question, know_block)
        grounded, offenders = verify_grounding(draft, allowed)
        if not grounded:
            return {"text": None, "used_llm": True, "grounded": False, "offenders": offenders}
        return {"text": draft, "used_llm": True, "grounded": True}
