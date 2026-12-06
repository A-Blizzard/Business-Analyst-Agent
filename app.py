"""Local web UI for the constrained O-LIST risk analyst.

Run:  .venv-1/bin/python app.py   then open http://127.0.0.1:5000

Use .venv-1 for the spoken voice (it has the Kokoro TTS stack). The app also
runs on .venv, just silently. Everything stays on this machine: the Flask
server, the pandas tools, optional local Ollama for routing / conversational
narration / embeddings, and optional local Kokoro for speech. No order data
leaves the host.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import requests
from flask import Flask, jsonify, request, send_from_directory

from olist_agent.agent import AnalystAgent, KokoroAdapter
from olist_agent.data import OlistData
from olist_agent.eda import GeneralEDA
from olist_agent.knowledge import Embedder, KnowledgeBase
from olist_agent.narrator import Narrator
from olist_agent.risk import RiskModel
from olist_agent.tools import AnalystTools

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "audio"

print("Loading Olist data, risk model and knowledge base ...")
data = OlistData(ROOT / "Olist")
risk = RiskModel(ROOT / "risk_model")
tools = AnalystTools(data)
eda = GeneralEDA(data)
knowledge = KnowledgeBase(ROOT / "knowledge", Embedder())
narrator = Narrator()


def _ollama_available(url: str = "http://127.0.0.1:11434") -> bool:
    try:
        requests.get(f"{url}/api/tags", timeout=1.5).raise_for_status()
        return True
    except Exception:
        return False


llm_on = _ollama_available()
voice_on = KokoroAdapter.available()
kokoro = KokoroAdapter(output_dir=str(AUDIO_DIR)) if voice_on else None
agent = AnalystAgent(tools, risk=risk, eda=eda, knowledge=knowledge, narrator=narrator,
                     use_llm_router=llm_on, kokoro=kokoro)

# Per-session conversation history for multi-turn follow-ups ("why?", "what about RJ?").
histories: dict[str, list] = defaultdict(list)
MAX_TURNS = 12

print(f"Ready. Risk model: {'loaded' if risk.available() else 'MISSING'} "
      f"({risk.n_scored():,} scored orders). "
      f"Knowledge: {len(knowledge.chunks)} chunks ({knowledge.mode}). "
      f"LLM: {'on' if llm_on else 'off'}. "
      f"Voice: {'on (Kokoro)' if voice_on else 'off'}.")

app = Flask(__name__, static_folder=str(ROOT / "web"))


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/config")
def config():
    return jsonify({"voice": voice_on, "llm": llm_on, "conversational": llm_on,
                    "knowledge_mode": knowledge.mode})


@app.get("/catalog")
def catalog():
    return jsonify(eda.catalog())


@app.get("/audio/<path:filename>")
def audio(filename):
    return send_from_directory(str(AUDIO_DIR), filename)


@app.post("/reset")
def reset():
    session = (request.get_json(silent=True) or {}).get("session", "default")
    histories.pop(session, None)
    return jsonify({"ok": True})


@app.post("/ask")
def ask():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    if not question:
        return jsonify({"error": "empty question"}), 400
    session = payload.get("session", "default")
    speak = payload.get("speak", True)
    history = histories[session]

    saved_kokoro = agent.kokoro
    if not speak:
        agent.kokoro = None
    try:
        response = agent.run(question, history=history)
    finally:
        agent.kokoro = saved_kokoro

    # Remember the turn so follow-ups have context.
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": response["answer"]})
    del history[:-MAX_TURNS]

    audio_path = response.pop("audio_path", None)
    response.pop("spoken_script", None)
    response["audio_url"] = f"/audio/{Path(audio_path).name}" if audio_path else None
    return jsonify(response)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
