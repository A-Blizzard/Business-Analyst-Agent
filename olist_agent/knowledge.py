"""Local retrieval over the project's documentation (the RAG layer).

Only *unstructured knowledge* is embedded here -- the proposal, methodology,
glossary, data dictionary, fairness notes and the agent guide. Business
numbers are never embedded: those come from the tools, which are the exact
retrieval step for figures. This keeps the proposal's grounding guarantee.

Embeddings use a local Ollama model (default ``nomic-embed-text``) and are
cached to disk so startup is instant and offline after the first build. If
Ollama is unavailable, retrieval falls back to a dependency-free TF-IDF score,
so the knowledge path never hard-fails.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import requests


def _chunk_markdown(text: str, source: str) -> list[dict]:
    """Split a markdown doc into retrievable chunks, one per `##` section."""
    title = ""
    first = re.match(r"#\s+(.+)", text.strip())
    if first:
        title = first.group(1).strip()
    parts = re.split(r"\n(?=##\s)", text)
    chunks = []
    for part in parts:
        body = part.strip()
        if not body or body.startswith("# "):
            # Skip the lone top-level title block.
            if not body.startswith("##"):
                continue
        heading_match = re.match(r"##\s+(.+)", body)
        heading = heading_match.group(1).strip() if heading_match else title
        label = f"{title} — {heading}" if title and heading and heading != title else (heading or title or source)
        chunks.append({"text": body, "source": source, "label": label})
    return chunks


class Embedder:
    """Local embeddings via Ollama; returns None on any failure."""

    def __init__(self, ollama_url: str = "http://127.0.0.1:11434", model: str = "nomic-embed-text"):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model

    def embed(self, texts: list[str]) -> np.ndarray | None:
        vectors = []
        try:
            for text in texts:
                r = requests.post(
                    f"{self.ollama_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                    timeout=30,
                )
                r.raise_for_status()
                vec = r.json().get("embedding")
                if not vec:
                    return None
                vectors.append(vec)
        except Exception:
            return None
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-8, None)


class KnowledgeBase:
    def __init__(self, corpus_dir, embedder: Embedder | None = None, cache_path=None):
        self.corpus_dir = Path(corpus_dir)
        self.embedder = embedder or Embedder()
        self.cache_path = Path(cache_path) if cache_path else self.corpus_dir / ".index.json"
        self.chunks: list[dict] = []
        self.vectors: np.ndarray | None = None
        self.mode = "none"
        self._idf: dict[str, float] = {}
        self._chunk_tf: list[Counter] = []
        self._load_corpus()
        self._build()

    # ------------------------------------------------------------- corpus
    def _load_corpus(self) -> None:
        if not self.corpus_dir.exists():
            return
        for path in sorted(self.corpus_dir.glob("*.md")):
            self.chunks.extend(_chunk_markdown(path.read_text(encoding="utf-8"), path.name))

    def _corpus_hash(self) -> str:
        h = hashlib.sha256()
        for c in self.chunks:
            h.update(c["text"].encode("utf-8"))
        h.update(self.embedder.model.encode("utf-8"))
        return h.hexdigest()[:16]

    # -------------------------------------------------------------- build
    def _build(self) -> None:
        if not self.chunks:
            return
        self._build_tfidf()  # always available as a fallback
        if self._load_cache():
            self.mode = "semantic"
            return
        vectors = self.embedder.embed([c["text"] for c in self.chunks])
        if vectors is not None:
            self.vectors = vectors
            self.mode = "semantic"
            self._save_cache()
        else:
            self.mode = "keyword"

    def _load_cache(self) -> bool:
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if data.get("hash") != self._corpus_hash():
            return False
        self.vectors = np.asarray(data["vectors"], dtype=np.float32)
        return self.vectors.shape[0] == len(self.chunks)

    def _save_cache(self) -> None:
        try:
            self.cache_path.write_text(json.dumps({
                "hash": self._corpus_hash(),
                "model": self.embedder.model,
                "vectors": self.vectors.tolist(),
            }), encoding="utf-8")
        except Exception:
            pass

    # --------------------------------------------------------- tf-idf fallback
    _STOP = {
        "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was",
        "were", "be", "by", "with", "at", "as", "it", "its", "this", "that", "these", "those",
        "do", "does", "did", "how", "what", "which", "who", "why", "when", "where", "can",
        "we", "you", "i", "me", "us", "our", "my", "your", "they", "them", "from", "about",
        "into", "over", "than", "then", "so", "if", "not", "no", "yes", "has", "have", "had",
    }

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in cls._STOP and len(t) > 1]

    def _build_tfidf(self) -> None:
        docs = [Counter(self._tokenize(c["text"])) for c in self.chunks]
        self._chunk_tf = docs
        df: Counter = Counter()
        for d in docs:
            df.update(d.keys())
        n = len(docs)
        self._idf = {t: math.log((1 + n) / (1 + dfi)) + 1 for t, dfi in df.items()}

    def _tfidf_vec(self, tf: Counter) -> dict[str, float]:
        return {t: (1 + math.log(c)) * self._idf.get(t, 0.0) for t, c in tf.items()}

    def _tfidf_score(self, query: str) -> np.ndarray:
        q = self._tfidf_vec(Counter(self._tokenize(query)))
        qnorm = math.sqrt(sum(v * v for v in q.values())) or 1.0
        scores = []
        for tf in self._chunk_tf:
            d = self._tfidf_vec(tf)
            dot = sum(q[t] * d.get(t, 0.0) for t in q)
            dnorm = math.sqrt(sum(v * v for v in d.values())) or 1.0
            scores.append(dot / (qnorm * dnorm))
        return np.asarray(scores, dtype=np.float32)

    # ------------------------------------------------------------- retrieve
    def available(self) -> bool:
        return bool(self.chunks)

    def retrieve(self, query: str, k: int = 4, min_score: float | None = None) -> list[dict]:
        if not self.chunks:
            return []
        scores = None
        semantic_used = False
        if self.vectors is not None:
            qv = self.embedder.embed([query])
            if qv is not None:
                scores = (self.vectors @ qv[0]).astype(np.float32)
                semantic_used = True
        if scores is None:  # Ollama down or never built -> lexical fallback
            scores = self._tfidf_score(query)
        if min_score is None:
            # Dense-embedding cosine sits far higher than TF-IDF overlap even for
            # unrelated text (off-topic ~0.4-0.5, on-topic >0.6), so the relevance
            # floor must depend on which scorer produced these scores.
            min_score = 0.55 if semantic_used else 0.05
        order = np.argsort(-scores)[:k]
        out = []
        for i in order:
            if float(scores[i]) < min_score:
                continue
            c = self.chunks[int(i)]
            out.append({"text": c["text"], "source": c["source"], "label": c["label"], "score": round(float(scores[i]), 3)})
        return out
