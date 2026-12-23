"""Stage 17: reranking with a cross-encoder.

Hybrid search compares the question and each section separately (fast, rough).
A cross-encoder reads the question and one section together, so it judges relevance
much more carefully. It is slower, so we only use it on the top few hybrid hits.
Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (small, free, runs locally).
"""
from __future__ import annotations

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rank(self, query: str, passages: list[str]) -> list[int]:
        """Return passage indexes, best first."""
        scores = self.model.predict([(query, p) for p in passages])
        return sorted(range(len(passages)), key=lambda i: -float(scores[i]))
