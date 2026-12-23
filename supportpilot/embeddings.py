"""Semantic search: turn text into vectors so similar meanings land close together.

Uses a small free model (all-MiniLM-L6-v2) that runs on your own computer.
The first run downloads it once (about 90 MB). No API key needed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path(".cache/embeddings.json")


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class Embedder:
    """Wraps the model and caches vectors on disk so docs are embedded only once."""

    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # imported here so v1 runs without it
        self.model = SentenceTransformer(model_name)
        self.cache: dict[str, list[float]] = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        missing = [t for t, k in zip(texts, keys) if k not in self.cache]
        if missing:
            vecs = self.model.encode(missing, normalize_embeddings=True).tolist()
            for t, v in zip(missing, vecs):
                self.cache[hashlib.sha1(t.encode()).hexdigest()] = v
            CACHE.parent.mkdir(exist_ok=True)
            CACHE.write_text(json.dumps(self.cache))
        return [self.cache[k] for k in keys]
