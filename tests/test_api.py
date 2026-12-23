import hashlib
import math
import unittest

import supportpilot.embeddings as em
from supportpilot.agent import tokenize


class _FakeEmbedder:
    """Stands in for the real model so tests run offline and fast."""
    def __init__(self, *a, **k):
        pass

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 128
            for w in tokenize(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 128] += 1
            n = math.sqrt(sum(x * x for x in v)) or 1
            out.append([x / n for x in v])
        return out


em.Embedder = _FakeEmbedder
from fastapi.testclient import TestClient  # noqa: E402
from supportpilot.api import app  # noqa: E402

client = TestClient(app)


class TestAPI(unittest.TestCase):
    def test_health(self):
        self.assertEqual(client.get("/health").json()["status"], "ok")

    def test_gas_escalates(self):
        r = client.post("/api/ticket", json={"question": "I smell gas in my kitchen"}).json()
        self.assertEqual(r["action"], "escalate")
        self.assertIn("latency_ms", r)

    def test_validation_rejects_empty(self):
        self.assertEqual(client.post("/api/ticket", json={"question": ""}).status_code, 422)

    def test_home_page(self):
        self.assertIn("SupportPilot", client.get("/").text)
