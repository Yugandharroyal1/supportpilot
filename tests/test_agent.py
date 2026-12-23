import unittest
from pathlib import Path

from supportpilot.agent import SupportAgent, refund_amount

AGENT = SupportAgent(Path("data/docs"))


def run(q):
    return AGENT.handle({"id": "x", "question": q})


class TestAgent(unittest.TestCase):
    def test_answers_with_citation(self):
        r = run("Dishwasher shows E4 and will not drain")
        self.assertEqual(r["action"], "answer")
        self.assertEqual(r["source_doc"], "dishwasher")
        self.assertEqual(r["source_heading"], "Water will not drain")

    def test_gas_always_escalates(self):
        self.assertEqual(run("I smell gas in the kitchen")["action"], "escalate")

    def test_large_refund_escalates(self):
        r = run("I want a refund of $1,200")
        self.assertEqual(r["action"], "escalate")
        self.assertIn("manager approval", r["escalate_reason"])

    def test_small_refund_answers(self):
        self.assertEqual(run("refund of $120 for my return")["action"], "answer")

    def test_off_topic_refused(self):
        self.assertEqual(run("What is the capital of France?")["action"], "refuse")

    def test_refund_parsing(self):
        self.assertEqual(refund_amount("refund 650 dollars"), 650)
        self.assertIsNone(refund_amount("my fridge is warm"))


if __name__ == "__main__":
    unittest.main()


class TestLLMReplies(unittest.TestCase):
    """The LLM is mocked so tests run without Ollama."""

    def test_good_llm_reply_is_used(self):
        from supportpilot.llm import write_reply
        src = "Error E4 means the dishwasher cannot drain. Check the filter."
        reply, how = write_reply("E4?", "Water will not drain", src,
                                 llm=lambda m: "Sorry about that! Code E4 means it can't drain, so please check the filter.")
        self.assertEqual(how, "llm")

    def test_reply_that_drops_a_fact_falls_back(self):
        from supportpilot.llm import write_reply
        src = "Error E4 means the dishwasher cannot drain."
        reply, how = write_reply("E4?", "x", src, llm=lambda m: "It cannot drain, check the filter.")
        self.assertEqual((reply, how), (src, "fallback"))

    def test_llm_down_falls_back(self):
        from supportpilot.llm import write_reply
        def boom(m):
            raise ConnectionError("ollama not running")
        self.assertEqual(write_reply("q", "h", "text", llm=boom)[1], "fallback")


class TestRerank(unittest.TestCase):
    def test_reranker_reorders_hits(self):
        import hashlib, math
        from supportpilot.agent import SupportAgent, tokenize

        class FakeEmbed:
            def embed(self, texts):
                out = []
                for t in texts:
                    v = [0.0] * 64
                    for w in tokenize(t):
                        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
                    n = math.sqrt(sum(x * x for x in v)) or 1
                    out.append([x / n for x in v])
                return out

        class PickDryer:  # pretends to be a smart reranker that prefers the dryer section
            def rank(self, q, passages):
                return sorted(range(len(passages)), key=lambda i: "dry" not in passages[i].lower())

        agent = SupportAgent(Path("data/docs"), mode="hybrid", embedder=FakeEmbed(), rerank=True, reranker=PickDryer())
        agent.MIN_SEMANTIC = 0.0
        r = agent.handle({"id": "x", "question": "clothes still wet after drying cycle"})
        self.assertEqual(r["source_doc"], "dryer")


class TestMetadataFilter(unittest.TestCase):
    def test_detect_appliance(self):
        from supportpilot.agent import detect_appliance
        self.assertEqual(detect_appliance("water barely trickles out of the fridge door"), "refrigerator")
        self.assertEqual(detect_appliance("my dishwasher leaks"), "dishwasher")
        self.assertEqual(detect_appliance("cake is burnt on the bottom"), "oven_range")
        self.assertIsNone(detect_appliance("when will my package arrive"))
        self.assertIsNone(detect_appliance("my washer and dryer both broke"))

    def test_sections_carry_metadata(self):
        from supportpilot.agent import load_docs
        secs = load_docs(Path("data/docs"))
        self.assertTrue(any(s.appliance == "microwave" for s in secs))
        self.assertTrue(all(s.appliance is None for s in secs if s.doc == "warranty"))
