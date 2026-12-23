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
