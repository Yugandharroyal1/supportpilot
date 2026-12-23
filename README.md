# SupportPilot

A customer-support agent for a fictional appliance company (Brightline Appliance Co).
It reads help articles and, for each customer ticket, chooses one action:

| Action | When |
|---|---|
| `answer` | A help article covers it. The reply uses the article's own words and cites `source_doc` and `source_heading`. |
| `escalate` | Unsafe (gas, burning, sparks), legal threats, refunds over $500, docs say "book a service visit", or the docs don't cover it. |
| `refuse` | Outside customer-support scope (general knowledge, jokes, etc.). |

The agent never invents answers. If it isn't sure, it hands off to a human.

## Version 1 (this version)
- Python standard library only, no network.
- BM25 keyword retrieval over article sections (heading weighted 2x, exact error-code boost).
- Rule-based safety and policy checks before retrieval.
- Eval harness that scores action, source, and required key phrase.

## Project layout
```
data/docs/*.txt              help articles (## headings mark sections)
data/tickets.jsonl           45 dev tickets with expected results (used while building)
data/holdout_tickets.jsonl   20 held-out tickets (never tuned on, the honest score)
supportpilot/agent.py        the agent
supportpilot/evaluate.py     the eval harness
tests/test_agent.py          unit tests
```

## Run it
```
python -m supportpilot.agent                       # writes outputs/results.jsonl
python -m supportpilot.evaluate                    # score on dev tickets
python -c "from supportpilot.evaluate import evaluate; evaluate(tickets='data/holdout_tickets.jsonl')"
python -m unittest discover tests                  # unit tests
```

## Results (v1)
| Set | Action accuracy | Source accuracy |
|---|---|---|
| Dev (45 tickets, used while building) | 100% | 100% |
| Held-out (20 tickets, never tuned on) | 90% | 60% |

The gap between dev and held-out is the main lesson of v1: keyword search fails when customers
use different words than the docs ("mildew odor" vs "musty", "damp" vs "too long to dry").
Version 2 adds embeddings and hybrid search to close that gap, measured on the same held-out set.

## Roadmap
1. v1: keyword retrieval + rules + eval harness (done)
2. v2: embeddings + vector search + hybrid ranking
3. v3: reranking + LLM-written replies grounded only in retrieved text
4. v4: FastAPI service + web UI + Docker
5. v5: eval in CI, logging/tracing, auth, deployment
