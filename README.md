---
title: SupportPilot
emoji: 🛠️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: RAG support agent that answers, escalates, or refuses
---

# SupportPilot

An AI customer-support agent for a fictional appliance company (Brightline Appliance Co).
It reads help articles and, for each customer ticket, chooses one action:

| Action | When |
|---|---|
| `answer` | A help article covers it. The reply uses the article's own words and cites `source_doc` and `source_heading`. |
| `escalate` | Unsafe (gas, burning, sparks), legal threats, refunds over $500, docs say "book a service visit", or the docs don't cover it. |
| `refuse` | Outside customer-support scope (general knowledge, jokes, etc.). |

The agent never invents answers. If it isn't sure, it hands off to a human.

## Results

Held-out set: 20 tickets that were never used for building or tuning.

| Version | Retrieval | Action accuracy | Source accuracy |
|---|---|---|---|
| v1 | BM25 keyword search | 90% | 60% |
| **v2** | **Hybrid: 10% BM25 + 90% embeddings (all-MiniLM-L6-v2)** | **90%** | **90%** |
| v3 | v2 + grounded LLM replies (Llama 3.2 3B via Ollama) with fact guardrail | 90% | 90% (70% of replies written by the LLM passed the guardrail) |

v1 failed when customers used different words than the docs ("mildew odor" vs "musty",
"damp" vs "too long to dry"). v2 adds meaning-based search and fixes those cases.

## How it was evaluated

Three separate ticket sets, so the final score is honest:

| Set | Size | Used for |
|---|---|---|
| `data/tickets.jsonl` | 45 | Building the agent |
| `data/validation_tickets.jsonl` | 34 | Tuning hybrid settings (keyword weight, confidence threshold) |
| `data/holdout_tickets.jsonl` | 20 | Final test only, run once |

`supportpilot/tune.py` tried 24 combinations on the validation set. Best: keyword weight 0.1,
minimum meaning score 0.25. Those settings were then run once on the held-out set.

Known trade-off: "gas burner clicks but no flame" is escalated because the safety rule sees
"gas" and "flame". Escalating a safe question is preferred over missing a real gas leak.

## Experiments that did not ship

**Cross-encoder reranking (Stage 17).** Re-ordered the top 5 hybrid hits with
`cross-encoder/ms-marco-MiniLM-L-6-v2`. On the validation set, source accuracy dropped
(hybrid alone: 73.1%, with reranker: lower, 13 misses vs 9). The model is trained on web-search
queries and was fooled by surface words ("locked out of my account" -> washer "Door will not unlock").
Kept as an optional `--rerank` flag, not the default. Next idea: a reranker tuned on support data.

## How it works

1. **Safety and policy rules first**: gas, burning, sparks, legal threats, refunds over $500.
2. **Hybrid retrieval** over help-article sections (split by `##` heading).
3. **Decision**: if no article is close in meaning, escalate (support topic) or refuse (off-topic).
   If the matched article says "book a service visit" or "contact support", escalate.
4. **Answer** with the article's text and cite the source.

## Project layout
```
data/docs/*.txt                    help articles
data/*.jsonl                       dev, validation, and held-out tickets
supportpilot/agent.py              the agent (BM25, hybrid search, rules, decisions)
supportpilot/embeddings.py         local embedding model with disk cache
supportpilot/evaluate.py           eval harness
supportpilot/tune.py               settings search on the validation set
tests/test_agent.py                unit tests
```

## Run it
```
uvicorn supportpilot.api:app                   # web app at http://127.0.0.1:8000

pip install -r requirements.txt
python -m supportpilot.evaluate --compare                       # v1 vs v2
python -m supportpilot.tune                                     # tune on validation set
python -m supportpilot.evaluate --mode hybrid --tickets data/holdout_tickets.jsonl
python -m unittest discover tests
```

## Roadmap
1. v1: keyword retrieval + rules + eval harness (done)
2. v2: embeddings + hybrid search, tuned on validation set (done)
3. v3: vector database (pgvector) + metadata filtering
4. v4: reranking + LLM-written replies grounded only in retrieved text
5. v5: FastAPI service + web UI + Docker + live demo
6. v6: evals in CI, logging/tracing, prompt-injection defense
