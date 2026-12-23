"""Grounded reply writing with a local LLM (Ollama). Stages 18-20 of the RAG plan.

The model only sees the one help-article section we retrieved, and is told to use
nothing else. If the model is unavailable or its reply drops required facts, we fall
back to the article text, so the agent never answers worse than v2.
"""
from __future__ import annotations

import json
import re
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:3b"

SYSTEM_PROMPT = """You are a customer support agent for Brightline Appliance Co.
Rules:
- Use ONLY the facts in the HELP ARTICLE below. Do not add steps, numbers, or advice that are not in it.
- Keep every number, time, error code, and product name exactly as written in the article.
- Reply in 2 to 4 short sentences, friendly and clear, written directly to the customer.
- Do not mention that you are an AI, and do not mention the article by name."""


def build_prompt(question: str, heading: str, text: str) -> list[dict]:
    """Stage 18: prompt construction. The article is the only allowed knowledge."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"HELP ARTICLE ({heading}):\n{text}\n\nCUSTOMER QUESTION:\n{question}"},
    ]


def call_ollama(messages: list[dict], timeout: float = 60) -> str:
    """Stage 19: LLM API integration (local Ollama server)."""
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False,
                       "options": {"temperature": 0.2}}).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]["content"].strip()


def facts_kept(reply: str, source: str) -> bool:
    """Guardrail: every number and error code in the source must survive in the reply."""
    facts = set(re.findall(r"\b[A-Z]?\d+(?:-\w+)?\b", source))
    return all(f.lower() in reply.lower() for f in facts)


def write_reply(question: str, heading: str, text: str, llm=call_ollama) -> tuple[str, str]:
    """Stage 20: answer generation. Returns (reply, how) where how is 'llm' or 'fallback'."""
    try:
        reply = llm(build_prompt(question, heading, text))
    except Exception:
        return text, "fallback"
    if not reply or not facts_kept(reply, text):
        return text, "fallback"
    return reply, "llm"
