"""Stage 25 + 23: SupportPilot as a web service with structured logging.

Run locally:   uvicorn supportpilot.api:app --reload
Then open:     http://127.0.0.1:8000

Endpoints
  GET  /            web page to try the agent
  POST /api/ticket  {"question": "..."} -> agent decision (answer / escalate / refuse)
  GET  /health      liveness check
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from supportpilot.agent import SupportAgent

ROOT = Path(__file__).resolve().parent.parent
USE_LLM = os.getenv("SUPPORTPILOT_LLM", "0") == "1"  # local LLM is optional; off on free hosting

# Stage 23: one JSON log line per request, easy to search and chart later.
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("supportpilot")

app = FastAPI(title="SupportPilot", version="3.1")
agent = SupportAgent(ROOT / "data" / "docs", mode="hybrid", use_llm=USE_LLM)


class Ticket(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": USE_LLM}


@app.post("/api/ticket")
def handle_ticket(ticket: Ticket) -> dict:
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    try:
        result = agent.handle({"id": request_id, "question": ticket.question})
    except Exception as exc:  # never leak internals to the client
        log.error(json.dumps({"event": "ticket_error", "request_id": request_id, "error": str(exc)}))
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")
    ms = round((time.perf_counter() - start) * 1000, 1)
    log.info(json.dumps({
        "event": "ticket", "request_id": request_id, "latency_ms": ms,
        "action": result["action"], "source_doc": result.get("source_doc"),
        "reply_source": result.get("reply_source"), "question_chars": len(ticket.question),
    }))
    return {**result, "latency_ms": ms}


@app.get("/")
def home() -> FileResponse:
    return FileResponse(ROOT / "supportpilot" / "static" / "index.html")
