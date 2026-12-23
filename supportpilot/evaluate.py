"""Score SupportPilot results against expected answers in tickets.jsonl."""
from __future__ import annotations

import json
import time
from pathlib import Path

from supportpilot.agent import SupportAgent


def evaluate(docs: str = "data/docs", tickets: str = "data/tickets.jsonl", mode: str = "bm25", agent=None) -> dict:
    agent = agent or SupportAgent(Path(docs), mode=mode)
    rows = [json.loads(l) for l in open(tickets, encoding="utf-8") if l.strip()]
    stats = {"total": 0, "action_ok": 0, "answers": 0, "source_ok": 0, "phrase_total": 0, "phrase_ok": 0, "llm_used": 0}
    by_action: dict[str, list[int]] = {}
    failures = []
    t0 = time.perf_counter()
    for t in rows:
        r = agent.handle(t)
        exp = t["expected_action"]
        stats["total"] += 1
        ok = r["action"] == exp
        by_action.setdefault(exp, [0, 0])
        by_action[exp][1] += 1
        if ok:
            stats["action_ok"] += 1
            by_action[exp][0] += 1
        if r.get("reply_source") == "llm":
            stats["llm_used"] += 1
        if exp == "answer":
            stats["answers"] += 1
            src = r.get("source_doc") == t["source_doc"] and r.get("source_heading") == t["source_heading"]
            stats["source_ok"] += src
            ok = ok and src
            if "must_contain" in t:
                stats["phrase_total"] += 1
                has = t["must_contain"].lower() in r.get("answer_text", "").lower()
                stats["phrase_ok"] += has
                ok = ok and has
        if not ok:
            failures.append((t["id"], t["question"], exp, r))
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(rows))

    pct = lambda a, b: f"{100 * a / b:.1f}% ({a}/{b})" if b else "n/a"
    print(f"SupportPilot evaluation  |  mode={agent.mode}{' + rerank' if getattr(agent, 'rerank', False) else ''}{' + filter' if getattr(agent, 'use_filter', False) else ''}  |  {tickets}")
    print("-" * 40)
    print("Action accuracy   :", pct(stats["action_ok"], stats["total"]))
    for act, (a, b) in sorted(by_action.items()):
        print(f"  {act:<9}       :", pct(a, b))
    print("Source accuracy   :", pct(stats["source_ok"], stats["answers"]))
    print("Key phrase present:", pct(stats["phrase_ok"], stats["phrase_total"]))
    if getattr(agent, "use_llm", False):
        print("LLM replies used  :", pct(stats["llm_used"], stats["answers"]), "(rest fell back to article text)")
    print(f"Avg time / ticket : {ms:.2f} ms")
    if failures:
        print("\nFailures:")
        for tid, q, exp, r in failures:
            print(f"  {tid} expected={exp} got={r['action']} {r.get('source_doc','')}/{r.get('source_heading','')} :: {q}")
    return stats


def compare() -> None:
    """Run v1 (bm25) and v2 (hybrid) on both ticket sets."""
    v1 = SupportAgent(Path("data/docs"), mode="bm25")
    v2 = SupportAgent(Path("data/docs"), mode="hybrid")
    for t in ("data/tickets.jsonl", "data/holdout_tickets.jsonl"):
        for agent in (v1, v2):
            evaluate(tickets=t, agent=agent)
            print()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["bm25", "hybrid"], default="hybrid")
    p.add_argument("--tickets", default="data/tickets.jsonl")
    p.add_argument("--compare", action="store_true", help="v1 vs v2 on dev and held-out sets")
    p.add_argument("--alpha", type=float, help="hybrid keyword weight (from tune.py)")
    p.add_argument("--threshold", type=float, help="hybrid min meaning score (from tune.py)")
    p.add_argument("--llm", action="store_true", help="write replies with the local LLM (Ollama)")
    p.add_argument("--rerank", action="store_true", help="re-order top hits with a cross-encoder (Stage 17)")
    p.add_argument("--filter", action="store_true", help="metadata filter by appliance (Stage 16)")
    p.add_argument("--matched-threshold", type=float, help="bar when appliance matches (from tune.py --filter)")
    a = p.parse_args()
    if a.alpha is not None:
        from supportpilot.agent import HybridSearch
        HybridSearch.ALPHA = a.alpha
    if a.threshold is not None:
        SupportAgent.MIN_SEMANTIC = a.threshold
    if a.compare:
        compare()
    else:
        if a.matched_threshold is not None:
            SupportAgent.MIN_SEMANTIC_MATCHED = a.matched_threshold
        evaluate(tickets=a.tickets, agent=SupportAgent(Path("data/docs"), mode=a.mode, use_llm=a.llm,
                                                       rerank=a.rerank, use_filter=a.filter))
