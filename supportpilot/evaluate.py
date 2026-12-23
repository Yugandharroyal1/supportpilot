"""Score SupportPilot results against expected answers in tickets.jsonl."""
from __future__ import annotations

import json
import time
from pathlib import Path

from supportpilot.agent import SupportAgent


def evaluate(docs: str = "data/docs", tickets: str = "data/tickets.jsonl") -> dict:
    agent = SupportAgent(Path(docs))
    rows = [json.loads(l) for l in open(tickets, encoding="utf-8") if l.strip()]
    stats = {"total": 0, "action_ok": 0, "answers": 0, "source_ok": 0, "phrase_total": 0, "phrase_ok": 0}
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
    print("SupportPilot v1 evaluation")
    print("-" * 40)
    print("Action accuracy   :", pct(stats["action_ok"], stats["total"]))
    for act, (a, b) in sorted(by_action.items()):
        print(f"  {act:<9}       :", pct(a, b))
    print("Source accuracy   :", pct(stats["source_ok"], stats["answers"]))
    print("Key phrase present:", pct(stats["phrase_ok"], stats["phrase_total"]))
    print(f"Avg time / ticket : {ms:.2f} ms")
    if failures:
        print("\nFailures:")
        for tid, q, exp, r in failures:
            print(f"  {tid} expected={exp} got={r['action']} {r.get('source_doc','')}/{r.get('source_heading','')} :: {q}")
    return stats


if __name__ == "__main__":
    evaluate()
