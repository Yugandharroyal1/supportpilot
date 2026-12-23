"""Try different hybrid settings on the VALIDATION set and report the best one.

Never tune on the held-out set: that is the final exam and must stay unseen.
"""
from __future__ import annotations

import contextlib
import io
import itertools
from pathlib import Path

from supportpilot.agent import HybridSearch, SupportAgent
from supportpilot.evaluate import evaluate

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6]       # weight on keywords; the rest goes to meaning
THRESHOLDS = [0.25, 0.30, 0.35, 0.40]          # minimum meaning score to trust a match


MATCHED = [0.10, 0.15, 0.20, 0.25]               # bar when the hit is about the appliance named


def tune_filter() -> None:
    """Stage 16: with the metadata filter on, tune the lower bar used when the appliance matches."""
    agent = SupportAgent(Path("data/docs"), mode="hybrid", use_filter=True)
    results = []
    for m in MATCHED:
        agent.MIN_SEMANTIC_MATCHED = m
        with contextlib.redirect_stdout(io.StringIO()):
            s = evaluate(tickets="data/validation_tickets.jsonl", agent=agent)
        action, source = s["action_ok"] / s["total"], s["source_ok"] / s["answers"]
        results.append((action + source, m, action, source))
        print(f"matched bar {m:.2f}:  action {action:.1%}  source {source:.1%}")
    best = max(results)
    print(f"\nBEST matched bar: {best[1]}  (action {best[2]:.1%}, source {best[3]:.1%})")


def main() -> None:
    agent = SupportAgent(Path("data/docs"), mode="hybrid")
    results = []
    for alpha, thr in itertools.product(ALPHAS, THRESHOLDS):
        HybridSearch.ALPHA = alpha
        agent.MIN_SEMANTIC = thr
        with contextlib.redirect_stdout(io.StringIO()):
            s = evaluate(tickets="data/validation_tickets.jsonl", agent=agent)
        action = s["action_ok"] / s["total"]
        source = s["source_ok"] / s["answers"]
        results.append((source + action, alpha, thr, action, source))

    print("Validation results (keyword weight / threshold):")
    print(f"{'alpha':>6} {'thresh':>7} {'action':>8} {'source':>8}")
    for _, a, t, act, src in sorted(results, reverse=True)[:10]:
        print(f"{a:>6.1f} {t:>7.2f} {act:>8.1%} {src:>8.1%}")
    best = max(results)
    print(f"\nBEST: alpha={best[1]}  threshold={best[2]}  "
          f"(action {best[3]:.1%}, source {best[4]:.1%})")


if __name__ == "__main__":
    import sys
    tune_filter() if "--filter" in sys.argv else main()
