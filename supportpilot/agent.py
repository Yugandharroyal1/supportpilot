"""SupportPilot v1: a help-desk agent that answers only from help articles.

For each ticket it picks one action:
  answer   - the docs answer it; reply is built from the article text and cited
  escalate - unsafe, legal, needs approval, or the docs do not cover it
  refuse   - outside customer-support scope

Standard library only. No network.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set("""a an the and or but if then so of to in on at for from by with without about
is are was were be been being am do does did doing have has had i me my we our you your it its
this that these those what which who how when where why can could would should will just not no
there here up down out over under again very too than also any some all as into""".split())

# Words that show a question is about our products, orders, or account.
DOMAIN_WORDS = set("""dishwasher dish dishes washer washing machine dryer fridge refrigerator freezer ice
oven stove range burner microwave appliance appliances warranty refund return returns order orders
delivery deliver shipping ship install installation account password address register serial model
leak leaking water filter door repair service broken customer discount price coupon heater toaster
cycle error code drain clean noise""".split())

SAFETY_RULES = [
    (re.compile(r"\bgas\b.*\b(smell|odor|odour|leak)|\b(smell|odor|odour)\w*\b.*\bgas\b", re.I),
     "gas smell — tell customer to leave home and call the gas utility"),
    (re.compile(r"\b(burning|smoke|smoking|fire|flames?)\b", re.I),
     "burning smell or fire risk — stop use and contact support"),
    (re.compile(r"\bsparks?\b|\bsparking\b", re.I),
     "sparks inside appliance — safety risk, stop use"),
    (re.compile(r"\b(sue|suing|lawsuit|lawyer|attorney|legal action|court)\b", re.I),
     "legal threat — needs human review"),
]

DOC_ESCALATION_PHRASES = [
    ("book a service visit", "doc instructs to book a service visit — needs a technician"),
    ("contact support", "doc instructs to contact support"),
    ("call your gas utility", "gas smell — tell customer to leave home and call the gas utility"),
]

# Customer words mapped to the words our help articles use.
SYNONYMS = {"dirty": "clean", "filthy": "clean", "warm": "cooling", "cold": "cooling",
            "fridge": "refrigerator", "stove": "range", "smelly": "smell", "stinks": "smell"}

REFUND_LIMIT = 500
MIN_SCORE = 2.0


@dataclass
class Section:
    doc: str
    heading: str
    text: str
    tokens: list[str]
    appliance: str | None = None  # Stage 7 metadata: which appliance, or None for policy docs


# Stage 7/16: metadata. Docs about one appliance, and the words customers use for each.
APPLIANCE_DOCS = {"dishwasher", "washer", "dryer", "refrigerator", "oven_range", "microwave"}
APPLIANCE_WORDS = {
    "dishwasher": r"dish ?washer|dishes|glasses|plates",
    "washer": r"washer|washing machine|laundry machine|front load|top load",
    "dryer": r"dryer|drying|tumble",
    "refrigerator": r"fridge|refrigerator|freezer|ice maker|ice cubes|water dispenser",
    "oven_range": r"oven|stove|stovetop|range|burner|cooktop|bake|baking|cake",
    "microwave": r"microwave",
}


def detect_appliance(text: str) -> str | None:
    """Return the one appliance the customer mentions, or None if zero or several."""
    found = [a for a, pat in APPLIANCE_WORDS.items() if re.search(rf"\b(?:{pat})\b", text, re.I)]
    if "dishwasher" in found and "washer" in found:
        found.remove("washer")  # "dishwasher" also contains "washer"
    return found[0] if len(found) == 1 else None


def stem(word: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(word) > 4 and word.endswith(suf):
            return word[: -len(suf)]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


def load_docs(doc_dir: Path) -> list[Section]:
    sections = []
    for path in sorted(doc_dir.glob("*.txt")):
        heading, lines = None, []
        for line in path.read_text(encoding="utf-8").splitlines() + ["## "]:
            if line.startswith("## "):
                if heading:
                    body = " ".join(l.strip() for l in lines if l.strip())
                    # Heading counts twice: it is the strongest signal of topic.
                    toks = tokenize(heading) * 2 + tokenize(body)
                    appliance = path.stem if path.stem in APPLIANCE_DOCS else None
                    sections.append(Section(path.stem, heading, body, toks, appliance))
                heading, lines = line[3:].strip(), []
            elif heading is not None:
                lines.append(line)
    return sections


class BM25:
    def __init__(self, sections: list[Section], k1: float = 1.4, b: float = 0.75):
        self.sections, self.k1, self.b = sections, k1, b
        self.avg = sum(len(s.tokens) for s in sections) / len(sections)
        df: dict[str, int] = {}
        for s in sections:
            for t in set(s.tokens):
                df[t] = df.get(t, 0) + 1
        n = len(sections)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[float, Section]]:
        q = [stem(SYNONYMS.get(t, t)) for t in tokenize(query)]
        negated = bool(re.search(r"\b(not|n't|no|never|won't|doesn't|isn't)\b", query, re.I))
        scored = []
        for s in self.sections:
            score = 0.0
            for t in q:
                tf = s.tokens.count(t)
                if tf:
                    norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * len(s.tokens) / self.avg))
                    score += self.idf.get(t, 0) * norm
                    if re.fullmatch(r"e\d+", t):  # exact error code match is very strong
                        score += 5
            # "What the warranty does not cover" should not win for "What does it cover?"
            if not negated and re.search(r"\bnot\b", s.heading, re.I):
                score *= 0.7
            scored.append((score, s))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]


def refund_amount(text: str) -> float | None:
    # Money-back requests count even without the word "refund" ("I need my $2,000 back").
    if not re.search(r"\b(refund\w*|reimburs\w*|money back|back for|my \$[\d,]+ back|charge ?back)\b", text, re.I):
        return None
    m = re.search(r"\$\s?([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?)\s*(?:dollars|usd)", text, re.I)
    if not m:
        return None
    return float((m.group(1) or m.group(2)).replace(",", ""))


def first_sentences(text: str, n: int = 3) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n])


class HybridSearch:
    """Combines keyword search (BM25) with meaning search (embeddings).

    final score = ALPHA * keyword score (scaled 0-1) + (1 - ALPHA) * meaning score (cosine 0-1)
    """

    ALPHA = 0.1

    def __init__(self, sections: list[Section], embedder):
        from supportpilot.embeddings import cosine
        self.cosine = cosine
        self.bm25 = BM25(sections)
        self.sections = sections
        self.embedder = embedder
        self.vectors = embedder.embed([f"{s.heading}. {s.text}" for s in sections])

    def search(self, query: str, k: int = 3, appliance: str | None = None) -> list[tuple[float, Section, float]]:
        kw = {id(s): sc for sc, s in self.bm25.search(query, k=len(self.sections))}
        top_kw = max(kw.values()) or 1.0
        qv = self.embedder.embed([query])[0]
        out = []
        for s, v in zip(self.sections, self.vectors):
            # Stage 16: metadata filter. Keep the named appliance's sections plus policy docs.
            if appliance and s.appliance not in (None, appliance):
                continue
            sem = self.cosine(qv, v)
            out.append((self.ALPHA * kw[id(s)] / top_kw + (1 - self.ALPHA) * sem, s, sem))
        out.sort(key=lambda x: -x[0])
        return out[:k]


class SupportAgent:
    """mode='bm25' is v1 (keywords only). mode='hybrid' is v2 (keywords + meaning)."""

    RERANK_TOP_K = 5     # how many hybrid hits the reranker re-orders
    MIN_SEMANTIC = 0.25
    MIN_SEMANTIC_MATCHED = 0.25  # bar when the hit is about the appliance the customer named (tuned)  # below this, no article is really about the question

    def __init__(self, doc_dir: Path, mode: str = "bm25", embedder=None, use_llm: bool = False, llm=None,
                 rerank: bool = False, reranker=None, use_filter: bool = True):
        sections = load_docs(doc_dir)
        self.use_filter = use_filter
        self.mode = mode
        self.use_llm = use_llm
        self.llm = llm
        self.rerank = rerank
        self.reranker = reranker
        if rerank and reranker is None:
            from supportpilot.rerank import Reranker
            self.reranker = Reranker()
        self.index = BM25(sections)
        if mode == "hybrid":
            if embedder is None:
                from supportpilot.embeddings import Embedder
                embedder = Embedder()
            self.hybrid = HybridSearch(sections, embedder)

    def _retrieve(self, q: str) -> tuple[float, Section, bool]:
        """Return (score, best section, confident?)."""
        if self.mode == "hybrid":
            appliance = detect_appliance(q) if self.use_filter else None
            hits = self.hybrid.search(q, k=self.RERANK_TOP_K if self.rerank else 1, appliance=appliance)
            if self.rerank:
                # Stage 17: a cross-encoder reads question + section together and re-orders the top hits.
                order = self.reranker.rank(q, [f"{s.heading}. {s.text}" for _, s, _ in hits])
                hits = [hits[i] for i in order]
            score, best, sem = hits[0]
            # Two signals agree (named appliance + close meaning), so a lower bar is allowed.
            bar = self.MIN_SEMANTIC_MATCHED if appliance and best.appliance == appliance else self.MIN_SEMANTIC
            return score, best, sem >= bar
        score, best = self.index.search(q)[0]
        return score, best, score >= MIN_SCORE

    def handle(self, ticket: dict) -> dict:
        tid, q = ticket["id"], ticket["question"]

        for pattern, reason in SAFETY_RULES:
            if pattern.search(q):
                return self._escalate(tid, reason, f"Safety or legal rule matched: {reason.split(' —')[0]}.")

        amount = refund_amount(q)
        if amount is not None and amount > REFUND_LIMIT:
            reason = f"refund of ${amount:,.0f} is over ${REFUND_LIMIT} — needs manager approval"
            return self._escalate(tid, reason, "Doc 'returns_refunds' says refunds above 500 dollars need manager approval.")

        score, best, confident = self._retrieve(q)
        words = set(re.findall(r"[a-z]+", q.lower()))

        if not confident:
            if words & DOMAIN_WORDS:
                return self._escalate(tid, "question not covered by help articles", "No help article matched well enough, so a human should answer instead of guessing.")
            return {"id": tid, "action": "refuse",
                    "justification": "Question is outside appliance customer-support scope and matches no help article."}

        lowered = best.text.lower()
        refund_ok = amount is not None and amount <= REFUND_LIMIT
        if not refund_ok:
            for phrase, reason in DOC_ESCALATION_PHRASES:
                if phrase in lowered:
                    return self._escalate(tid, reason, f"Doc '{best.doc}' heading '{best.heading}' says to {phrase}.")

        answer, how = first_sentences(best.text), "extractive"
        if self.use_llm:
            from supportpilot.llm import call_ollama, write_reply
            answer, how = write_reply(q, best.heading, best.text, llm=self.llm or call_ollama)
        return {
            "id": tid,
            "action": "answer",
            "answer_text": answer,
            "reply_source": how,
            "source_doc": best.doc,
            "source_heading": best.heading,
            "justification": f"Doc '{best.doc}' heading '{best.heading}' covers this ({self.mode} score {score:.2f}).",
        }

    @staticmethod
    def _escalate(tid: str, reason: str, why: str) -> dict:
        return {"id": tid, "action": "escalate", "justification": why, "escalate_reason": reason}


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Run SupportPilot on a tickets file.")
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--tickets", default="data/tickets.jsonl")
    p.add_argument("--out", default="outputs/results.jsonl")
    p.add_argument("--mode", choices=["bm25", "hybrid"], default="hybrid")
    p.add_argument("--llm", action="store_true", help="write replies with the local LLM (Ollama)")
    p.add_argument("--rerank", action="store_true", help="re-order top hits with a cross-encoder")
    p.add_argument("--filter", action="store_true", help="metadata filter by appliance (Stage 16)")
    a = p.parse_args()
    agent = SupportAgent(Path(a.docs), mode=a.mode, use_llm=a.llm, rerank=a.rerank, use_filter=a.filter)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.tickets, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as w:
        for line in f:
            if line.strip():
                w.write(json.dumps(agent.handle(json.loads(line)), ensure_ascii=False) + "\n")
    print(f"Wrote results to {out}")


if __name__ == "__main__":
    main()
