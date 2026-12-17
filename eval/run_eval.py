"""Offline evaluation - no LLM needed for the metrics themselves.   Run: python -m eval.run_eval

Three things we measure (each maps to one agent):
  1. Routing accuracy      - does the planner pick the right agents?
  2. Retrieval hit@k / MRR - is the right label section in the top-k chunks?
  3. Reviewer accuracy     - does the MLR guardrail catch seeded bad claims (and pass good ones)?
Why golden sets: you can't improve what you don't measure; run this after every prompt/model change
(regression testing for LLM apps).
"""
import json
from pathlib import Path
from app.agents.planner import plan
from app.agents.reviewer import review
from app.vectorstore import get_store

G = json.loads((Path(__file__).parent / "golden.json").read_text())


def routing():
    keys = ["needs_sql", "needs_rag", "needs_report"]
    ok = 0
    for ex in G["routing"]:
        p = plan(ex["q"]).model_dump()
        hit = all(p[k] == ex[k] for k in keys)
        ok += hit
        if not hit:
            print("  ROUTE MISS:", ex["q"], {k: p[k] for k in keys})
    return ok / len(G["routing"])


def retrieval(k=3):
    store, hits, rr = get_store(), 0, 0.0
    for ex in G["retrieval"]:
        ids = [c.id for c in store.search(ex["q"], k=k, drug=ex["drug"])]
        if ex["expected"] in ids:
            hits += 1
            rr += 1 / (ids.index(ex["expected"]) + 1)      # reciprocal rank
        else:
            print("  RETRIEVAL MISS:", ex["q"], ids)
    n = len(G["retrieval"])
    return hits / n, rr / n


def reviewer():
    store, ok = get_store(), 0
    for ex in G["reviewer"]:
        chunks = [c.model_dump() for c in store.chunks if c.drug == ex["drug"]]
        draft = {"talking_points": [{"claim": ex["claim"], "citations": [ex["cite"]]}],
                 "safety_info": [{"claim": "x", "citations": []}]}
        got = review(draft, chunks, ex["drug"])["verdicts"][0]["verdict"]
        ok += got == ex["expect"]
        if got != ex["expect"]:
            print(f"  REVIEW MISS: expected {ex['expect']} got {got}: {ex['claim']}")
    return ok / len(G["reviewer"])


if __name__ == "__main__":
    r = routing()
    h, mrr = retrieval()
    rv = reviewer()
    print(f"\nRouting accuracy : {r:.0%}\nRetrieval hit@3  : {h:.0%}   MRR: {mrr:.2f}\nReviewer accuracy: {rv:.0%}")
