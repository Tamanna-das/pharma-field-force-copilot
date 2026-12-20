# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""RAG agent: retrieve label + trial evidence for the question.

Two retrieval modes:
 - semantic search on the question (what the user asked about)
 - MANDATORY retrieval of indications + safety sections when drafting a call plan.
   Why: the writer must have the approved indication (to stay on-label) and safety text
   (fair balance) in context - we never leave that to chance similarity scores.
"""
from app.vectorstore import get_store

SAFETY_SECTIONS = ["boxed_warning", "contraindications", "warnings_and_cautions"]


def rag_agent(question: str, drug: str | None, for_report: bool) -> list[dict]:
    store = get_store()
    hits = store.search(question, drug=drug)
    if for_report and drug:
        # Boxed warning = the most important safety text on a label. Picked BY SECTION, never by
        # similarity: on real labels it lost the top-k race to other warning chunks and went missing.
        hits = [c for c in store.chunks if c.drug == drug and c.section == "boxed_warning"] + hits
        hits += store.search(f"{drug} indications", k=3, drug=drug, sections=["indications"])
        hits += store.search(f"{drug} warnings contraindications risk", k=3, drug=drug, sections=SAFETY_SECTIONS)
        hits += store.search(f"{drug} cardiovascular outcomes trial", k=2, drug=drug, sections=["trial"])
    seen, out = set(), []
    for c in hits:                                   # de-duplicate by chunk id, keep order
        if c.id not in seen:
            seen.add(c.id)
            out.append(c.model_dump())
    return out
