# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Planner / router: decides WHICH agents run. It does not answer the question itself.

Why a planner: each specialist has a narrow job + narrow prompt -> fewer hallucinations,
cheaper calls, and easier debugging than one giant prompt that does everything.
"""
import re
from app import config
from app.llm import is_fake, structured
from app.schemas import Plan

DRUG_ALIASES = {"empagliflozin": ["empagliflozin", "jardiance"],
                "semaglutide": ["semaglutide", "ozempic"],
                "metformin": ["metformin", "glucophage"]}

PROMPT = """You are the router for a pharma field-force copilot.
Available agents:
- SQL agent: HCP (doctor) profiles, prescriptions (TRx/NRx by month and drug), call history.
- RAG agent: FDA label text and clinical-trial records for empagliflozin, semaglutide, metformin.
- Report agent: drafts an HCP call plan (needs an HCP id; uses both SQL and RAG).
Decide which are needed. Extract hcp_id (format HCP###) and the generic drug name if present.
Question: {question}"""


def detect_drug(text: str) -> str | None:
    t = text.lower()
    for generic, names in DRUG_ALIASES.items():
        if any(n in t for n in names):
            return generic
    return None


def plan(question: str) -> Plan:
    hcp = re.search(r"\bHCP\d{3}\b", question, re.I)
    if is_fake():
        q = question.lower()
        report = any(w in q for w in ["call plan", "plan a call", "prepare", "visit", "detail"])
        return Plan(
            needs_sql=report or any(w in q for w in ["prescrib", "trx", "nrx", "top", "hcp", "doctor", "declin", "call history"]),
            needs_rag=report or any(w in q for w in ["label", "indicat", "dose", "dosing", "safety", "warning",
                                                     "trial", "side effect", "contraindicat", "adverse", "approved"]),
            needs_report=report and bool(hcp),
            hcp_id=hcp.group(0).upper() if hcp else None,
            drug=detect_drug(question),
            reasoning="keyword rules (fake mode)")
    p = structured(Plan, config.JUDGE_MODEL).invoke(   # routing is easy -> cheaper model
        PROMPT.format(question=question))
    # Never trust the LLM blindly for IDs: normalise / back-fill with regex + alias map.
    p.hcp_id = hcp.group(0).upper() if hcp else p.hcp_id
    p.drug = detect_drug(question) or (p.drug.lower() if p.drug else None)
    if p.needs_report:
        p.needs_sql = p.needs_rag = True
    return p
