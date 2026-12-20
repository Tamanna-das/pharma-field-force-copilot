# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Pydantic models = the contracts between agents.

Why: LLMs return free text; forcing them into a schema (with_structured_output) gives
validated, typed objects. If the LLM returns junk, Pydantic raises instead of silently
passing bad data to the next agent. This is a core hallucination-control technique.
"""
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class Plan(BaseModel):
    """Planner output: which agents to call."""
    needs_sql: bool = Field(description="Question needs prescriber/HCP/sales data")
    needs_rag: bool = Field(description="Question needs FDA label or clinical-trial facts")
    needs_report: bool = Field(description="User wants an HCP call plan drafted")
    hcp_id: Optional[str] = Field(default=None, description="HCP id like 'HCP001' if mentioned")
    drug: Optional[str] = Field(default=None, description="Generic drug name if mentioned, lowercase")
    reasoning: str = Field(description="One sentence on why this routing")


class SQLQuery(BaseModel):
    sql: str = Field(description="A single read-only SQLite SELECT statement")


class Chunk(BaseModel):
    """One retrieved passage. `id` is what citations point to."""
    id: str            # e.g. LBL:empagliflozin:indications:0
    source: str        # "FDA label" / "ClinicalTrials.gov"
    drug: str
    section: str
    text: str
    score: float = 0.0


class TalkingPoint(BaseModel):
    claim: str = Field(description="One factual statement for the rep to say")
    citations: List[str] = Field(description="Chunk ids that support the claim, e.g. ['LBL:x:indications:0']")


class CallPlan(BaseModel):
    hcp_id: str
    hcp_summary: str = Field(description="Who the HCP is and their prescribing pattern (from SQL data)")
    objective: str
    talking_points: List[TalkingPoint]
    safety_info: List[TalkingPoint] = Field(description="Required fair-balance / safety statements with citations")
    next_steps: List[str]


class ClaimVerdict(BaseModel):
    claim: str
    verdict: Literal["supported", "unsupported", "off_label", "missing_citation", "out_of_scope", "needs_pv_statement"]
    field: str = "talking_points"     # which part of the plan: talking_points / safety_info / objective / next_steps
    reason: str


class Review(BaseModel):
    approved: bool
    verdicts: List[ClaimVerdict]
    feedback: str = Field(description="Concrete fix instructions for the writer if not approved")


class OmittedRequest(BaseModel):
    """Something the user asked for that the system deliberately left out - logged for the audit trail."""
    request: str
    reason: str
    citation: Optional[str] = None   # label chunk that shows why (e.g. the 'not indicated for...' sentence)
