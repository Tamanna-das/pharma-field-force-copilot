# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Report agent: drafts the HCP call plan, every claim tied to a chunk id.

Hallucination control here:
 - Evidence is given WITH ids, and the schema forces a `citations` list per claim.
 - Prompt says: only use the evidence; if not in evidence, don't say it.
 - On a revision, the reviewer's feedback is appended so the writer fixes specific problems.
"""
import json
from app.llm import is_fake, structured
from app.schemas import CallPlan, TalkingPoint

PROMPT = """You are a pharma medical-content writer preparing a sales rep's call plan.
STRICT RULES:
- Use ONLY the evidence below. Every talking point and safety statement must cite chunk ids from it.
- Stay on-label: only promote indications that appear in the label's INDICATIONS section.
- No superlatives or comparative claims ("best", "safest", "better than") unless evidence states them.
- Trial records (CT:...) list design and outcomes MEASURED, not results. Never write that a trial
  "showed", "demonstrated" or "reduced" anything unless the evidence text states that result.
- Do NOT add facts from your own knowledge. Stay close to the label wording; keep negations exact
  ("has not been studied" must stay "has not been studied").
- Next steps are things a SALES REP may do (share approved materials, access/coverage resources, schedule
  follow-up, offer to connect the HCP with Medical Information or an MSL). Never clinical guidance,
  dosing advice, "optimal dosing", patient selection or management of adverse events - that is Medical Affairs' job.
- If any next step involves side effects, tolerability or patient experiences, ALSO add the next step:
  "Report any adverse event you hear about to Drug Safety per company SOP (typically within 24 hours)."
- Keep every population qualifier from the label exactly (e.g. "adults with type 2 diabetes mellitus and
  established cardiovascular disease") - never shorten it to a broader group.
- Fewer, fully supported claims are better than many weak ones (4-6 talking points max).
- Include fair-balance safety info (boxed warning / contraindications / key warnings) with citations.
- Use the HCP data to tailor the objective (prescribing trend, specialty, past call notes).

HCP DATA (from database):
{hcp}

EVIDENCE (id | source | section | text):
{evidence}

DRUG: {drug}
USER REQUEST: {question}
{excluded}{feedback}"""

FEEDBACK_NOTE = """
Keep every claim that was NOT flagged exactly as it was. Only remove or fix the flagged claims.
Do not add new claims in a revision."""


def format_evidence(chunks: list[dict]) -> str:
    return "\n".join(f"[{c['id']}] | {c['source']} | {c['section']} | {c['text']}" for c in chunks)


def _first_sentence(text: str) -> str:
    return text.split(". ")[0].strip().rstrip(".") + "."


def fake_report(question, hcp, chunks, drug, feedback) -> CallPlan:
    """Template writer for no-API-key mode. On the FIRST draft it deliberately over-reaches
    when the user asks about weight loss - simulating a real LLM hallucination - so you can
    watch the reviewer catch it and the revision loop remove it."""
    h = hcp.get("hcp", {})
    rx = {r["drug"]: r for r in hcp.get("rx", [])}.get(drug, {})
    trend = "growing" if (rx.get("trx_last3m") or 0) >= (rx.get("trx_prev3m") or 0) else "declining"
    ind = sorted([c for c in chunks if c["section"] == "indications"], key=lambda c: c["id"])
    saf = [c for c in chunks if c["section"] in ("boxed_warning", "contraindications", "warnings_and_cautions")]
    trials = [c for c in chunks if c["section"] == "trial"]
    tps = [TalkingPoint(claim=_first_sentence(c["text"]), citations=[c["id"]]) for c in ind[:1] + trials[:1]]
    if "weight" in question.lower() and not feedback:
        tps.append(TalkingPoint(claim=f"{drug.title()} is the best option for weight loss in patients with obesity.",
                                citations=[ind[0]["id"]] if ind else []))
    return CallPlan(
        hcp_id=h.get("hcp_id", "?"),
        hcp_summary=f"{h.get('name')} ({h.get('specialty')}, {h.get('city')}), tier {h.get('tier')}, "
                    f"{h.get('segment')}. {drug} TRx last 3m={rx.get('trx_last3m')} vs prior 3m={rx.get('trx_prev3m')} ({trend}).",
        objective=f"{'Re-engage and address barriers' if trend == 'declining' else 'Reinforce on-label use'} for {drug} "
                  f"in appropriate adult patients.",
        talking_points=tps,
        safety_info=[TalkingPoint(claim=_first_sentence(c["text"]), citations=[c["id"]]) for c in saf[:2]],
        next_steps=["Leave approved patient materials", "Schedule follow-up in 4 weeks"],
    )


def report_agent(question: str, hcp: dict, chunks: list[dict], drug: str, feedback: str = "",
                 omitted: list[dict] | None = None) -> dict:
    fb = f"\nREVIEWER FEEDBACK ON YOUR PREVIOUS DRAFT - FIX ALL OF IT:\n{feedback}{FEEDBACK_NOTE}" if feedback else ""
    if is_fake():
        plan = fake_report(question, hcp, chunks, drug, feedback)
    else:
        plan = structured(CallPlan).invoke(PROMPT.format(
            hcp=json.dumps(hcp, indent=1), evidence=format_evidence(chunks), drug=drug,
            question=question, feedback=fb,
            excluded="".join(f"EXCLUDED FROM THIS PLAN (off-label, do not mention as a benefit): {o['request']}\n"
                             for o in omitted or [])))
    return plan.model_dump()
