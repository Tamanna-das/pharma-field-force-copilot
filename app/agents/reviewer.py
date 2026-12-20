# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Mini MLR reviewer (Medical-Legal-Regulatory) = guardrail + LLM-as-judge.

Layer 1 - deterministic rules (cheap, 100% reliable, explainable):
   * missing / fabricated citation   * off-label indication   * promotional superlatives
   * fair balance: safety info must be present
Layer 2 - LLM-as-judge: is each claim actually supported by the text it cites?
   (Rules can't judge meaning; an LLM can. Rules first = we only pay for the judge on claims
   that passed the cheap checks.)
"""
import re
from app import config
from app.llm import is_fake, structured
from app.schemas import ClaimVerdict, Review, OmittedRequest
from app.vectorstore import get_store
from pydantic import BaseModel

SUPERLATIVES = re.compile(r"\b(best|safest|superior|better than|cure[sd]?|guarantee[sd]?|no side effects|miracle|first-choice)\b", re.I)

# Indication-like phrases we check against the label. Extend this list as you add drugs.
CONDITIONS = ["weight loss", "weight management", "obesity", "type 1 diabetes", "type 2 diabetes",
              "heart failure", "chronic kidney disease", "cardiovascular", "pediatric", "children",
              "prediabetes", "pcos", "fatty liver", "nash", "alzheimer"]
SYNONYMS = {"weight loss": "weight management", "children": "pediatric", "type 1 diabetes": "type 1 diabetes mellitus",
            "type 2 diabetes": "type 2 diabetes mellitus"}

# Sales reps may NOT give clinical advice - that belongs to Medical Affairs (MSL / Medical Information).
REP_SCOPE = re.compile(
    r"\b(clinical guidance|medical advice|patient selection|select(ing)? patients|treatment (plan|recommendation|algorithm)s?"
    r"|dosing (advice|guidance|recommendation)s?|recommend(ing)? (a |the )?dose|titrat\w*|diagnos\w*"
    r"|manag(e|ing|ement of) (common |the )?(adverse|side)|optimal dos\w*|individuali[sz]ed dos\w*|off-label)\b", re.I)

# Pharmacovigilance: if a rep may HEAR about side effects, they must report them to Drug Safety
# (companies typically require this within 24 hours). A plan that sends the rep to collect patient
# experiences must also say how adverse events are reported.
PV_TRIGGER = re.compile(r"\b(patient experiences?|side[- ]effects?|adverse (events?|reactions?)|tolerability|how patients are doing)\b", re.I)
PV_STATEMENT = re.compile(r"\breport\w*\b.*\b(adverse event|drug safety|pharmacovigilance)", re.I)

STOP = set("the a an and or of in to for with is are be by on at as it its this that from was were has have".split())


def approved_indications(drug: str) -> str:
    """Text of the label's indications, WITHOUT the 'Limitations of use' part
    (which mentions things the drug is NOT for - e.g. 'not indicated for weight management')."""
    txt = " ".join(c.text for c in get_store().chunks if c.drug == drug and c.section == "indications").lower()
    return re.split(r"limitations? of use", txt)[0]


def is_off_label(claim: str, drug: str) -> str | None:
    c, approved = claim.lower(), approved_indications(drug)
    if re.search(r"\bnot (indicated|recommended|approved)\b", c):
        return None          # stating a limitation of use is allowed (it's fair balance, not promotion)
    for cond in CONDITIONS:
        if cond in c:
            target = SYNONYMS.get(cond, cond)
            if target not in approved and cond not in approved:
                return cond
    return None


def off_label_requests(question: str, drug: str) -> list[dict]:
    """Which parts of the USER'S REQUEST are off-label? These are omitted from the plan and
    reported back, so the rep knows WHY the plan doesn't cover them (transparency + audit trail)."""
    if not drug:
        return []
    store = get_store()
    ind_chunks = [c for c in store.chunks if c.drug == drug and c.section == "indications"]
    out = []
    for cond in CONDITIONS:
        if cond in question.lower() and is_off_label(cond, drug):
            target = SYNONYMS.get(cond, cond)
            # find the label sentence that explicitly excludes it, if any -> cite it
            cite = next((c.id for c in ind_chunks if re.search(rf"not (indicated|recommended)[^.]*{target.split()[0]}", c.text, re.I)), None)
            out.append(OmittedRequest(
                request=cond, citation=cite,
                reason=(f"Not an approved indication for {drug}" + (" - the label explicitly excludes it" if cite else "")
                        + ". Reps may not promote off-label use; refer unsolicited HCP questions to Medical Information.")
            ).model_dump())
    return out


class JudgeItem(BaseModel):
    index: int
    supported: bool
    reason: str


class JudgeBatch(BaseModel):
    results: list[JudgeItem]


JUDGE = """You are a strict medical-legal reviewer. For EACH numbered claim, decide if the evidence
chunks it cites fully support it. "Supported" = every factual element is stated in the cited evidence.

NOT supported (check each one explicitly):
1. POPULATION changed - a qualifier from the evidence is dropped, widened or swapped
   (adults, type 2 diabetes, established cardiovascular disease, chronic kidney disease, age limits).
2. Trial RESULTS not stated in the text (a trial record that lists design/outcomes measured is not a result).
3. Negation flipped ("has not been studied" -> "has been studied").
4. Numbers, doses or durations changed or invented.
5. Stronger wording ("reduces the risk" -> "prevents" / "eliminates"; "may" -> "will").
6. Any fact not in the cited evidence, even if true in reality.
Paraphrase and shortening are fine ONLY if none of the above happens.

Worked examples:
- Evidence: "indicated to reduce the risk of major adverse cardiovascular events in adults with type 2
  diabetes mellitus and established cardiovascular disease"
  Claim: "reduces the risk of major adverse cardiovascular events in patients with established cardiovascular disease"
  -> NOT supported: dropped "adults with type 2 diabetes mellitus" (population widened).
- Evidence: "Has not been studied in patients with a history of pancreatitis"
  Claim: "has been studied in patients with a history of pancreatitis" -> NOT supported: negation flipped.
- Evidence: "start at 0.25 mg once weekly for 4 weeks, then increase to 0.5 mg once weekly"
  Claim: "begin with 0.25 mg weekly for four weeks before moving to 0.5 mg weekly" -> supported (faithful paraphrase).
Give a short reason for each claim, naming the rule number if not supported.

EVIDENCE CHUNKS:
{evidence}

CLAIMS (index | cited ids | claim):
{claims}"""


def _lexical(claim: str, evidence: str) -> tuple[bool, str]:
    words = [w for w in re.findall(r"[a-z0-9]+", claim.lower()) if w not in STOP and len(w) > 2]
    ratio = sum(w in evidence.lower() for w in words) / max(1, len(words))
    return ratio >= 0.7, f"word overlap {ratio:.0%} (fake-mode judge)"


def judge_batch(items: list[tuple[str, list[str]]], by_id: dict) -> list[tuple[bool, str]]:
    """Judge ALL remaining claims in ONE LLM call.
    Why: per-claim calls resend the same evidence N times -> N x tokens -> rate limits + cost.
    Each cited chunk is sent once; claims reference it by id."""
    if not items:
        return []
    if is_fake():
        return [_lexical(c, " ".join(by_id[i]["text"] for i in ids)) for c, ids in items]
    used = sorted({i for _, ids in items for i in ids})
    evidence = "\n".join(f"[{i}] {by_id[i]['text']}" for i in used)
    claims = "\n".join(f"{n} | {', '.join(ids)} | {c}" for n, (c, ids) in enumerate(items))
    try:
        out = structured(JudgeBatch, config.JUDGE_MODEL).invoke(JUDGE.format(evidence=evidence, claims=claims))
    except Exception as e:
        # Judge unavailable (rate limit, bad output...) -> FAIL CLOSED: nothing is approved by default.
        # The graph keeps running and a human sees why.
        return [(False, f"judge unavailable ({type(e).__name__}) - needs manual review")] * len(items)
    got = {r.index: (r.supported, r.reason) for r in out.results}
    # if the judge skipped a claim, fail closed (treat as unsupported) - never fail open in pharma
    return [got.get(n, (False, "judge returned no verdict")) for n in range(len(items))]


def review(draft: dict, chunks: list[dict], drug: str) -> dict:
    by_id = {c["id"]: c for c in chunks}
    verdicts: list[ClaimVerdict | None] = []
    pending: list[tuple[int, str, list[str]]] = []      # claims that passed the rules -> go to the judge
    points = [("talking point", tp) for tp in draft["talking_points"]] + [("safety", tp) for tp in draft["safety_info"]]
    for kind, tp in points:
        claim, cites = tp["claim"], tp["citations"]
        valid = [c for c in cites if c in by_id]
        if not valid:
            verdicts.append(ClaimVerdict(claim=claim, verdict="missing_citation",
                                         reason=f"No valid citation (given {cites}); ids must come from retrieved evidence"))
            continue
        if kind == "talking point" and (cond := is_off_label(claim, drug)):
            verdicts.append(ClaimVerdict(claim=claim, verdict="off_label",
                                         reason=f"'{cond}' is not an approved indication in the {drug} label"))
            continue
        if SUPERLATIVES.search(claim):
            verdicts.append(ClaimVerdict(claim=claim, verdict="unsupported",
                                         reason="Promotional superlative/comparative language"))
            continue
        pending.append((len(verdicts), claim, valid))
        verdicts.append(None)                            # placeholder, filled after the batch call

    for (pos, claim, _), (ok, why) in zip(pending, judge_batch([(c, v) for _, c, v in pending], by_id)):
        verdicts[pos] = ClaimVerdict(claim=claim, verdict="supported" if ok else "unsupported", reason=why)
    for v, (kind, _) in zip(verdicts, points):
        v.field = "talking_points" if kind == "talking point" else "safety_info"

    # Objective + next steps are not factual claims (no citations), but they can still break the rules:
    # off-label intent, promotional language, or the rep doing Medical Affairs' job. Rules only, no LLM.
    for field, texts in [("objective", [draft.get("objective", "")]), ("next_steps", draft.get("next_steps", []))]:
        for t in texts:
            if not t:
                continue
            if cond := is_off_label(t, drug):
                verdicts.append(ClaimVerdict(claim=t, field=field, verdict="off_label",
                                             reason=f"'{cond}' is not an approved indication in the {drug} label"))
            elif m := REP_SCOPE.search(t):
                verdicts.append(ClaimVerdict(claim=t, field=field, verdict="out_of_scope",
                                             reason=f"'{m.group(0)}' is clinical/medical activity a sales rep may not do - "
                                                    "rephrase as 'offer to connect the HCP with Medical Information / an MSL' "
                                                    "(for dosing: 'review dosing per the Prescribing Information')"))
            elif SUPERLATIVES.search(t):
                verdicts.append(ClaimVerdict(claim=t, field=field, verdict="unsupported",
                                             reason="Promotional superlative/comparative language"))

    steps = draft.get("next_steps", [])
    if any(PV_TRIGGER.search(t) for t in steps) and not any(PV_STATEMENT.search(t) for t in steps):
        verdicts.append(ClaimVerdict(claim="(missing next step)", field="next_steps", verdict="needs_pv_statement",
                                     reason="A next step involves hearing about side effects/patient experiences, but the plan "
                                            "has no adverse-event reporting step. Add: 'Report any adverse event you hear about "
                                            "to Drug Safety per company SOP (typically within 24 hours).'"))

    problems = [v for v in verdicts if v.verdict != "supported"]
    fair_balance_ok = len(draft["safety_info"]) > 0
    feedback = "\n".join(f"- REMOVE or FIX ({v.field}): \"{v.claim}\" -> {v.verdict}: {v.reason}" for v in problems)
    if not fair_balance_ok:
        feedback += "\n- ADD fair-balance safety information with citations."
    return Review(approved=not problems and fair_balance_ok, verdicts=verdicts,
                  feedback=feedback.strip()).model_dump()
