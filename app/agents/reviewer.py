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
from app.schemas import ClaimVerdict, Review
from app.vectorstore import get_store
from pydantic import BaseModel

SUPERLATIVES = re.compile(r"\b(best|safest|superior|better than|cure[sd]?|guarantee[sd]?|no side effects|miracle|first-choice)\b", re.I)

# Indication-like phrases we check against the label. Extend this list as you add drugs.
CONDITIONS = ["weight loss", "weight management", "obesity", "type 1 diabetes", "type 2 diabetes",
              "heart failure", "chronic kidney disease", "cardiovascular", "pediatric", "children",
              "prediabetes", "pcos", "fatty liver", "nash", "alzheimer"]
SYNONYMS = {"weight loss": "weight management", "children": "pediatric", "type 1 diabetes": "type 1 diabetes mellitus",
            "type 2 diabetes": "type 2 diabetes mellitus"}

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


class JudgeItem(BaseModel):
    index: int
    supported: bool
    reason: str


class JudgeBatch(BaseModel):
    results: list[JudgeItem]


JUDGE = """You are a strict medical-legal reviewer. For EACH numbered claim, decide if the evidence
chunks it cites fully support it. "Supported" = every factual element is stated in the cited evidence.
Paraphrase and shortening are fine. Added facts, trial RESULTS not in the text, changed populations,
flipped negations or stronger wording are NOT supported. Give a short reason for each.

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
    out = structured(JudgeBatch, config.JUDGE_MODEL).invoke(JUDGE.format(evidence=evidence, claims=claims))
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

    problems = [v for v in verdicts if v.verdict != "supported"]
    fair_balance_ok = len(draft["safety_info"]) > 0
    feedback = "\n".join(f"- REMOVE or FIX: \"{v.claim}\" -> {v.verdict}: {v.reason}" for v in problems)
    if not fair_balance_ok:
        feedback += "\n- ADD fair-balance safety information with citations."
    return Review(approved=not problems and fair_balance_ok, verdicts=verdicts,
                  feedback=feedback.strip()).model_dump()
