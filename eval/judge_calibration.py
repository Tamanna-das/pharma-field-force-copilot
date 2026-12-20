# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Judge calibration: measure the LLM-as-judge against HAND-LABELLED claims (needs a real LLM).
Run: python -m eval.judge_calibration

recall    = of the claims that SHOULD be flagged, how many did it flag?   (missed = dangerous)
precision = of the claims it flagged, how many were really bad?           (false alarms = wasted review)
"Judge unavailable" (rate limit / error) is EXCLUDED and reported separately: in production the
judge fails closed, but counting a non-answer as a correct flag would inflate recall.
Keep the judge model + prompt FIXED when comparing runs, or the numbers are not comparable.
"""
import json
import time
from collections import Counter
from pathlib import Path
from app import config
from app.llm import is_fake
from app.agents.reviewer import judge_batch

BATCH = 4   # small batches keep each call under free-tier tokens-per-minute limits

if __name__ == "__main__":
    if is_fake():
        raise SystemExit("Calibration needs a real LLM judge. Set LLM_MODEL / JUDGE_MODEL in .env")
    cases = json.loads((Path(__file__).parent / "judge_cases.json").read_text())
    preds = []
    for start in range(0, len(cases), BATCH):
        part = cases[start:start + BATCH]
        by_id = {f"E{start + i}": {"text": c["evidence"]} for i, c in enumerate(part)}
        items = [(c["claim"], [f"E{start + i}"]) for i, c in enumerate(part)]
        print(f"judging cases {start + 1}-{start + len(part)} ...", flush=True)
        preds += judge_batch(items, by_id)
        time.sleep(3)

    tp = fp = fn = tn = errors = 0
    missed = Counter()
    print(f"\nJudge model: {config.JUDGE_MODEL}\n")
    for c, (ok, why) in zip(cases, preds):
        if why.startswith("judge unavailable"):
            errors += 1
            continue
        flagged, bad = not ok, not c["supported"]
        tp += flagged and bad; fp += flagged and not bad; fn += bad and not flagged; tn += ok and not bad
        if flagged != bad:
            if bad: missed[c["type"]] += 1
            print(f"{'MISSED (false negative)' if bad else 'FALSE ALARM'} [{c['type']}]: {c['claim']}\n    judge said: {why}\n")
    scored = len(cases) - errors
    if errors:
        print(f"WARNING: {errors} case(s) got no judge answer (rate limit?) and were excluded. Rerun later.")
    if scored:
        print(f"Scored cases: {scored}  |  accuracy {(tp + tn) / scored:.0%}")
        print(f"Recall (bad claims caught): {tp / max(1, tp + fn):.0%}   Precision (flags that were right): {tp / max(1, tp + fp):.0%}")
    if missed:
        print("Missed by type:", dict(missed))
