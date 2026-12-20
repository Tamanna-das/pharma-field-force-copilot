# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Download real public data: FDA drug labels (openFDA) + trial records (ClinicalTrials.gov v2 API).

Why these sources: both are free, public, no key needed - and they are exactly what medical
affairs teams cite. Run on your laptop (needs internet):
    python -m ingest.fetch_fda --drugs empagliflozin semaglutide metformin
Offline? The repo ships small sample files in data/labels and data/trials so everything still runs.
"""
import argparse
import json
import requests
from app import config

LABEL_SECTIONS = ["indications_and_usage", "dosage_and_administration", "contraindications",
                  "boxed_warning", "warnings_and_cautions", "adverse_reactions", "clinical_studies"]


# Which PRODUCT's label we want. Searching by generic name alone returned combination
# products (Synjardy = empagliflozin + metformin, Zituvimet = sitagliptin + metformin),
# so we search by brand where one exists, and always reject multi-ingredient labels.
BRANDS = {"empagliflozin": "JARDIANCE", "semaglutide": "OZEMPIC"}   # metformin: single-ingredient generic

# Landmark trials fetched by NCT id (a keyword search returns whichever small trials come first).
KEY_TRIALS = {
    "empagliflozin": ["NCT01131676", "NCT03057977"],   # EMPA-REG OUTCOME, EMPEROR-Reduced
    "semaglutide": ["NCT01720446", "NCT03819153"],     # SUSTAIN-6, FLOW
}


def is_single_ingredient(res: dict, drug: str) -> bool:
    names = [n.upper() for n in res.get("openfda", {}).get("generic_name", [])]
    return bool(names) and all(drug.upper() in n and " AND " not in n and "," not in n for n in names)


def fetch_label(drug: str) -> dict:
    url = "https://api.fda.gov/drug/label.json"
    brand = BRANDS.get(drug)
    query = f'openfda.brand_name:"{brand}"' if brand else f'openfda.generic_name:"{drug}"'
    r = requests.get(url, params={"search": query, "limit": 25}, timeout=30)   # 25 candidates, then filter
    r.raise_for_status()
    candidates = [x for x in r.json()["results"]
                  if is_single_ingredient(x, drug) and "indications_and_usage" in x
                  and (not brand or brand in [b.upper() for b in x.get("openfda", {}).get("brand_name", [])])]
    if not candidates:
        raise SystemExit(f"No single-ingredient label found for {drug} ({query})")
    res = candidates[0]
    out = {"drug": drug, "brand": res.get("openfda", {}).get("brand_name", [""])[0],
           "set_id": res.get("set_id"), "sections": {}}
    for s in LABEL_SECTIONS:
        if s in res:
            out["sections"][s] = " ".join(res[s])     # openFDA returns each section as a list of strings
    return out


def _trial(study: dict) -> dict:
    p = study["protocolSection"]
    return {
            "nct_id": p["identificationModule"]["nctId"],
            "title": p["identificationModule"].get("briefTitle", ""),
            "conditions": p.get("conditionsModule", {}).get("conditions", []),
            "summary": p.get("descriptionModule", {}).get("briefSummary", ""),
            "primary_outcomes": [o.get("measure", "") for o in p.get("outcomesModule", {}).get("primaryOutcomes", [])],
    }


def fetch_trials(drug: str, n: int = 3) -> list:
    base = "https://clinicaltrials.gov/api/v2/studies"
    trials = []
    for nct in KEY_TRIALS.get(drug, []):               # 1) landmark trials, by id
        r = requests.get(f"{base}/{nct}", params={"format": "json"}, timeout=30)
        r.raise_for_status()
        trials.append(_trial(r.json()))
    r = requests.get(base, params={"query.intr": drug, "filter.overallStatus": "COMPLETED",   # 2) a few more
                                   "pageSize": n, "format": "json"}, timeout=30)
    r.raise_for_status()
    seen = {t["nct_id"] for t in trials}
    trials += [t for t in map(_trial, r.json().get("studies", [])) if t["nct_id"] not in seen]
    return trials


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drugs", nargs="+", default=["empagliflozin", "semaglutide", "metformin"])
    args = ap.parse_args()
    config.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    config.TRIALS_DIR.mkdir(parents=True, exist_ok=True)
    for d in args.drugs:
        (config.LABELS_DIR / f"{d}.json").write_text(json.dumps(fetch_label(d), indent=2))
        (config.TRIALS_DIR / f"{d}.json").write_text(json.dumps({"drug": d, "trials": fetch_trials(d)}, indent=2))
        print(f"saved {d}: label brand = {json.loads((config.LABELS_DIR / f'{d}.json').read_text())['brand']}")


if __name__ == "__main__":
    main()
