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


def fetch_label(drug: str) -> dict:
    url = "https://api.fda.gov/drug/label.json"
    # search by generic name; limit=1 -> the most relevant label
    r = requests.get(url, params={"search": f'openfda.generic_name:"{drug}"', "limit": 1}, timeout=30)
    r.raise_for_status()
    res = r.json()["results"][0]
    out = {"drug": drug, "brand": res.get("openfda", {}).get("brand_name", [""])[0],
           "set_id": res.get("set_id"), "sections": {}}
    for s in LABEL_SECTIONS:
        if s in res:
            out["sections"][s] = " ".join(res[s])     # openFDA returns each section as a list of strings
    return out


def fetch_trials(drug: str, n: int = 5) -> list:
    url = "https://clinicaltrials.gov/api/v2/studies"
    r = requests.get(url, params={"query.intr": drug, "filter.overallStatus": "COMPLETED",
                                  "pageSize": n, "format": "json"}, timeout=30)
    r.raise_for_status()
    trials = []
    for st in r.json().get("studies", []):
        p = st["protocolSection"]
        trials.append({
            "nct_id": p["identificationModule"]["nctId"],
            "title": p["identificationModule"].get("briefTitle", ""),
            "conditions": p.get("conditionsModule", {}).get("conditions", []),
            "summary": p.get("descriptionModule", {}).get("briefSummary", ""),
            "primary_outcomes": [o.get("measure", "") for o in p.get("outcomesModule", {}).get("primaryOutcomes", [])],
        })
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
        print("saved", d)


if __name__ == "__main__":
    main()
