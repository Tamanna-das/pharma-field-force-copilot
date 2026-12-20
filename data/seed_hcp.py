# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Create a synthetic prescriber (HCP) database in SQLite.

Why synthetic: real prescriber data (IQVIA/Symphony) is licensed. Synthetic data with a
realistic schema shows you understand the domain without legal risk.
Run:  python -m data.seed_hcp
"""
import random
import sqlite3
from datetime import date, timedelta
from app import config

random.seed(42)  # reproducible: same DB every run -> stable demos and evals

FIRST = ["Aarav", "Maria", "James", "Priya", "Chen", "Fatima", "David", "Sofia", "Rahul", "Emily",
         "Omar", "Grace", "Lucas", "Ananya", "Noah", "Hannah", "Vikram", "Olivia", "Ethan", "Mei"]
LAST = ["Shah", "Garcia", "Smith", "Iyer", "Wang", "Khan", "Brown", "Rossi", "Mehta", "Johnson",
        "Ali", "Lee", "Martin", "Das", "Wilson", "Kim", "Rao", "Clark", "Lopez", "Zhang"]
SPECIALTIES = ["Endocrinology", "Cardiology", "Nephrology", "Internal Medicine", "Family Medicine"]
CITIES = [("Boston", "MA"), ("Chicago", "IL"), ("Houston", "TX"), ("Phoenix", "AZ"),
          ("Seattle", "WA"), ("Atlanta", "GA"), ("Denver", "CO"), ("Miami", "FL")]
DRUGS = ["empagliflozin", "semaglutide", "metformin"]
CHANNELS = ["in-person", "virtual", "email"]

SCHEMA = """
DROP TABLE IF EXISTS calls; DROP TABLE IF EXISTS prescriptions; DROP TABLE IF EXISTS hcp;
CREATE TABLE hcp (
  hcp_id TEXT PRIMARY KEY, name TEXT, specialty TEXT, city TEXT, state TEXT,
  tier TEXT CHECK (tier IN ('A','B','C')),          -- A = highest potential
  segment TEXT                                       -- e.g. 'Early adopter'
);
CREATE TABLE prescriptions (
  hcp_id TEXT REFERENCES hcp(hcp_id), drug TEXT, month TEXT,  -- 'YYYY-MM'
  trx INTEGER,   -- total prescriptions
  nrx INTEGER    -- new prescriptions (a leading indicator)
);
CREATE TABLE calls (
  hcp_id TEXT REFERENCES hcp(hcp_id), call_date TEXT, channel TEXT, notes TEXT
);
CREATE INDEX idx_rx_hcp ON prescriptions(hcp_id);
"""


def main(n_hcp: int = 40):
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.executescript(SCHEMA)
    months = [f"2026-{m:02d}" for m in range(1, 13)]
    for i in range(1, n_hcp + 1):
        hid = f"HCP{i:03d}"
        city, state = random.choice(CITIES)
        spec = random.choice(SPECIALTIES)
        tier = random.choices("ABC", weights=[2, 3, 5])[0]
        seg = random.choice(["Early adopter", "Loyalist", "Skeptic", "Cost-conscious"])
        con.execute("INSERT INTO hcp VALUES (?,?,?,?,?,?,?)",
                    (hid, f"Dr. {random.choice(FIRST)} {random.choice(LAST)}", spec, city, state, tier, seg))
        scale = {"A": 40, "B": 20, "C": 8}[tier]
        for drug in DRUGS:
            base = scale * random.uniform(0.3, 1.5) * (1.6 if drug == "metformin" else 1)
            trend = random.uniform(-0.05, 0.08)            # monthly growth or decline
            for k, m in enumerate(months):
                trx = max(0, int(base * (1 + trend) ** k + random.gauss(0, 2)))
                con.execute("INSERT INTO prescriptions VALUES (?,?,?,?,?)",
                            (hid, drug, m, trx, int(trx * random.uniform(0.15, 0.35))))
        for _ in range(random.randint(1, 5)):
            d = date(2026, 1, 1) + timedelta(days=random.randint(0, 340))
            note = random.choice(["Asked about renal dosing", "Interested in CV outcomes data",
                                  "Concerned about cost/coverage", "Requested patient brochures",
                                  "Asked about GI side effects", "No time, brief call"])
            con.execute("INSERT INTO calls VALUES (?,?,?,?)", (hid, d.isoformat(), random.choice(CHANNELS), note))
    con.commit()
    print(f"Seeded {n_hcp} HCPs into {config.DB_PATH}")


if __name__ == "__main__":
    main()
