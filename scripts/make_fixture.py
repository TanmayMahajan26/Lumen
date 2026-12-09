"""Generate a SYNTHETIC fixture so UI/API work can start before the real dataset is wired.

    python scripts/make_fixture.py && LUMEN_DATA_DIR=data/fixtures python scripts/run_desk.py --no-llm

Synthetic data is for development only. Never submit outputs built from it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures"
SECTORS = ["Banking", "IT", "FMCG", "Auto", "Pharma", "Energy"]

rng = np.random.default_rng(7)
dates = pd.bdate_range("2025-01-01", periods=260)
rows, cos = [], []
for k in range(18):
    code = f"Z{k:02d}"  # 'Z' prefix marks synthetic companies
    cos.append({"company": code, "sector": SECTORS[k % len(SECTORS)]})
    px = 100 * np.cumprod(1 + rng.normal(0.0004 * ((k % 4) - 1), 0.016, len(dates)))
    rows += [{"date": d.date(), "company": code, "close": round(p, 2), "volume": int(1e5 * (1 + rng.random()))}
             for d, p in zip(dates, px)]

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(OUT / "prices.csv", index=False)
pd.DataFrame(cos).to_csv(OUT / "companies.csv", index=False)
for sub in ("filings", "news", "social", "macro"):
    (OUT / sub).mkdir(exist_ok=True)
(OUT / "filings" / "Z01-q2.json").write_text(json.dumps({
    "id": "filings/Z01-q2", "company": "Z01", "date": "2025-11-10", "title": "Z01 Q2 results",
    "text": "Revenue from operations rose 12.5% year on year to Rs 980 crore.\n\n"
            "EBITDA margin expanded by 150 basis points on lower input costs.\n\n"
            "Management guided for double-digit growth in the second half."}))
(OUT / "macro" / "rbi.json").write_text(json.dumps({
    "id": "macro/rbi-oct", "date": "2025-10-08", "title": "RBI policy",
    "text": "The RBI Monetary Policy Committee kept the repo rate unchanged at 6.50%."}))
(OUT / "social" / "posts.jsonl").write_text("\n".join(json.dumps({
    "id": f"social/p{i}", "company": "Z03", "author": f"acct{i}", "date": f"2025-12-20T10:0{i}:00",
    "text": "Z03 is the next multibagger, operator buying, guaranteed 3x before Monday"}) for i in range(4)))
(OUT / "news" / "n1.json").write_text(json.dumps({
    "id": "news/n1", "company": "Z01", "date": "2025-12-15", "author": "wire",
    "text": "Company Z01 shares traded higher after its quarterly update."}))
print(f"Synthetic fixture written to {OUT}")
