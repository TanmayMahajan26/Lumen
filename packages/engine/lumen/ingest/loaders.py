"""Dataset adapter. OWNER: A.

TODO(A, hour 1): open data/raw/, look at the real file layout, and fill in the
`_load_*` functions so they return our schemas. Everything downstream only
depends on the return types here, so nobody else is blocked once this works.

Rules: ONLY the provided dataset. No external market data. Never try to map
"Company A17" to a real ticker.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from lumen.config import DATA_RAW
from lumen.schemas import TRUST_BY_SOURCE, Document, FeedItem, SourceType


def load_prices(root: Path = DATA_RAW) -> pd.DataFrame:
    """Return long-format prices: columns [date, company, open, high, low, close, volume].

    Also expected: an index series with company == "INDEX" (if the dataset has none,
    build an equal-weight index from all companies — see forecast.features.build_index).
    """
    # TODO(A): adapt to the real file name/format
    for name in ("prices.csv", "prices.parquet"):
        p = root / name
        if p.exists():
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            df.columns = [c.lower() for c in df.columns]
            df["date"] = pd.to_datetime(df["date"])
            return df.sort_values(["company", "date"]).reset_index(drop=True)
    raise FileNotFoundError(f"No prices file found in {root}. Fill in ingest/loaders.py.")


def load_sectors(root: Path = DATA_RAW) -> dict[str, str]:
    """company -> sector. TODO(A)."""
    p = root / "companies.csv"
    if p.exists():
        df = pd.read_csv(p)
        df.columns = [c.lower() for c in df.columns]
        return dict(zip(df["company"], df.get("sector", "Unknown")))
    return {}


def _doc(doc_id: str, source: SourceType, text: str, **kw) -> Document:
    return Document(doc_id=doc_id, source_type=source, trust=TRUST_BY_SOURCE[source], text=text, **kw)


def load_documents(root: Path = DATA_RAW) -> list[Document]:
    """Filings, transcripts, macro events, news and social as Documents. TODO(A)."""
    docs: list[Document] = []
    folders = {
        "filings": SourceType.FILING,
        "transcripts": SourceType.TRANSCRIPT,
        "macro": SourceType.MACRO,
        "news": SourceType.NEWS,
        "social": SourceType.SOCIAL,
    }
    for folder, source in folders.items():
        d = root / folder
        if not d.exists():
            continue
        for f in sorted(d.rglob("*")):
            if f.suffix in {".txt", ".md"}:
                docs.append(_doc(f"{folder}/{f.stem}", source, f.read_text(errors="ignore"), title=f.stem))
            elif f.suffix in {".json", ".jsonl"}:
                lines = f.read_text().splitlines() if f.suffix == ".jsonl" else [f.read_text()]
                for i, line in enumerate(l for l in lines if l.strip()):
                    rec = json.loads(line)
                    recs = rec if isinstance(rec, list) else [rec]
                    for j, r in enumerate(recs):
                        docs.append(
                            _doc(
                                str(r.get("id") or f"{folder}/{f.stem}-{i}-{j}"),
                                source,
                                r.get("text") or r.get("body") or r.get("content", ""),
                                company=r.get("company"),
                                date=r.get("date") or r.get("timestamp"),
                                title=r.get("title", ""),
                                meta={k: v for k, v in r.items() if k not in {"text", "body", "content"}},
                            )
                        )
    return docs


def feed_item_to_document(item: FeedItem) -> Document:
    return _doc(
        item.item_id,
        item.source_type,
        item.text,
        company=item.company,
        date=item.ts,
        title=item.title,
        meta={"author": item.author, "live": True},
    )
