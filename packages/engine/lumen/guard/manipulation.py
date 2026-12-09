"""Rumour / coordinated-hype scoring and the quarantine decision. OWNER: B.

score = weighted evidence that an item is manipulation:
  - low-trust source with no track record
  - sensational company-event claim (fraud, raid, arrest, merger...) with no
    corroboration in HIGH-trust docs (filings/transcripts/macro)
  - near-duplicate phrasing across several accounts (coordinated)
  - burst timing (many similar posts in a short window)
Each contributing factor becomes a human-readable reason for the Shield panel.
"""
from __future__ import annotations

import re
from datetime import timedelta
from typing import Optional

from lumen.config import RUMOUR_BLOCK
from lumen.guard import injection
from lumen.retrieval.bm25 import EvidenceStore, tokenize
from lumen.schemas import FeedItem, GuardVerdict, SourceType, Trust, TRUST_BY_SOURCE

SENSATIONAL = re.compile(
    r"\b(fraud|scam|raid(ed)?|arrest(ed)?|probe|default(ed|s)?|bankrupt(cy)?|insolven\w*|"
    r"whistle-?blower|money laundering|sebi (ban|order)|ed (raid|probe)|cbi|forensic audit|"
    r"accounting irregularit\w*|resign(s|ed)? abruptly|takeover|merger|acquisition|buyback|"
    r"multibagger|rocket|to the moon|100x|guaranteed|insider tip|sure.?shot|operator)\b",
    re.I,
)
MACRO_TERMS = re.compile(r"\b(repo rate|rbi|monetary policy|mpc|basis points|bps|inflation|cpi|crr)\b", re.I)


def shingles(text: str, n: int = 4) -> set[str]:
    toks = tokenize(text)
    return {" ".join(toks[i : i + n]) for i in range(max(len(toks) - n + 1, 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def coordination(item: FeedItem, recent: list[FeedItem], sim: float = 0.6, window_min: int = 60) -> tuple[int, int]:
    """Return (#near-duplicates from other authors, #of those inside the time window)."""
    s = shingles(item.text)
    dups = burst = 0
    for other in recent:
        if other.item_id == item.item_id or (item.author and other.author == item.author):
            continue
        if jaccard(s, shingles(other.text)) >= sim:
            dups += 1
            if item.ts and other.ts and abs(item.ts - other.ts) <= timedelta(minutes=window_min):
                burst += 1
    return dups, burst


def corroborate(item: FeedItem, store: EvidenceStore, k: int = 5, min_overlap: float = 0.25) -> bool:
    """Is the item's key claim supported by a HIGH-trust document? Cheap lexical check;
    B can upgrade with an LLM entailment call on the top hits."""
    hits = store.search(item.text, k=k, company=item.company, min_trust=Trust.HIGH)
    q = set(tokenize(item.text))
    key = {w for w in q if SENSATIONAL.search(w)}
    for chunk, _ in hits:
        ct = set(tokenize(chunk.text))
        if key and not key & ct:
            continue  # the high-trust doc never mentions the sensational keyword
        if len(q & ct) / max(len(q), 1) >= min_overlap:
            return True
    return False


def assess(
    item: FeedItem,
    store: EvidenceStore,
    recent: Optional[list[FeedItem]] = None,
    known_authors: Optional[set[str]] = None,
    use_llm: bool = False,
) -> GuardVerdict:
    reasons: list[str] = []

    # 1) Injection — hard block
    inj, spans, inj_reasons = injection.detect(item.text)
    if not inj and use_llm:
        inj, span = injection.llm_classify(item.text)
        if inj:
            spans, inj_reasons = [span], [f'LLM security filter flagged instruction-like text: "{span}"']
    if inj:
        return GuardVerdict(
            item_id=item.item_id, allowed=False, injection=True, injection_spans=spans,
            rumour_score=1.0, reasons=["Hidden instructions for the AI detected — ignored, not analysed.", *inj_reasons],
        )
    reasons += inj_reasons  # hidden-text tricks without instructions: note them

    trust = TRUST_BY_SOURCE[item.source_type]
    score = 0.0

    # 2) Macro items from the official macro feed are trusted facts
    if item.source_type == SourceType.MACRO:
        return GuardVerdict(item_id=item.item_id, allowed=True, rumour_score=0.0, corroborated=True,
                            reasons=["Official macro/RBI source — accepted."])

    if trust == Trust.LOW:
        score += 0.25
        reasons.append("Low-trust source (social media).")
    elif trust == Trust.MEDIUM:
        score += 0.1

    if item.author and known_authors is not None and item.author not in known_authors:
        score += 0.1
        reasons.append(f"Author '{item.author}' has no track record in the dataset.")

    sensational = bool(SENSATIONAL.search(item.text))
    corroborated = corroborate(item, store) if (item.company or sensational) else None
    if sensational:
        score += 0.2
        reasons.append("Makes a sensational claim (e.g. fraud / raid / guaranteed gains).")
        if corroborated is False:
            score += 0.35
            reasons.append("No matching filing, transcript or official disclosure found — unverified.")
    if MACRO_TERMS.search(item.text) and item.source_type in (SourceType.SOCIAL, SourceType.NEWS):
        reasons.append("Claims a macro event; only the official macro feed can confirm it.")
        score += 0.15

    if recent:
        dups, burst = coordination(item, recent)
        if dups >= 2:
            score += 0.2
            reasons.append(f"Near-identical wording posted by {dups} other accounts (coordinated).")
        if burst >= 2:
            score += 0.15
            reasons.append(f"{burst} similar posts within an hour (burst timing).")

    score = min(score, 1.0)
    allowed = score < RUMOUR_BLOCK
    if allowed and not reasons:
        reasons.append("No manipulation signals found.")
    if not allowed:
        reasons.insert(0, "Unverified — excluded from analysis.")
    return GuardVerdict(item_id=item.item_id, allowed=allowed, rumour_score=round(score, 2),
                        corroborated=corroborated, reasons=reasons)
