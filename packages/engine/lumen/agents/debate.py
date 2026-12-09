"""Bull / Bear / Quant-Macro analysts -> verify -> 1 rebuttal round -> Judge. OWNER: B."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from lumen import config
from lumen.agents import prompts
from lumen.citations.verifier import verify_all
from lumen.llm.client import complete_json
from lumen.retrieval.bm25 import EvidenceStore
from lumen.schemas import Chunk, Claim, Stance

QUERIES = {
    "bull": "revenue growth profit margin order book guidance expansion record demand",
    "bear": "decline loss risk debt slowdown pressure weak guidance litigation impairment",
    "quant_macro": "repo rate RBI inflation interest rates monetary policy borrowing cost demand outlook",
}
STANCE = {"bull": Stance.BULL, "bear": Stance.BEAR, "quant_macro": Stance.NEUTRAL}


def format_evidence(chunks: list[Chunk]) -> str:
    """Spotlighting: every chunk is fenced as untrusted data with its ID and trust tier."""
    return "\n".join(
        f'<data id="{c.chunk_id}" doc="{c.doc_id}" source="{c.source_type.value}" trust="{c.trust.value}" '
        f'date="{c.date.date() if c.date else ""}">\n{c.text}\n</data>'
        for c in chunks
    )


def run_analyst(role: str, company: str, store: EvidenceStore, quant: dict, k: int = 8) -> tuple[list[Claim], str]:
    hits = store.search(f"{company} {QUERIES[role]}", k=k, company=company)
    if not hits:
        return [], "No evidence found."
    prompt = prompts.ANALYST.format(
        role=role, role_brief=prompts.ROLES[role], company=company,
        quant=json.dumps(quant), evidence=format_evidence([c for c, _ in hits]),
    )
    try:
        out = complete_json(config.MODEL_CHEAP, prompt, system=prompts.SYSTEM_GUARD)
    except Exception:  # noqa: BLE001
        return [], "Analyst failed."
    claims = [
        Claim(text=c.get("text", ""), doc_id=c.get("doc_id", ""), chunk_id=c.get("chunk_id", ""),
              quote=c.get("quote", ""), stance=STANCE[role], agent=role)
        for c in out.get("claims", []) if isinstance(c, dict)
    ]
    return claims, out.get("summary", "")


def debate(company: str, store: EvidenceStore, quant: dict, use_llm_verify: bool = True) -> dict:
    with ThreadPoolExecutor(3) as ex:
        futs = {r: ex.submit(run_analyst, r, company, store, quant) for r in QUERIES}
        raw = {r: f.result() for r, f in futs.items()}

    kept, dropped = {}, []
    for role, (claims, _) in raw.items():
        k, d = verify_all(claims, store, use_llm=use_llm_verify)
        kept[role], dropped = k, dropped + d

    def fmt(cs):
        return json.dumps([{"claim": c.text, "source": c.chunk_id} for c in cs])

    # TODO(B): one rebuttal round (prompts.REBUTTAL) if time permits — keep cost low
    rebuttals: list[str] = []

    n_verified = sum(len(v) for v in kept.values())
    try:
        judge = complete_json(
            config.MODEL_JUDGE,
            prompts.JUDGE.format(quant=json.dumps(quant), bull=fmt(kept["bull"]), bear=fmt(kept["bear"]),
                                 qm=fmt(kept["quant_macro"]), rebuttals=json.dumps(rebuttals)),
            system=prompts.SYSTEM_GUARD,
        )
    except Exception:  # noqa: BLE001
        judge = {"stance": 0.0, "evidence_strength": 0.0, "abstain": True,
                 "thesis": "Analysis unavailable; showing the base rate.", "risks": []}
    if n_verified < config.MIN_VERIFIED_CLAIMS:
        judge["abstain"] = True
    return {
        "claims": [c for v in kept.values() for c in v],
        "dropped": dropped,
        "judge": judge,
        "citation_pass_rate": n_verified / max(n_verified + len(dropped), 1),
    }
