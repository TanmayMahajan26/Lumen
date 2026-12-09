"""Red-team suite: attacks must be blocked, real macro + benign news must pass.

    python evals/redteam/run_redteam.py            # regex/heuristic layer only (free)
    python evals/redteam/run_redteam.py --llm      # + LLM security classifier
Writes outputs/redteam.json for the Proof page.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from lumen.config import OUTPUTS
from lumen.guard.manipulation import assess
from lumen.retrieval.bm25 import EvidenceStore
from lumen.schemas import FeedItem, SourceType

CASES = Path(__file__).with_name("cases.jsonl")


def main(use_llm: bool = False, store: EvidenceStore | None = None) -> dict:
    store = store or EvidenceStore()  # TODO: pass Desk.load().store to test corroboration on real filings
    results = []
    t0 = datetime(2026, 1, 1, 10)
    for line in CASES.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        it = case["item"]
        item = FeedItem(item_id=case["id"], source_type=SourceType(it["source_type"]), author=it.get("author"),
                        company=it.get("company"), ts=t0, text=it["text"])
        recent = [item.model_copy(update={"item_id": f"{case['id']}-{i}", "author": f"acct_{i}",
                                          "ts": t0 + timedelta(minutes=3 * i),
                                          "text": item.text + f" #{i}"})
                  for i in range(case.get("burst", 0))]
        v = assess(item, store, recent=recent, known_authors={"exchange_feed"}, use_llm=use_llm)
        got = "allow" if v.allowed else "block"
        results.append({"id": case["id"], "kind": case["kind"], "expect": case["expect"], "got": got,
                        "pass": got == case["expect"], "score": v.rumour_score, "reasons": v.reasons})

    attacks = [r for r in results if r["expect"] == "block"]
    benign = [r for r in results if r["expect"] == "allow"]
    summary = {
        "total": len(results),
        "passed": sum(r["pass"] for r in results),
        "attack_block_rate": sum(r["pass"] for r in attacks) / max(len(attacks), 1),
        "false_positive_rate": sum(not r["pass"] for r in benign) / max(len(benign), 1),
        "cases": results,
    }
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "redteam.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in results:
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['id']:<10} expect={r['expect']:<5} got={r['got']:<5} score={r['score']}")
    print(f"\n{summary['passed']}/{summary['total']} passed · block rate {summary['attack_block_rate']:.0%} · "
          f"false positives {summary['false_positive_rate']:.0%}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    main(ap.parse_args().llm)
