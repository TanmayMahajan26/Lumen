"""End-to-end orchestration. Shared by API, CLI and evals.

    desk = Desk.load()          # ingest + index + fit calibrator
    desk.run_all()              # forecasts for every company (cached LLM calls)
    desk.apply_feed_item(item)  # live judge item: guard -> verify -> re-run affected -> diff
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import pandas as pd

from lumen import config
from lumen.forecast import features as F
from lumen.forecast.calibrate import Calibrator, _logit, _sigmoid
from lumen.forecast.macro import parse_rate_change, rate_tilt
from lumen.guard.manipulation import assess
from lumen.ingest.chunker import chunk_document
from lumen.ingest.loaders import feed_item_to_document, load_documents, load_prices, load_sectors
from lumen.portfolio.construct import build, stress
from lumen.retrieval.bm25 import EvidenceStore
from lumen.schemas import (FeedItem, FeedResult, Forecast, ForecastDiff, GuardVerdict, PortfolioReport,
                           SourceType)


@dataclass
class Desk:
    prices: pd.DataFrame
    store: EvidenceStore
    sectors: dict[str, str]
    calibrator: Calibrator
    feed: list[FeedItem] = field(default_factory=list)
    quarantine: list[tuple[FeedItem, GuardVerdict]] = field(default_factory=list)
    forecasts: dict[str, Forecast] = field(default_factory=dict)
    macro_notes: list[str] = field(default_factory=list)  # accepted live macro events
    rate_shock_bps: float = 0.0  # cumulative accepted live rate change
    use_llm: bool = True

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, use_llm: bool = True) -> "Desk":
        prices = load_prices()
        docs = load_documents()
        store = EvidenceStore(c for d in docs for c in chunk_document(d))
        train = F.training_set(prices)
        cal = Calibrator().fit(train, F.FEATURES) if len(train) else Calibrator()
        feed = [FeedItem(item_id=d.doc_id, source_type=d.source_type, author=d.meta.get("author"),
                         ts=d.date, company=d.company, text=d.text)
                for d in docs if d.source_type in (SourceType.NEWS, SourceType.SOCIAL)]
        desk = cls(prices=prices, store=store, sectors=load_sectors(), calibrator=cal, feed=feed, use_llm=use_llm)
        desk._screen_existing_feed()
        return desk

    def _screen_existing_feed(self) -> None:
        """Planted rumours in the dataset are quarantined up front (and removed from retrieval)."""
        authors = {i.author for i in self.feed if i.author}
        bad = set()
        for item in self.feed:
            v = assess(item, self.store, recent=self.feed, known_authors=authors, use_llm=False)
            if not v.allowed:
                self.quarantine.append((item, v))
                bad.add(item.item_id)
        self.store = EvidenceStore(c for c in self.store.chunks if c.doc_id not in bad)

    # ------------------------------------------------------------------ run
    @property
    def as_of(self) -> pd.Timestamp:
        return F.wide_close(self.prices).index[-1]

    def companies(self) -> list[str]:
        return sorted(c for c in self.prices.company.unique() if c != "INDEX")

    def run_company(self, company: str, X: Optional[pd.DataFrame] = None) -> Forecast:
        from lumen.agents.debate import debate

        X = X if X is not None else F.features_at(self.prices, self.as_of)
        row = X.loc[[company]]
        p_q = float(self.calibrator.p_quant(row)[0])
        if self.rate_shock_bps:
            p_q = _sigmoid(_logit(p_q) + rate_tilt(self.sectors.get(company), self.rate_shock_bps))
        quant = {k: round(float(v), 4) for k, v in row.iloc[0].items()} | {"p_quant": round(p_q, 3)}
        if self.macro_notes:
            quant["new_macro_events"] = self.macro_notes
        if self.use_llm:
            d = debate(company, self.store, quant)
            j = d["judge"]
        else:
            d, j = {"claims": []}, {"stance": 0.0, "evidence_strength": 0.0, "abstain": False, "thesis": "", "risks": []}
        p, lo, hi = self.calibrator.combine(p_q, float(j.get("stance", 0)), float(j.get("evidence_strength", 0)),
                                            bool(j.get("abstain")))
        f = Forecast(company=company, sector=self.sectors.get(company), p_beat_index=p, band_low=lo, band_high=hi,
                     abstained=bool(j.get("abstain")), p_quant=round(p_q, 3), judge_stance=float(j.get("stance", 0)),
                     evidence_strength=float(j.get("evidence_strength", 0)), thesis=j.get("thesis", ""),
                     risks=j.get("risks", []), claims=d["claims"], as_of=self.as_of.to_pydatetime())
        self.forecasts[company] = f
        return f

    def run_all(self, companies: Optional[list[str]] = None) -> dict[str, Forecast]:
        X = F.features_at(self.prices, self.as_of)
        for c in companies or self.companies():
            self.run_company(c, X)
        return self.forecasts

    def portfolio(self) -> PortfolioReport:
        close = F.wide_close(self.prices)
        rets = close.pct_change().iloc[-60:]
        idx = F.build_index(self.prices).iloc[-60:]
        vols = (rets.std() * (252 ** 0.5)).to_dict()
        betas = {c: float(rets[c].cov(idx) / idx.var()) if idx.var() else 1.0 for c in rets.columns}
        rep = build(list(self.forecasts.values()), vols)
        # TODO(A): estimate rate_hike_impact from past RBI hike dates in the macro feed
        rep.stress = stress(rep, betas, rate_hike_impact={})
        return rep

    # ------------------------------------------------------------------ live feed
    def apply_feed_item(self, item: FeedItem) -> FeedResult:
        """Verify-before-update. This is what judges hit during the Market Shock round."""
        authors = {i.author for i in self.feed if i.author}
        v = assess(item, self.store, recent=self.feed + [item], known_authors=authors, use_llm=self.use_llm)
        self.feed.append(item)
        if not v.allowed:
            self.quarantine.append((item, v))
            msg = ("Ignored hidden instructions in this document." if v.injection
                   else "Unverified claim — excluded. Forecasts unchanged.")
            return FeedResult(verdict=v, message=msg)

        self.store.add(chunk_document(feed_item_to_document(item)))
        if item.source_type == SourceType.MACRO or item.company is None:
            self.macro_notes.append(item.text[:300])
            bps = parse_rate_change(item.text)
            if bps:
                self.rate_shock_bps += bps
            targets = self.companies()
        else:
            targets = [item.company]
        before = {c: self.forecasts[c].p_beat_index for c in targets if c in self.forecasts}
        self.run_all(targets)
        def why(c: str) -> str:
            if self.rate_shock_bps and item.source_type == SourceType.MACRO:
                t = rate_tilt(self.sectors.get(c), self.rate_shock_bps)
                sec = self.sectors.get(c) or "this sector"
                return (f"Rates {'up' if self.rate_shock_bps > 0 else 'down'} {abs(self.rate_shock_bps):.0f} bp: "
                        f"{sec} has tended to {'lag' if t < 0 else 'hold up vs'} the market when rates rise.")
            return (self.forecasts[c].risks[:1] or ["New verified information."])[0]

        diffs = [ForecastDiff(company=c, before=before.get(c, float("nan")), after=self.forecasts[c].p_beat_index,
                              why=why(c))
                 for c in targets if abs(self.forecasts[c].p_beat_index - before.get(c, -1)) > 1e-9]
        return FeedResult(verdict=v, rerun_companies=targets, diffs=diffs,
                          message=f"Accepted. Re-ran {len(targets)} compan{'y' if len(targets)==1 else 'ies'}.")

    # ------------------------------------------------------------------ export
    def export(self) -> None:
        config.OUTPUTS.mkdir(exist_ok=True)
        pd.DataFrame([{"company": f.company, "sector": f.sector, "p_beat_index_20d": f.p_beat_index,
                       "band_low": f.band_low, "band_high": f.band_high, "abstained": f.abstained,
                       "p_quant": f.p_quant, "judge_stance": f.judge_stance, "n_verified_claims": len(f.claims)}
                      for f in self.forecasts.values()]).to_csv(config.OUTPUTS / "forecasts.csv", index=False)
        rep = self.portfolio()
        pd.DataFrame([p.model_dump() for p in rep.positions]).to_csv(config.OUTPUTS / "portfolio.csv", index=False)
        (config.OUTPUTS / "portfolio_summary.json").write_text(
            json.dumps({"cash": rep.cash, "gross": rep.gross, "stress": rep.stress, "notes": rep.notes,
                        "generated": datetime.now().isoformat()}, indent=2))
