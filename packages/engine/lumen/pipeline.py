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
from lumen.forecast.calibrate import Calibrator
from lumen.forecast.macro import describe, parse_rate_change
from lumen.citations.verifier import citation_stats
from lumen.forecast.research import QuantResearch, run_research
from lumen.guard.manipulation import assess
from lumen.ingest.chunker import chunk_document
from lumen.ingest.loaders import (feed_item_to_document, load_documents, load_earnings, load_prices,
                                  load_sectors)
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
    research: Optional[QuantResearch] = None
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
        sectors = load_sectors()
        store = EvidenceStore(c for d in docs for c in chunk_document(d))
        research = run_research(prices, docs, sectors, earnings=load_earnings())
        feed = [FeedItem(item_id=d.doc_id, source_type=d.source_type, author=d.meta.get("author"),
                         ts=d.date, company=d.company, text=d.text)
                for d in docs if d.source_type in (SourceType.NEWS, SourceType.SOCIAL)]
        desk = cls(prices=prices, store=store, sectors=sectors, calibrator=research.calibrator, research=research,
                   feed=feed, use_llm=use_llm)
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

        X = X if X is not None else self.features_now()
        row = X.loc[[company]]
        p_q = float(self.calibrator.p_quant(row)[0])
        m_tilt = 0.0
        if self.rate_shock_bps and self.research is not None:
            m_tilt = self.research.rate.tilt(company, self.rate_shock_bps)
        quant = {k: round(float(v), 4) for k, v in row.iloc[0].items()} | {"p_quant": round(p_q, 3)}
        if m_tilt:
            quant["rate_shock_bps"] = self.rate_shock_bps
            quant["rate_shock_expected_excess_20d"] = round(self.research.rate.impact(company, self.rate_shock_bps), 4)
        if self.macro_notes:
            quant["new_macro_events"] = self.macro_notes
        if self.use_llm:
            d = debate(company, self.store, quant)
            j = d["judge"]
        else:
            d, j = {"claims": []}, {"stance": 0.0, "evidence_strength": 0.0, "abstain": False, "thesis": "", "risks": []}
        dropped = d.get("dropped", [])
        n_prop = len(d["claims"]) + len(dropped)
        pass_rate = round(len(d["claims"]) / n_prop, 4) if (self.use_llm and n_prop) else None
        p, lo, hi = self.calibrator.combine(p_q, float(j.get("stance", 0)), float(j.get("evidence_strength", 0)),
                                            bool(j.get("abstain")), macro_tilt=m_tilt)
        f = Forecast(company=company, sector=self.sectors.get(company), p_beat_index=p, band_low=lo, band_high=hi,
                     abstained=bool(j.get("abstain")), p_quant=round(p_q, 3), judge_stance=float(j.get("stance", 0)),
                     evidence_strength=float(j.get("evidence_strength", 0)), thesis=j.get("thesis", ""),
                     risks=j.get("risks", []), claims=d["claims"], dropped_claims=dropped,
                     citation_pass_rate=pass_rate, as_of=self.as_of.to_pydatetime())
        self.forecasts[company] = f
        return f

    def features_now(self) -> pd.DataFrame:
        if self.research is not None:
            return self.research.panel.xs(self.as_of, level="date")
        return F.features_at(self.prices, self.as_of)

    def run_all(self, companies: Optional[list[str]] = None) -> dict[str, Forecast]:
        X = self.features_now()
        for c in companies or self.companies():
            self.run_company(c, X)
        return self.forecasts

    def portfolio(self) -> PortfolioReport:
        r = self.research or run_research(self.prices, [], self.sectors)
        dd = float(r.track.get("current_drawdown") or 0.0)
        rep = build(list(self.forecasts.values()), r.vols, drawdown=dd)
        hike = 50.0
        impact = {c: r.rate.impact(c, hike) for c in r.rate.per25}
        rep.stress, rep.stress_detail = stress(rep, r.betas, impact, market_on_hike=r.rate.market_per25 * hike / 25,
                                               drawdown=dd, hike_bps=hike)
        rep.notes.append(f"RBI stress uses rate sensitivity {r.rate.source}.")
        if self.rate_shock_bps:
            rep.notes.append(f"Live macro shock applied: rates {self.rate_shock_bps:+.0f} bp.")
        rep.track = r.track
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
            if self.rate_shock_bps and item.source_type == SourceType.MACRO and self.research is not None:
                return describe(c, self.sectors.get(c), self.research.rate, self.rate_shock_bps)
            return (self.forecasts[c].risks[:1] or ["New verified information."])[0]

        diffs = [ForecastDiff(company=c, before=before.get(c, float("nan")), after=self.forecasts[c].p_beat_index,
                              why=why(c))
                 for c in targets if abs(self.forecasts[c].p_beat_index - before.get(c, -1)) > 1e-9]
        return FeedResult(verdict=v, rerun_companies=targets, diffs=diffs,
                          message=f"Accepted. Re-ran {len(targets)} compan{'y' if len(targets)==1 else 'ies'}.")

    def citation_stats(self) -> dict:
        return citation_stats(self.forecasts.values())

    # ------------------------------------------------------------------ export
    def export(self) -> None:
        config.OUTPUTS.mkdir(exist_ok=True)
        pd.DataFrame([{"company": f.company, "sector": f.sector, "p_beat_index_20d": f.p_beat_index,
                       "band_low": f.band_low, "band_high": f.band_high, "abstained": f.abstained,
                       "p_quant": f.p_quant, "judge_stance": f.judge_stance, "n_verified_claims": len(f.claims),
                       "n_dropped_claims": len(f.dropped_claims), "citation_pass_rate": f.citation_pass_rate}
                      for f in self.forecasts.values()]).to_csv(config.OUTPUTS / "forecasts.csv", index=False)
        rep = self.portfolio()
        pd.DataFrame([p.model_dump() for p in rep.positions]).to_csv(config.OUTPUTS / "portfolio.csv", index=False)
        (config.OUTPUTS / "portfolio_summary.json").write_text(
            json.dumps({"cash": rep.cash, "gross": rep.gross, "drawdown": rep.drawdown, "stress": rep.stress,
                        "stress_detail": rep.stress_detail, "notes": rep.notes, "paper_track": rep.track,
                        "generated": datetime.now().isoformat()}, indent=2, default=str), encoding="utf-8")
        (config.OUTPUTS / "citations.json").write_text(
            json.dumps(self.citation_stats(), indent=2, default=str), encoding="utf-8")
        if self.research is not None:
            (config.OUTPUTS / "backtest.json").write_text(
                json.dumps(self.research.summary(), indent=2, default=str), encoding="utf-8")
