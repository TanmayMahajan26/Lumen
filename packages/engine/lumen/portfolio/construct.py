"""Risk-managed PAPER portfolio + stress tests. OWNER: A."""
from __future__ import annotations

from collections import defaultdict

from lumen import config
from lumen.schemas import Forecast, PortfolioReport, Position


def build(
    forecasts: list[Forecast],
    vols: dict[str, float],
    drawdown: float = 0.0,
    max_pos: float = config.MAX_POSITION,
    max_sector: float = config.MAX_SECTOR,
    min_cash: float = config.MIN_CASH,
    entry_p: float = config.ENTRY_P,
) -> PortfolioReport:
    notes: list[str] = []
    picks = [f for f in forecasts if not f.abstained and f.p_beat_index >= entry_p]
    raw = {f.company: (f.p_beat_index - 0.5) / max(vols.get(f.company, 0.3), 0.05) for f in picks}
    total = sum(raw.values())
    if not total:
        return PortfolioReport(positions=[], cash=1.0, gross=0.0, notes=["No company cleared the entry bar — 100% cash."])

    budget = 1 - min_cash
    if drawdown >= config.DD_FLAT:
        budget, notes = 0.0, [f"Drawdown {drawdown:.0%} ≥ {config.DD_FLAT:.0%}: moved to cash."]
    elif drawdown >= config.DD_HALVE:
        budget /= 2
        notes.append(f"Drawdown {drawdown:.0%} ≥ {config.DD_HALVE:.0%}: exposure halved.")

    w = {c: budget * v / total for c, v in raw.items()}
    sector_of = {f.company: f.sector or "Unknown" for f in picks}
    # iterate caps (position, then sector) a few times; freed weight goes to cash
    for _ in range(5):
        w = {c: min(x, max_pos) for c, x in w.items()}
        by_sec = defaultdict(float)
        for c, x in w.items():
            by_sec[sector_of[c]] += x
        for s, tot in by_sec.items():
            if tot > max_sector:
                scale = max_sector / tot
                for c in w:
                    if sector_of[c] == s:
                        w[c] *= scale
    gross = sum(w.values())
    positions = [
        Position(company=f.company, sector=sector_of[f.company], weight=round(w[f.company], 4),
                 p_beat_index=f.p_beat_index, vol=vols.get(f.company, 0.3))
        for f in sorted(picks, key=lambda f: -w[f.company]) if w[f.company] > 0.0005
    ]
    notes.append(f"Caps: ≤{max_pos:.0%}/name, ≤{max_sector:.0%}/sector, ≥{min_cash:.0%} cash. Paper trades only.")
    return PortfolioReport(positions=positions, cash=round(1 - gross, 4), gross=round(gross, 4), notes=notes)


def stress(report: PortfolioReport, betas: dict[str, float], rate_hike_impact: dict[str, float]) -> dict[str, float]:
    """Portfolio return under scenarios.

    betas: 60d beta vs index per company.
    rate_hike_impact: per-company average 20d excess return after past RBI hikes in the dataset
                      (A estimates from macro events; fall back to -beta*2% if no history).
    """
    mkt = sum(p.weight * betas.get(p.company, 1.0) * -0.10 for p in report.positions)
    hike = sum(p.weight * rate_hike_impact.get(p.company, -0.02 * betas.get(p.company, 1.0)) for p in report.positions)
    return {"market_-10%": round(mkt, 4), "rbi_+50bp": round(hike, 4)}
