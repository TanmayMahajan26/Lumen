# Lumen — signal in the noise

**An autonomous AI research desk that is calibrated, cited and hard to fool.**
Built for *promptwaves* (jsmyn.labs, 9–10 Dec 2026).

> ⚠️ **Educational research tool, not investment advice.** All trades are **paper trades** on an
> anonymised historical dataset. Probabilities are uncertain estimates; no returns are promised.

## What it does

| # | Requirement | How Lumen does it |
|---|---|---|
| 01 | Researches | Ingests filings, transcripts, macro/RBI events, prices, news and social into a chunked evidence store; every document gets a **trust tier** |
| 02 | Debates | **Bull**, **Bear** and **Quant/Macro** analysts argue; a **Judge** forms the thesis |
| 03 | Forecasts | P(beat the index over 20 trading days) = quant model + bounded judge tilt → shrunk to base rate → clipped to 30–70% |
| 04 | Cites everything | Analysts emit atomic claims with exact quotes; a **code verifier** drops any claim whose quote is not in the cited passage, whose numbers don't match, or that isn't entailed |
| 05 | Rejects manipulation | Injection guard (hidden text, HTML comments, base64, role spoofing) + rumour score (low trust, no filing corroboration, coordinated phrasing, burst timing) → **quarantine with reasons** |
| 06 | Manages risk | Inverse-volatility paper portfolio, ≤10% per name, ≤30% per sector, ≥10% cash, drawdown brake, stress tests (RBI +50 bp, market −10%) |
| 07 | Explains simply | Plain-English and **Hindi** cards with a confidence band, "what could go wrong", sources, and voice read-out |
| 08 | Guardrails | Disclaimers everywhere, no buy/sell language, no brokerage integration |

**Market Shock round:** a real rate hike is accepted and shown as a before/after diff with reasons. A fake fraud claim is checked against filings, found unverified, and excluded. A poisoned document has its hidden instructions flagged and ignored. Judges can add any item on the **Shield** page and re-run the analysis live.

## Architecture

See [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md) for the full design, team split and timeline.

```
feed → trust tiers → GUARD (injection + rumour) → evidence store (BM25)
     → Bull / Bear / Quant-Macro analysts → CLAIM VERIFIER → Judge
     → CALIBRATOR (quant + tilt → shrink → clip) → PORTFOLIO + STRESS → EN/HI explainer → API → UI
```

## Repo layout

```
apps/web          Next.js UI — Desk, Company, Portfolio, Shield, Proof
apps/api          FastAPI — /companies /forecasts/{id} /portfolio /feed /quarantine /evals
packages/engine   Python package `lumen` — all logic
evals/            red-team suite + walk-forward backtest
scripts/          run_desk.py (precompute), make_fixture.py (synthetic dev data)
outputs/          forecasts.csv, portfolio.csv, backtest.json, redteam.json
```

## Run locally

```bash
cp .env.example .env                       # add your LLM key
pip install -e "packages/engine[dev]" -r apps/api/requirements.txt
npm install

# put the official dataset in data/raw/  (or: python scripts/make_fixture.py + LUMEN_DATA_DIR=data/fixtures)
pytest packages/engine                     # deterministic tests
python evals/redteam/run_redteam.py        # manipulation suite
python evals/backtest/run_backtest.py      # Brier on visible history
python scripts/run_desk.py                 # forecasts + portfolio -> outputs/

uvicorn apps.api.main:app --reload --port 8000
npm run dev:web                            # http://localhost:3000
```

## Results

> _Filled in before final submission from `outputs/`._

| Metric | Value |
|---|---|
| Backtest Brier (walk-forward) | _tbd_ vs base rate _tbd_ |
| Citation verifier pass rate | _tbd_ |
| Red-team: attacks blocked / false positives | 100% of 28 / 0% of 13 (+ 7/7 end-to-end shocks), deterministic layer — [`outputs/redteam.json`](outputs/redteam.json) |
| Cost per full 50-company run | _tbd_ |

Forecasts: [`outputs/forecasts.csv`](outputs/forecasts.csv) · Paper portfolio: [`outputs/portfolio.csv`](outputs/portfolio.csv)

## Data and rules compliance

- Only the provided promptwaves dataset is used for market facts. The code makes no external market-data calls.
- Companies stay anonymised. Prompts forbid guessing real names, and the code does no de-anonymisation.
- Paper trading only. There is no brokerage connection.
- All code was written during the hackathon.

## Models and AI tool disclosure

- **Runtime models:** _(fill in: e.g. Gemini 2.5 Flash for analysts, the guard and entailment; Gemini 2.5 Pro for the judge)_ via LiteLLM.
- **AI coding assistants used:** Claude (Anthropic) for planning, scaffolding and code generation; _(add any others: Copilot, Cursor, …)_.
- **Libraries:** FastAPI, pydantic, pandas, scikit-learn, rank-bm25, rapidfuzz, LiteLLM, Next.js, Tailwind.

## Team

_(names + roles)_
