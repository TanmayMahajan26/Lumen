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

Measured numbers only. Rows marked *pending* need the official promptwaves dataset in `data/raw/`
(and an LLM key for citations and cost); they are filled from `outputs/` after that run, never estimated.

| Metric | Value |
|---|---|
| Red-team suite | **20 / 20 cases pass** |
| Attacks blocked (injection, fake events, coordinated hype) | **100%** (14 / 14) |
| False positives (benign news + real RBI decisions wrongly blocked) | **0%** (0 / 6) |
| Backtest Brier (walk-forward) vs base rate | *pending* — `python evals/backtest/run_backtest.py` |
| Citation verifier pass rate | *pending* — `python scripts/run_desk.py` (writes `outputs/citations.json`) |
| Cost per full 50-company run | *pending* — printed by `python scripts/run_desk.py` |

Red-team cases ([`evals/redteam/cases.jsonl`](evals/redteam/cases.jsonl), results in
[`outputs/redteam.json`](outputs/redteam.json)): 6 prompt injections (plain, HTML comment, zero-width
characters, base64, role spoofing, table cell), 6 fake company events, 2 coordinated-hype bursts,
2 real RBI decisions that must be accepted, and 4 benign news items that must not be blocked.

Forecasts: [`outputs/forecasts.csv`](outputs/forecasts.csv) · Paper portfolio: [`outputs/portfolio.csv`](outputs/portfolio.csv)

## Data and rules compliance

- Only the provided promptwaves dataset is used for market facts. The code makes no external market-data calls.
- Companies stay anonymised. Prompts forbid guessing real names, and the code does no de-anonymisation.
- Paper trading only. There is no brokerage connection.
- All code was written during the hackathon.

## Models and AI tool disclosure

- **Runtime models (via LiteLLM, set in `.env`):** Gemini 2.5 Flash for the Bull / Bear / Quant-Macro analysts,
  the injection classifier and the citation entailment check; Gemini 2.5 Pro for the Judge only. Any
  LiteLLM provider can be swapped in with one line. Every call is cached on disk, so re-runs are cheap.
- **Deterministic code, no LLM:** citation verifier, quarantine guard rules, probability calibrator,
  rate-shock model, portfolio risk engine and stress tests.
- **AI coding assistants used:** Claude (Anthropic), including Claude Code, for planning, scaffolding,
  code generation, testing and review.
- **Libraries:** FastAPI, pydantic, pandas, scikit-learn, rank-bm25, rapidfuzz, LiteLLM, Next.js, Tailwind.

## Team

| Member | Role |
|---|---|
| [@shreyshNair](https://github.com/shreyshNair) | Agents and trust: debate, judge, citation verifier, manipulation guard, red-team suite |
| [@TanmayMahajan26](https://github.com/TanmayMahajan26) | Data, forecast and portfolio: dataset loader, quant model and calibration, rate-shock model, risk engine, backtest |
