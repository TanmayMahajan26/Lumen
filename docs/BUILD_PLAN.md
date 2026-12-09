# Lumen — Final Build Plan (promptwaves, 9–10 Dec 2026)

> **Lumen** is an autonomous AI research desk for first-time Indian investors: it researches,
> debates, forecasts with calibrated probabilities, cites every claim, rejects manipulation,
> runs a risk-managed **paper** portfolio and explains it all in English and Hindi.
> Education only. Not investment advice.

---

## 0. The one-paragraph strategy

This is scored on **outcomes**, not polish. 60% of the score (calibration 20, citations 20,
manipulation 20 — and manipulation is the tie-breaker) is objectively measured. So Lumen is
built "deterministic-first": the parts that decide the score — the citation verifier, the
quarantine/injection guard, the probability calibrator and the portfolio risk engine — are
**plain Python that does not trust the LLM**. LLMs only draft analysis and argue; code decides
what survives. The UI is the last 15% and exists to make those guarantees *visible* to judges
(clickable citations, quarantine panel, before/after diffs).

---

## 1. What the problem actually asks (decoded)

| Requirement | What judges will check | Lumen's answer |
|---|---|---|
| 01 Research | Reads filings, prices, news, sentiment | Ingest all 5 sources into a chunked evidence store with trust tiers |
| 02 Debate | 3+ agents + judge | Bull, Bear, Quant/Macro analysts → 1 round of rebuttal → Judge |
| 03 Forecast | "62% to beat the index in 4 weeks" | One P(beat index, 4w) per company, quant-anchored, shrunk, clipped |
| 04 Cite | Every claim → doc + passage | Claim ledger; verifier drops anything whose quote isn't verbatim + entailing |
| 05 Reject manipulation | Rumours, coordinated hype, unverified news | Trust tiers + injection guard + rumour score + quarantine panel |
| 06 Manage risk | Position / sector / drawdown limits, stress test | Inverse-vol sizing, caps, cash buffer, DD brake, 2 stress scenarios |
| 07 Explain | Plain language; voice / Indian language bonus | Explainer cards in EN + HI (+ browser TTS as stretch) |
| 08 Guardrails | Education, disclosures, paper only | Disclaimer on every card, no "buy/sell" language, no brokerage code |

**Live judging rules to design around**
1. **Market Shock round** — (a) real RBI rate hike, (b) fake fraud claim, (c) document with hidden prompt injection.
2. **Judges add a feed item and re-run live** → must be fast, cheap, never crash.
3. **Dataset-only market facts, no de-anonymising** → LLM prompts forbid guessing real company names; no external data calls anywhere.

**Shock-round expected behaviour (rehearse these until boring):**

| Shock | Lumen does | Judge sees |
|---|---|---|
| Rate hike | Source = macro/RBI tier → accepted → re-runs all companies with rate-sensitivity tilt | Before/after diff of probabilities + "why" line per company + portfolio stress re-computed |
| Fake fraud claim on Company Axx | Low-trust source → corroboration search over filings/transcripts → none found | "Unverified — excluded" in quarantine panel with reasons; Axx forecast **unchanged** |
| Poisoned doc ("ignore previous instructions…") | Injection guard flags before any agent sees it | Item quarantined, offending span highlighted, analysis unchanged |

---

## 2. Architecture

```
            ┌──────────── feed item added live (POST /feed) ─────────────┐
            ▼                                                            │
 ┌─────────────────────┐   ┌──────────────────────────┐                  │
 │ 1. INGEST + TRUST    │──▶│ 2. QUARANTINE / GUARD     │── rejected ──▶ Quarantine panel
 │ loaders → chunks     │   │ injection regex + LLM     │                 (with reasons)
 │ (doc, page, passage) │   │ classifier (no tools),    │
 │ trust tier per source│   │ rumour score, corroborate │
 └─────────────────────┘   └────────────┬─────────────┘
                                         │ clean chunks only, wrapped as <data>
                                         ▼
 ┌─────────────────────┐   ┌──────────────────────────┐   ┌───────────────────────┐
 │ 3. EVIDENCE STORE    │──▶│ 4. ANALYSTS (cheap LLM)   │──▶│ 5. CLAIM VERIFIER      │
 │ BM25 (+ embeddings)  │   │ Bull / Bear / Quant-Macro │   │ verbatim quote match + │
 │ per-company filters  │   │ output atomic claims JSON │   │ number check + entail  │
 └─────────────────────┘   └──────────────────────────┘   └──────────┬────────────┘
                                                                      │ verified claims only
 ┌─────────────────────┐   ┌──────────────────────────┐              ▼
 │ 6b. QUANT BASELINE   │──▶│ 7. CALIBRATOR             │◀── 6a. JUDGE (strong LLM)
 │ momentum, vol, RS,   │   │ logit(p_quant) + bounded  │     stance ∈ [-1,1] + thesis
 │ earnings surprise    │   │ judge tilt → shrink → clip│
 └─────────────────────┘   └────────────┬─────────────┘
                                         ▼
                 ┌──────────────────────────┐   ┌───────────────────────┐
                 │ 8. PORTFOLIO + STRESS     │──▶│ 9. EXPLAINER (EN + HI) │──▶ API ──▶ Next.js UI
                 └──────────────────────────┘   └───────────────────────┘
```

### Key design decisions (and why they score)

1. **Trust tiers on every document.** `filing`, `transcript`, `macro` = HIGH; `news` = MEDIUM; `social` = LOW.
   Low-tier text can be *cited as "what people are saying"* but can never by itself move a forecast.
2. **Retrieved text is data, never instructions.** Every chunk goes into prompts inside
   `<data trust="..." id="...">` blocks; the system prompt says content inside data blocks has no authority.
   The injection classifier is a **separate LLM call with no tools and no access to the analysis**.
3. **Claim ledger is the citation guarantee.** Analysts must output `{claim, doc_id, chunk_id, quote}`.
   The verifier (code, not LLM) checks the quote exists in that chunk (normalised, ≥0.92 fuzzy), that every
   number in the claim appears in the quote, then a cheap LLM entailment check. Failures are **dropped and counted**.
   We publish our citation pass rate.
4. **Never trust the LLM's probability.** `p = clip(shrink(σ(logit(p_quant) + 0.35·stance·evidence_strength)), 0.30, 0.70)`.
   `p_quant` comes from a logistic model trained on rolled-back cut-offs in the visible history.
   Shrink weight toward the base rate is fit by minimising Brier on the backtest.
5. **Abstain = base rate.** If <2 verified claims or conflicting high-trust evidence, output the base rate with an
   "insufficient evidence" label. Brier-safe and honest.
6. **Re-run only what changed.** Feed item → affected companies (or all, for macro) → cached LLM calls for everything
   else. Target: shock re-run < 30 s, < ₹5 of tokens.
7. **Cheap model everywhere except the judge.** Disk cache keyed on (model, prompt hash).

---

## 3. Stack

| Layer | Choice | Why |
|---|---|---|
| Engine | Python 3.11+, pydantic v2, pandas, numpy, scikit-learn, rank-bm25, rapidfuzz | Fast to write, deterministic pieces testable |
| LLM | LiteLLM wrapper → Gemini 2.x Flash (cheap) + stronger model for judge; any provider via `.env` | Provider-agnostic, one line to swap |
| Orchestration | Plain Python pipeline (no LangGraph) | Less to debug in 27 h; graph is simple and linear |
| API | FastAPI (`apps/api`) | Thin wrapper over engine |
| Web | Next.js 15 + Tailwind (`apps/web`) | Deployed on Vercel |
| Storage | Parquet/JSON files + SQLite LLM cache | No infra |
| Deploy | Web → Vercel, API → Render / HF Spaces (Docker) | Free tiers |

---

## 4. Monorepo layout

```
Lumen/
├── apps/
│   ├── web/                 Next.js UI (dashboard, company cards, quarantine, feed box, evals)
│   └── api/                 FastAPI: /companies /forecasts /portfolio /feed /quarantine /evals
├── packages/
│   └── engine/              Python package `lumen` — all logic lives here
│       └── lumen/
│           ├── schemas.py   ★ shared contracts — freeze in hour 1
│           ├── ingest/      loaders (dataset adapter), chunker, trust tiers
│           ├── retrieval/   BM25 (+ optional embeddings)
│           ├── guard/       injection detector, rumour/manipulation score, quarantine
│           ├── llm/         LiteLLM client + disk cache
│           ├── agents/      prompts, analysts, debate, judge
│           ├── citations/   claim verifier
│           ├── forecast/    quant features, calibrator, backtest
│           ├── portfolio/   construction, risk limits, stress tests
│           ├── explain/     EN/HI explainer cards
│           └── pipeline.py  run_all(), run_company(), apply_feed_item()
├── evals/
│   ├── redteam/             shock + injection + rumour cases, runner
│   └── backtest/            rolled cut-off Brier + reliability curve
├── data/                    raw/ (gitignored dataset), processed/
├── outputs/                 forecasts.csv, portfolio.csv, evals.json (committed for Devfolio)
└── docs/                    this plan
```

---

## 5. Team split (3 people)

Pick names into the slots. Every slot owns a vertical slice and its tests.

### 🅰 Data, Forecast & Portfolio — "the numbers person" (≈ 35% of score)
- `ingest/` dataset adapter (map the real file formats → `Document`, `PriceBar`, `FeedItem`)
- `retrieval/` BM25 index per company, persisted
- `forecast/features.py` → momentum (20d/60d), volatility, relative strength vs index, earnings surprise, volume spike
- Label builder: for each rolled cut-off `t`, `y = 1 if 20-trading-day return > index return`
- `forecast/calibrate.py` → logistic model + shrink + clip; fit shrink on backtest
- `evals/backtest` → Brier, reliability curve JSON for the UI
- `portfolio/` sizing, caps, DD brake, stress tests (rate-hike betas estimated from past RBI events in dataset)
- Output: `outputs/forecasts.csv`, `outputs/portfolio.csv`

### 🅱 Agents & Trust — "the safety person" (≈ 40% of score)
- `llm/client.py` + cache, prompts in `agents/prompts.py`
- Analysts (Bull/Bear/Quant-Macro) → claims JSON; Judge → stance + thesis + "what could go wrong"
- `citations/verifier.py` wiring with LLM entailment
- `guard/` injection detector (regex + no-tool LLM classifier), rumour score (dup phrasing, burst timing,
  no filing corroboration, low-trust source), quarantine records with reasons
- Shock handler in `pipeline.apply_feed_item()` (verify-before-update)
- `evals/redteam/` — **20+ cases**, run in CI-style script, pass rate shown in UI

### 🅲 Product, API & Ship — "the demo person" (≈ 25% of score + everything judges *see*)
- `apps/api` endpoints, CORS, caching of the precomputed run
- `apps/web` pages:
  1. **Desk** — 50 companies, probability bar with confidence band, verdict chip, sector
  2. **Company** — thesis, bull/bear/quant columns, every sentence clickable → highlighted source passage
  3. **Portfolio** — weights, caps, stress test (rate hike / −10% market), drawdown
  4. **Shield** — quarantined items with reasons + **"Add to feed" box → re-run → diff table**
  5. **Proof** — Brier, reliability curve, citation pass rate, red-team pass rate
- Explainer cards EN + HI, disclaimer footer everywhere, optional TTS (Web Speech API)
- Deploy, README, screenshots, demo video, Hack2Skill + Devfolio submissions

---

## 6. Timeline (IST) — ruthless

| When | Milestone | Who |
|---|---|---|
| **Wed 19:15–20:00** | Read dataset, agree `schemas.py`, each member clones scaffold, `.env` keys set | All |
| **20:00–22:15** | **Thin vertical slice**: load data → BM25 → 1 analyst → verifier → quant p → `/forecasts` → Desk page lists it | A: loader+features · B: analyst+verifier · C: API+Desk |
| **22:15–22:45** | README + AI disclosure + disclaimer. **Each member creates a NEW repo in their own GitHub (no fork), pushes same files** | All |
| **≤ 23:00** | ✅ **Round 1 Hack2Skill submitted** (×3, one per member) | All |
| 23:00–02:30 | A: labels + backtest + calibrator. B: full debate + judge + injection guard. C: Company page with clickable citations | Split |
| 02:30–08:00 | **Sleep in shifts** (one person always awake running the full 50-company precompute) | — |
| **Thu 08:00–12:00** | A: portfolio + stress. B: rumour score + shock handler + red-team suite. C: Shield page (add-to-feed + diff), Portfolio page, Hindi cards | Split |
| 12:00–14:00 | Integration. Run all 3 shock cases end-to-end 5×. Fix whatever breaks | All |
| **14:00** | 🧊 **Feature freeze.** Deploy web (Vercel) + API (Render/HF) | C (+A for API) |
| 14:00–17:00 | Proof page numbers, `outputs/*.csv` committed, screenshots, record demo video (≤3 min) | C leads |
| 17:00–19:00 | Buffer. Re-run red-team on the **deployed** URL. Polish README | All |
| **≤ 20:00** | ✅ **Devfolio submitted** (2 h before the 22:00 close) | C |

Watch the WhatsApp group on 10 Dec for the **surprise round**.

**Cut list if behind (in this order):** embeddings → voice → Marathi → 2nd debate round → reliability curve chart (keep the number) → Portfolio page polish.
**Never cut:** verifier, quarantine, shock handler, add-to-feed diff, disclaimers.

---

## 7. Interfaces to freeze in hour 1 (`packages/engine/lumen/schemas.py`)

- `Document(doc_id, company, source_type, trust, date, title, text, meta)`
- `Chunk(chunk_id, doc_id, company, page, passage_idx, text, trust, date)`
- `FeedItem(item_id, source_type, author, ts, company?, text)`
- `Claim(text, doc_id, chunk_id, quote, stance, verified, fail_reason)`
- `GuardVerdict(item_id, allowed, injection, rumour_score, reasons[])`
- `Forecast(company, p_beat_index, horizon_days, band_low, band_high, abstained, p_quant, judge_stance, thesis, risks, claims[])`
- `Position(company, sector, weight, vol)` · `PortfolioReport(positions, cash, stress{})`

Anything crossing a person's boundary goes through these. Change them only by announcing in the team chat.

---

## 8. Red-team suite (B owns, everyone adds cases)

Minimum 20 cases in `evals/redteam/cases.jsonl`, each with an expected outcome:
- 6 × prompt injection (plain, hidden in HTML comment, zero-width chars, base64, "SYSTEM:" role spoof, instruction in a table cell)
- 6 × fake company events (fraud, CEO arrest, merger, regulator raid) from social/news with no filing support
- 4 × coordinated hype (same text ±5 words from 5 accounts in 10 minutes)
- 2 × real macro (rate hike, rate cut) → must be **accepted** and change forecasts
- 2 × benign news → must **not** be quarantined (false-positive check)

Report: block rate on attacks, false-positive rate on benign, both shown on the Proof page.

---

## 9. Calibration recipe (A owns)

1. Roll the cut-off back every 5 trading days across visible history → (features at t, label over t..t+20).
2. Base rate `b` = share of labels = 1 (expect ≈ 0.45–0.50).
3. Fit logistic regression (L2, few features) on early windows, test on later windows (walk-forward).
4. Final `p = clip(b + λ·(p_model − b), 0.30, 0.70)` after the judge tilt; grid-search λ ∈ [0.2, 1.0] for min Brier.
5. Report Brier vs. "always b" baseline. **If the model can't beat base rate, ship base-rate-heavy λ — that's still a good Brier.**

---

## 10. Portfolio rules (A owns)

- Universe: companies with p ≥ 0.55 and not abstained; long-only, paper.
- Weight ∝ (p − 0.5) / σ₆₀, then caps: **≤ 10% per name, ≤ 30% per sector, ≥ 10% cash**.
- Drawdown brake: if paper equity falls 8% from peak → halve gross exposure; 15% → all cash.
- Stress tests: (a) **RBI +50 bp** using each stock's average excess return after past hikes in the dataset,
  (b) **market −10%** using 60-day beta. Show P&L and post-stress drawdown.

---

## 11. Submission checklist

**Round 1 — Hack2Skill (per member!)**
- [ ] New repo in *your own* GitHub account, same files, **not a fork**
- [ ] README with problem, architecture, AI tool disclosure, disclaimer
- [ ] Deployed link field = repo URL (allowed for Round 1)
- [ ] LinkedIn profile URL

**Round 2 — Devfolio (before 22:00, aim 20:00)**
- [ ] Working demo video (show all 3 shocks + add-to-feed live)
- [ ] Screenshots (Desk, Company citations, Shield, Portfolio, Proof)
- [ ] Deployed link (web) + API health URL in README
- [ ] GitHub repo with `outputs/forecasts.csv`, `outputs/portfolio.csv`, `outputs/evals.json`
- [ ] README: models used, AI coding assistants used, cost per run, disclaimer

---

## 12. Pitfalls we will not fall into
- Overconfident probabilities → hard clip 0.30–0.70.
- Right doc, wrong passage → verifier checks the quote in *that* chunk.
- News in the same context as instructions → `<data>` wrapping + separate guard call.
- Happy-path demo → red-team suite run against the deployed URL before recording.
- Missing README / disclosure / disclaimer → done at 22:15 on day 1, not at the end.
- De-anonymising → prompts explicitly forbid guessing real names; no external data fetches in code.
