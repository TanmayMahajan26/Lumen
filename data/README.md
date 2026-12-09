# Data

- `raw/` — put the **official promptwaves dataset** here (gitignored). Then fill in
  `packages/engine/lumen/ingest/loaders.py` to match its layout.
- `processed/` — indexes and the LLM cache (gitignored).
- `fixtures/` — synthetic dev data from `scripts/make_fixture.py` (gitignored). Companies are `Z00…Z17`.
  Development only; never submit outputs built from it.

Rules: only the provided dataset is used for market facts. No external market data.
No attempt is made to de-anonymise companies or dates.
