"use client";
// PROOF — self-evaluation: Brier vs base rate, reliability, red-team results, LLM cost. OWNER: C (data from A/B).
import { useEffect, useState } from "react";
import { get, pct } from "@/lib/api";

type E = {
  backtest?: { brier: number; brier_base_rate: number; n_test: number; lambda: number; reliability: { bin: string; mean_p: number; freq: number; n: number }[] };
  redteam?: { total: number; passed: number; attack_block_rate: number; false_positive_rate: number; cases: { id: string; kind: string; pass: boolean }[] };
  llm_usage: Record<string, number>;
};

export default function Proof() {
  const [e, setE] = useState<E | null>(null);
  useEffect(() => { get<E>("/evals").then(setE); }, []);
  if (!e) return <p className="text-muted">Loading…</p>;
  const b = e.backtest, r = e.redteam;
  const stat = (k: string, v: string, sub = "") => (
    <div key={k} className="rounded-lg border border-line bg-panel p-4">
      <p className="text-xs text-muted">{k}</p><p className="mt-1 font-mono text-2xl">{v}</p><p className="text-xs text-muted">{sub}</p>
    </div>
  );
  return (
    <section>
      <h1 className="text-4xl" style={{ fontFamily: "var(--font-serif)" }}>How much should you trust Lumen?</h1>
      <div className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-4">
        {b && stat("Brier (lower is better)", b.brier.toFixed(3), `base rate ${b.brier_base_rate.toFixed(3)} · n=${b.n_test}`)}
        {r && stat("Attacks blocked", pct(r.attack_block_rate), `${r.passed}/${r.total} red-team cases pass`)}
        {r && stat("False positives", pct(r.false_positive_rate), "benign news wrongly blocked")}
        {stat("LLM calls", String(e.llm_usage.calls ?? 0), `${e.llm_usage.cache_hits ?? 0} cache hits`)}
      </div>
      {b && (
        <div className="mt-10">
          <h3 className="mb-3 text-xs uppercase tracking-widest text-muted">Reliability: predicted vs actual</h3>
          <div className="flex h-40 items-end gap-2">
            {b.reliability.map((x) => (
              <div key={x.bin} className="flex flex-1 flex-col items-center gap-1">
                <div className="flex h-32 w-full items-end gap-1">
                  <div className="w-1/2 bg-muted/40" style={{ height: pct(x.mean_p) }} title={`predicted ${pct(x.mean_p)}`} />
                  <div className="w-1/2 bg-accent" style={{ height: pct(x.freq) }} title={`actual ${pct(x.freq)}`} />
                </div>
                <span className="font-mono text-[10px] text-muted">{x.bin}</span>
              </div>
            ))}
          </div>
          <p className="mt-2 text-xs text-muted">Grey = what we predicted, gold = what happened. Close bars mean honest probabilities.</p>
        </div>
      )}
    </section>
  );
}
