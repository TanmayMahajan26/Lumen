"""Walk-forward backtest on the VISIBLE history (cut-off rolled back). OWNER: A.

    python evals/backtest/run_backtest.py
Writes outputs/backtest.json (Brier vs base rate, reliability curve) for the Proof page.
"""
import json

from lumen.config import OUTPUTS
from lumen.forecast import features as F
from lumen.forecast.calibrate import walk_forward
from lumen.ingest.loaders import load_prices

if __name__ == "__main__":
    prices = load_prices()
    train = F.training_set(prices)
    res = walk_forward(train, F.FEATURES)
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "backtest.json").write_text(json.dumps(res, indent=2))
    print(f"Brier {res['brier']:.4f} vs base-rate {res['brier_base_rate']:.4f} "
          f"(raw model {res['brier_raw_model']:.4f}), λ={res['lambda']:.2f}, n={res['n_test']}")
