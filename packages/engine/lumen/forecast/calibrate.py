"""Turn quant signal + debate stance into a calibrated, humble probability. OWNER: A.

p_final = clip( b + λ·(σ(logit(p_quant) + tilt·stance·strength) − b), floor, ceil )
Brier punishes overconfidence, so λ < 1 and a hard clip are features, not bugs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lumen import config


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 8) -> list[dict]:
    p, y = np.asarray(p), np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            out.append({"bin": f"{lo:.2f}-{hi:.2f}", "mean_p": float(p[m].mean()), "freq": float(y[m].mean()), "n": int(m.sum())})
    return out


@dataclass
class Calibrator:
    base_rate: float = 0.5
    lam: float = config.SHRINK_LAMBDA
    tilt: float = config.JUDGE_TILT
    floor: float = config.P_FLOOR
    ceil: float = config.P_CEIL
    model: object = None
    features: list[str] = field(default_factory=list)

    # ---- quant model -------------------------------------------------------
    def fit(self, train: pd.DataFrame, features: list[str]) -> "Calibrator":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.features = features
        self.base_rate = float(train["y"].mean())
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500))
        self.model.fit(train[features].values, train["y"].values)
        return self

    def p_quant(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return np.full(len(X), self.base_rate)
        return self.model.predict_proba(X[self.features].values)[:, 1]

    # ---- final combination -------------------------------------------------
    def combine(self, p_quant: float, stance: float = 0.0, strength: float = 0.0, abstain: bool = False) -> tuple[float, float, float]:
        """Returns (p, band_low, band_high)."""
        if abstain:
            p = self.base_rate
        else:
            stance = max(-1.0, min(1.0, stance))
            strength = max(0.0, min(1.0, strength))
            raw = _sigmoid(_logit(p_quant) + self.tilt * stance * strength)
            p = self.base_rate + self.lam * (raw - self.base_rate)
        p = min(max(p, self.floor), self.ceil)
        half = 0.12 - 0.06 * (0.0 if abstain else strength)  # weaker evidence -> wider band
        return round(p, 3), round(max(p - half, 0.0), 3), round(min(p + half, 1.0), 3)

    def tune_lambda(self, p_raw: np.ndarray, y: np.ndarray, grid=np.linspace(0.1, 1.0, 19)) -> float:
        best = min(grid, key=lambda l: brier(np.clip(self.base_rate + l * (p_raw - self.base_rate), self.floor, self.ceil), y))
        self.lam = float(best)
        return self.lam


def walk_forward(train: pd.DataFrame, features: list[str], split: float = 0.7) -> dict:
    """Backtest on visible history: fit on early cut-offs, score on later ones."""
    ts = sorted(train["t"].unique())
    cut = ts[int(len(ts) * split)]
    tr, te = train[train.t < cut], train[train.t >= cut]
    # fit on the first 70% of train, tune λ on the last 30% (out-of-sample), score on test
    tts = sorted(tr["t"].unique())
    vcut = tts[int(len(tts) * 0.7)]
    fit, val = tr[tr.t < vcut], tr[tr.t >= vcut]
    cal = Calibrator().fit(fit, features)
    cal.tune_lambda(cal.p_quant(val), val["y"].values)
    p_raw = cal.p_quant(te)
    p = np.array([cal.combine(x)[0] for x in p_raw])
    y = te["y"].values
    return {
        "brier": brier(p, y),
        "brier_base_rate": brier(np.full(len(y), cal.base_rate), y),
        "brier_raw_model": brier(p_raw, y),
        "base_rate": cal.base_rate,
        "lambda": cal.lam,
        "n_test": int(len(y)),
        "reliability": reliability(p, y),
    }
