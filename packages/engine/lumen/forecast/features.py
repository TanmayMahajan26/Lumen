"""Quant features + labels from prices. OWNER: A."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["mom_20", "mom_60", "rs_20", "vol_60", "vol_spike", "dist_high_60"]


def build_index(prices: pd.DataFrame) -> pd.Series:
    """Equal-weight index of daily returns if the dataset ships no index."""
    if "INDEX" in set(prices["company"]):
        s = prices[prices.company == "INDEX"].set_index("date")["close"]
        return s.pct_change()
    wide = prices.pivot(index="date", columns="company", values="close").sort_index()
    return wide.pct_change().mean(axis=1)


def wide_close(prices: pd.DataFrame) -> pd.DataFrame:
    return prices[prices.company != "INDEX"].pivot(index="date", columns="company", values="close").sort_index()


def features_at(prices: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """One row per company using data up to and including t (no look-ahead)."""
    close = wide_close(prices).loc[:t]
    rets = close.pct_change()
    idx = build_index(prices).loc[:t]
    vol = prices[prices.company != "INDEX"].pivot(index="date", columns="company", values="volume").sort_index().loc[:t] \
        if "volume" in prices.columns else None

    out = pd.DataFrame(index=close.columns)
    out["mom_20"] = close.iloc[-1] / close.iloc[-21] - 1 if len(close) > 21 else 0.0
    out["mom_60"] = close.iloc[-1] / close.iloc[-61] - 1 if len(close) > 61 else 0.0
    idx20 = (1 + idx.iloc[-20:]).prod() - 1
    out["rs_20"] = out["mom_20"] - idx20
    out["vol_60"] = rets.iloc[-60:].std() * np.sqrt(252)
    if vol is not None and len(vol) > 60:
        out["vol_spike"] = vol.iloc[-5:].mean() / vol.iloc[-60:].mean().replace(0, np.nan) - 1
    else:
        out["vol_spike"] = 0.0
    out["dist_high_60"] = close.iloc[-1] / close.iloc[-60:].max() - 1
    # TODO(A): earnings surprise from results filings if the dataset has estimates/actuals
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)[FEATURES]


def label_at(prices: pd.DataFrame, t: pd.Timestamp, horizon: int = 20) -> pd.Series:
    """1 if the company beats the index over the next `horizon` trading days after t."""
    close = wide_close(prices)
    idx = build_index(prices)
    dates = close.index
    i = dates.get_loc(t)
    if i + horizon >= len(dates):
        return pd.Series(dtype=float)
    fwd = close.iloc[i + horizon] / close.iloc[i] - 1
    idx_fwd = (1 + idx.iloc[i + 1 : i + horizon + 1]).prod() - 1
    return (fwd > idx_fwd).astype(int)


def training_set(prices: pd.DataFrame, horizon: int = 20, step: int = 5, warmup: int = 65) -> pd.DataFrame:
    """Roll the cut-off back through visible history -> (t, company, features..., y)."""
    dates = wide_close(prices).index
    rows = []
    for i in range(warmup, len(dates) - horizon, step):
        t = dates[i]
        X = features_at(prices, t)
        y = label_at(prices, t, horizon)
        df = X.join(y.rename("y"), how="inner")
        df["t"] = t
        rows.append(df.reset_index(names="company"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
