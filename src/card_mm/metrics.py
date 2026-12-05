"""PnL, markouts, fill rates by counterparty type, confidence intervals and Sharpe.

PnL decomposition per fill (MM point of view):
    q = signed qty, p = fill price, f = MM fair at fill, S = settlement
    total          = q * (S - p)
    spread capture = q * (f - p)   # edge vs. your own fair value when you traded
    adverse sel.   = q * (S - f)   # how the fair value moved against you afterward

Markout at horizon h: q * (fair h reveals after the fill - p). h = 0 is the spread capture;
the last horizon (the settlement) is the total PnL of the fill.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from card_mm.core_types import Fill

DECOMP_COLUMNS = ["counterparty", "n_fills", "volume", "spread_capture", "adverse_selection", "total"]


def mean_ci(x: Sequence[float], level: float = 0.95) -> tuple[float, float, float]:
    """Return (mean, lower, upper): a Student-t interval for the mean.

    With fewer than 2 observations the interval is undefined and returned as NaN.
    """
    x = np.asarray(x, dtype=float)
    mean = float(x.mean()) if len(x) else float("nan")
    if len(x) < 2:
        return mean, float("nan"), float("nan")
    se = x.std(ddof=1) / np.sqrt(len(x))
    if se == 0:
        return mean, mean, mean
    lo, hi = stats.t.interval(level, len(x) - 1, loc=mean, scale=se)
    return mean, float(lo), float(hi)


def sharpe_per_game(pnls: Sequence[float]) -> float:
    """mean / std of per-game PnL (sample std, not annualized). NaN if undefined."""
    x = np.asarray(pnls, dtype=float)
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else float("nan")


def pnl_decomposition(fills: Sequence[Fill], settlement: float) -> pd.DataFrame:
    """One row per counterparty type: n_fills, volume, spread_capture, adverse_selection, total."""
    if not fills:
        return pd.DataFrame(columns=DECOMP_COLUMNS)
    df = pd.DataFrame(
        {
            "counterparty": [f.trader for f in fills],
            "n_fills": 1,
            "volume": [abs(f.mm_qty) for f in fills],
            "spread_capture": [f.mm_qty * (f.fair_at_fill - f.price) for f in fills],
            "adverse_selection": [f.mm_qty * (settlement - f.fair_at_fill) for f in fills],
            "total": [f.mm_qty * (settlement - f.price) for f in fills],
        }
    )
    return df.groupby("counterparty", as_index=False).sum()[DECOMP_COLUMNS]


def markouts(
    fills: Sequence[Fill], fair_path: Sequence[float], horizons: Sequence[int] = (0, 1, 2, 3)
) -> pd.DataFrame:
    """Markout of each fill h reveals later: q * (fair_path[round + h] - price).

    fair_path[r] is the fair before round r's trading, so fair_path[round + h] is the fair after
    h more reveals. Horizons past the end use the settlement (the last entry of fair_path).
    One row per fill, with a markout_<h> column per horizon.
    """
    last = len(fair_path) - 1
    rows = []
    for f in fills:
        row = {"round": f.round_idx, "counterparty": f.trader, "mm_qty": f.mm_qty, "price": f.price}
        for h in horizons:
            row[f"markout_{h}"] = f.mm_qty * (fair_path[min(f.round_idx + h, last)] - f.price)
        rows.append(row)
    cols = ["round", "counterparty", "mm_qty", "price", *[f"markout_{h}" for h in horizons]]
    return pd.DataFrame(rows, columns=cols)


def markout_curve(logs: Sequence, horizons: Sequence[int] = (0, 1, 2, 3, 4, 5)) -> pd.DataFrame:
    """Average markout per lot traded, by counterparty type and horizon, over many games.

    `logs` are engine.GameLog objects. Returns one row per counterparty type, one column per
    horizon. A curve that falls with h is adverse selection: the price moves against you after
    you trade.
    """
    parts = [markouts(log.fills, log.fair_path, horizons) for log in logs if log.fills]
    if not parts:
        return pd.DataFrame(columns=[f"markout_{h}" for h in horizons])
    df = pd.concat(parts, ignore_index=True)
    df["lots"] = df["mm_qty"].abs()
    sums = df.groupby("counterparty")[[f"markout_{h}" for h in horizons] + ["lots"]].sum()
    per_lot = sums[[f"markout_{h}" for h in horizons]].div(sums["lots"], axis=0)
    per_lot.columns = list(horizons)
    return per_lot


def fill_rates(fills: Sequence[Fill], n_rounds: int) -> pd.Series:
    """Average number of fills per round, by counterparty type."""
    if not fills or n_rounds <= 0:
        return pd.Series(dtype=float, name="fills_per_round")
    counts = pd.Series([f.trader for f in fills]).value_counts().sort_index()
    return (counts / n_rounds).rename("fills_per_round")


def summarize(pnls: np.ndarray) -> dict[str, float]:
    """Headline numbers for the README table."""
    mean, lo, hi = mean_ci(pnls)
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "std": float(np.std(pnls, ddof=1)),
            "sharpe": sharpe_per_game(pnls), "n": len(pnls)}
