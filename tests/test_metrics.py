"""Metrics: confidence intervals, Sharpe, PnL decomposition, markouts, fill rates."""

import math

import numpy as np
import pytest

from card_mm.core_types import Fill
from card_mm.metrics import (
    fill_rates,
    markout_curve,
    markouts,
    mean_ci,
    pnl_decomposition,
    sharpe_per_game,
)

FILLS = [
    Fill(0, "noise", +2, 30.0, 32.0),
    Fill(1, "informed", -1, 36.0, 34.0),
    Fill(1, "noise", -3, 38.0, 35.0),
]
FAIR_PATH = [35.0, 34.0, 37.0, 40.0]  # 3 rounds, then the settlement (40)


def test_mean_ci_contains_true_mean():
    x = np.random.default_rng(0).normal(5.0, 2.0, size=10_000)
    mean, lo, hi = mean_ci(x)
    assert lo < 5.0 < hi
    assert mean == pytest.approx(5.0, abs=0.1)
    assert hi - lo == pytest.approx(2 * 1.96 * 2.0 / 100, rel=0.05)


def test_mean_ci_edge_cases():
    assert math.isnan(mean_ci([3.0])[1])
    assert mean_ci([2.0, 2.0, 2.0]) == (2.0, 2.0, 2.0)


def test_sharpe():
    assert sharpe_per_game([1.0, 3.0]) == pytest.approx(2.0 / np.std([1.0, 3.0], ddof=1))
    assert math.isnan(sharpe_per_game([1.0, 1.0]))


def test_decomposition_sums_to_total():
    df = pnl_decomposition(FILLS, settlement=40).set_index("counterparty")
    assert np.allclose(df["spread_capture"] + df["adverse_selection"], df["total"])
    assert df.loc["noise", "total"] == pytest.approx(2 * (40 - 30) - 3 * (40 - 38))
    assert df.loc["informed", "total"] == pytest.approx(-1 * (40 - 36))
    assert df.loc["noise", "n_fills"] == 2 and df.loc["noise", "volume"] == 5


def test_decomposition_of_no_fills_is_empty():
    assert pnl_decomposition([], 40).empty


def test_markouts():
    m = markouts(FILLS, FAIR_PATH, horizons=(0, 1, 5))
    # fill 0: q=+2 @ 30 in round 0 -> fair_path[0]=35, [1]=34, past the end -> settlement 40
    assert list(m.loc[0, ["markout_0", "markout_1", "markout_5"]]) == [10.0, 8.0, 20.0]
    # the last horizon equals the fill's total PnL
    assert m["markout_5"].sum() == pytest.approx(pnl_decomposition(FILLS, 40)["total"].sum())


def test_markout_curve_is_per_lot():
    class Log:
        fills, fair_path = FILLS, FAIR_PATH

    curve = markout_curve([Log()], horizons=(0, 5))
    assert curve.loc["informed", 5] == pytest.approx(-4.0)          # one lot, lost 4
    assert curve.loc["noise", 5] == pytest.approx((20 - 6) / 5)      # 5 lots, made 14


def test_fill_rates():
    r = fill_rates(FILLS, n_rounds=4)
    assert r["noise"] == 0.5 and r["informed"] == 0.25
