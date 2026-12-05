"""Pricing (k_model = 1, t = 0, N = 4). Values verified by brute force."""

import numpy as np
import pytest

from card_mm import pricing
from card_mm.fair_value import edge_distribution

N = 4
D1 = edge_distribution([], N, 1)
D2 = edge_distribution([], N, 2)


def test_edge_sd():
    assert D1.sd == pytest.approx(3.522, abs=1e-3)


@pytest.mark.parametrize("h,expected", [(0, 3.041), (2, 1.376), (4, 0.362), (6, 0.0)])
def test_loss_reference_values(h, expected):
    assert pricing.loss(h, D1, "both") == pytest.approx(expected, abs=1e-3)


def test_informed_trade_probability_at_h4():
    p_ask, _ = pricing.tail(D1, "ask", 4)
    p_bid, _ = pricing.tail(D1, "bid", 4)
    assert p_ask + p_bid == pytest.approx(16 / 52)   # only cards 1, 2, 12, 13


def test_loss_is_non_increasing_and_convex():
    hs = np.linspace(0, 8, 401)
    L = np.array([pricing.loss(h, D1, "both") for h in hs])
    assert np.all(np.diff(L) <= 1e-12)
    assert np.all(np.diff(L, 2) >= -1e-12)


def test_loss_derivative_is_minus_tail_probability():
    atoms = np.abs(D1.values)
    for h in np.linspace(0.1, 5.5, 25):
        if np.min(np.abs(atoms - h)) < 0.02:
            continue  # L has kinks at the atoms of |D|
        eps = 1e-5
        deriv = (pricing.loss(h + eps, D1) - pricing.loss(h - eps, D1)) / (2 * eps)
        p_tail = D1.probs[np.abs(D1.values) > h].sum()
        assert deriv == pytest.approx(-p_tail, abs=1e-6)


@pytest.mark.parametrize("alpha,expected", [(0.1, 0.307), (0.3, 0.934), (0.5, 1.637)])
def test_gm_floor_with_inelastic_noise(alpha, expected):
    h = pricing.gm_floor(alpha, D1, p=1.0, kappa=0.0, side="ask", W=8)
    assert h == pytest.approx(expected, abs=0.01)
    assert pricing.gm_floor(alpha, D1, p=1.0, kappa=0.0, side="bid", W=8) == pytest.approx(h, abs=1e-6)


def test_gm_floor_is_break_even():
    h = pricing.gm_floor(0.3, D1, 1.0, 0.0, "ask", 8)
    assert h == pytest.approx(pricing.gm_shift(0.3, D1, 1.0, 0.0, "ask", h), abs=1e-6)


def test_profit_target_without_informed_flow_is_one_over_kappa():
    for kappa in (0.25, 0.5, 1.0):
        assert pricing.profit_target(0.0, D1, 1.0, kappa, "ask", W=8) == pytest.approx(
            min(1 / kappa, 4.0), abs=1e-3
        )


@pytest.mark.parametrize("alpha,expected", [(0.1, 2.47), (0.2, 3.07)])
def test_profit_target_reference_values(alpha, expected):
    assert pricing.profit_target(alpha, D1, 1.0, 0.5, "ask", W=8) == pytest.approx(expected, abs=0.02)


def test_profit_target_is_the_grid_maximum():
    hs = np.linspace(0, 4, 4001)
    best = max(pricing.side_profit(0.15, D1, 1.0, 0.5, "ask", h) for h in hs)
    h = pricing.profit_target(0.15, D1, 1.0, 0.5, "ask", W=8)
    assert pricing.side_profit(0.15, D1, 1.0, 0.5, "ask", h) >= best - 1e-9


def test_pull_rule_k2_alpha_half():
    """Even the most profitable half-spread loses money: both sides must be pulled."""
    hs = np.linspace(0, 4, 4001)
    for side in ("ask", "bid"):
        best = max(pricing.side_profit(0.5, D2, 1.0, 0.5, side, h) for h in hs)
        assert best == pytest.approx(-0.18, abs=0.01)
        h = pricing.half_spread(0.5, D2, 1.0, 0.5, side, W=8)
        assert pricing.side_profit(0.5, D2, 1.0, 0.5, side, h) < 0


def test_size_rule_is_monotone_in_alpha():
    s = pricing.uniform_sizes(5)
    sizes = []
    for alpha in np.linspace(0, 0.99, 100):
        h = pricing.half_spread(alpha, D1, 1.0, 0.5, "ask", W=8)
        sizes.append(pricing.size(alpha, h, pricing.loss(h, D1, "ask"), s, z_max=5))
    assert sizes[0] == 5
    assert all(a >= b for a, b in zip(sizes, sizes[1:], strict=False))


def test_size_rule_edge_cases():
    s = pricing.uniform_sizes(5)
    assert pricing.size(1.0, 2.0, 1.0, s, 5) == 0
    assert pricing.size(0.0, 2.0, 1.0, s, 3) == 3          # capped at z_max
    # threshold 0.3: P(s > z') = 1, .8, .6, .4, .2 -> largest z with P(s > z-1) > .3 is 4
    assert pricing.size(0.3, 1.0, 0.7, s, 5) == 4
