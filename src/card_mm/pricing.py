"""Width and size decisions for one side of the quote.

All functions take the informed-edge distribution D (fair_value.EdgeDist) and work on one side:

    "ask": an informed trader buys when D > h          L_a(h) = E[(D - h)^+]
    "bid": an informed trader sells when D < -h        L_b(h) = E[(-D - h)^+]
    "both" (loss only):                                L(h)   = E[(|D| - h)^+]

Noise flow on one side arrives with probability (1/2) p exp(-kappa h)  (pricing model of the
elastic noise trader).

Floor  [Canon: Glosten & Milgrom 1985]   zero expected profit: the ask must equal E[value | buy],
       i.e. h = pi(h) * E[D | D > h], with pi(h) = P(informed | a buy at half-spread h).
Target [Canon: Copeland & Galai 1983, derived here per side]
       Pi(h) = (1 - alpha) (1/2) p exp(-kappa h) h  -  alpha L(h)      (expected profit per arrival)
Pull   [Canon: GM market breakdown]      show size 0 if Pi(h) < 0.
Size   [Derived; Easley & O'Hara 1987]   largest z <= z_max with P(s > z - 1) > alpha L / ((1 - alpha) h).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from card_mm.fair_value import EdgeDist

Side = Literal["ask", "bid"]


# --------------------------------------------------------------------------- tail quantities


def _signed(D: EdgeDist, side: str) -> np.ndarray:
    """Edge in the direction of the informed trade on this side: D for the ask, -D for the bid."""
    if side == "ask":
        return D.values
    if side == "bid":
        return -D.values
    raise ValueError(f"side must be 'ask' or 'bid', got {side!r}")


def tail(D: EdgeDist, side: Side, h: float) -> tuple[float, float]:
    """(P(X > h), E[X 1{X > h}]) for X = the signed edge on `side`."""
    x = _signed(D, side)
    mask = x > h
    w = D.probs[mask]
    return float(w.sum()), float(w @ x[mask])


def loss(h: float, D: EdgeDist, side: Literal["ask", "bid", "both"] = "both") -> float:
    """Expected loss per informed arrival, L(h) = E[(X - h)^+]."""
    x = np.abs(D.values) if side == "both" else _signed(D, side)
    return float(D.probs @ np.maximum(x - h, 0.0))


def noise_rate(h: float, p: float, kappa: float) -> float:
    """Probability a noise arrival trades on one given side at half-spread h."""
    return 0.5 * min(1.0, p * math.exp(-kappa * h))


def informed_share(alpha: float, D: EdgeDist, p: float, kappa: float, side: Side, h: float) -> float:
    """pi(h) = P(informed | a trade on this side at half-spread h)."""
    P, _ = tail(D, side, h)
    inf = alpha * P
    den = inf + (1.0 - alpha) * noise_rate(h, p, kappa)
    return inf / den if den > 0 else 0.0


def gm_shift(alpha: float, D: EdgeDist, p: float, kappa: float, side: Side, h: float) -> float:
    """pi(h) * E[X | X > h]: how far a trade on this side should move the flow-adjusted fair value.

    Equals alpha E[X 1{X>h}] / (alpha P(X>h) + (1 - alpha) noise_rate(h)), computed without the
    0/0 that conditioning on an empty tail would give.
    """
    P, E1 = tail(D, side, h)
    den = alpha * P + (1.0 - alpha) * noise_rate(h, p, kappa)
    return alpha * E1 / den if den > 0 else 0.0


def side_profit(alpha: float, D: EdgeDist, p: float, kappa: float, side: Side, h: float) -> float:
    """Pi(h): expected profit per arrival on one side (one unit)."""
    return (1.0 - alpha) * noise_rate(h, p, kappa) * h - alpha * loss(h, D, side)


# --------------------------------------------------------------------------- width


def gm_floor(
    alpha: float, D: EdgeDist, p: float, kappa: float, side: Side, W: float, tol: float = 1e-9
) -> float:
    """Smallest break-even half-spread: root of g(h) = h - gm_shift(h) on [0, W/2], by bisection.

    g(0) <= 0 always (the shift is non-negative), so if g(W/2) <= 0 there is no break-even
    half-spread inside the width limit and W/2 is returned.
    """
    hi = W / 2

    def g(h: float) -> float:
        return h - gm_shift(alpha, D, p, kappa, side, h)

    if g(0.0) >= 0:
        return 0.0
    if g(hi) <= 0:
        return hi
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            hi = mid
        else:
            lo = mid
    return hi


def _profit_grid(alpha, D, p, kappa, side, hs: np.ndarray) -> np.ndarray:
    x = _signed(D, side)
    L = np.maximum(x[None, :] - hs[:, None], 0.0) @ D.probs
    noise = 0.5 * np.minimum(1.0, p * np.exp(-kappa * hs))
    return (1.0 - alpha) * noise * hs - alpha * L


def _golden_max(f, a: float, b: float, tol: float = 1e-7) -> float:
    """Golden-section search for the maximizer of a unimodal f on [a, b]."""
    invphi = (math.sqrt(5) - 1) / 2
    c, d = b - invphi * (b - a), a + invphi * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def profit_target(
    alpha: float, D: EdgeDist, p: float, kappa: float, side: Side, W: float, n_grid: int = 801
) -> float:
    """argmax of Pi(h) on [0, W/2]: a vectorized grid (robust to the kinks L has at the atoms of
    D), then golden-section refinement inside the best grid cell."""
    hs = np.linspace(0.0, W / 2, n_grid)
    vals = _profit_grid(alpha, D, p, kappa, side, hs)
    i = int(np.argmax(vals))
    lo, hi = hs[max(i - 1, 0)], hs[min(i + 1, n_grid - 1)]
    h = _golden_max(lambda x: side_profit(alpha, D, p, kappa, side, x), lo, hi)
    return h if side_profit(alpha, D, p, kappa, side, h) >= vals[i] else float(hs[i])


def half_spread(alpha: float, D: EdgeDist, p: float, kappa: float, side: Side, W: float) -> float:
    """h = min(max(GM floor, profit target), W/2)."""
    return min(max(gm_floor(alpha, D, p, kappa, side, W), profit_target(alpha, D, p, kappa, side, W)), W / 2)


# --------------------------------------------------------------------------- size


def size(alpha: float, h: float, L: float, s_dist: np.ndarray, z_max: int) -> int:
    """Largest z <= z_max such that P(s > z') > alpha L / ((1 - alpha) h) for every z' < z.

    s_dist[i] = P(noise order size = i + 1). P(s > z') falls as z' grows, so the condition only has
    to hold at z' = z - 1. The marginal lot z earns h only from a noise order of size >= z, but an
    informed trader takes the whole displayed size, so every lot shown costs alpha * L.
    """
    if alpha >= 1.0:
        return 0
    if h <= 0:
        return 0 if alpha * L > 0 else z_max
    threshold = alpha * L / ((1.0 - alpha) * h)
    survival = 1.0 - np.concatenate([[0.0], np.cumsum(s_dist)])  # survival[z'] = P(s > z')
    z = 0
    while z < z_max and z < len(s_dist) and survival[z] > threshold:
        z += 1
    return z


def uniform_sizes(s_max: int) -> np.ndarray:
    """P(s = i) for s ~ Uniform{1..s_max}."""
    return np.full(s_max, 1.0 / s_max)
