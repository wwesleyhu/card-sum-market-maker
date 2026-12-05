"""Exact conditional moments of the settlement sum, and the informed edge distribution.

Notation
--------
revealed : values already revealed (t of them)
m        : settlement cards still hidden, m = N - t
unseen   : the R cards not yet revealed (deck minus revealed); the hidden cards are a uniformly
           random m-subset of them, by exchangeability of draws without replacement
mu, s2   : mean and *population* variance of `unseen`

V_t     = sum(revealed) + m * mu
sigma^2 = m * s2 * (R - m) / (R - 1)        (without replacement: finite-population correction)
sigma^2 = m * s2                            (with replacement)

[Canon] Var of a sample sum without replacement = n * sigma_pop^2 * (N - n) / (N - 1)
(Cochran, Sampling Techniques; Rice, Mathematical Statistics).

Edge distribution
-----------------
An informed trader also knows k of the hidden cards. From the public's point of view those k
cards are a uniformly random k-subset of the R unseen cards, with sum K. Then

    E[S | G_t] = sum(revealed) + K + (m - k) * (U - K) / (R - k)        (U = sum of unseen)
    D = E[S | G_t] - V_t = K * (1 - (m - k)/(R - k)) + U * ((m - k)/(R - k) - m/R)

so D is an affine function of K, and the distribution of K is computed exactly by counting
k-subsets of the unseen multiset by their sum (a small DP over the 13 card values).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

#: 4 copies of each value 1..13 (ace low): 52 cards, sum 364, mean 7.
STANDARD_DECK: tuple[int, ...] = tuple(v for v in range(1, 14) for _ in range(4))


# --------------------------------------------------------------------------- engine API


def expected_sum(revealed: Sequence[int], unseen: Sequence[int], m: int) -> float:
    """E[S | revealed]. `unseen` is the pool the m remaining hidden cards come from."""
    if m == 0:
        return float(sum(revealed))
    return float(sum(revealed) + m * (sum(unseen) / len(unseen)))


def variance_sum(unseen: Sequence[int], m: int, with_replacement: bool = False) -> float:
    """Var[S | revealed]. Returns 0 when m == 0."""
    if m == 0:
        return 0.0
    u = np.asarray(unseen, dtype=float)
    n = len(u)
    s2 = float(u.var())  # population variance (ddof=0)
    if with_replacement:
        return m * s2
    if n == 1:
        return 0.0
    return m * s2 * (n - m) / (n - 1)


def std_sum(unseen: Sequence[int], m: int, with_replacement: bool = False) -> float:
    """sigma_remaining: the standard deviation used to size the spread."""
    return variance_sum(unseen, m, with_replacement) ** 0.5


# --------------------------------------------------------------------------- strategy API


def _unseen(revealed: Sequence[int], deck: Sequence[int]) -> list[int]:
    pool = list(deck)
    for c in revealed:
        try:
            pool.remove(int(c))
        except ValueError:
            raise ValueError(f"revealed card {c} is not in the deck") from None
    return pool


def fair_value(revealed: Sequence[int], N: int, deck: Sequence[int] = STANDARD_DECK) -> float:
    """V_t = E[S | F_t] for a contract on N cards dealt without replacement from `deck`."""
    return expected_sum(revealed, _unseen(revealed, deck), N - len(revealed))


def fair_var(revealed: Sequence[int], N: int, deck: Sequence[int] = STANDARD_DECK) -> float:
    """sigma_t^2 = Var(S | F_t), exact, without replacement."""
    return variance_sum(_unseen(revealed, deck), N - len(revealed))


@dataclass(frozen=True, eq=False)
class EdgeDist:
    """Exact distribution of the informed edge D: sorted distinct `values`, `probs` summing to 1.

    Arrays are read-only because instances are cached and shared; equality and hashing are by
    identity, so an instance can key a pricing cache.
    """

    values: np.ndarray
    probs: np.ndarray

    def as_dict(self) -> dict[float, float]:
        return dict(zip(self.values.tolist(), self.probs.tolist(), strict=True))

    @property
    def mean(self) -> float:
        return float(self.probs @ self.values)

    @property
    def sd(self) -> float:
        return float(np.sqrt(self.probs @ (self.values - self.mean) ** 2))


def _subset_sum_counts(counts: dict[int, int], k: int) -> dict[int, int]:
    """Number of k-card subsets of a multiset (value -> copies), keyed by their sum. Exact ints."""
    ways: dict[tuple[int, int], int] = {(0, 0): 1}
    for v, c in counts.items():
        nxt: dict[tuple[int, int], int] = {}
        for (j, s), w in ways.items():
            for take in range(min(c, k - j) + 1):
                key = (j + take, s + take * v)
                nxt[key] = nxt.get(key, 0) + w * comb(c, take)
        ways = nxt
    return {s: w for (j, s), w in ways.items() if j == k}


@lru_cache(maxsize=65_536)
def _edge_cached(revealed_sorted: tuple[int, ...], N: int, k: int, deck: tuple[int, ...]) -> EdgeDist:
    pool = _unseen(revealed_sorted, deck)
    R, m, U = len(pool), N - len(revealed_sorted), sum(pool)
    k = min(k, m)
    if k <= 0:
        return EdgeDist(_readonly(np.array([0.0])), _readonly(np.array([1.0])))
    a = 1.0 - (m - k) / (R - k)
    b = U * ((m - k) / (R - k) - m / R)
    by_sum = _subset_sum_counts(Counter(pool), k)
    total = comb(R, k)
    sums = np.array(sorted(by_sum), dtype=float)
    probs = np.array([by_sum[int(s)] / total for s in sums])
    return EdgeDist(_readonly(a * sums + b), _readonly(probs))


def _readonly(x: np.ndarray) -> np.ndarray:
    x.setflags(write=False)
    return x


def edge_distribution(
    revealed: Sequence[int], N: int, k: int, deck: Sequence[int] = STANDARD_DECK
) -> EdgeDist:
    """Exact distribution of D = E[S | F_t + k hidden cards] - V_t.

    If fewer than k cards are still hidden, the informed trader knows all of them (k -> m).
    Results are cached by the revealed multiset, so repeated calls inside a game are free.
    """
    return _edge_cached(tuple(sorted(int(c) for c in revealed)), N, k, tuple(deck))
