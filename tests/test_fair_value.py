"""Exact fair value and variance vs. brute-force enumeration."""

from itertools import combinations, product

import numpy as np
import pytest

from card_mm.fair_value import expected_sum, variance_sum


def brute_force_moments(revealed, unseen, m, with_replacement=False):
    """Enumerate every equally likely draw of m cards from `unseen` and return (E[S], Var[S])."""
    unseen = list(unseen)
    if with_replacement:
        draws = product(unseen, repeat=m)
    else:
        # combinations of *positions* handle duplicate values correctly
        draws = (tuple(unseen[i] for i in idx) for idx in combinations(range(len(unseen)), m))
    sums = np.array([sum(revealed) + sum(d) for d in draws], dtype=float)
    return sums.mean(), sums.var()  # population variance over equally likely outcomes


def small_deck(n_ranks=5, n_suits=3):
    return [r for r in range(1, n_ranks + 1) for _ in range(n_suits)]


CASES = [
    # (revealed, m)
    ((), 4),
    ((3,), 3),
    ((1, 5), 2),
    ((2, 2, 4), 1),
    ((5, 5, 1, 3), 0),
]


@pytest.mark.parametrize("revealed,m", CASES)
def test_without_replacement_small_deck(revealed, m):
    deck = small_deck()
    unseen = list(deck)
    for c in revealed:
        unseen.remove(c)
    mean_bf, var_bf = brute_force_moments(revealed, unseen, m)
    assert expected_sum(revealed, unseen, m) == pytest.approx(mean_bf)
    assert variance_sum(unseen, m) == pytest.approx(var_bf)


@pytest.mark.parametrize("revealed,m", [((), 3), ((2,), 2), ((1, 4), 1)])
def test_with_replacement_small_deck(revealed, m):
    unseen = small_deck(n_ranks=4, n_suits=2)
    mean_bf, var_bf = brute_force_moments(revealed, unseen, m, with_replacement=True)
    assert expected_sum(revealed, unseen, m) == pytest.approx(mean_bf)
    assert variance_sum(unseen, m, with_replacement=True) == pytest.approx(var_bf)


def test_full_52_card_deck_one_revealed():
    deck = [r for r in range(1, 14) for _ in range(4)]
    revealed = (13,)
    unseen = list(deck)
    unseen.remove(13)
    mean_bf, var_bf = brute_force_moments(revealed, unseen, 3)  # C(51,3) = 20,825 draws
    assert expected_sum(revealed, unseen, 3) == pytest.approx(mean_bf)
    assert variance_sum(unseen, 3) == pytest.approx(var_bf)


def test_variance_zero_when_nothing_hidden():
    assert variance_sum(small_deck(), 0) == 0
