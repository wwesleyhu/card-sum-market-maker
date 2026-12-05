"""Fair value (N = 4, ace low). Reference values verified by brute force."""

from itertools import combinations

import numpy as np
import pytest

from card_mm.fair_value import STANDARD_DECK, edge_distribution, fair_value, fair_var

N = 4


def brute(revealed):
    pool = list(STANDARD_DECK)
    for c in revealed:
        pool.remove(c)
    m = N - len(revealed)
    sums = np.array([sum(revealed) + sum(pool[i] for i in idx)
                     for idx in combinations(range(len(pool)), m)], dtype=float)
    return sums.mean(), sums.var()


@pytest.mark.parametrize(
    "revealed,v,sd",
    [([], 28.000, 7.260), ([13], 33.647, 6.248), ([13, 2], 28.960, 5.112), ([13, 2, 7], 28.980, 3.689)],
)
def test_reference_values(revealed, v, sd):
    assert fair_value(revealed, N) == pytest.approx(v, abs=1e-3)
    assert fair_var(revealed, N) ** 0.5 == pytest.approx(sd, abs=1e-3)


def test_initial_variance():
    assert fair_var([], N) == pytest.approx(52.706, abs=1e-3)


def test_formula_matches_brute_force_on_random_paths():
    rng = np.random.default_rng(0)
    for _ in range(6):
        path = rng.permutation(np.array(STANDARD_DECK))[:N].tolist()
        for t in (1, 2, 3):  # t = 0 is covered by the reference values (270k combinations)
            mean, var = brute(path[:t])
            assert fair_value(path[:t], N) == pytest.approx(mean, abs=1e-9)
            assert fair_var(path[:t], N) == pytest.approx(var, abs=1e-9)


@pytest.mark.parametrize("revealed", [[], [13], [1, 1], [13, 2, 7]])
def test_martingale(revealed):
    pool = list(STANDARD_DECK)
    for c in revealed:
        pool.remove(c)
    expected_next = np.mean([fair_value([*revealed, x], N) for x in pool])  # each unseen card equally likely
    assert expected_next == pytest.approx(fair_value(revealed, N), abs=1e-9)


def test_value_after_all_reveals_is_the_settlement():
    assert fair_value([4, 9, 13, 1], N) == 27
    assert fair_var([4, 9, 13, 1], N) == 0


# --------------------------------------------------------------------------- edge distribution


def test_edge_distribution_k1_matches_direct_enumeration():
    D = edge_distribution([], N, 1)
    direct = {}
    for x in range(1, 14):  # each value has 4/52 probability
        d = x + 3 * (364 - x) / 51 - 28
        direct[round(d, 12)] = direct.get(round(d, 12), 0) + 4 / 52
    got = {round(k, 12): v for k, v in D.as_dict().items()}
    assert got.keys() == direct.keys()
    assert all(got[k] == pytest.approx(direct[k]) for k in direct)


@pytest.mark.parametrize("revealed,k", [([], 2), ([13], 2), ([5, 9], 1), ([13, 2], 3)])
def test_edge_distribution_matches_brute_force(revealed, k):
    """Enumerate every k-subset of the unseen cards and recompute D from scratch."""
    pool = list(STANDARD_DECK)
    for c in revealed:
        pool.remove(c)
    m = N - len(revealed)
    k_eff = min(k, m)
    v = fair_value(revealed, N)
    ds = []
    for idx in combinations(range(len(pool)), k_eff):
        known = [pool[i] for i in idx]
        ds.append(fair_value([*revealed, *known], N) - v)  # V with the known cards revealed
    ds = np.array(ds)
    D = edge_distribution(revealed, N, k)
    assert D.probs.sum() == pytest.approx(1.0)
    assert D.mean == pytest.approx(0.0, abs=1e-9)        # martingale: no edge on average
    assert D.mean == pytest.approx(ds.mean(), abs=1e-9)
    assert D.sd == pytest.approx(ds.std(), abs=1e-9)
    assert np.sort(np.unique(np.round(ds, 9))) == pytest.approx(D.values, abs=1e-9)


def test_edge_is_zero_when_nothing_is_hidden():
    D = edge_distribution([1, 2, 3, 4], N, 2)
    assert D.as_dict() == {0.0: 1.0}
