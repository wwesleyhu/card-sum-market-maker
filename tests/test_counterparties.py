"""Counterparty behavior. Environment code only: no dependency on fair_value.py."""

import numpy as np
import pytest

from card_mm.core_types import BUY, SELL, Quote
from card_mm.counterparties import InformedTrader, MomentumTrader, NoiseTrader, _conditional_mean
from card_mm.deck import DeckConfig, GameState, build_deck

CFG = DeckConfig(n_hidden=5)


def state(hidden, n_revealed=0, cfg=CFG):
    s = GameState(cfg, build_deck(cfg), list(hidden))
    for _ in range(n_revealed):
        s.reveal_next()
    return s


# --------------------------------------------------------------------------- environment mean


def test_conditional_mean_before_any_reveal():
    assert _conditional_mean(state([1, 2, 3, 4, 5]), []) == pytest.approx(35.0)


def test_conditional_mean_after_reveals_matches_formula():
    s = state([13, 13, 1, 2, 3], n_revealed=2)
    # 3 cards left from 50 unseen cards whose total is 364 - 26 = 338
    assert _conditional_mean(s, s.revealed) == pytest.approx(26 + 3 * 338 / 50)


def test_conditional_mean_with_everything_known_is_the_settlement():
    s = state([4, 9, 1, 12, 7])
    assert _conditional_mean(s, s.hidden) == s.settlement()


# --------------------------------------------------------------------------- noise


def test_noise_with_zero_value_noise_never_trades_against_a_quote_around_fair():
    rng = np.random.default_rng(0)
    nt = NoiseTrader(p_trade=1.0, max_size=5, value_sd=0.0)
    assert all(nt.respond(Quote(34, 36, 10), state([1, 2, 3, 4, 5]), rng) is None for _ in range(200))


def test_noise_buys_a_cheap_ask_and_sells_a_rich_bid():
    rng = np.random.default_rng(1)
    nt = NoiseTrader(p_trade=1.0, max_size=5, value_sd=0.0)
    s = state([1, 2, 3, 4, 5])  # public fair 35
    assert nt.respond(Quote(30, 33, 10), s, rng).side == BUY
    assert nt.respond(Quote(37, 40, 10), s, rng).side == SELL


def test_noise_is_unbiased_and_respects_size_and_activity():
    rng = np.random.default_rng(2)
    nt = NoiseTrader(p_trade=0.6, max_size=5, value_sd=4.0)
    s = state([1, 2, 3, 4, 5])
    orders = [nt.respond(Quote(34, 36, 10), s, rng) for _ in range(20_000)]
    traded = [o for o in orders if o is not None]
    buys = sum(o.side == BUY for o in traded)
    assert abs(buys / len(traded) - 0.5) < 0.02          # symmetric around fair
    assert 0.45 < len(traded) / len(orders) < 0.55       # 0.6 x P(|N(0,4)| > 1) ~ 0.48
    assert {o.size for o in traded} == {1, 2, 3, 4, 5}


# --------------------------------------------------------------------------- informed


def test_informed_knows_the_last_k_cards():
    it = InformedTrader(k_known=2)
    s = state([1, 2, 3, 12, 13])
    assert it.known_cards(s) == [12, 13]
    s.reveal_next()
    s.reveal_next()
    s.reveal_next()
    assert it.known_cards(s) == [1, 2, 3, 12, 13]
    s.reveal_next()  # 12 is now public; it still privately knows 13
    assert it.known_cards(s) == [1, 2, 3, 12, 13]


def test_informed_trades_only_beyond_edge():
    rng = np.random.default_rng(3)
    s = state([13, 13, 13, 13, 12])
    it = InformedTrader(k_known=5, edge=1.0, max_size=7)   # knows everything: value 64
    assert it.respond(Quote(60, 62, 10), s, rng) == it.respond(Quote(60, 62, 10), s, rng)
    order = it.respond(Quote(60, 62, 10), s, rng)
    assert order.side == BUY and order.size == 7
    assert it.respond(Quote(61, 63, 10), s, rng) is None   # 64 - 63 = 1, not beyond edge
    assert it.respond(Quote(66, 68, 10), s, rng).side == SELL


def test_informed_with_k_zero_has_no_edge_over_public_fair():
    it = InformedTrader(k_known=0)
    s = state([13, 13, 1, 2, 3], n_revealed=2)
    assert it.posterior_mean(s) == pytest.approx(_conditional_mean(s, s.revealed))


# --------------------------------------------------------------------------- momentum


def test_momentum_waits_for_a_reveal_and_chases_it():
    rng = np.random.default_rng(4)
    mt = MomentumTrader(p_trade=1.0, max_size=3)
    q = Quote(30, 38, 10)
    assert mt.respond(q, state([12, 1, 1, 1, 1]), rng) is None
    assert mt.respond(q, state([12, 1, 1, 1, 1], 1), rng).side == BUY
    assert mt.respond(q, state([2, 1, 1, 1, 1], 1), rng).side == SELL
    assert mt.respond(q, state([7, 1, 1, 1, 1], 1), rng) is None   # exactly the mean
