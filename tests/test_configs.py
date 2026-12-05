"""Presets are well-formed."""

import pytest

from card_mm.configs import GAMES, MIXES, initial_variance, make_mix
from card_mm.counterparties import Counterparty


@pytest.mark.parametrize("name", GAMES)
def test_game_presets_are_sane(name):
    g = GAMES[name]
    assert g.max_spread >= 2 * (g.tick_size or 0)
    assert 0 < g.max_quote_size <= g.position_limit
    assert 1 <= g.deck.n_hidden <= g.deck.n_ranks * g.deck.n_suits


def test_interview_preset_matches_the_classic_format():
    g = GAMES["interview"]
    assert (g.deck.n_hidden, g.max_spread, g.tick_size) == (5, 8.0, 1.0)


@pytest.mark.parametrize("game", GAMES)
@pytest.mark.parametrize("mix", MIXES)
def test_mixes_build(game, mix):
    cps = make_mix(mix, GAMES[game])()
    assert cps and all(isinstance(c, Counterparty) for c in cps)
    assert all(c.max_size <= GAMES[game].max_quote_size for c in cps)


def test_initial_variance_matches_the_formula():
    # 5 cards from 52: 5 * 14 * 47/51
    assert initial_variance(GAMES["interview"]) == pytest.approx(5 * 14 * 47 / 51)

