"""Deck construction, dealing and reveals."""

from collections import Counter

import numpy as np

from card_mm.deck import DeckConfig, build_deck, deal


def test_standard_deck():
    deck = build_deck(DeckConfig())
    assert len(deck) == 52
    assert Counter(deck.tolist()) == {v: 4 for v in range(1, 14)}


def test_ace_high():
    deck = build_deck(DeckConfig(ace_high=True))
    assert deck.min() == 2 and deck.max() == 14


def test_deal_and_reveal_without_replacement():
    cfg = DeckConfig(n_hidden=5)
    state = deal(cfg, np.random.default_rng(0))
    assert len(state.hidden) == 5
    assert state.n_hidden_left == 5
    for i in range(5):
        card = state.reveal_next()
        assert card == state.hidden[i]
        assert len(state.unseen()) == 52 - (i + 1)
    assert state.n_hidden_left == 0
    assert state.settlement() == sum(state.revealed)


def test_hidden_cards_respect_deck_counts():
    cfg = DeckConfig(n_ranks=2, n_suits=2, n_hidden=4)  # deck = [1,1,2,2]
    state = deal(cfg, np.random.default_rng(1))
    assert sorted(state.hidden) == [1, 1, 2, 2]


def test_with_replacement_unseen_is_full_deck():
    cfg = DeckConfig(with_replacement=True, n_hidden=4)
    state = deal(cfg, np.random.default_rng(2))
    state.reveal_next()
    assert len(state.unseen()) == 52
