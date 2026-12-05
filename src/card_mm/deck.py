"""Deck, deal, reveal and the remaining-card distribution.

The contract settles at the sum of N hidden cards. One hidden card is revealed per round,
in a fixed order chosen at the deal.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class DeckConfig:
    n_ranks: int = 13              # card values 1..13
    n_suits: int = 4               # 52-card deck by default
    ace_high: bool = False         # if True the ace is worth n_ranks + 1 (14) instead of 1
    with_replacement: bool = False
    n_hidden: int = 5              # N: number of cards the contract settles on

    def __post_init__(self) -> None:
        if self.n_ranks < 1 or self.n_suits < 1:
            raise ValueError("n_ranks and n_suits must be positive")
        if self.n_hidden < 1:
            raise ValueError("n_hidden must be at least 1")
        if not self.with_replacement and self.n_hidden > self.n_ranks * self.n_suits:
            raise ValueError("cannot deal more hidden cards than the deck holds without replacement")


def build_deck(config: DeckConfig) -> np.ndarray:
    """Return the full deck as an int array of card values, length n_ranks * n_suits, sorted.

    With ace_high=True, rank 1 becomes n_ranks + 1 (values 2..14 for a standard deck).
    """
    ranks = np.arange(1, config.n_ranks + 1)
    if config.ace_high:
        ranks = np.where(ranks == 1, config.n_ranks + 1, ranks)
    return np.sort(np.repeat(ranks, config.n_suits))


def remove_cards(values: np.ndarray, cards: Iterable[int]) -> np.ndarray:
    """Multiset difference: remove one copy of each card in `cards` from `values`.

    Raises ValueError if a card is not present (it would mean an impossible game state).
    """
    remaining = list(np.asarray(values).tolist())
    for c in cards:
        try:
            remaining.remove(int(c))
        except ValueError:
            raise ValueError(f"card {c} is not in the remaining deck") from None
    return np.array(remaining, dtype=int)


@dataclass
class GameState:
    """The full (privileged) state of one game. The MM only sees a MarketView."""

    config: DeckConfig
    deck: np.ndarray                 # full deck values
    hidden: list[int]                # the N settlement cards, in reveal order
    revealed: list[int] = field(default_factory=list)

    @property
    def n_hidden_left(self) -> int:
        return len(self.hidden) - len(self.revealed)

    def unseen(self) -> np.ndarray:
        """Card values the MM has not seen: the deck minus the revealed cards (as a multiset).

        Without replacement this includes the still-hidden settlement cards. With replacement,
        every draw comes from the full deck, so this is just the full deck.
        """
        if self.config.with_replacement:
            return self.deck.copy()
        return remove_cards(self.deck, self.revealed)

    def reveal_next(self) -> int:
        """Reveal the next hidden card, append it to `revealed` and return its value."""
        if self.n_hidden_left == 0:
            raise RuntimeError("all hidden cards are already revealed")
        card = int(self.hidden[len(self.revealed)])
        self.revealed.append(card)
        return card

    def settlement(self) -> int:
        """True settlement value: the sum of all N hidden cards."""
        return int(sum(self.hidden))


def deal(config: DeckConfig, rng: np.random.Generator) -> GameState:
    """Build a deck and draw N hidden cards (with or without replacement)."""
    deck = build_deck(config)
    if config.with_replacement:
        hidden = rng.choice(deck, size=config.n_hidden, replace=True)
    else:
        hidden = rng.permutation(deck)[: config.n_hidden]
    return GameState(config=config, deck=deck, hidden=[int(c) for c in hidden])
