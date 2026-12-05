"""Counterparty types. They are what make adverse selection measurable.

| Type      | Behavior                                                                  |
|-----------|---------------------------------------------------------------------------|
| noise     | active with probability p; trades vs. a noisy, unbiased private valuation |
| informed  | knows k hidden cards; trades max size only when the quote is mispriced    |
|           | against its posterior by more than `edge`                                 |
| momentum  | active with probability p; chases the last reveal (high card -> buy),     |
|           | ignoring price                                                            |
| elastic   | noise whose trade probability decays with the half-spread: |
| noise     | P(trade | h) = p * exp(-kappa * h), random side, size U{1..s_max}         |

Counterparties receive the privileged GameState (the informed trader needs the hidden cards).
Each returns an Order or None.

The environment computes valuations with its own `_conditional_mean`, not with your
fair_value.py, so a bug in your pricing code can never change how the market behaves.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Literal

import numpy as np

from card_mm.core_types import BUY, SELL, Order, Quote
from card_mm.deck import GameState, remove_cards


def _conditional_mean(state: GameState, known: Sequence[int]) -> float:
    """E[settlement | the settlement cards in `known` are known], from the environment's side.

    known: settlement cards whose values are known (revealed ones, plus any private ones).
    The other N - len(known) settlement cards are drawn from the deck minus `known`
    (or from the full deck, with replacement).
    """
    n_unknown = len(state.hidden) - len(known)
    pool = state.deck if state.config.with_replacement else remove_cards(state.deck, known)
    return float(sum(known) + (n_unknown * pool.mean() if n_unknown else 0.0))


def _size(rng: np.random.Generator, max_size: int) -> int:
    return int(rng.integers(1, max_size + 1))


class Counterparty(ABC):
    name: str = "base"
    cp_id: str = ""  # persistent opaque ID; the engine assigns one if unset

    def order(self, side: int, size: int) -> Order:
        return Order(side, size, self.name, self.cp_id)

    @abstractmethod
    def respond(self, quote: Quote, state: GameState, rng: np.random.Generator) -> Order | None:
        """Decide whether to trade against `quote` this round."""

    def reset(self) -> None:  # noqa: B027  (optional hook)
        """Called by the engine at the start of every game."""


class NoiseTrader(Counterparty):
    """Uninformed but price-sensitive.

    With probability p_trade it is active this round and draws a private valuation
        v = public fair value + N(0, value_sd^2)       (public fair: revealed cards only)
    then buys `size` (uniform in 1..max_size) if v > ask, sells if v < bid, else does nothing.

    Why price-sensitive: if noise traders ignored price, a wider quote would never lose volume
    (so the widest quote always wins in M2) and skewing your prices could never steer inventory
    (so skew can't work in M3). The valuation noise is unbiased, so this flow is still
    uninformed: it pays the spread on average.
    """

    name = "noise"

    def __init__(self, p_trade: float = 0.5, max_size: int = 3, value_sd: float = 4.0) -> None:
        self.p_trade = p_trade
        self.max_size = max_size
        self.value_sd = value_sd

    def valuation(self, state: GameState, rng: np.random.Generator) -> float:
        return _conditional_mean(state, state.revealed) + rng.normal(0.0, self.value_sd)

    def respond(self, quote: Quote, state: GameState, rng: np.random.Generator) -> Order | None:
        if rng.random() >= self.p_trade:
            return None
        v = self.valuation(state, rng)
        if v > quote.ask:
            return self.order(BUY, _size(rng, self.max_size))
        if v < quote.bid:
            return self.order(SELL, _size(rng, self.max_size))
        return None


class InformedTrader(Counterparty):
    """Sees k of the hidden cards. Which k is set by `window`:

    - "last": the last k in reveal order. Its edge is largest early and decays as those cards are
      revealed. (Used by the interview / competition presets.)
    - "next": the next k cards to be revealed (a sliding window). Its edge stays the same size all
      game (while m >= k), and the very next reveal moves the price its way, so next-reveal
      markouts can detect it. This is the informed trader of the strategy game.

    It always trades max_size, and only when its posterior beats the quote by more than `edge`:
    classic toxic flow.
    """

    name = "informed"

    def __init__(
        self,
        k_known: int = 2,
        edge: float = 0.0,
        max_size: int = 3,
        window: Literal["last", "next"] = "last",
    ) -> None:
        if window not in ("last", "next"):
            raise ValueError(f"window must be 'last' or 'next', got {window!r}")
        self.k_known = k_known
        self.edge = edge
        self.max_size = max_size
        self.window = window

    def known_cards(self, state: GameState) -> list[int]:
        """Revealed cards plus the still-hidden cards it can see."""
        n = len(state.hidden)
        n_rev = len(state.revealed)
        if self.window == "next":
            private = state.hidden[n_rev : min(n, n_rev + self.k_known)]
        else:
            private = state.hidden[max(n - self.k_known, n_rev) :]
        return list(state.revealed) + list(private)

    def posterior_mean(self, state: GameState) -> float:
        """E[S | revealed cards + the hidden cards it knows]."""
        return _conditional_mean(state, self.known_cards(state))

    def respond(self, quote: Quote, state: GameState, rng: np.random.Generator) -> Order | None:
        v = self.posterior_mean(state)
        if v > quote.ask + self.edge:
            return self.order(BUY, self.max_size)
        if v < quote.bid - self.edge:
            return self.order(SELL, self.max_size)
        return None


class MomentumTrader(Counterparty):
    """Chases the last reveal, ignoring price.

    With probability p_trade, after a card above the deck mean it buys, after one below it sells
    (size uniform in 1..max_size). Before the first reveal, or on a card exactly at the mean, it
    does nothing. Uninformed (cards are exchangeable, so the last reveal says nothing about the
    rest), but one-directional, so it builds inventory: the risk inventory skew is meant to manage.
    """

    name = "momentum"

    def __init__(self, p_trade: float = 0.7, max_size: int = 2) -> None:
        self.p_trade = p_trade
        self.max_size = max_size

    def respond(self, quote: Quote, state: GameState, rng: np.random.Generator) -> Order | None:
        if not state.revealed or rng.random() >= self.p_trade:
            return None
        last, mean = state.revealed[-1], float(state.deck.mean())
        if last > mean:
            return self.order(BUY, _size(rng, self.max_size))
        if last < mean:
            return self.order(SELL, _size(rng, self.max_size))
        return None


class ElasticNoiseTrader(Counterparty):
    """Uninformed, price-elastic noise.

    Each arrival picks a side at random, then trades with probability
        P(trade | h) = min(1, p * exp(-kappa * h))
    where h is how far that side's price is from the public fair value V_t
    (h = ask - V_t to buy, h = V_t - bid to sell). Size s ~ Uniform{1..s_max}; the engine fills
    min(s, displayed size). This is the exponential fill-intensity model of Avellaneda & Stoikov
    (2008), lambda(delta) = A exp(-k delta), with A -> p and k -> kappa.

    Note the probability is per side: P(buy) = 1/2 * p * exp(-kappa * h_a), which is exactly the
    noise term the pricing model (pricing.py) assumes.
    """

    name = "noise"

    def __init__(self, p: float = 1.0, kappa: float = 0.5, s_max: int = 5) -> None:
        self.p = p
        self.kappa = kappa
        self.s_max = s_max
        self.max_size = s_max

    def respond(self, quote: Quote, state: GameState, rng: np.random.Generator) -> Order | None:
        v_public = _conditional_mean(state, state.revealed)
        side = BUY if rng.random() < 0.5 else SELL
        h = (quote.ask - v_public) if side == BUY else (v_public - quote.bid)
        if rng.random() >= min(1.0, self.p * math.exp(-self.kappa * h)):
            return None
        return self.order(side, _size(rng, self.s_max))
