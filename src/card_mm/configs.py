"""Named presets: game rules and counterparty mixes, plus the strategy game.

Every experiment and test refers to these by name, so the numbers in the README always trace back
to one place.

Scale check for the default deck (52 cards, values 1..13, mean 7, population variance 14):
    N = 5  hidden: fair = 35, sigma = sqrt(5 * 14 * 47/51) ~ 8.0
    N = 10 hidden: fair = 70, sigma = sqrt(10 * 14 * 42/51) ~ 10.7
"""

from __future__ import annotations

from collections.abc import Callable

from card_mm.counterparties import (
    Counterparty,
    ElasticNoiseTrader,
    InformedTrader,
    MomentumTrader,
    NoiseTrader,
)
from card_mm.deck import DeckConfig
from card_mm.engine import GameConfig
from card_mm.market_maker import StrategyConfig

# --------------------------------------------------------------------------- games
#
# interview        The classic "make me a market on the sum of 5 cards" format: integer prices,
#                  spread at most 8 wide (about +/- half a sigma at the start), up to 10 lots a side.
# interview_tight  Same, but the interviewer caps the width at 4, so you must take real risk
#                  and manage inventory instead of hiding behind a wide quote.
# competition      A longer trading-competition style game: 10 reveals, more size, a larger
#                  position limit and a tighter width relative to sigma.

GAMES: dict[str, GameConfig] = {
    "interview": GameConfig(
        deck=DeckConfig(n_hidden=5),
        max_spread=8.0,
        position_limit=50,
        max_quote_size=10,
        tick_size=1.0,
    ),
    "interview_tight": GameConfig(
        deck=DeckConfig(n_hidden=5),
        max_spread=4.0,
        position_limit=50,
        max_quote_size=10,
        tick_size=1.0,
    ),
    "competition": GameConfig(
        deck=DeckConfig(n_hidden=10),
        max_spread=6.0,
        position_limit=100,
        max_quote_size=20,
        tick_size=1.0,
    ),
}

# --------------------------------------------------------------------------- counterparties
#
# Factories (not lists) so every run gets fresh counterparty objects.
# Sizes scale with the game's max_quote_size so the same mix works in every game.

MixFactory = Callable[[GameConfig], list[Counterparty]]


def _noise(g: GameConfig) -> NoiseTrader:
    # value_sd = half the max width: a full-width quote still trades with ~1/3 of active noise
    return NoiseTrader(p_trade=0.6, max_size=max(1, g.max_quote_size // 2),
                       value_sd=g.max_spread / 2)


def _informed(g: GameConfig, k: int = 2, edge: float = 1.0) -> InformedTrader:
    return InformedTrader(k_known=k, edge=edge, max_size=g.max_quote_size)


def _momentum(g: GameConfig) -> MomentumTrader:
    return MomentumTrader(p_trade=0.7, max_size=max(1, g.max_quote_size // 2))


MIXES: dict[str, MixFactory] = {
    # Pure uninformed flow: any sensible quoter should make money.
    "noise": lambda g: [_noise(g) for _ in range(3)],
    # Momentum pushes inventory one way after big reveals: where inventory skew pays.
    "noise_momentum": lambda g: [_noise(g), _noise(g), _momentum(g)],
    # Realistic mix: mostly uninformed, one trader who sees 2 hidden cards.
    "mixed": lambda g: [_noise(g), _noise(g), _informed(g, k=2, edge=1.0), _momentum(g)],
    # Hostile flow: two well-informed traders and little noise to pay for them.
    "toxic": lambda g: [_noise(g), _informed(g, k=3, edge=0.5), _informed(g, k=3, edge=0.5)],
}

# --------------------------------------------------------------------------- helpers


def initial_variance(g: GameConfig) -> float:
    """Var[S] before any reveal (closed form, so presets don't depend on your fair_value.py)."""
    d = g.deck
    card_var = (d.n_ranks**2 - 1) / 12      # population variance of n_ranks consecutive values
    n_deck, m = d.n_ranks * d.n_suits, d.n_hidden
    fpc = 1.0 if d.with_replacement else (n_deck - m) / (n_deck - 1)
    return m * card_var * fpc


def make_mix(name: str, game: GameConfig) -> Callable[[], list[Counterparty]]:
    """Zero-argument factory for engine.run_many / engine.simulate."""
    factory = MIXES[name]
    return lambda: factory(game)


# --------------------------------------------------------------------------- strategy v1
#
# The game of docs/strategy.md: N = 4 cards, width <= W = 8, |q| <= Q = 10,
# up to z_max = 5 lots a side, continuous prices, RFQ or public quoting.
#
# Population (rows 2-6 of the ablation): 6 elastic noise traders, 2 informed traders who see the
# next card (k = 1), 1 momentum trader. True informed share of arrivals: 2/9 = 0.22.


def tdd_game(cfg: StrategyConfig, protocol: str = "rfq") -> GameConfig:
    return GameConfig(
        deck=DeckConfig(n_hidden=cfg.N),
        max_spread=cfg.W,
        position_limit=cfg.Q,
        max_quote_size=cfg.z_max,
        tick_size=None,
        protocol=protocol,
    )


def tdd_mix(
    cfg: StrategyConfig,
    n_noise: int = 6,
    n_informed: int = 2,
    n_momentum: int = 1,
    k_true: int = 1,
) -> list[Counterparty]:
    """Fresh counterparties for the strategy game. Informed traders take the full displayed size."""
    return (
        [ElasticNoiseTrader(p=cfg.p, kappa=cfg.kappa, s_max=cfg.s_max) for _ in range(n_noise)]
        + [InformedTrader(k_known=k_true, edge=0.0, max_size=cfg.z_max, window="next")
           for _ in range(n_informed)]
        + [MomentumTrader(p_trade=0.5, max_size=3) for _ in range(n_momentum)]
    )
