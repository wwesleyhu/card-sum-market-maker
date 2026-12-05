"""The market maker interface and the v1 strategy of docs/strategy.md.

CardMarketMaker quotes around the exact public fair value, shifts the center for order flow
(Glosten-Milgrom) and inventory (Avellaneda-Stoikov), sets each side's half-spread from the
informed-edge distribution, sizes and pulls quotes by expected informed loss, and scores every
counterparty ID for toxicity from next-reveal markouts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from card_mm import pricing
from card_mm.core_types import Fill, MarketView, Quote
from card_mm.fair_value import EdgeDist, edge_distribution, fair_value, fair_var
from card_mm.toxicity import ToxicityModel, calibrate


class MarketMaker(ABC):
    name: str = "base"

    @abstractmethod
    def quote(self, view: MarketView) -> Quote:
        """Return the bid/ask/size for this round."""

    def on_fill(self, fill: Fill) -> None:  # noqa: B027  (optional hook)
        """Called after each fill."""

    def on_reveal(self, card: int, view: MarketView) -> None:  # noqa: B027  (optional hook)
        """Called after each reveal: use it to compute markouts for toxicity updates."""

    def reset(self) -> None:  # noqa: B027  (optional hook)
        """Called at the start of each game."""


# =========================================================================== strategy v1


@dataclass(frozen=True)
class StrategyConfig:
    """Strategy parameters. `protocol` is not here: it is a game rule (GameConfig.protocol):
    the bot only needs to know whether a quote request names a counterparty (view.requester)."""

    N: int = 4
    W: float = 8.0
    Q: int = 10
    z_max: int = 5
    gamma: float = 0.0
    kappa: float = 0.5
    p: float = 1.0
    k_model: int = 1
    alpha0: float = 0.1
    toxicity: Literal["beta", "sprt"] = "beta"
    s_max: int = 5                 # noise size model s ~ U{1..s_max}, used by the size rule
    fixed_h: float | None = None   # half-spread when use_width is off; None -> 1/kappa (alpha=0 optimum)
    fixed_size: int = 1            # size when use_size is off (ablation row 0: z = 1)
    # ablation switches
    use_skew: bool = True
    use_flow: bool = True
    use_width: bool = True
    use_size: bool = True
    use_scoring: bool = True

    @property
    def base_h(self) -> float:
        if self.fixed_h is not None:
            return self.fixed_h
        return min(1.0 / self.kappa, self.W / 2) if self.kappa > 0 else self.W / 2


@lru_cache(maxsize=262_144)
def _price_side(cfg: StrategyConfig, D: EdgeDist, alpha: float, side: str) -> tuple[float, int]:
    """(half-spread, size before the position limit) for one side. Pure, so it is cached;
    alpha arrives rounded to 1e-4, so constant-alpha configurations hit the cache every time."""
    h = pricing.half_spread(alpha, D, cfg.p, cfg.kappa, side, cfg.W) if cfg.use_width else cfg.base_h
    if not cfg.use_size:
        return h, cfg.fixed_size
    if pricing.side_profit(alpha, D, cfg.p, cfg.kappa, side, h) < 0:   # pull rule
        return h, 0
    L = pricing.loss(h, D, side)
    return h, pricing.size(alpha, h, L, pricing.uniform_sizes(cfg.s_max), cfg.z_max)


class CardMarketMaker(MarketMaker):
    """The v1 quote loop.

    Sees only its MarketView, its own fills (counterparty ID, never type) and reveals.
    It must not import card_mm.counterparties (checked by a test).
    """

    name = "tdd_v1"

    def __init__(self, cfg: StrategyConfig = StrategyConfig()) -> None:
        self.cfg = cfg
        self.toxicity = ToxicityModel(
            calibration=calibrate(cfg.N, cfg.k_model, cfg.W), kind=cfg.toxicity, alpha0=cfg.alpha0
        )
        self.reset()

    def reset(self) -> None:
        """Per-game state only. Toxicity scores persist: counterparty IDs are persistent."""
        self.delta_flow = 0.0
        self._ctx: tuple[float, EdgeDist, float, float] | None = None

    def _alpha(self, requester: str | None) -> float:
        if not self.cfg.use_scoring:
            return self.cfg.alpha0
        if requester is not None:
            return self.toxicity.alpha(requester)       # RFQ: this counterparty's score
        return self.toxicity.mean_alpha()               # public: expected arrival mix

    def quote(self, view: MarketView) -> Quote:
        cfg, q = self.cfg, view.position
        V = fair_value(view.revealed, cfg.N)                                    # Step 1
        center = V + (self.delta_flow if cfg.use_flow else 0.0)                 # Step 2
        if cfg.use_skew:
            center -= cfg.gamma * q * fair_var(view.revealed, cfg.N)            # Step 3
        alpha = round(self._alpha(view.requester), 4)                           # Step 4
        D = edge_distribution(view.revealed, cfg.N, cfg.k_model)
        h_a, z_a = _price_side(cfg, D, alpha, "ask")                            # Steps 5-6
        h_b, z_b = _price_side(cfg, D, alpha, "bid")
        z_a = max(0, min(z_a, cfg.Q + q))                                       # position limit
        z_b = max(0, min(z_b, cfg.Q - q))
        if h_a + h_b <= 0:                                                      # never lock the market
            h_a = h_b = 1e-6
        self._ctx = (alpha, D, h_a, h_b)
        return Quote(center - h_b, center + h_a, bid_size=z_b, ask_size=z_a)

    def on_fill(self, fill: Fill) -> None:                                      # Step 7
        self.toxicity.record(fill)
        if not self.cfg.use_flow or self._ctx is None:
            return
        alpha, D, h_a, h_b = self._ctx
        cfg = self.cfg
        if fill.mm_qty < 0:   # the counterparty bought at our ask
            self.delta_flow += pricing.gm_shift(alpha, D, cfg.p, cfg.kappa, "ask", h_a)
        else:                 # the counterparty sold at our bid
            self.delta_flow -= pricing.gm_shift(alpha, D, cfg.p, cfg.kappa, "bid", h_b)

    def on_reveal(self, card: int, view: MarketView) -> None:                   # Step 8
        self.delta_flow = 0.0
        self.toxicity.on_reveal(fair_value(view.revealed, self.cfg.N))
