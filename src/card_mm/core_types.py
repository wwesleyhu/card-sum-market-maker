"""Shared data types passed between the engine, the market maker and counterparties."""

from __future__ import annotations

from dataclasses import dataclass

BUY = +1   # counterparty buys from the MM (lifts the ask) -> MM position decreases
SELL = -1  # counterparty sells to the MM (hits the bid)   -> MM position increases


@dataclass(frozen=True)
class Quote:
    """A two-sided quote from the market maker.

    `size` is the legacy one-size-for-both-sides field. Per-side sizes (`bid_size`, `ask_size`)
    default to `size`; either may be 0 to pull that side.
    """

    bid: float
    ask: float
    size: int = 0
    bid_size: int | None = None
    ask_size: int | None = None

    def __post_init__(self) -> None:
        if self.bid_size is None:
            object.__setattr__(self, "bid_size", self.size)
        if self.ask_size is None:
            object.__setattr__(self, "ask_size", self.size)
        object.__setattr__(self, "size", max(self.bid_size, self.ask_size))

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def width(self) -> float:
        return self.ask - self.bid


@dataclass(frozen=True)
class Order:
    """A counterparty's aggressive order against the MM's quote."""

    side: int  # BUY or SELL, from the counterparty's point of view
    size: int
    trader: str  # counterparty type, e.g. "noise", "informed", "momentum"
    cp_id: str = ""  # persistent, opaque counterparty ID


@dataclass(frozen=True)
class Fill:
    """An executed trade, recorded from the MM's point of view.

    `trader` (the counterparty type) is kept in the engine's log for analysis only. The copy the
    engine hands to the market maker has it masked: the bot sees only `cp_id`.
    """

    round_idx: int
    trader: str
    mm_qty: int          # signed change in MM position (+ = MM bought)
    price: float
    fair_at_fill: float  # public fair value V_t when the trade happened (for markouts)
    cp_id: str = ""


@dataclass(frozen=True)
class MarketView:
    """Everything the market maker is allowed to see when it quotes.

    Hidden card values are NOT in here; only the engine and the informed
    counterparty see those.
    """

    round_idx: int
    n_rounds: int
    revealed: tuple[int, ...]
    unseen: tuple[int, ...]  # deck values not yet revealed (includes the hidden cards)
    n_hidden_left: int       # m = number of settlement cards still hidden
    position: int
    cash: float
    last_reveal: int | None
    requester: str | None = None  # RFQ protocol: ID of the counterparty asking for a quote
