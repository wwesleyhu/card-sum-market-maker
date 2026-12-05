"""Game loop, quote validation, fills, settlement and Monte Carlo.

One game (N = config.deck.n_hidden rounds):

    state = deal(...)                                   # N hidden cards
    for round r in 0..N-1:
        fair  = E[S | revealed]                         # logged for markouts
        quote = validate_quote(mm.quote(view))          # width <= max_spread, size <= max_quote_size,
                                                        # prices snapped to the tick grid
        for each counterparty, in a random order:
            order = cp.respond(quote, state, rng)
            fill against the *displayed* size left on that side, clipped to the position limit
        reveal one card -> mm.on_reveal(...)
    PnL = cash + position * settlement

Rules that mirror interview / competition market-making games:
- One two-sided quote per round. The size you show is shared by every counterparty on that side
  (first come, first served), like displayed size on an exchange.
- The quote must be two-sided and no wider than max_spread; size must be an integer in
  [0, max_quote_size] (0 = pulled quote, nobody can trade).
- Fills that would push |position| past position_limit are clipped (an exchange's risk check).
- Prices are snapped to the tick grid (integers by default: "31 at 39").

Quote protocols (GameConfig.protocol):
- "round"  (default) one quote per round, shared displayed size, as above.
- "public" one standing quote that anyone can hit, but the MM re-quotes before every arrival, so
           no two trades ever fill against the same stale quote. The MM is not told who is next.
- "rfq"    a counterparty arrives, the MM is told its ID (MarketView.requester) and quotes for it.
In "public" and "rfq" each arrival trades against a fresh quote and its own displayed size.

Counterparties carry persistent, opaque IDs (cp0, cp1, ... in a seeded random order). The MM is
handed fills with the counterparty *type* masked, so it can only learn from IDs and markouts.

Reproducibility: each game gets two RNG streams spawned from (seed, game index). The deal stream
only depends on (seed, game), so every strategy run with the same seed sees *the same cards*:
comparisons between strategies use common random numbers, which cuts the variance of the
difference a lot.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd

from card_mm.core_types import BUY, SELL, Fill, MarketView, Order, Quote
from card_mm.counterparties import Counterparty
from card_mm.deck import DeckConfig, GameState, deal
from card_mm.fair_value import expected_sum
from card_mm.market_maker import MarketMaker


class InvalidQuote(ValueError):
    """The market maker submitted a quote that breaks the game rules."""


@dataclass(frozen=True)
class GameConfig:
    """Rules of one game. Defaults are the 'interview' preset (see card_mm.configs)."""

    deck: DeckConfig = field(default_factory=DeckConfig)
    max_spread: float = 8.0      # widest allowed ask - bid
    position_limit: int = 50     # |position| can never exceed this
    max_quote_size: int = 10     # most contracts you can show per side
    tick_size: float | None = 1.0  # price grid; None = continuous prices
    protocol: Literal["round", "public", "rfq"] = "round"


@dataclass
class GameLog:
    quotes: list[Quote] = field(default_factory=list)      # the validated quote, per round
    fills: list[Fill] = field(default_factory=list)
    reveals: list[int] = field(default_factory=list)
    fair_path: list[float] = field(default_factory=list)   # MM fair at each round, then the settlement
    positions: list[int] = field(default_factory=list)     # position after each round's trading
    settlement: int = 0
    position: int = 0
    cash: float = 0.0

    @property
    def pnl(self) -> float:
        return self.cash + self.position * self.settlement


# --------------------------------------------------------------------------- rules


def _snap(price: float, tick: float) -> float:
    return round(price / tick) * tick


def validate_quote(quote: Quote, config: GameConfig) -> Quote:
    """Check a quote against the rules and snap it to the tick grid.

    Raises InvalidQuote on a crossed/locked or too-wide quote, or a bad size. After snapping each
    side to the nearest tick, the width is clamped back to max_spread if rounding pushed it over.
    """
    bid, ask = quote.bid, quote.ask
    if not (math.isfinite(bid) and math.isfinite(ask)):
        raise InvalidQuote(f"non-finite price in {quote}")
    if bid >= ask:
        raise InvalidQuote(f"crossed or locked quote {bid} @ {ask}")
    if ask - bid > config.max_spread + 1e-9:
        raise InvalidQuote(f"width {ask - bid:g} exceeds max_spread {config.max_spread:g}")
    for size in (quote.bid_size, quote.ask_size):
        if int(size) != size or not 0 <= size <= config.max_quote_size:
            raise InvalidQuote(f"size {size} must be an integer in [0, {config.max_quote_size}]")

    tick = config.tick_size
    if tick:
        bid, ask = _snap(bid, tick), _snap(ask, tick)
        if ask <= bid:
            ask = bid + tick
        if ask - bid > config.max_spread + 1e-9:
            ask = bid + config.max_spread
    return Quote(float(bid), float(ask), bid_size=int(quote.bid_size), ask_size=int(quote.ask_size))


def make_view(
    state: GameState, position: int, cash: float, round_idx: int, requester: str | None = None
) -> MarketView:
    """Build the MM's restricted view of the game (no hidden cards)."""
    return MarketView(
        round_idx=round_idx,
        n_rounds=state.config.n_hidden,
        revealed=tuple(int(c) for c in state.revealed),
        unseen=tuple(int(c) for c in state.unseen()),
        n_hidden_left=state.n_hidden_left,
        position=position,
        cash=cash,
        last_reveal=int(state.revealed[-1]) if state.revealed else None,
        requester=requester,
    )


def apply_fill(
    log: GameLog,
    quote: Quote,
    order: Order,
    round_idx: int,
    fair: float,
    position_limit: int,
    remaining: dict[int, int] | None = None,
) -> Fill | None:
    """Fill `order` against `quote`.

    Counterparty BUY  -> MM sells at the ask (position -= qty, cash += ask * qty).
    Counterparty SELL -> MM buys at the bid  (position += qty, cash -= bid * qty).

    qty is clipped to the order size, the displayed size left on that side (`remaining`, shared by
    every counterparty that trades against this quote; defaults to the quote's size on that side)
    and the position limit.
    Updates the log and `remaining` in place. Returns None if nothing traded.
    """
    if order.side == BUY:
        price, direction = quote.ask, -1
        room = position_limit + log.position   # how much further short the MM may go
    elif order.side == SELL:
        price, direction = quote.bid, +1
        room = position_limit - log.position   # how much further long the MM may go
    else:
        raise ValueError(f"order side must be BUY (+1) or SELL (-1), got {order.side}")

    if remaining is None:
        available = quote.ask_size if order.side == BUY else quote.bid_size
    else:
        available = remaining[order.side]
    qty = min(int(order.size), available, room)
    if qty <= 0:
        return None
    if remaining is not None:
        remaining[order.side] -= qty

    mm_qty = direction * qty
    log.position += mm_qty
    log.cash -= mm_qty * price
    fill = Fill(round_idx=round_idx, trader=order.trader, mm_qty=mm_qty, price=price,
                fair_at_fill=fair, cp_id=order.cp_id)
    log.fills.append(fill)
    return fill


# --------------------------------------------------------------------------- one game


def _fill_for_mm(fill: Fill) -> Fill:
    """The MM sees who traded (ID) but never what they are (type)."""
    return replace(fill, trader="")


def _round_single_quote(config, mm, counterparties, state, log, r, fair, view, rng) -> None:
    """protocol="round": one quote, displayed size shared by everyone this round."""
    quote = validate_quote(mm.quote(view), config)
    log.quotes.append(quote)
    remaining = {BUY: quote.ask_size, SELL: quote.bid_size}
    for i in rng.permutation(len(counterparties)):
        if remaining[BUY] == 0 and remaining[SELL] == 0:
            break
        order = counterparties[i].respond(quote, state, rng)
        if order is None:
            continue
        fill = apply_fill(log, quote, order, r, fair, config.position_limit, remaining)
        if fill is not None:
            mm.on_fill(_fill_for_mm(fill))


def _round_requote(config, mm, counterparties, state, log, r, fair, rng) -> None:
    """protocol="public" / "rfq": a fresh quote for every arrival, so no stale quote is ever hit."""
    rfq = config.protocol == "rfq"
    for i in rng.permutation(len(counterparties)):
        cp = counterparties[i]
        view = make_view(state, log.position, log.cash, r, requester=cp.cp_id if rfq else None)
        quote = validate_quote(mm.quote(view), config)
        log.quotes.append(quote)
        order = cp.respond(quote, state, rng)
        if order is None:
            continue
        fill = apply_fill(log, quote, order, r, fair, config.position_limit)
        if fill is not None:
            mm.on_fill(_fill_for_mm(fill))



def run_game(
    config: GameConfig,
    mm: MarketMaker,
    counterparties: Sequence[Counterparty],
    rng: np.random.Generator,
    deal_rng: np.random.Generator | None = None,
) -> GameLog:
    """Play one full game and return its log.

    `rng` drives the counterparties and their arrival order; `deal_rng` (default: `rng`) deals the
    cards. Pass a separate deal_rng to give different strategies identical deals.
    """
    mm.reset()
    for i, cp in enumerate(counterparties):
        if not getattr(cp, "cp_id", ""):
            cp.cp_id = f"cp{i}"
        reset = getattr(cp, "reset", None)
        if callable(reset):
            reset()

    state = deal(config.deck, deal_rng if deal_rng is not None else rng)
    log = GameLog()

    for r in range(config.deck.n_hidden):
        view = make_view(state, log.position, log.cash, r)
        fair = float(expected_sum(view.revealed, view.unseen, view.n_hidden_left))
        log.fair_path.append(fair)

        if config.protocol == "round":
            _round_single_quote(config, mm, counterparties, state, log, r, fair, view, rng)
        elif config.protocol in ("public", "rfq"):
            _round_requote(config, mm, counterparties, state, log, r, fair, rng)
        else:
            raise ValueError(f"unknown protocol {config.protocol!r}")

        log.positions.append(log.position)
        card = int(state.reveal_next())
        log.reveals.append(card)
        mm.on_reveal(card, make_view(state, log.position, log.cash, r + 1))

    log.settlement = int(state.settlement())
    log.fair_path.append(float(log.settlement))
    return log


# --------------------------------------------------------------------------- Monte Carlo


def simulate(
    config: GameConfig,
    make_mm: Callable[[], MarketMaker],
    make_counterparties: Callable[[], Sequence[Counterparty]],
    n_games: int = 10_000,
    seed: int = 0,
) -> list[GameLog]:
    """Play n_games and return every log.

    The MM and counterparties are built once per run; mm.reset() is called at the start of each
    game, so anything reset() does not clear (e.g. a toxicity posterior) carries across games.
    """
    mm = make_mm()
    cps = list(make_counterparties())
    id_order = np.random.default_rng([seed, 7]).permutation(len(cps))
    for cp, j in zip(cps, id_order, strict=True):
        cp.cp_id = f"cp{j}"
    logs = []
    for game_seq in np.random.SeedSequence(seed).spawn(n_games):
        deal_seq, flow_seq = game_seq.spawn(2)
        logs.append(
            run_game(config, mm, cps, np.random.default_rng(flow_seq), np.random.default_rng(deal_seq))
        )
    return logs


def game_record(log: GameLog) -> dict[str, float]:
    """One row of summary stats for a game.

    PnL decomposition per fill (q = signed MM qty, p = price, f = MM fair at fill, S = settlement):
        q * (S - p) = q * (f - p)  +  q * (S - f)
            total   = spread capture + adverse selection
    """
    s = log.settlement
    rec: dict[str, float] = {
        "settlement": s,
        "pnl": log.pnl,
        "final_position": log.position,
        "max_abs_position": max((abs(p) for p in log.positions), default=0),
        "n_fills": len(log.fills),
        "volume": sum(abs(f.mm_qty) for f in log.fills),
        "spread_capture": sum(f.mm_qty * (f.fair_at_fill - f.price) for f in log.fills),
        "adverse_selection": sum(f.mm_qty * (s - f.fair_at_fill) for f in log.fills),
        "avg_width": float(np.mean([q.width for q in log.quotes])) if log.quotes else 0.0,
    }
    # Same split per counterparty type: pnl_<type> = sc_<type> + as_<type>
    for f in log.fills:
        t = f.trader
        rec[f"pnl_{t}"] = rec.get(f"pnl_{t}", 0.0) + f.mm_qty * (s - f.price)
        rec[f"sc_{t}"] = rec.get(f"sc_{t}", 0.0) + f.mm_qty * (f.fair_at_fill - f.price)
        rec[f"as_{t}"] = rec.get(f"as_{t}", 0.0) + f.mm_qty * (s - f.fair_at_fill)
        rec[f"volume_{t}"] = rec.get(f"volume_{t}", 0) + abs(f.mm_qty)
    return rec


PER_TYPE_PREFIXES = ("pnl_", "sc_", "as_", "volume_")


def to_frame(logs: Sequence[GameLog]) -> pd.DataFrame:
    df = pd.DataFrame([game_record(log) for log in logs])
    per_type = [c for c in df.columns if c.startswith(PER_TYPE_PREFIXES)]
    df[per_type] = df[per_type].fillna(0.0)
    df.index.name = "game"
    return df


def run_many(
    config: GameConfig,
    make_mm: Callable[[], MarketMaker],
    make_counterparties: Callable[[], Sequence[Counterparty]],
    n_games: int = 10_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Monte Carlo over n_games. One row per game (see game_record for the columns)."""
    return to_frame(simulate(config, make_mm, make_counterparties, n_games, seed))
