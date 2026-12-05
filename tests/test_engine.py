"""Engine rules and accounting.

These use scripted test doubles for the market maker and counterparties, so they test the
rules independently of any strategy.
"""

import numpy as np
import pytest

from card_mm.core_types import BUY, SELL, Order, Quote
from card_mm.counterparties import Counterparty
from card_mm.deck import DeckConfig
from card_mm.engine import (
    GameConfig,
    GameLog,
    InvalidQuote,
    apply_fill,
    run_game,
    run_many,
    validate_quote,
)
from card_mm.market_maker import MarketMaker

INTERVIEW = GameConfig()  # 5 cards, width <= 8, size <= 10, limit 50, integer ticks


# --------------------------------------------------------------------------- test doubles


class FixedQuoter(MarketMaker):
    """Quotes the same market every round and counts hook calls."""

    name = "fixed"

    def __init__(self, bid=31.0, ask=39.0, size=10):
        self.q = Quote(bid, ask, size)
        self.n_reset = self.n_fill = self.n_reveal = 0

    def quote(self, view):
        return self.q

    def reset(self):
        self.n_reset += 1

    def on_fill(self, fill):
        self.n_fill += 1

    def on_reveal(self, card, view):
        self.n_reveal += 1


class FairQuoter(MarketMaker):
    """Centers an 8-wide quote on the engine's notion of fair (sum revealed + m * mean unseen)."""

    name = "fair"

    def quote(self, view):
        fv = sum(view.revealed) + view.n_hidden_left * np.mean(view.unseen)
        return Quote(fv - 4, fv + 4, 10)


class Scripted(Counterparty):
    """Sends the same order every round."""

    def __init__(self, side, size, name="noise"):
        self.side, self.size, self.name = side, size, name

    def respond(self, quote, state, rng):
        return Order(self.side, self.size, self.name)


class RandomNoise(Counterparty):
    name = "noise"

    def respond(self, quote, state, rng):
        if rng.random() < 0.6:
            return Order(BUY if rng.random() < 0.5 else SELL, int(rng.integers(1, 6)), self.name)
        return None


# --------------------------------------------------------------------------- fills


def test_counterparty_buy_lifts_ask():
    log = GameLog()
    fill = apply_fill(log, Quote(31, 39, 10), Order(BUY, 2, "noise"), 0, 35.0, position_limit=50)
    assert fill.mm_qty == -2 and fill.price == 39
    assert log.position == -2 and log.cash == pytest.approx(78)


def test_counterparty_sell_hits_bid():
    log = GameLog()
    fill = apply_fill(log, Quote(31, 39, 10), Order(SELL, 3, "noise"), 0, 35.0, position_limit=50)
    assert fill.mm_qty == 3 and fill.price == 31
    assert log.position == 3 and log.cash == pytest.approx(-93)


def test_order_clipped_to_quote_size():
    log = GameLog()
    fill = apply_fill(log, Quote(31, 39, 4), Order(SELL, 9, "noise"), 0, 35.0, position_limit=50)
    assert fill.mm_qty == 4


@pytest.mark.parametrize("start,side,expected", [(48, SELL, 2), (-48, BUY, -2), (50, SELL, 0)])
def test_position_limit_clips(start, side, expected):
    log = GameLog(position=start)
    fill = apply_fill(log, Quote(31, 39, 10), Order(side, 10, "noise"), 0, 35.0, position_limit=50)
    if expected == 0:
        assert fill is None and log.position == start
    else:
        assert fill.mm_qty == expected and abs(log.position) == 50


def test_displayed_size_is_shared_within_a_round():
    log = GameLog()
    quote = Quote(31, 39, 10)
    remaining = {BUY: 10, SELL: 10}
    f1 = apply_fill(log, quote, Order(BUY, 7, "a"), 0, 35.0, 50, remaining)
    f2 = apply_fill(log, quote, Order(BUY, 7, "b"), 0, 35.0, 50, remaining)
    f3 = apply_fill(log, quote, Order(BUY, 7, "c"), 0, 35.0, 50, remaining)
    f4 = apply_fill(log, quote, Order(SELL, 7, "d"), 0, 35.0, 50, remaining)
    assert (f1.mm_qty, f2.mm_qty, f3) == (-7, -3, None)
    assert f4.mm_qty == 7  # the bid side has its own 10 lots


def test_bad_side_raises():
    with pytest.raises(ValueError):
        apply_fill(GameLog(), Quote(31, 39, 10), Order(0, 1, "x"), 0, 35.0, 50)


# --------------------------------------------------------------------------- quote validation


@pytest.mark.parametrize(
    "quote",
    [
        Quote(35, 35, 5),          # locked
        Quote(36, 34, 5),          # crossed
        Quote(30, 39, 5),          # 9 wide > 8
        Quote(31, 39, 11),         # size above max_quote_size
        Quote(31, 39, -1),         # negative size
        Quote(31, 39, 2.5),        # fractional size
        Quote(float("nan"), 39, 5),
    ],
)
def test_invalid_quotes_rejected(quote):
    with pytest.raises(InvalidQuote):
        validate_quote(quote, INTERVIEW)


def test_quote_snapped_to_integer_ticks():
    q = validate_quote(Quote(31.3, 38.8, 5), INTERVIEW)
    assert (q.bid, q.ask, q.size) == (31.0, 39.0, 5)


def test_snapping_never_breaks_width_or_crosses():
    rng = np.random.default_rng(0)
    for _ in range(2_000):
        bid = rng.uniform(10, 60)
        ask = bid + rng.uniform(0.01, INTERVIEW.max_spread)
        q = validate_quote(Quote(bid, ask, 1), INTERVIEW)
        assert q.bid < q.ask and q.width <= INTERVIEW.max_spread
        assert q.bid == int(q.bid) and q.ask == int(q.ask)


def test_zero_size_quote_means_no_trading():
    cps = [Scripted(BUY, 5), Scripted(SELL, 5)]
    log = run_game(INTERVIEW, FixedQuoter(size=0), cps, np.random.default_rng(0))
    assert log.fills == [] and log.pnl == 0


# --------------------------------------------------------------------------- full game


def test_run_game_bookkeeping():
    mm = FixedQuoter()
    log = run_game(INTERVIEW, mm, [RandomNoise(), RandomNoise()], np.random.default_rng(1))
    n = INTERVIEW.deck.n_hidden

    assert len(log.reveals) == len(log.quotes) == len(log.positions) == n
    assert len(log.fair_path) == n + 1
    assert log.settlement == sum(log.reveals) == log.fair_path[-1]
    assert log.fair_path[0] == pytest.approx(35.0)  # 5 cards x mean 7 before any reveal
    assert log.pnl == pytest.approx(sum(f.mm_qty * (log.settlement - f.price) for f in log.fills))
    assert log.position == sum(f.mm_qty for f in log.fills)
    assert (mm.n_reset, mm.n_reveal, mm.n_fill) == (1, n, len(log.fills))


def test_position_limit_holds_for_a_whole_game():
    cfg = GameConfig(deck=DeckConfig(n_hidden=10), position_limit=15)
    log = run_game(cfg, FixedQuoter(), [Scripted(SELL, 10)], np.random.default_rng(2))
    assert max(abs(p) for p in log.positions) == 15
    assert log.position == 15


def test_one_sided_seller_fills_one_quote_size_per_round():
    log = run_game(INTERVIEW, FixedQuoter(size=3), [Scripted(SELL, 10)], np.random.default_rng(3))
    assert log.positions == [3, 6, 9, 12, 15]
    assert all(f.price == 31 for f in log.fills)


def test_same_seed_same_game():
    a = run_game(INTERVIEW, FixedQuoter(), [RandomNoise()], np.random.default_rng(4))
    b = run_game(INTERVIEW, FixedQuoter(), [RandomNoise()], np.random.default_rng(4))
    assert a.fills == b.fills and a.reveals == b.reveals


# --------------------------------------------------------------------------- Monte Carlo


def test_run_many_columns_and_identities():
    df = run_many(INTERVIEW, FairQuoter, lambda: [RandomNoise(), RandomNoise()], n_games=200, seed=5)
    assert len(df) == 200
    for col in ["pnl", "settlement", "spread_capture", "adverse_selection", "max_abs_position"]:
        assert col in df.columns
    assert np.allclose(df["spread_capture"] + df["adverse_selection"], df["pnl"])
    assert np.allclose(df["pnl_noise"], df["pnl"])  # only one counterparty type
    assert np.allclose(df["sc_noise"] + df["as_noise"], df["pnl_noise"])
    assert (df["max_abs_position"] <= INTERVIEW.position_limit).all()


def test_common_random_numbers_across_strategies():
    """Same seed -> same cards, whatever the strategy does."""
    cps = lambda: [RandomNoise()]  # noqa: E731
    a = run_many(INTERVIEW, FixedQuoter, cps, n_games=100, seed=6)
    b = run_many(INTERVIEW, FairQuoter, cps, n_games=100, seed=6)
    assert (a["settlement"] == b["settlement"]).all()


def test_fair_quoter_beats_noise_on_average():
    """Sanity check of the whole pipeline: quoting around fair vs. pure noise makes money."""
    df = run_many(INTERVIEW, FairQuoter, lambda: [RandomNoise()] * 3, n_games=2_000, seed=7)
    se = df["pnl"].std() / np.sqrt(len(df))
    assert df["pnl"].mean() > 3 * se
