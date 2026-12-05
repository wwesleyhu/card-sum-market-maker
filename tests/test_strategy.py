"""Market maker behaviour and toxicity scoring."""

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from card_mm.configs import tdd_game, tdd_mix
from card_mm.core_types import Fill, MarketView, Quote
from card_mm.counterparties import ElasticNoiseTrader, InformedTrader, MomentumTrader
from card_mm.deck import DeckConfig, GameState, build_deck
from card_mm.engine import simulate
from card_mm.fair_value import STANDARD_DECK, fair_value
from card_mm.market_maker import CardMarketMaker, MarketMaker, StrategyConfig

SRC = Path(__file__).resolve().parents[1] / "src" / "card_mm"


def view(revealed=(), position=0, requester=None, N=4):
    unseen = list(STANDARD_DECK)
    for c in revealed:
        unseen.remove(c)
    return MarketView(len(revealed), N, tuple(revealed), tuple(unseen), N - len(revealed),
                      position, 0.0, revealed[-1] if revealed else None, requester)


# --------------------------------------------------------------------------- behaviour


def test_long_position_shifts_both_quotes_down():
    mm = CardMarketMaker(StrategyConfig(gamma=0.01))
    flat, long = mm.quote(view(position=0)), mm.quote(view(position=5))
    assert long.bid < flat.bid and long.ask < flat.ask


def test_buy_fill_raises_the_next_quote():
    mm = CardMarketMaker(StrategyConfig())
    before = mm.quote(view())
    mm.on_fill(Fill(0, "", -1, before.ask, 28.0, "cp0"))   # counterparty bought one at the ask
    after = mm.quote(view(position=-1))
    assert after.ask > before.ask and after.bid > before.bid
    assert mm.delta_flow > 0


def test_sell_fill_lowers_the_next_quote():
    mm = CardMarketMaker(StrategyConfig(gamma=0.0))
    before = mm.quote(view())
    mm.on_fill(Fill(0, "", +1, before.bid, 28.0, "cp0"))
    after = mm.quote(view(position=1))
    assert after.ask < before.ask and after.bid < before.bid


def test_reveal_resets_flow():
    mm = CardMarketMaker(StrategyConfig())
    q = mm.quote(view())
    mm.on_fill(Fill(0, "", -1, q.ask, 28.0, "cp0"))
    mm.on_reveal(9, view(revealed=(9,), position=-1))
    assert mm.delta_flow == 0


def test_flow_switch_off_ignores_fills():
    mm = CardMarketMaker(StrategyConfig(use_flow=False))
    before = mm.quote(view())
    mm.on_fill(Fill(0, "", -1, before.ask, 28.0, "cp0"))
    assert mm.quote(view()) == before


@pytest.mark.parametrize("protocol", ["rfq", "public"])
def test_position_limit_and_width_over_many_games(protocol):
    cfg = StrategyConfig(gamma=0.01)
    game = tdd_game(cfg, protocol)
    logs = simulate(game, lambda: CardMarketMaker(cfg), lambda: tdd_mix(cfg), n_games=3_000, seed=1)
    assert max(abs(p) for log in logs for p in [*log.positions, log.position]) <= cfg.Q
    assert all(q.width <= cfg.W + 1e-9 and q.bid < q.ask for log in logs for q in log.quotes)


class _StaleQuoteDetector(MarketMaker):
    """Fails if two fills ever arrive without a fresh quote in between."""

    def __init__(self):
        self.fresh = False

    def quote(self, view):
        self.fresh = True
        return Quote(25, 31, bid_size=5, ask_size=5)

    def on_fill(self, fill):
        assert self.fresh, "filled against a stale quote"
        assert fill.trader == "", "the bot must not see counterparty types"
        self.fresh = False


@pytest.mark.parametrize("protocol", ["rfq", "public"])
def test_engine_never_fills_a_stale_quote(protocol):
    cfg = StrategyConfig()
    simulate(tdd_game(cfg, protocol), _StaleQuoteDetector, lambda: tdd_mix(cfg), n_games=300, seed=2)


def test_rfq_tells_the_bot_who_is_asking_and_public_does_not():
    seen = {"rfq": set(), "public": set()}

    class Spy(MarketMaker):
        def __init__(self, protocol):
            self.protocol = protocol

        def quote(self, view):
            seen[self.protocol].add(view.requester)
            return Quote(25, 31, 1)

    cfg = StrategyConfig()
    for protocol in seen:
        simulate(tdd_game(cfg, protocol), lambda p=protocol: Spy(p), lambda: tdd_mix(cfg), 5, 3)
    assert None not in seen["rfq"] and len(seen["rfq"]) == len(tdd_mix(cfg))
    assert seen["public"] == {None}


@pytest.mark.parametrize("module", ["market_maker.py", "pricing.py", "toxicity.py", "fair_value.py"])
def test_bot_never_reads_counterparty_types(module):
    tree = ast.parse((SRC / module).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "card_mm.counterparties"
        if isinstance(node, ast.Import):
            assert all(a.name != "card_mm.counterparties" for a in node.names)
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("trader", "hidden"), f"{module} reads .{node.attr}"


# --------------------------------------------------------------------------- environment


def _state(hidden, n_revealed=0):
    cfg = DeckConfig(n_hidden=len(hidden))
    s = GameState(cfg, build_deck(cfg), list(hidden))
    for _ in range(n_revealed):
        s.reveal_next()
    return s


def test_elastic_noise_trade_probability_decays_with_half_spread():
    rng = np.random.default_rng(0)
    nt = ElasticNoiseTrader(p=1.0, kappa=0.5, s_max=5)
    s = _state([1, 2, 3, 4])   # public fair 28
    for h in (0.0, 2.0, 4.0):
        q = Quote(28 - h, 28 + h, 5)
        rate = np.mean([nt.respond(q, s, rng) is not None for _ in range(40_000)])
        assert rate == pytest.approx(np.exp(-0.5 * h), abs=0.01)


def test_next_window_informed_knows_the_upcoming_cards():
    it = InformedTrader(k_known=1, window="next")
    s = _state([13, 2, 7, 9], n_revealed=1)
    assert it.known_cards(s) == [13, 2]


# --------------------------------------------------------------------------- toxicity


def test_noise_markouts_have_zero_mean():
    """100k noise trades scored at the next reveal: mean markout within 3 standard errors of 0."""
    rng = np.random.default_rng(4)
    nt = ElasticNoiseTrader(p=1.0, kappa=0.0, s_max=1)   # kappa = 0: trades every time
    deck = np.array(STANDARD_DECK)
    m = []
    for _ in range(100_000):
        hidden = rng.permutation(deck)[:4].tolist()
        t = int(rng.integers(0, 4))
        s = _state(hidden, t)
        order = nt.respond(Quote(0, 100, 1), s, rng)
        m.append(order.side * (fair_value(hidden[: t + 1], 4) - fair_value(hidden[:t], 4)))
    m = np.array(m)
    assert abs(m.mean()) < 3 * m.std(ddof=1) / np.sqrt(len(m))


class _FixedScorer(MarketMaker):
    """Quotes public fair +/- 2 for 5 lots to everyone and only scores markouts. Keeps trading with
    every counterparty, so the estimator sees a full stream of evidence."""

    def __init__(self, kind):
        self.toxicity = CardMarketMaker(StrategyConfig(toxicity=kind)).toxicity

    def quote(self, view):
        v = fair_value(view.revealed, 4)
        return Quote(v - 2, v + 2, 5)

    def on_fill(self, fill):
        self.toxicity.record(fill)

    def on_reveal(self, card, view):
        self.toxicity.on_reveal(fair_value(view.revealed, 4))


def _three_types():
    return [ElasticNoiseTrader(1.0, 0.5, 5), InformedTrader(1, 0.0, 5, "next"), MomentumTrader(0.5, 3)]


@pytest.mark.parametrize("kind", ["beta", "sprt"])
def test_estimator_separates_informed_from_noise_and_momentum(kind):
    mm, cps = _FixedScorer(kind), _three_types()
    simulate(tdd_game(StrategyConfig(), "rfq"), lambda: mm, lambda: cps, n_games=400, seed=5)
    noise, informed, momentum = (mm.toxicity.alpha(c.cp_id) for c in cps)
    assert informed > 0.9
    assert noise < 0.15
    assert momentum < 0.15


@pytest.mark.parametrize("kind", ["beta", "sprt"])
def test_rfq_scoring_shuts_out_the_informed_trader(kind):
    """With scoring on, a few toxic trades are enough: the bot widens / pulls for that ID, so the
    informed trader stops trading (and its score stops updating, short of 1 - by design)."""
    cfg = StrategyConfig(toxicity=kind)
    mm, cps = CardMarketMaker(cfg), _three_types()
    logs = simulate(tdd_game(cfg, "rfq"), lambda: mm, lambda: cps, n_games=400, seed=5)
    noise, informed, momentum = (mm.toxicity.alpha(c.cp_id) for c in cps)
    assert informed > 0.5 and noise < 0.15 and momentum < 0.15
    late = [f for log in logs[200:] for f in log.fills if f.trader == "informed"]
    assert len(late) == 0


def test_unseen_counterparty_starts_at_the_prior():
    mm = CardMarketMaker(StrategyConfig(alpha0=0.1))
    assert mm.toxicity.alpha("never-seen") == 0.1
    for kind in ("beta", "sprt"):
        tox = replace(mm.toxicity, kind=kind, stats={}, pending=[])
        tox.record(Fill(0, "", -1, 30.0, 28.0, "new"))
        assert tox.alpha("new") == pytest.approx(0.1, abs=1e-9)


def test_markout_sign_convention():
    tox = CardMarketMaker(StrategyConfig()).toxicity
    tox.record(Fill(0, "", -2, 30.0, 28.0, "x"))   # x bought; value then rises -> M > 0
    tox.on_reveal(31.0)
    assert tox.stats["x"].a > tox._new_stats().a and tox.stats["x"].n_trades == 1

