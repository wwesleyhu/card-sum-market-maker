"""Print one game of the strategy as a trade-by-trade transcript.

    uv run python experiments/play_one_game.py                   # bot after 200 warm-up games
    uv run python experiments/play_one_game.py --warmup 0        # cold start: no toxicity scores yet
    uv run python experiments/play_one_game.py --protocol public --seed 3

The bot never sees counterparty types; the transcript shows them (in brackets) so you can check
who it is trading with. Toxicity scores carry over from the warm-up games, as they would against
the same counterparties in a live competition.
"""

import argparse

import numpy as np

from card_mm.configs import tdd_game, tdd_mix
from card_mm.core_types import Fill, MarketView, Quote
from card_mm.engine import run_game
from card_mm.fair_value import fair_value, fair_var
from card_mm.market_maker import CardMarketMaker, MarketMaker, StrategyConfig


class Narrator(MarketMaker):
    """Delegates to the bot and prints what happens. Types come from the observer, not the bot."""

    def __init__(self, bot: CardMarketMaker, types: dict[str, str]):
        self.bot, self.types = bot, types
        self.round, self.last = -1, None   # last quote shown

    def reset(self) -> None:
        self.bot.reset()

    def quote(self, view: MarketView) -> Quote:
        if view.round_idx != self.round:
            self.round = view.round_idx
            v, sd = fair_value(view.revealed, self.bot.cfg.N), fair_var(view.revealed, self.bot.cfg.N) ** 0.5
            print(f"\nRound {self.round + 1}   fair {v:6.2f} +/- {sd:4.2f}   position {view.position:+d}")
        self.last = self.bot.quote(view)
        return self.last

    def on_fill(self, fill: Fill) -> None:
        self.bot.on_fill(fill)
        q = self.last
        who = f"{fill.cp_id} [{self.types[fill.cp_id]}]"
        verb = "buys " if fill.mm_qty < 0 else "sells"
        alpha = f"alpha_hat {self.bot.toxicity.alpha(fill.cp_id):.2f}"
        print(f"  {who:<18} {verb} {abs(fill.mm_qty)} @ {fill.price:6.2f}   "
              f"quote {q.bid:6.2f} x{q.bid_size} / {q.ask:6.2f} x{q.ask_size}   {alpha}")

    def on_reveal(self, card: int, view: MarketView) -> None:
        self.bot.on_reveal(card, view)
        print(f"  reveal {card}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", default="rfq", choices=["rfq", "public"])
    p.add_argument("--warmup", type=int, default=200, help="games played before the transcript")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    cfg = StrategyConfig(gamma=0.01)
    game, cps, bot = tdd_game(cfg, a.protocol), tdd_mix(cfg), CardMarketMaker(cfg)
    for i, cp in enumerate(cps):
        cp.cp_id = f"cp{i}"
    rng = np.random.default_rng(a.seed)
    for _ in range(a.warmup):
        run_game(game, bot, cps, rng)

    types = {cp.cp_id: cp.name for cp in cps}
    print(f"Sum of {cfg.N} cards, width <= {cfg.W:g}, |position| <= {cfg.Q}, "
          f"<= {cfg.z_max} lots a side, {a.protocol} quoting, after {a.warmup} warm-up games")
    print("Scores: " + ", ".join(f"{j} [{types[j]}] {bot.toxicity.alpha(j):.2f}" for j in types))
    log = run_game(game, Narrator(bot, types), cps, rng)
    print(f"\nSettlement {log.settlement} (cards {', '.join(map(str, log.reveals))})   "
          f"final position {log.position:+d}   cash {log.cash:+.2f}   PnL {log.pnl:+.2f}")


if __name__ == "__main__":
    main()
