"""The ablation ladder, the RFQ-vs-public comparison and Beta vs. SPRT.

    uv run python experiments/tdd_ablation.py            # 3,000 games per row
    uv run python experiments/tdd_ablation.py 10000      # 10k games per row

Every row uses the same seed, so every configuration sees identical deals (common random numbers).

Rows (each adds one switch):
    0  symmetric, fixed h = 1/kappa, z = 1, noise only
    1  + inventory skew (gamma = 0.01)
    2  + informed flow (2 informed, 1 momentum join the 6 noise traders), no defenses
    3  + GM flow update
    4  + floor/target width
    5  + size rule and pull
    6  + per-counterparty scoring
Rows 0-5 never use the requester ID, so they are identical under RFQ and public quoting (checked
below on row 5). Row 6 is run under both protocols, and with both toxicity estimators.

Outputs: results/tdd_ablation.csv, results/tdd_ablation.md, results/tdd_ablation.png
"""

import sys
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import INK_2, RESULTS, save, style, summary_row, to_markdown

from card_mm.configs import tdd_game, tdd_mix
from card_mm.engine import simulate, to_frame
from card_mm.market_maker import CardMarketMaker, StrategyConfig

SEED = 2026
GAMMA = 0.01   # chosen on the noise-only row: -28% PnL std, mean PnL unchanged within its CI

ALL_OFF = StrategyConfig(gamma=GAMMA, use_skew=False, use_flow=False, use_width=False,
                         use_size=False, use_scoring=False)
LADDER = [
    (0, "Symmetric, fixed h, z=1, noise only", ALL_OFF, False),
    (1, "+ inventory skew", replace(ALL_OFF, use_skew=True), False),
    (2, "+ informed flow, no defenses", replace(ALL_OFF, use_skew=True), True),
    (3, "+ GM flow update", replace(ALL_OFF, use_skew=True, use_flow=True), True),
    (4, "+ floor/target width", replace(ALL_OFF, use_skew=True, use_flow=True, use_width=True), True),
    (5, "+ size rule and pull", replace(ALL_OFF, use_skew=True, use_flow=True, use_width=True,
                                         use_size=True), True),
    (6, "+ per-counterparty scoring", StrategyConfig(gamma=GAMMA), True),
]


def run_row(cfg: StrategyConfig, informed: bool, protocol: str, n_games: int):
    mix = (lambda: tdd_mix(cfg)) if informed else (lambda: tdd_mix(cfg, n_informed=0, n_momentum=0))
    holder = {}

    def make_mm():
        holder["mm"] = CardMarketMaker(cfg)
        return holder["mm"]

    cps_holder = {}

    def make_cps():
        cps_holder["cps"] = mix()
        return cps_holder["cps"]

    logs = simulate(tdd_game(cfg, protocol), make_mm, make_cps, n_games=n_games, seed=SEED)
    return to_frame(logs), holder["mm"], cps_holder["cps"]


def describe(df: pd.DataFrame, **labels) -> dict:
    row = summary_row(df, **labels)
    row["as_informed"] = df.get("as_informed", pd.Series(0.0)).mean()
    row["fills"] = df["n_fills"].mean()
    return row


def main(n_games: int = 3_000) -> pd.DataFrame:
    style()
    t0 = time.perf_counter()
    rows, frames = [], {}
    for i, label, cfg, informed in LADDER:
        df, mm, cps = run_row(cfg, informed, "rfq", n_games)
        frames[i] = df
        rows.append(describe(df, row=i, config=label, protocol="rfq", estimator=cfg.toxicity))
        if i == 6:
            scores = {f"{c.name}:{c.cp_id}": round(mm.toxicity.alpha(c.cp_id), 3) for c in cps}
    # Protocol comparison and estimator comparison on the scoring row
    df_pub, _, _ = run_row(StrategyConfig(gamma=GAMMA), True, "public", n_games)
    rows.append(describe(df_pub, row=6, config="+ per-counterparty scoring", protocol="public",
                         estimator="beta"))
    df_sprt, _, _ = run_row(StrategyConfig(gamma=GAMMA, toxicity="sprt"), True, "rfq", n_games)
    rows.append(describe(df_sprt, row=6, config="+ per-counterparty scoring", protocol="rfq",
                         estimator="sprt"))
    # Sanity check: without scoring the requester ID is unused, so RFQ == public exactly
    df5_pub, _, _ = run_row(LADDER[5][2], True, "public", n_games)
    rfq_equals_public = bool(np.allclose(df5_pub["pnl"], frames[5]["pnl"]))

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "tdd_ablation.csv", index=False)
    md = table.assign(
        pnl_95ci=[f"{m:.2f} [{lo:.2f}, {hi:.2f}]" for m, lo, hi in
                  zip(table["mean"], table["ci_lo"], table["ci_hi"], strict=True)],
    )[["row", "config", "protocol", "estimator", "pnl_95ci", "std", "sharpe", "spread_capture",
       "adverse_selection", "as_informed", "fills"]]
    (RESULTS / "tdd_ablation.md").write_text(
        f"{n_games:,} games per row, identical deals across rows (seed {SEED}).\n\n"
        + to_markdown(md) + "\n"
    )

    _plot(table, n_games)
    print(to_markdown(md))
    print(f"\nRFQ == public on row 5 (no scoring): {rfq_equals_public}")
    print(f"Final toxicity scores, row 6 RFQ (type:id -> alpha_hat): {scores}")
    print(f"{time.perf_counter() - t0:.0f}s")
    return table


def _plot(table: pd.DataFrame, n_games: int) -> None:
    rfq = table[(table["protocol"] == "rfq") & (table["estimator"] == "beta")]
    pub = table[table["protocol"] == "public"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    for sub, color, label, dx in [(rfq, "#257de0", "RFQ", 0.0), (pub, "#f47230", "Public", 0.15)]:
        err = [sub["mean"] - sub["ci_lo"], sub["ci_hi"] - sub["mean"]]
        ax1.errorbar(sub["row"] + dx, sub["mean"], yerr=err, fmt="o", markersize=7, capsize=4,
                     color=color, label=label)
    ax1.axhline(0, color=INK_2, linewidth=1)
    ax1.set(title="Mean PnL per game (95% CI)", xlabel="Ablation row", ylabel="PnL per game")
    ax1.set_xticks(range(7))
    ax1.legend(loc="lower left")

    x, w = rfq["row"].to_numpy(), 0.38
    ax2.bar(x - w / 2, rfq["spread_capture"], w * 0.92, color="#00b894", label="Spread capture")
    ax2.bar(x + w / 2, rfq["adverse_selection"], w * 0.92, color="#f2a600", label="Adverse selection")
    ax2.axhline(0, color=INK_2, linewidth=1)
    ax2.set(title="PnL decomposition, RFQ", xlabel="Ablation row", ylabel="Mean per game")
    ax2.set_xticks(range(7))
    ax2.legend(loc="lower left")
    fig.suptitle(f"Ablation ladder, {n_games:,} games per row", x=0.01, ha="left")
    save(fig, "tdd_ablation.png")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3_000)
