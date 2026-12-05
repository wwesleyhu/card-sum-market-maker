# card-mm: a market maker for a card-sum contract

[![ci](https://github.com/wwesleyhu/card-sum-market-maker/actions/workflows/ci.yml/badge.svg)](https://github.com/wwesleyhu/card-sum-market-maker/actions/workflows/ci.yml)

A market-making bot for the classic trading-interview game "make me a market on the sum of N
hidden cards", tested against simulated noise, momentum and informed traders. It quotes around an
exact conditional fair value. It sets spread and size from the informed-edge distribution, using
Glosten–Milgrom and Copeland–Galai pricing. It also learns which counterparties are informed from
post-trade markouts, then stops trading with them.

**Result:** the full strategy earns **48.7 per game (95% CI 47.6–49.8, Sharpe 1.61)** against a
population where 2 of 9 traders see the next card. Adverse selection falls from −45.6 per game to
**zero**. Each component is checked in a 7-step ablation over 3,000 identical deals per row.

![Ablation ladder: mean PnL per game with 95% CIs, and the PnL decomposition per row](results/tdd_ablation.png)

For a short plain-language version, see
[docs/strategy.md](docs/strategy.md).

## The game

- **Deal:** 4 cards are dealt face down from a 52-card deck (values 1–13). The contract settles at their sum $S$.
- **Rounds:** each of the 4 rounds has three steps.
  1. The bot quotes a bid and an ask with a size per side (width ≤ 8, |position| ≤ 10, ≤ 5 lots a side).
  2. Counterparties arrive one at a time and may trade.
  3. One card is revealed.
- **Settlement:** PnL = cash + position × $S$.

| Counterparty | Count | Behaviour |
|---|---|---|
| Noise | 6 | Random side; trades with probability $e^{-\kappa h}$ at half-spread $h$, size uniform on 1–5 |
| Momentum | 1 | Trades in the direction of the last revealed card vs. the deck mean |
| Informed | 2 | Knows the **next** card to be revealed; takes the full displayed size whenever the quote is mispriced |

**Quote protocols.** Counterparties have persistent but anonymous IDs. The bot never sees anyone's
type, and a test checks the source code to enforce this. The game runs in one of two modes:

- **RFQ:** the bot learns who is asking before it quotes.
- **Public:** one quote that anyone can hit.

In both modes the bot re-quotes before every arrival, so no two trades ever hit the same stale quote.

## The strategy

On every quote request:

1. **Fair value (exact).** With $m$ cards hidden and $R$ unseen in the deck:
   $V_t = \sum \text{revealed} + m\,\mu_{\text{unseen}}$ and
   $\sigma_t^2 = m\,s^2_{\text{unseen}}\,\frac{R-m}{R-1}$ (finite-population correction).
2. **Flow adjustment (Glosten–Milgrom 1985).** After each fill, the center moves by
   $\pi(h)\,\mathbb{E}[D \mid D > h]$, the expected information in that trade. The shift is reset at each reveal.
3. **Inventory skew (Avellaneda–Stoikov 2008).** $r = \tilde V - \gamma\,q\,\sigma_t^2$.
4. **Toxicity.** $\hat\alpha_j$ is the estimated probability that counterparty $j$ is informed. RFQ quotes use the requester's own score; public quotes use the average over counterparties seen.
5. **Width per side.** The informed edge $D$ has an exact distribution, computed by a subset-sum
   counting DP. Each half-spread is the larger of two values, capped at $W/2$:
   - the **GM break-even floor**, $h = \pi(h)\,\mathbb{E}[D \mid D > h]$, solved by bisection;
   - the **profit-maximizing target**, $\max_h\,(1-\alpha)\tfrac12 p e^{-\kappa h} h - \alpha\,\mathbb{E}[(D-h)^+]$, solved by a grid search refined with golden-section search.
6. **Size per side.** A side is **pulled** (size 0) when it loses money even at its best
   half-spread. Otherwise the bot shows the largest size whose marginal noise fill still pays for
   the expected informed loss (motivated by Easley & O'Hara 1987).
7. **Scoring.** Every trade is marked against the next public fair value:
   $M = \text{sign} \times (V_{t+1} - V_t)$. For uninformed flow $\mathbb{E}[M] = 0$ exactly
   (martingale property), so a persistent positive markout signals information. Two estimators are implemented:
   - a Beta posterior on $P(M>0)$;
   - Wald's sequential likelihood ratio on the markout size.

   Both are calibrated offline under the bot's own model of informed traders, never the true one.

## Results

3,000 games per row, RFQ quoting. Every row sees identical deals (common random numbers). Spread
capture and adverse selection follow the Glosten–Milgrom decomposition. Full table:
[results/tdd_ablation.md](results/tdd_ablation.md).

| Row | Adds | PnL / game (95% CI) | Std | Sharpe | Spread capture | Adverse selection | of which informed |
|---|---|---|---|---|---|---|---|
| 0 | Symmetric, fixed $h$, 1 lot, noise only | 17.71 [17.07, 18.35] | 17.90 | 0.99 | 17.61 | +0.10 | — |
| 1 | + inventory skew | 17.17 [16.71, 17.63] | 12.82 | 1.34 | 17.16 | +0.02 | — |
| 2 | + informed flow, no defenses | 12.56 [12.02, 13.11] | 15.26 | 0.82 | 30.59 | −18.03 | −21.88 |
| 3 | + GM flow update | 15.77 [15.33, 16.20] | 12.11 | 1.30 | 27.79 | −12.02 | −21.10 |
| 4 | + floor/target width | 18.64 [18.22, 19.07] | 11.93 | 1.56 | 29.64 | −11.00 | −19.37 |
| 5 | + size rule and pull | 35.00 [33.92, 36.08] | 30.17 | 1.16 | 80.63 | −45.63 | −82.72 |
| **6** | **+ per-counterparty scoring** | **48.72 [47.64, 49.81]** | 30.29 | **1.61** | 48.71 | **+0.01** | **−0.04** |
| 6 | same, public quoting | 43.65 [42.52, 44.78] | 31.50 | 1.39 | 76.63 | −32.98 | −60.62 |
| 6 | same, SPRT estimator | 48.68 [47.62, 49.75] | 29.86 | 1.63 | 48.90 | −0.21 | −0.02 |

- **Rows 0–1, noise only:** adverse selection is zero, as it should be for uninformed flow. Inventory skew cuts PnL std by 28% (17.9 → 12.8) with mean PnL unchanged.
- **Rows 2–4:** informed flow costs about 22 per game. The flow update and the width rules each recover part of it, and Sharpe rises from 0.82 to 1.56.
- **Row 6, scoring:** the biggest gain. Within a few trades each informed ID is scored at $\hat\alpha \approx 0.6$, while noise IDs score 0.00–0.02. The bot then pulls or widens for those IDs only, so the informed traders stop trading and adverse selection disappears.
- **RFQ vs. public:** RFQ beats public by 5.1 per game. A public quote must price the average counterparty, so it still loses 61 per game to informed flow.
- **Beta vs. SPRT:** no meaningful difference. Informed IDs are shut out after so few trades that the SPRT's faster convergence doesn't matter.

## What didn't work, and what surprised me

- **The size rule and pull never fire at the prior $\alpha_0 = 0.1$.** The size threshold works out
  to about 0.02, so the bot always shows the full 5 lots. Row 5 is identical to row 4 run at 5 lots;
  its jump in PnL comes only from showing more size. These defenses only start to matter once
  scoring pushes a counterparty's $\hat\alpha$ up.
- **"Informed $\hat\alpha \to 1$" is not testable through the live bot.** Once a counterparty
  scores about 0.6, the bot stops trading with it, so no new evidence arrives. The test suite
  therefore checks the estimator alone (a fixed quoter that keeps trading: $\hat\alpha > 0.9$) and
  the integration result separately (no informed fills in the last 200 of 400 games).
- **Which cards the informed trader knows matters.** If it knew the *last* $k$ cards, its trades
  would show no signal at the next reveal and markout scoring could not find it. Knowing the *next*
  $k$ cards keeps its edge constant and makes it detectable.
- **With $\gamma = 0$ the skew row does nothing.** $\gamma = 0.01$ was chosen on the noise-only row.

## Limitations and next steps

- **Ablation scale:** run 10k games per row, and the sweeps over $\alpha$, $k$, $\kappa$, $\gamma$ and a misspecified $k_{\text{model}}$.
- **Size row:** rows 2–4 at 5 lots, so that row 5 isolates the size rule.
- **Smarter informed traders:** ones that split orders or trade noise-like to avoid detection.
- **Flow information:** keep the flow update across reveals for cards still hidden, and use no-trade evidence (Easley & O'Hara 1992).
- **Multi-round pricing:** dynamic programming across rounds instead of pricing each quote in isolation.

## Reproduce

```bash
uv sync
uv run pytest -q                                    # 134 tests, ~20 s
uv run python experiments/tdd_ablation.py           # 3,000 games per row, writes results/
uv run python experiments/tdd_ablation.py 10000     # 10k games per row
uv run python experiments/play_one_game.py          # trade-by-trade transcript of one game
```

Sample transcript, after 200 warm-up games. The informed IDs (cp6, cp7) score 0.60 and get no
fills. Types in brackets are shown by the observer; the bot never sees them.

```
Scores: cp0 [noise] 0.00, ..., cp6 [informed] 0.60, cp7 [informed] 0.60, cp8 [momentum] 0.20

Round 1   fair  28.00 +/- 7.26   position +0
  cp2 [noise]        buys  5 @  30.00   quote  26.00 x5 /  30.00 x5   alpha_hat 0.00
  cp4 [noise]        sells 3 @  28.58   quote  28.58 x5 /  32.69 x5   alpha_hat 0.01
  ...
Settlement 31 (cards 3, 11, 10, 7)   final position -3   cash +110.10   PnL +17.10
```

## Layout

```
src/card_mm/
├── fair_value.py      # exact V_t, sigma_t^2 and the informed-edge distribution (counting DP)
├── pricing.py         # loss L(h), GM floor, profit target, size and pull rules
├── toxicity.py        # markout scoring: Beta and SPRT estimators, offline calibration
├── market_maker.py    # CardMarketMaker: the quote loop
├── engine.py          # game loop, RFQ / public protocols, fills, settlement, Monte Carlo
├── counterparties.py  # noise, elastic noise, momentum, informed
├── deck.py            # deck, deal, reveal
├── configs.py         # game and counterparty presets
├── metrics.py         # PnL decomposition, markouts, CIs, Sharpe
└── core_types.py      # Quote, Order, Fill, MarketView
experiments/           # ablation ladder, one-game transcript
tests/                 # brute-force checks of every formula, strategy behaviour, toxicity
```

## License

[MIT](LICENSE) © 2026 Wesley Hu

## References

- Glosten & Milgrom (1985), *Bid, ask and transaction prices in a specialist market with heterogeneously informed traders*, JFE 14(1).
- Copeland & Galai (1983), *Information effects on the bid-ask spread*, Journal of Finance 38(5).
- Easley & O'Hara (1987), *Price, trade size, and information in securities markets*, JFE 19(1).
- Avellaneda & Stoikov (2008), *High-frequency trading in a limit order book*, Quantitative Finance 8(3).
- Wald (1945), *Sequential tests of statistical hypotheses*, Annals of Mathematical Statistics 16(2).
- Hasbrouck (2007), *Empirical Market Microstructure*, Oxford University Press.
