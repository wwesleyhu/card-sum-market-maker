# Strategy, game loop and results

## The game

Four cards are dealt face down from a 52-card deck (values 1-13). A contract settles at their sum.
The bot is the market maker: it quotes a bid and an ask, and others choose whether to trade.
Quotes are at most 8 wide, with up to 5 lots a side and a position limit of 10.

The other traders are 6 noise traders (random side, less likely to trade as the spread widens),
1 momentum trader (follows the last card) and 2 informed traders (see the next card).

## Strategy

The bot answers three questions for every quote.

**Where to center it**
1. Start from the exact expected sum: revealed cards plus the number hidden times the mean of the unseen cards.
2. Shift toward the last trades since the previous reveal: a buy moves the center up, a sell moves it down
   (Glosten-Milgrom).
3. Shift against inventory by `gamma * position * variance` (Avellaneda-Stoikov).

**How wide**
- Compute the exact distribution of the edge an informed trader could have.
- On each side, use the wider of the break-even half-spread and the profit-maximizing half-spread.

**How much**
- Pull a side (size 0) if it loses money even at its best price.
- Otherwise show only as much size as the extra noise flow justifies.

**Who is asking**
- Each trade is scored at the next reveal: did the fair value move against the bot?
- Uninformed trades average zero. A counterparty who repeatedly wins is scored as likely informed,
  and gets wider quotes or none. The bot never sees anyone's true type.

## Game loop

For each game, repeat for 4 rounds:

1. Counterparties arrive one at a time, in random order.
2. The bot quotes (to that counterparty in RFQ mode, or without knowing who it is in public mode).
3. The counterparty buys, sells or passes.
4. After a fill, the bot updates its position, cash and center, then re-quotes for the next arrival.
5. After all arrivals, one card is revealed. The bot scores that round's trades, updates each
   counterparty's score and resets the trade-driven shift.

After the fourth card, the position settles at the true sum: `PnL = cash + position * sum`.
Counterparty scores carry over to the next game.

## Results

3,000 games per row, RFQ quoting, identical deals in every row. Each row adds one component.

| Row | Adds | PnL / game (95% CI) | Sharpe | Adverse selection |
|---|---|---|---|---|
| 0 | Fixed spread, 1 lot, noise traders only | 17.71 [17.07, 18.35] | 0.99 | +0.10 |
| 1 | Inventory skew | 17.17 [16.71, 17.63] | 1.34 | +0.02 |
| 2 | Informed and momentum traders, no defenses | 12.56 [12.02, 13.11] | 0.82 | -18.03 |
| 3 | Trade-driven center shift | 15.77 [15.33, 16.20] | 1.30 | -12.02 |
| 4 | Model-based spread | 18.64 [18.22, 19.07] | 1.56 | -11.00 |
| 5 | Size and pull rules | 35.00 [33.92, 36.08] | 1.16 | -45.63 |
| 6 | Counterparty scoring | 48.72 [47.64, 49.81] | 1.61 | +0.01 |

![Ablation results](../results/tdd_ablation.png)

- Inventory skew lowers the PnL standard deviation from 17.9 to 12.8.
- Counterparty scoring is the largest gain: the informed traders stop trading and adverse selection disappears.
- In public mode the full strategy earns 43.65, against 48.72 with RFQ.
- The size and pull rules do not activate at the starting 10% informed assumption, so row 5's jump
  comes from showing 5 lots instead of 1.
