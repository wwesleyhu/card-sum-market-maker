3,000 games per row, identical deals across rows (seed 2026).

| row | config | protocol | estimator | pnl_95ci | std | sharpe | spread_capture | adverse_selection | as_informed | fills |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Symmetric, fixed h, z=1, noise only | rfq | beta | 17.71 [17.07, 18.35] | 17.90 | 0.99 | 17.61 | 0.10 | 0.00 | 8.80 |
| 1 | + inventory skew | rfq | beta | 17.17 [16.71, 17.63] | 12.82 | 1.34 | 17.16 | 0.02 | 0.00 | 8.98 |
| 2 | + informed flow, no defenses | rfq | beta | 12.56 [12.02, 13.11] | 15.26 | 0.82 | 30.59 | -18.03 | -21.88 | 15.87 |
| 3 | + GM flow update | rfq | beta | 15.77 [15.33, 16.20] | 12.11 | 1.30 | 27.79 | -12.02 | -21.10 | 16.43 |
| 4 | + floor/target width | rfq | beta | 18.64 [18.22, 19.07] | 11.93 | 1.56 | 29.64 | -11.00 | -19.37 | 13.96 |
| 5 | + size rule and pull | rfq | beta | 35.00 [33.92, 36.08] | 30.17 | 1.16 | 80.63 | -45.63 | -82.72 | 14.42 |
| 6 | + per-counterparty scoring | rfq | beta | 48.72 [47.64, 49.81] | 30.29 | 1.61 | 48.71 | 0.01 | -0.04 | 11.25 |
| 6 | + per-counterparty scoring | public | beta | 43.65 [42.52, 44.78] | 31.50 | 1.39 | 76.63 | -32.98 | -60.62 | 10.31 |
| 6 | + per-counterparty scoring | rfq | sprt | 48.68 [47.62, 49.75] | 29.86 | 1.63 | 48.90 | -0.21 | -0.02 | 11.25 |
