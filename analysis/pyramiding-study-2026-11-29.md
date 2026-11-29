# Livermore pyramiding vs all-at-once entry (2026-11-29)

Pyramid = first buy X% of the full position, then add Y% each time the close is another Z% above the entry; never add below the entry; the rule's exit sells all. Same signals and exits, costs included (IBKR tiered + $0.01/share), 2005-2026, 12 stocks/ETFs (SPY, QQQ, AAPL, MSFT, NVDA, AMZN, JPM, XOM, KO, TSM, AMD, CAT).

| Rule | Entry | Median CAGR | Median max DD | Beats all-at-once on return | Smaller DD |
|---|---|---|---|---|---|
| SMA 50/200 cross | All at once | 11.7% | -47.0% | - | - |
| | 25/25 +2% | 10.3% | -45.1% | 2/12 | 6/12 |
| | 25/25 +5% | 9.2% | -43.9% | 2/12 | 8/12 |
| | 50/25 +5% | 10.3% | -42.6% | 2/12 | 8/12 |
| | 25/25 +10% | 7.5% | -36.1% | 1/12 | 11/12 |
| 20d breakout, exit < SMA50 | All at once | 7.9% | -42.0% | - | - |
| | 25/25 +2% | 5.9% | -36.2% | 1/12 | 12/12 |
| | 25/25 +5% | 4.5% | -30.6% | 1/12 | 12/12 |
| | 50/25 +5% | 5.5% | -35.3% | 1/12 | 12/12 |
| | 25/25 +10% | 3.3% | -23.9% | 1/12 | 12/12 |

Return per unit of drawdown is lower than all at once in every variant (e.g. breakout 25/25 +5%: 0.15 vs 0.19). The smaller drawdown comes from being partly in cash, not from better timing; the full position is reached near the top of a move, so a reversal hits the biggest size (AAPL SMA 50/200 2022-26: pyramid max DD -34.7% vs -30.0%).

## Portfolio tab presets (pyramid on trend-line holdings, weekly/quarterly rebalance, 0.1% costs)

| Preset | Entry | Return %/yr | Max DD % | Worst year DD % |
|---|---|---|---|---|
| Low drawdown (study) | All at once | 7.4 | -9.6 | -9.4 |
| | 25/25 +5% | 6.3 | -9.2 | -9.2 |
| | 25/25 +2% | 6.8 | -9.1 | -9.1 |
| Low drawdown at 1.5x | All at once | 10.0 | -15.2 | -14.9 |
| | 25/25 +2% | 9.2 | -13.6 | -13.6 |
| 5-ETF mix, 200-day trend | All at once | 9.1 | -20.4 | -18.8 |
| | 25/25 +5% | 8.1 | -13.3 | -13.3 |
| | 25/25 +2% | 9.4 | -15.5 | -13.4 |
| 5-ETF mix, stepped trend | All at once | 7.7 | -19.4 | -18.4 |
| | 25/25 +5% | 6.6 | -14.3 | -12.8 |

On the single 200-day trend 5-ETF mix the pyramid cut drawdown by 5-7 points (whipsaws around the 200-day line re-enter small), and 25/25 +2% also kept the return. Elsewhere it trades return for drawdown. One history, few settings tried; check the Portfolio robustness tests before relying on it.
