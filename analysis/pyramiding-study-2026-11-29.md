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
