# backtester

Streamlit app for stock trend analysis, breakout identification and pre-trade reports.

## Layout

Each tab keeps its own settings. On a desktop they fill the sidebar and change with the open tab; on a phone
or tablet (detected from the browser) there is no sidebar and the settings sit in collapsible menus above the
charts. **Display > Layout** overrides the detection. In the mobile layout a swipe over a chart scrolls the page
and a tap shows the values; **Display > Swiping on a chart** switches charts back to zoom and pan. The main US and industry indexes (S&P 500, Nasdaq,
Dow, Russell 2000, ^SOX, the sector ETFs ...) load when the app starts and are cached for 6 hours.

## Tabs

**Backtest**: moving-average rule backtester with EPS, quarterly fundamentals (SEC + Yahoo),
P/E, benchmark, equity and drawdown panels.

**Signal Analysis & Trade Plan**: the analysis date is the end of the date range in the settings.

| Step | What it does | Module |
|---|---|---|
| Signal rule (settings, shared by Backtest, Signal Analysis and Validate) | **Moving-average rule**: the Backtest tab's buy/sell rule on a fast and slow MA (EMA/SMA, default SMA 50 / SMA 200), firing on the first bar the condition becomes true. **Breakout**: fresh close beyond the prior N-bar high/low (default 20), volume-confirmed in Signal Analysis (default 1.5x the 50-bar average); the Backtest sells on a close below the exit SMA (default 200). **Pullback in trend**: trend fast MA (default 50) rising and above the trend slow MA (default 200), a dip of at least N ATR (default 1.5) from the swing high to the pullback EMA (default 20) on light volume, then a close above the prior bar's high (mirror image for downtrends). **Reversal**: in a long-term uptrend (same trend MAs), buy the first close below the prior N-bar low (default 20); the Backtest sells at the first close above the prior bar's high, or after N bars (default 10). **Day breakout**: price trades above the prior N-day high (default 10) and closes in the top third of the day's range (adjustable); a held position is sold at the first close below that, long only (the Backtest exits there). Every period is editable in the settings. The defaults were tuned on 60 large US stocks, 2015-2026, keeping only changes that improved results both before and after 2022. An illustration under the settings shows how the chosen rule enters and exits (`analysis/rule_diagrams.py`). | `analysis/patterns.py` |
| Trend | Daily and weekly trend from MA position/slope, swing structure (HH/HL) and ADX. | `analysis/patterns.py` |
| Support / resistance | Clustered swing pivots (more touches = stronger), volume-profile high-volume nodes, and the lookback high/low. | `analysis/levels.py` |
| Volume | Up/down-day volume ratio, OBV trend and divergence, Chaikin Money Flow. | `analysis/patterns.py` |
| Intraday entry | On the session after the daily signal: 5-min opening-range breakout beyond the daily trigger and VWAP, checked against the latest 15-min bar (VWAP, EMA 9/20). | `analysis/intraday.py` |
| Fundamentals | P/E vs its own history, PEG, TTM EPS growth, forward vs trailing P/E, revenue growth, margin trend, and whether the price move is earnings-driven or a re-rating. Quarterly data is dated by its earnings release, so past analysis never sees unreleased results. | `analysis/fundamentals.py` |
| Historical edge | How the same signal performed on this ticker before (entry at next open), versus the base rate. | `analysis/patterns.py` |
| Sizing | Stop 0.5 ATR beyond the nearest support (or the setup's invalidation level), target at the next zone; shares = equity x risk% / (entry - stop), capped at a max position %. Size tier by confidence: full >= 75, half >= 60, none below. | `analysis/risk.py` |
| Report | Action, confidence (0-100), reasoning, trade plan; download as Markdown/JSON or send to a Slack/Discord webhook. | `analysis/engine.py`, `analysis/notify.py` |

**Long-only by default.** A bearish signal is reported as **EXIT** (close or reduce an existing long, no new
short). Tick "Allow short trades" in the settings to get short trade plans instead.

Confidence = 50 + 50 x weighted average of component scores in [-1, 1]
(signal quality 25%, trend alignment 20%, volume 15%, intraday 15%, fundamentals 15%,
historical edge 10%). Components that cannot be evaluated are dropped and the weights are re-normalised;
the report shows how much of the model was available. **The weights are a starting point; check them in the
Validate tab before relying on the score.**

**Validate**: replays the engine on every past day the selected setup fired, using only data available on
that day, and simulates the trade plan (entry at the next open, stop/target with gap handling, time exit).
Reports results in R (profit / planned risk) with a t-statistic, results per confidence bucket and threshold,
and whether each score component actually ranks outcomes better than a random score would. Use it to test
any signal setting across many tickers before trusting it (`analysis/validation.py`).

**Trade Journal** (US-dollar trades): upload an IBKR Flex Query trade export (.xlsx or .csv with CurrencyPrimary, Symbol,
TradeID, OrderID, TradeDate, Buy/Sell, Quantity, Price, Commission, OrderType; Date/Time optional). Trades in other
currencies and currency conversions are left out. The fills of each stock are grouped into round trips (from the first
buy, or short sale, to the sale that leaves no shares; a fill through zero is split), with P&L after IBKR's fees. The
tab shows the headline numbers (win rate against the break-even win rate, average win against average loss, profit
factor), cumulative P&L, a breakdown by holding time, exit order type, stock, month, long or short, adding to a losing
position, number of buys, position size or weekday, and the trade list; select a trade to see its fills on its price
bars, with a choice of 1, 5, 15 or 30-minute, hourly, daily or weekly bars (only those Yahoo still keeps for the
trade's dates: about 30 days of 1-minute bars, 60 days of 5 to 30-minute bars, two years of hourly bars). Under the
chart, a note records what would have improved the trade (place a stop with the entry, don't add to a losing position,
sell by the close, sell sooner, take profit at the target, use the standard size, skip the trade, hold the winner
longer, good trade, other), a comment and an optional dollar estimate; the notes are the last columns of the trade list.
**Improvement notes** totals them by action: stops, targets, sizes and time limits are replayed on the noted trades
with the values under What-if rules, "skip the trade" removes its P&L, and "hold the winner longer" / "other" add up
your estimates. Notes last while the app is open: download them as CSV and load them back next time (they are matched
to trades by stock and IBKR TradeID, so they also fit a newer export). Filters: entry dates, stocks, side (cash-like funds such as SGOV are left out by default).

**What-if rules** replay your own buys and sells on Yahoo's hourly bars (about two years) or 5-minute bars (about 60
days, hourly before that), with any of: a stop placed with the first buy (filled at the stop, or the open on a gap,
less a slippage), a profit target, no adding to a losing position (buys more than 0.2% below the first buy are skipped
and later sells close only what is held), the same dollar amount on every trade (the first order scaled to it), and a
time limit (sold at the close after N trading days). Your fills keep your commissions; new exits pay IBKR Pro Tiered.
The result is compared with your own on the same trades, with a chart of net P&L for stop distances from 1% to 10%.
Without trade times in the export, each fill is placed in the first bar of its day that traded at its price; stops are
checked before your own fills in a bar, and on the buy's own bar only count when the bar closes beyond the stop - both
the cautious choice. With no rule on, the replay gives back your actual P&L exactly (`analysis/trade_journal.py`).

**Day Breakout Rule**: the rule from the review of the 2026 IBKR trades, run mechanically on a list of tickers.
Long only: buy the first day a stock trades above its prior N-day high (default 10), filled at that level or at the
open on a gap up; at each close hold overnight only if the close is in the top third of the day's range (other
overnight rules: always sell at the close, or hold while the close is above an SMA/EMA of any period, default
SMA 20), with a time limit (default 60 days), and an optional SMA
trend filter. Fixed dollars per trade and flat fees per round trip. Results are split at a date into the period the
rule was fitted on and the check after it, with equity, monthly P&L, per-ticker results and the trade list
(`analysis/day_breakout.py`).

**First-bar day trade** (a signal rule in the Backtest tab): a day trade decided by the session's first intraday bar
(1, 5 or 15 minutes, chosen as the Timeframe). If that bar closes at least N points above its open (default 0, any
green bar) the day is a long day: buy at its close with the stop at its low, sized so a stop-out loses at most 10% of
the allocated capital (adjustable, and by default never more shares than the capital buys; the Account size is the
capital allocated to the stock). Other days the rule stays out, unless "Short on short days" is ticked: then a first
bar that closes at least N points below its open is shorted, the mirror image of the long trade. After ignoring the
next M bars (default 2; the stop still applies), sell everything on the chosen exit: **pullback** (a close below the
previous close sets the pullback; the next close below it sells, filled at that close or, as written, at the pullback
price) or **lower high** (the first bar whose high is below the previous bar's high sells at its close). Anything
still held is sold 5 minutes before the close. Costs are IBKR Pro commissions for US stocks (Tiered by default:
$0.0035 a share, min $0.35 an order, plus exchange, clearing and regulatory fees, about $1.30 a round trip on
$10,000) and a slippage per share (default 1 cent) on every fill. The Backtest shows its usual chart with the
day trades as signals. Yahoo keeps ~60 days of 5- and 15-minute bars and ~30 days of 1-minute bars; Signal Analysis
and Validate do not run this rule (`analysis/opening_bar.py`).

The first three tabs cover the market from the top down (`analysis/screener.py`, `analysis/signal_groups.py`,
`analysis/universe.py`):

**Stock Screener**: scans US stocks (S&P 500, Nasdaq-100, Dow Jones 30 or a custom list). Each condition row starts with a **signal group**, modelled on TradingView's
screener filters: Moving average, Index, Price, Chg %, Mkt cap, P/E, EPS dil growth, Div yield %, Sector,
Industry, Analyst rating, Perf %, Revenue growth, PEG, ROE, Beta, Recent / Upcoming earnings date. The inputs
after the group follow it (e.g. `Close Cross Above SMA 50`, `P/E between 0 and 30`, `Sector is any of Energy`,
`Earnings in the next 14 days`), and the results table adds a column for each group in use. Fundamentals come
from Yahoo's quote summary, fetched only when a condition needs them and kept for 12 hours. The settings can be
collapsed, and the screen can be limited to days when the Market Analysis filter passes. Results can be
downloaded as CSV; select a row to open that stock in Signal Analysis.

**Market Analysis** (US): trend of the main indexes (close vs short/medium/long SMAs, % from the 52-week high,
returns) and breadth of the S&P 500, Nasdaq-100 or Dow 30 (% of stocks above their medium/long SMA, % that set
a new 52-week high or low in the last N days), plus the VIX (latest close, level from calm to fear, 20-day
average, rank over the past year and a one-year chart). A market filter turns these into a PASS/FAIL verdict,
optionally requiring the VIX to be below a chosen level.

**Industry Analysis** (US): overlays the main index of each chosen industry (e.g. ^SOX for semiconductors, sector
SPDR ETFs such as XLK / XLF, ^NBI, ^BKX, ^DJT), optionally normalized to 100 at the start of the period (1M to
5Y), with a table of returns, trend and distance from the 52-week high. Optionally compares up to 5 leading
companies of one industry on price, MAs and quarterly revenue / net income trend.

**Stock Fundamentals** (any Yahoo ticker): five stacked panels on one date axis over 3 to 10 years. 1) Year-over-year
% change of quarterly revenue and EPS next to the daily price YoY %, with the rank correlation between growth and price
at several lags (price a quarter earlier, same quarter, a quarter later, a year later). 2) Quarterly revenue (SEC,
falling back to Yahoo) and 3) quarterly reported EPS, each with the next two quarters of analyst estimates as hatched
bars. 4) Trailing P/E with its median and 5) trailing PEG, with captions placing today's values in their own history
plus Yahoo's forward P/E and a forward PEG. Code in `analysis/valuation_chart.py`.

Below it, **What happened next**: at each check date (every day, week or month) it ranks the trailing P/E against every
trading day in the prior 3, 5 or 10 years (only EPS reported by then), and measures the total return over the next week
to 12 months minus SPY's. A scatter shows every check, with those near today's P/E percentile highlighted; a table
summarises them, counting how many checks do not overlap; and a walkthrough draws the close, trailing EPS, P/E window
and look-ahead return behind any one dot. Code in `analysis/what_happened_next.py`.

**Valuation Model** (any Yahoo ticker; opens on ASMVY): a block model of what a share is worth, drawn as a
diagram. Results and prices go in, an estimated price per share comes out, and every block shows the value it
produces. The model runs at two rates. On each earnings release: **income and cost map** (trailing revenue growth and
net margin) -> **earnings quality** (reported EPS of the last four quarters less a haircut) -> **scenario engine**
(next year's EPS in a bear, base and bull case) -> **risk weighting** (the weighted EPS). On each close: **rate
model** (the US policy rate from FRED, or your forward rate on the last day, turned into an N-year yield: the short
rate drifts back to a neutral rate, so only part of a rate change reaches a long yield) -> **multiple builder**
(median P/E of the peers and of the stock's own past, each moved by the yield change so that the earnings yield 1/P/E
rises point for point with it, plus or minus P/E points) -> **product** (EPS x acceptable P/E = price per share) ->
**market check** (the gap to the close, including the policy rate that would explain it). Hold blocks keep the
quarterly outputs until the next release. **Rate cases** price the stock under a few policy rates (hold, +0.25,
+0.50 by default) and weigh them by your probabilities into an expected model price.

The assumptions about the future sit together under **Forward assumptions** at the top of the settings: the
forward policy rate; a growth and margin table (Current = latest reported, Forward = your base case or the auto rule,
then the bull and bear adjustments in points; your Forward values apply from the latest release, earlier quarters
keep the auto rule); and an item table (Current % = the market-implied probability that alone makes the model price
equal the close, Forward %, bull and bear adjustments, sizes). An event item's EPS effect is worked out in each case
at that case's probability; its P/E effect is weighted over the cases. Beside each block they
change, the diagram shows **now** (today's data: today's rate, no items, the clean trailing EPS with no growth or
margin change) and **fwd** (with the assumptions), down to the price; a **Now vs forward** table under the headline
numbers sums it up, and the price chart adds the "now" price as a dotted line.

The P/E anchor's outside view is, by default, the **fundamental P/E**: the P/E the company's own revenue growth
(a year, over the last 3 years, within -50% and +300%: some companies grow over 100% a year) and gross margin justify.
Next year's earnings grow at that rate and the growth above a 3% terminal rate fades in log terms, halving every
half-life: 0.5 years at a gross margin of 20% or less, up to 2 years at 60% or more (pricing power keeps growth going).
The stream is discounted at the Rate model's yield plus a 4.5% equity risk premium. At a 4.3% yield and a 60%+ gross
margin: 8% growth gives about 19x, 30% about 28x, 100% about 71x, 300% about 340x; at an 18% gross margin 100% growth
gives about 21x. Under Forward assumptions a **P/E table** puts each input of the fundamental P/E next to your reasonable forward guess
(growth, growth half-life, equity risk premium; used from the latest release, blank = the history), and keeps a
**market premium** apart: a % on the P/E for what no fundamental explains (brand, scarcity, a story). Its Current
column shows how much the market pays over the model today; Forward is what you choose to accept (0 by default), so
the premium never hides inside a stretched growth rate.

The fundamental P/E also follows three **rules on data known at each date**, so they hold for the whole history:
growth for the P/E is halfway between the latest year's growth and the history's; steady growth (yearly growth
varying by 2 points or less over the last 12 releases) earns a half-life of up to 6 years even with a low gross
margin; and the risk premium is scaled by the stock's adjusted beta to the S&P 500 (0.67 x raw + 0.33, as data vendors
report it; SPY, weekly, 3 years), within 2.5% and 8%.
Each can be switched off in the Multiple builder settings.

A **Model check** under the headline numbers reads each stock's own data and lists where the model is likely off
(fallback data, a bear case that wipes out a thin margin, growth that changed pace, a rule switched off that the data
calls for, peers priced as a different business, a P/E held at the cap or floor, a large market premium) and suggests
settings, each marked as applying to every quarter (a rule) or from the latest release (a forward guess, e.g. halfway
to the analysts' expected growth). A table shows what **Apply the suggestions** will change, including the acceptable
P/E and model price before and after. The price itself is never used, so what is left shows up as the market premium.

The **Market premium model** runs by default for the selected stock, in two parts. Part 1 calibrates on history:
the ground truth is the trailing P/E the market paid (close / reported EPS of the last four quarters); the premium
is its log gap to the P/E the fundamentals justify (the fundamental P/E, on trailing earnings), and a ridge
regression explains it with fundamentals known at the time (revenue growth, its change of pace, the gross-margin
trend, the net margin, EPS growth), fitted walk-forward at each month-end on earlier months only. Part 2: today's
premium against the explained one says whether the close is on the rich or the cheap side, shown as a **2-3 year
signal** with the stock's own record (how cheap and rich months did 3, 12, 24 and 36 months later). The **next
quarter** is the close grown by a quarter of the yearly growth, with bear and bull prices at the 20th and 80th
percentile of this forecast's past errors, set each month from errors already known then.

Why: a walk-forward check on 39 large US stocks (2016-2026, about 4,400 stock-months) found that the premium does
not drift back within a quarter (assuming it did made the forecast worse than "no change"), and that the rich/cheap
gap said nothing about the next quarter or year but a little about the next 2-3 years (the cheapest fifth of months
beat the richest by 4-6 points). Rerun it from the Actions tab ("Validate the valuation model on real stocks").
The Model check and its Apply step stay as the update step.

The **Owner-earnings value** is a second opinion that never looks at the price (`analysis/owner_value.py`). Owner earnings
are net income + depreciation and other non-cash charges - upkeep - the extra working capital inflation needs. Upkeep is
depreciation raised by inflation over the assets' average age (accumulated depreciation / depreciation), and never more
than the company's 3-year average spending. The value is the payouts discounted at the N-year yield + 4.5 points (at least
8%), with payout = 1 - growth / return on capital, so growth adds value only when the return beats the required one. The
bear and bull cases move the owner margin by its own past swings: an unpredictable business gets a wide range. **Cheap** =
close below the bear value. The section also shows the return at today's price, the growth that price needs and whether
the two models agree. Results come from SEC filings as they stood on each filing date (a restatement counts only from its own
filing); a foreign filer uses Yahoo's last 4-5 fiscal years, today only. Banks and insurers have no owner value.

**Is it better when both say cheap? Not proven.** The rules were fixed before the run and nothing was tuned on returns: 290
non-financial members of the S&P 500 of January 2014, monthly from December 2015 to November 2026, bought the next day,
dividends included, against the average of all stocks over the same months (`scripts/validate_owner_value.py`,
`analysis/cheap_signals.py`):

| Return less the average stock's, points | 12 months | 24 months | 36 months |
|---|---|---|---|
| Both say cheap | -0.9 (t -0.2) | +7.7 (t 0.8) | +6.5 (t 0.8) |
| Market model only | -1.2 (t -0.8) | -2.0 (t -0.8) | +2.8 (t 0.9) |
| Owner value only | -4.5 (t -2.0) | +0.3 (t 0.1) | -12.4 (t -1.9) |
| Neither | +2.7 (t 1.1) | +1.0 (t 0.8) | +0.1 (t 0.2) |
| Both less market model only | +0.3 (t 0.1) | +9.7 (t 0.9) | +3.6 (t 0.3) |

* The 24-month lead comes from a few big winners: only 40% of these stock-months beat the average, the same as with the
  market model alone, and the lead was 21.6 points in one random half of the stocks and 2.9 in the other.
* 'Both less owner value only' at 36 months stands out (+18.8, t 3.4), but only two separate 3-year periods fit in the test and it is
  one of many comparisons, so it is not evidence yet.
* Owner value on its own did not pay: its cheap stocks trailed by 4.6 points after a year (t -2.0).
* On these 290 stocks the market model's cheapest fifth beat its richest by 8.1 points after 36 months (t 1.9) and by nothing
  after 24, weaker than the earlier 39-stock check at two years.
* Limits: 120 of the 500 companies have no prices any more (taken over or failed); the market model's inputs are the latest
  restated results, not those of the day; after a spin-off the last 12 months still include the part that left.

Rerun: Actions > "Validate the valuation model on real stocks" > check = `owner` (about 40 minutes; a number or tickers in
`limit` gives a data check only, without returns).

The **Textbook models for comparison** (`analysis/textbook_models.py`) are a reference only, not backtested: a two-stage DCF
(free cash flow at the WACC, less net debt) and a residual income value, on the same yield and risk premium as this app's model.
The DCF starts from operating cash flow less all capital spending, plus interest after tax (unless an IFRS filer books interest
under financing, where the cash flow is already before it); the owner-earnings value takes off only upkeep and charges
growth separately, so the two can differ widely for a company that is investing heavily.

"Last quarter" in the Last quarter vs forward table and beside the blocks ("last Q") is the last four quarters'
results at today's rate, with no forward assumption. The peers' median P/E is still available as the outside view; the rest of the anchor can come from
the stock's own P/E history.

With the **Forward** P/E basis, past forward P/Es carry no hindsight: before the latest report they use the trailing
EPS grown by half of its past year's growth (within -20% and +100% by default, settable in the Multiple builder so
a fast grower is not cut to an ordinary one) or, when trailing EPS is below its 3-year average, half of the gap
back (whichever is higher, as the market values a cyclical in a slump), not the EPS reported later, which would make the past P/E collapse
before a boom and explode before a slump. Analyst estimates are used from the latest report on; the data note
compares the rule's growth with the analysts' on that day, to help tune it. A peer P/E above the P/E cap (earnings
near zero) sits out that day's peer median, like a loss; the Multiple builder's inspector charts each peer's P/E.

Inputs are signals (results, prices, the risk and product register); everything you choose is a parameter of the
block that owns it, set in the settings: the EPS haircut, the growth and margin of each case, the scenario weights,
the P/E look-back and peer share, the materiality bar. Tap a block (or pick it under the diagram) to see its
parameters and each of its input and output signals over time, quarterly ones as steps and daily ones as lines.

The **risk and product register** is an editable table. Each item enters once: an event inside the forecast year
changes earnings by probability x EPS impact; a general risk, or anything beyond the horizon, changes the P/E by its
points. The **item tracker** counts how often Yahoo's latest stories mention each item's keywords, flags modelled
items no story mentions, and lists the stories no item explains, which can be parked as new items; the **triage
gate** keeps an item out of the price until it is marked Modelled, sized and above the materiality bar. A change log
records each edit with the model price before and after, and the register can be saved and loaded as CSV.

**Market check: what the price implies** solves the model backwards: for every dial (bear weight, growth, margin,
EPS haircut, acceptable P/E, each item's probability or P/E points, parked items included) the value that would make
the model price equal the close with everything else unchanged, marked plausible, a stretch or impossible on its
own. The history chart shows the model price and its bear-to-bull range against the close; each day uses only
results released by then, while the parameters and register are today's. ASMVY loads a preset from a worked example
(peers BESIY, KLIC, AMAT, COHU, CAMT; a typed-in EPS per ADR because Yahoo reports the company in Hong Kong dollars).
An estimate from stated assumptions, not investment advice. Code in `analysis/valuation_model.py` and
`analysis/model_diagram.py`.

**Semicon Supply Chain** (US-listed companies only): a bottom-up graph of the semiconductor supply chain behind
an end market: **Mobile devices**, **AI / data center**, **Automotive**, or **All end markets** merged into one graph
(which shows where the chains meet, e.g. TSM and ASML). Columns run from the end market (and system makers such as
DELL, SMCI, ANET) through chips and components, memory, fabs and packaging, to tools, software and materials; a line
means the left company buys from the right one. Each company shows a node metric (3-month return by default, also
1m/6m/YTD/1y return or % from the 52-week high) as its label and color. Hover a company or a line for details; tap or
click a company (or pick it under the graph) to highlight everything upstream and downstream of it and open its
detail panel: who it buys from and sells to, its price over the last year against ^SOX, and quarterly revenue. The
chains and their links are curated by hand in `analysis/supply_chain.py` (`CHAINS`).

US index members come from Wikipedia (S&P 500 falls back to a public CSV).

The tool never places orders. The report is the gate before you execute.


## What validation found (October 2026)

Every number below comes from the Validate tab's walk-forward replay (signals use only data available on the
day, trades enter at the next open, 20-bar maximum hold, R measured against the planned risk). Each signal is
compared with five random entry days in the same stock and period that copy its stop and target distances,
so market drift and the exit rules are netted out.

Rules were fixed before testing. Results were checked on a design set (AAPL MSFT NVDA AMZN META GOOGL JPM XOM
KO COST UNH CAT), confirmed on a holdout set of 20 other large US stocks, and in two periods (2016-21, 2022-26).

**Long trades the engine would take - edge over matched random entries:**

| Setup | Stocks | 2016-21 | 2022-26 |
|---|---|---|---|
| Breakout | design | -0.03R (t -0.3) | -0.03R (t -0.3) |
| Breakout | holdout | -0.03R (t -0.3) | -0.26R (t -2.5) |
| Pullback | design | -0.03R (t -0.7) | -0.02R (t -0.4) |
| Pullback | holdout | -0.08R (t -2.7) | -0.10R (t -2.2) |

* **No setup beat random entries.** Raw results look positive (pullbacks earned +0.20R per trade in
  2016-21 on the design set), but random days with the same stops and targets did as well or better - the
  profit came from a rising market, not from the signal timing.
* **The confidence score and its components did not rank outcomes** consistently better than a random score.
  The weights were therefore not re-tuned: fitting them to this data would only fit noise.
* **Bearish signals were poor exit signals.** In all eight cells (2 setups x 2 stock sets x 2 periods) the stock
  rose *more* in the 10 bars after a bearish signal than after an average day.
* That pattern suggested a **reversal** rule (buy a 20-bar breakdown inside an uptrend). Tested afterwards on 20
  fresh stocks (QCOM IBM GE AMGN GS MS BLK SBUX MCD LOW ABT TMO DHR NEE LIN UPS MMM AXP SPGI ISRG), it was **not
  confirmed**: +0.11R (t 1.2) in 2016-21 and -0.10R (t -0.8) in 2022-26 versus random entries.

**What this means:** the data, levels, sizing, reports and validation work as designed, but none of the
built-in signal rules has a demonstrated edge on large US stocks. Use the Signal Analysis tab as a structured
checklist and risk calculator, and require any rule you add or tune to show a positive edge versus random
(|t| >= 2) on tickers and years you did not tune it on. Limits of this study: large US stocks only, daily bars
(the intraday trigger cannot be replayed beyond ~60 days of Yahoo data), no commissions or slippage.

## Saved settings

Every setting (all tabs, including each Valuation Model ticker's boxes, the Portfolio holdings and the screener
conditions) is saved as you change it and put back when a new session starts, so it survives an app reboot.
Downloaded data, results, uploaded files and the password are not saved (`analysis/settings_store.py`).

- **In a private GitHub repository** (same settings on every device), when the app's Secrets have
  `[settings_github]`. Each change is a commit, so **Saved settings > Go back to the settings of** can load the
  last save of any of the past 60 days (`analysis/cloud_settings.py`).
- **In the browser** (localStorage) always, as a backup and when no repository is set up.

**Saved settings > Reset all settings to defaults** starts over.

Setup for the GitHub copy (once):

1. Create a **private** repository, e.g. `backtester-settings`, with a README so it has a `main` branch. (This
   app's own repository is public: do not keep settings such as the account size there.)
2. GitHub > Settings > Developer settings > Fine-grained tokens > Generate new token: Repository access = only
   that repository; Permissions > Contents = Read and write. Pick an expiry and renew it before then.
3. Streamlit Community Cloud > the app > Manage app > Settings > Secrets, add:

   ```toml
   [settings_github]
   token = "github_pat_..."
   repo = "kelvindev2017/backtester-settings"
   ```

   Optional: `branch` (default `main`) and `path` (default `settings/latest.txt`).

## Secrets

Configure in Streamlit Cloud (App settings -> Secrets), or locally in `.streamlit/secrets.toml` (not committed):

```toml
password = "..."
SEC_USER_AGENT = "YourApp/1.0 you@example.com"
ALERT_WEBHOOK_URL = "https://hooks.slack.com/services/..."   # optional
```

## Data limitations (Yahoo Finance)

* 5-minute bars only go back ~60 days, so the intraday trigger can be evaluated live but not backtested over years.
* Point-in-time fields (forward P/E, Yahoo PEG) describe *today*; they are skipped when the analysis date is historical.
* "Reported EPS" from Yahoo is usually adjusted (non-GAAP) EPS, so P/E can differ from GAAP P/E.

## Development

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
streamlit run App.py
```

`tests/test_app_smoke.py` runs the whole app headlessly with Yahoo and SEC replaced by synthetic data.
