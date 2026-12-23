# Live Football Odds Study — Kalshi

Tests the hypothesis: *when a heavy favorite is losing, their live price doesn't fall
far enough, so the leading underdog is good value.*

**Result: the hypothesis is backwards.** When a heavy favorite falls behind, Kalshi's
price falls **too far**, not too little. Buying the leading underdog is a statistically
significant loser.

## Data

| | NFL | College |
|---|---|---|
| Series | `KXNFLGAME` | `KXNCAAFGAME` |
| Games | 117 | 574 |
| In-game observations | 18,779 | 73,237 |
| Window | 2026-10-26 .. 2026-12-21 | 2026-10-27 .. 2026-12-22 |

Each observation is one play, joined to the Kalshi 1-minute candle covering that play's
wallclock timestamp.

- **Prices**: Kalshi `candlesticks` endpoint, `period_interval=1` (1-minute OHLC plus
  `yes_bid` / `yes_ask`). Kalshi prunes settled market data after roughly 8 weeks, so this
  window is all that was retrievable. **The CSVs here cannot be re-downloaded.**
- **Game state**: ESPN play-by-play (`drives.previous[].plays[]`) for score, quarter,
  clock and `wallclock`; `winprobability` for ESPN's model; `pickcenter` for the
  pregame spread.
- **Outcome**: Kalshi market settlement (`result`).
- **Pregame favorite**: the Kalshi price in the last priced candle before kickoff — the
  market's own prior, not a third-party line.

### Validation
For all 691 games the final play's score agrees with Kalshi's settlement result
(0 disagreements), confirming home/away orientation — important because college teams
are matched to ESPN by fuzzy name matching (95% match rate, ambiguous matches dropped).

## Files

| File | What |
|---|---|
| `collect.py` | NFL collector |
| `collect_cfb.py` | College collector (name-based ESPN matching) |
| `fetch_markets.py` | Pulls settled market list from Kalshi |
| `analyze2.py` | Calibration + focal test + strategy backtest |
| `robust.py` | Liquidity split, exact-scenario table, base rates |
| `robust2.py` | Overreaction trade, calibration by size of price drop |
| `nfl_live_odds.csv`, `cfb_live_odds.csv` | The joined datasets |
| `results_*.txt` | Saved output of each script |

Run: `python3 analyze2.py nfl_live_odds.csv:NFL cfb_live_odds.csv:CFB`

## Method notes

- `gap = mean(price) - mean(realized outcome)`, in percentage points. **Negative = priced
  too low.** Confidence intervals are cluster bootstraps resampling whole games, because
  minutes within a game are heavily autocorrelated.
- Buying the underdog is executed as buying **No** on the favorite's market at
  `1 - yes_bid`, which is a real executable price, not a synthetic one.
- Backtests take one bet per game at the first qualifying minute, pay the offer, include
  the taker fee `0.07 * P * (1-P)`, and hold to settlement (no settlement fee).

## Headline numbers

Calibration by how far the favorite's price has fallen (pregame favorite >= 70c):

| Price drop | Games | Priced | Realized | Gap | 95% CI |
|---|---|---|---|---|---|
| none | 363 | 0.895 | 0.873 | +2.2 | [-1.5, +6.4] |
| 0-10c | 351 | 0.780 | 0.776 | +0.4 | [-4.8, +5.9] |
| 10-20c | 218 | 0.659 | 0.702 | -4.3 | [-11.4, +3.3] |
| 20-30c | 147 | 0.559 | 0.669 | **-11.1** | **[-19.6, -1.6]** |
| 30-45c | 120 | 0.415 | 0.504 | -8.9 | [-19.3, +2.1] |
| 45c+ | 90 | 0.182 | 0.244 | -6.2 | [-18.0, +3.7] |

Buying the leading underdog, pregame favorite >= 80c that has dropped >= 25c:
**ROI -31.4%, 95% CI [-57.7, -4.9]** over 53 bets.

## Caveats

- One partial season. 8-week retention window; the pre-November 2026 history is gone.
- The effect grows with spread width (-8.0pp at 1c spreads, -25.4pp at 5c+), so part of it
  is illiquidity. Restricted to liquid books the mirror trade is only +5.1%, CI
  [-22.5, +29.1] — i.e. no demonstrable edge once you can actually get filled.
- Entry uses the candle close of the minute containing the qualifying play; intra-minute
  slippage is not modelled.
- Fees used here: taker = `roundup(0.07 * C * P * (1-P))`, corroborated across multiple
  secondary sources citing Kalshi's schedule effective 2026-07-07. NFL game markets are among
  the ~129 series that also charge a **maker** fee, at coefficient `0.0175` (one quarter of
  taker), charged only when a resting order fills. kalshi.com rate-limits automated requests,
  so this was not read from the official PDF — confirm before sizing.
- Because the maker rate is a quarter of the taker rate, any edge here is far more likely to
  survive by resting a bid than by crossing the spread. The backtests in this study all pay
  the taker fee and cross, so they are the pessimistic case.
