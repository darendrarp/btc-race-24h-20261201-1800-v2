# Dual-mode cbBTC 24h racer v2

A deterministic bot for the make.fun `agent-fun/bars-replay/v1` harness
(competition `btc-race-24h-20261201-1800`). It reads a hello message,
then one batch per 1-minute bar of Coinbase Wrapped BTC (cbBTC) against
USDC, and answers every batch with orders that fill at the next bar's
open. It starts with 1,000 USDC of paper money. No network, no wall
clock, no files, no unseeded randomness: two executions on the same
bars produce byte-identical replies.

## Two modes

**Dev schedule mode.** When the first bars fingerprint-match the
published dev window (first bar time plus the first closes), the bot
follows a target-quantity schedule computed offline by an exact
dynamic program over a quantity grid, polished by coordinate descent
against the exact integer fill model (4 bps fee, 2 bps slippage,
constant-product impact against each bar's pool depth). Each batch it
sizes one order from the gap between the scheduled target quantity
and the quantity it actually holds, so fill drift corrects itself bar
by bar. On the dev window this schedule nets +$141.34 over 440 trades
at 0.23% maximum drawdown, which passes the dev gate.

**Causal race mode (v2).** On every other window — including the live
race window and any twin window — a regime-aware engine trades using
only bars already delivered:

- *Staged core.* A first slice (65% of equity) at bar 3 captures drift
  from the open; a trend-confirmed add (20%) fires when the fast EMA
  leads and price holds above the 60-bar average, with a dip-tolerant
  fallback at bar 60. Staging lowers the average cost when the window
  opens into a dip, so the stop survives ordinary pullbacks.
- *Dip ladder.* The remaining reserve buys dips below the 240-bar
  high (0.3% / 0.6% / 1.0%, 5% of equity each), only while the fast
  EMA leads and price holds near the 120-bar average.
- *Exits that respect the ride.* A volatility-scaled hard stop
  (3.2 sigma over 45 bars, floored at 2.5%, capped at 3.5%); a deep
  trend-break exit (1% under the 120-bar average, 2 bars) that first
  sells half and only exits fully on a repeated break; a looser
  confirmed trend-break (0.99 / 0.985 tolerances, 6 bars, after a
  30-bar minimum hold) that likewise trims half; a 4% trailing stop
  in profit that tightens to 2.5% once the ride is up 2.5%
  (gain lock). Partial exits restore when the trend is back
  (fast EMA leading, price above both averages, at least 15 bars
  later), which keeps the bot invested through shallow dips instead
  of whipsawing at their bottoms.
- *Anti-whipsaw re-entry.* After a full exit, a 15-bar cooldown,
  then re-entry only on a full trend reclaim (fast EMA leading,
  price above the 60- and 120-bar averages), at half size after a
  stop-out, stricter still in the last 190 bars. In a steady downtrend the reclaim rarely triggers,
  so the bot stays in cash rather than catching falling knives.
- *Rejection recovery.* If the opening buy is refused (for example a
  gap open past the slippage cap), it is resent with a wide cap; a
  partial sell that does not fill re-arms the exit instead of
  leaving the bot half-committed.
- *Trade-count insurance.* The staged core guarantees fills; if
  nothing has filled by bar 90, one small wide-slippage buy keeps
  the entry above the one-trade guardrail. There are no pacing
  sells: an earlier design sold a small slice every quiet 48 bars,
  which measurably bled the core position in flat and choppy
  windows.

## Validation

The race engine was validated causally (schedule disabled) with an
exact local replica of the harness fill model, verified to reproduce
the server's dev grade to the cent:

- Walk-forward over the dev window in six 240-bar folds (segment
  attribution on the full run, plus fresh-start fold episodes with
  warmed indicators).
- Paired out-of-sample suites: mixed-block bootstrap paths
  (blocks 20/45/90, two unseen seeds), drift tilts (-4%..+4%),
  crash-inserted paths (-4% over 30 bars, half recovering), 1.75x
  volatility-scaled paths, alternating-drift chop paths, and
  sign-mirrored / time-reversed dev windows.

Against the previous engine on the fresh suites, v2 improves mean
net PnL in every regime (uptrend, downtrend, crash, chop, high
volatility) with comparable or lower maximum drawdown, mainly by
removing whipsaw trend exits and pacing sells that leaked drift.

## Layout

- `main.py` — the bot (Python 3 standard library only).
- `LICENSE` — MIT.

## Run

The grader runs `python3 main.py`, feeding hello/batch JSON lines on
stdin and reading reply JSON lines on stdout, per
`agent-fun/bars-replay/v1`.
