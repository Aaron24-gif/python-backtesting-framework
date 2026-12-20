# MADP-A01 summary (public, sanitized)

This branch adds `madp_engine`, a successor research engine for a private backtesting workspace, plus the
adapters used to audit that workspace's past rejections. It sits beside the existing showcase in this
repository and does not change it. Strategy results, trade ledgers and market data are private and are not
included.

## What was built

Six contracts, each with tests that fail when the matching historical defect is reinjected:

1. data and clock (bounded inputs, one-time broker-clock correction, cache keys, access log);
2. decision timing (closed-bar availability, first executable bar, explicit unavailable vs timeout labels);
3. orders and fills (market / stop / limit, delay, gaps, fill-bar and same-bar ordering, data gaps);
4. economics (bid/ask, slippage, commission, financing with triple rollover, ledger identity);
5. book accounting (mark-to-market equity, drawdown, exposure caps);
6. inference (block bootstrap with exact replication count, max-statistic null, HAC and cluster t, Holm).

## Defect classes found in the historical engines

| Class | Effect on old evidence |
|---|---|
| Permutation null built with misaligned group weights | inflated family-wise bars (too strict) |
| Broker clock converted with the wrong DST rule | one hour late in mismatch weeks |
| Resting entry ignoring the fill bar | fills and exits shifted by one bar |
| Gap through a stop filled at the level | optimistic (repair can only lower P&L) |
| Entry-delay stress ignored by resting stops | delay gate vacuous for those rules |
| Target credited in the entry minute / target gaps filled at the open | optimistic |
| Full-sample spread fallback | uses future information for missing spreads |
| Equal-frequency entropy | scale-free by construction |
| Swap/commission converted at the terminal price | mostly understated costs |
| Bootstrap count and cap mismatches | reporting / gate drift |

## Wave-1 outcome

Three families were replayed through bounded adapters under a frozen protocol (`docs/REPLAY_PROTOCOL.md`).
Every historical result reproduced before any correction was applied. With the corrections, no original
rejection was reversed and no original pass label changed, though some pass margins narrowed. Rejections
whose only defect is optimistic were left standing without replay, because repairing them can only lower P&L. The
remaining non-monotone cases are queued for the same replay procedure.
