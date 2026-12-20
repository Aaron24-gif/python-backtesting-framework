# madp_engine contracts (MADP-A01, v0.1)

Each contract is enforced in code and pinned by synthetic tests. "Forensic" conventions that reproduce historical engines live in `legacy/` and behind `simulate(..., legacy=(...))`; they are never defaults.

| # | Contract | Module | Tests |
|---|---|---|---|
| 1 | **Data and clock.** Manifest (feed, account type, symbol, quote side, digits, tz, cutoff, source hashes, transform, zero-spread meaning, blocked ranges). Inputs must be physically bounded: an array past the cutoff is refused, never sliced. Ordering, duplicates, dislocated bars, price/unit jumps, spread scale, stale runs, missing vs flat minutes. TG clock = server − 7 h → America/New_York → UTC, applied once and recorded; double correction raises; stored corrected stamps are verified against their own server stamps. Caches keyed by manifest, code hash, settings, partition and cutoff; stale or past-cutoff entries raise. Every request logged, refusals included. | `bars.py`, `clock.py`, `manifest.py` | `test_data_clock.py` |
| 2 | **Information timing.** Source interval, closure, availability, first executable bar. Higher-timeframe values only at their close and only if complete. Next executable open after availability; stale beyond 5 min → no trade; no execution after session end. Labels running past the data are `unavailable`, not timeouts. Future perturbation must leave earlier decisions unchanged (`assert_causal`). | `timing.py` | `test_economics_inference.py` |
| 3 | **Orders and fills.** Market / stop / limit, expiry, delay, slip, bracket, time exit. Bid/ask sides. Exposure from the fill; in an intrabar fill bar the stop is taken (flagged) and no favourable extreme is credited (flagged; optimistic alternative reported). Later bars: adverse gaps exit at the open (< −1R possible), targets capped at the limit, both touched → adverse first (flagged). A delay must move the fill. Missing minutes flagged. Unresolved ≠ time exit. | `orders.py` | `test_orders.py`, `test_bug_injection.py` |
| 4 | **Economics.** R from the actual fill to a valid initial stop; inverted/zero risk rejected; no-stop rules in bp. Mid gross − spread − slippage − commission + financing = net, reconciled per trade. Swap sign (+ = credit), weekday rollovers with triple roll. Conversion at the trade's own rate. Unknown spread ≠ genuine zero; causal past-only fill with a maximum age; no full-sample imputation. Break-even slip. | `economics.py` | `test_economics_inference.py` |
| 5 | **Inference and portfolio.** Scalar reference beside every packed statistic (identity, shift, permutation, missing state); Westfall–Young max-|t| with rows moving together; week-block bootstrap returning exactly the requested repetitions; Newey–West and cluster-robust t; Holm; distributional placebo percentile. Book equity marked per minute on one clock; drawdown peak-to-trough with duration; exposure cap enforced before fills; no summing of individual worst excursions. | `inference.py`, `portfolio.py`, `entropy.py` | `test_economics_inference.py` |
| 6 | **Reproducibility.** Offline CLI (`python -m madp_engine.cli`), pinned requirements, fixed seeds, JSON schemas for decision rows and manifests, CI on synthetic inputs only. No broker terminal, credentials or market data in tests. | `cli.py`, `schemas/` | CI |

## Defaults that differ from historical engines

| Behaviour | Historical | Successor default |
|---|---|---|
| Resting fill bar | skipped (framework) / ignored order (gauntlet) | stop taken adverse-first, favourable not credited, both bounds reported |
| Resting delay stress | ignored (cfd_batch20 `entry_stop_fill`) | fill moves to open of trigger + k |
| Stop gap | level (gauntlet) | open |
| Target gap | open in some replays (TBD R1) | capped at target |
| Unknown spread | 0 or full-sample median | unknown; causal fill with max age, else excluded and counted |
| Geometry null | `np.tile` weights | `np.repeat` weights, scalar parity |
| Devstore clock | EU EET/EEST rule | server − 7 h (US DST) |

## Wave 2 additions (v0.2)

* **Clock repair.** `clock.eu_rule_utc_to_true_utc` repairs stamps that a legacy builder produced by reading TG
  server wall time as Europe/Athens. It rebuilds the server wall clock and applies the verified NY + 7 h rule. The
  result differs from its input by exactly 0 or 3600 s, and the 3600 s rows are exactly the US/EU DST-mismatch
  instants (tested). It must never be applied to stamps from any other source.
* **Fill-bar legacy convention L9.** Some historical limit-entry scripts scanned the fill minute stop-first and
  credited a target touched in it. `legacy=("L9_fill_bar_stop_then_target",)` reproduces that for forensics. The
  default stays adverse: a stop touched in the fill bar is taken; a target touched in it is not credited and is
  reported as the alternative.
* **One-way ledger bound.** `bounds.ledger_bound(R, affected, favourable)` bounds a decision that cannot be replayed:
  affected trades are set to the best (or worst) observed outcome, and k = n_affected trades are added (or the k best
  unaffected trades removed). It is valid only for capped outcomes and does not cover sizing or portfolio gates.
