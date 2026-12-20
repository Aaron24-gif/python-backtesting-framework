# Migration map: historical interfaces → madp_engine

The historical engines stay where they are, read-only. Replays reach them through bounded adapters that
import the original modules unmodified and wrap one function at a time (see `docs/REPLAY_PROTOCOL.md`).
This table says which successor piece replaces each historical interface for **new** work, and which old
behaviour is kept only as a forensic toggle.

| Historical interface (P/...) | What it did | Successor | Forensic toggle |
|---|---|---|---|
| `framework.py::run` (`entry_type`, `sl_first`, `min_unit_spreads`) | signals → fills → R, market / at_price / limit / stop | `orders.simulate(Bars, Order)` + `economics.ledger` | `legacy=("L4_skip_fill_bar",)` |
| `framework.py` two-spread stop floor | rejects stops tighter than 2 spreads | explicit `Order.stop` validity + cost/risk report; floors are strategy rules, not engine conventions | — |
| `gauntlet/core.py::_fill`, `resolve` | next-open or level fills, adverse-first race, stop at level | `orders.simulate` (gap stops at the open) | `legacy=("L5_gap_at_level",)` |
| `gauntlet/run.py` random-clock placebo, decided-only binomial | screen pass/fail | `inference.placebo_percentile` on a matched opportunity set; unresolved rows kept | — |
| `cfd_batch20_v1/engine.py::M1`, `load` (TG/MT5 caches, spread fill) | bid M1 + spread, causal ffill then full-sample median | `bars.Bars` + `manifest.bounded_check` + `economics.causal_spread_fill(max_age)` | `legacy.conventions.L7_fill_spread_fullsample` |
| `cfd_batch20_v1/engine.py::mkt_fill`, `mkt_exit` | open fills with `STRESS["delay"]` | `Order(kind="market", delay=k)` | — |
| `cfd_batch20_v1/engine.py::entry_stop_fill`, `entry_limit_fill` | first touch on [a, b), level or open | `Order(kind="stop"/"limit", activate, expire, delay)` | `legacy=("L3_inert_delay",)` |
| `cfd_batch20_v1/engine.py::scan` | first SL/TP from index a, gaps at the open for both | exit loop in `orders.simulate` (fill-bar rule, target cap) | `legacy=("L8_target_gap_at_open",)` |
| `cfd_batch20_v1/score.py` paired weekly control, ΔSharpe, caps | book gates | `portfolio.mtm_equity`, `drawdown`, `ExposureLimit`, `inference.week_block_bootstrap` (exact reps) | — |
| `ema_vwap_tournament_v1/common.py::cost_model` | swap/commission in bp at the last price | `economics.CostModel` + `ledger(fx_at_trade=...)` (trade-date rate) | — |
| `geometry/analyse.py::perm_max_t` | Westfall–Young null with tiled weights | `inference.max_stat_null` (repeat weights, scalar parity) | `legacy.conventions.L1_group_sums_tile` |
| `qr/devstore.py`, `session_state_v1` store builder | server → UTC with EU DST | `clock.tg_server_to_utc` / `apply_tg_clock` (once, recorded) | `legacy.conventions.L2_eu_rule_server_to_utc` |
| `substack_leads_v1/common.py::devstore_true_utc` | repairs devstore UTC | `clock.verify_corrected` checks a stored corrected array against its server stamps | — |
| `sleeve4/entropy.py::shannon_entropy` | equal-frequency Shannon | `entropy.shannon_fixed_edges` (edges fixed outside the window); `perm_entropy` reports ties | `legacy.conventions.L6_shannon_equalfreq` |
| `tbd_audit_v1/xexec.py::stop_fill`, `exits_after` | delay-honouring stop fill, conservative entry minute | `orders.simulate` (same conventions, plus target cap) | — |
| study-specific `freeze.py` / `FREEZE.json` | file hashes before scoring | replay `FREEZE_<family>.json` written by the run harness (never overwritten) | — |
| stores built with the EU rule (stamps already converted to UTC) | EU-rule UTC kept in the store | `clock.eu_rule_utc_to_true_utc` (rebuild server wall, then NY + 7 h; shift is 0 or 3600 s) | — |
| standalone scripts that localise server time as `Europe/Athens` | session windows on the EU clock | load server stamps, then `clock.tg_server_to_utc` | `legacy.conventions.L2_eu_rule_server_to_utc` |
| standalone limit-entry loops that scan from the fill minute, stop first | fill-minute target credited | `orders.simulate` (fill bar adverse, target not credited; alternative flagged) | `legacy=("L9_fill_bar_stop_then_target",)` |
| decisions that cannot be replayed (no runnable code or no eligible input) | — | `bounds.ledger_bound` on the published ledger, for capped outcomes only | — |

Strategy definitions (signals, windows, parameters) stay in each study. The successor only owns engine
conventions: clock, availability, fills, costs, inference and book accounting.
