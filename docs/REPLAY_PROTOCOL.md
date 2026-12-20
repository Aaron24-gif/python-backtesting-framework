# Counterfactual replay protocol (MADP-A01 Stage 3)

## Boundaries

- Inputs: only physically bounded, previously exposed data, cut at the earlier of the study's own cutoff and
  2026-05-21 23:59:59 New York (TG) or UTC (Trial10). An input whose last stamp passes the cutoff is refused,
  never sliced. The nine sealed series, every later block and every unused study-specific holdout stay closed.
- Historical code is imported **read-only and unmodified** by path. An adapter may wrap a single function and
  must call the original inside the wrapper. No historical file, freeze, ledger or table is written.
- Spent later windows are not recomputed; their released summaries are cited.
- No scored outcome before the family freeze. Pre-freeze QA runs on synthetic data only.

## Per family

1. **Freeze** `FREEZE_<family>.json` (sha256 of the adapter, the historical sources, the inputs, the frozen spec
   and the engine commit). It is never overwritten. A code change after freezing is a numbered amendment with a
   stated reason, written before the rerun.
2. **A, historical reproduction.** Saved event IDs, counts, side, timestamps, prices, exits, costs and gates must
   match: discrete fields exactly, numbers within 1e-9 (or the printed rounding interval for printed-only
   figures). If A fails, the first divergence is isolated and no causal attribution is made.
3. **B, single correction.** Change only the implicated engine behaviour; every parameter stays. Report
   added / removed / altered events by reason. For interacting repairs run each alone and then together.
4. **C, all verified corrections.** Apply the original gates. Score today's standards separately. A historical
   stage never reached is recorded as untested; an unused holdout is never opened to complete it.

A false rejection is attributed only if A reproduces the rejection, B (or a documented interaction) explains it,
and C clears the failed gates with no independent blocker. A new pass on old data is exploratory internal
evidence. Results that depend on unknown fills are bounded and classified inconclusive.

## Adapters in this repository

`replays/` holds the three wave-1 adapters (geometry null, nas_pm_breakout F1 clock, TradeByData resting
stops). Each takes the historical tree as an argument and writes to an output directory given on the command
line. Outputs (ledgers, diffs, metrics) are private and are not committed.

```
python -I replays/replay_geometry.py <historical_root> <out_dir> [--synthetic]
python -I replays/replay_naspm.py    <historical_root> <out_dir> [--synthetic]
python -I replays/replay_tbd_rest.py <historical_root> <out_dir> [--synthetic]
python -I replays/check_d6_patch.py  <historical_root>
```

Pinned versions for replays: `requirements-madp.txt`. Run one replay at a time: the historical loaders hold a full instrument in memory.

**Provenance note.** These are the frozen adapters, byte-identical to the private run copies except one line
in `replay_geometry.py`: the engine import path now points at this repository root instead of a local
checkout path. `replay_tbd_rest.py` and `check_d6_patch.py` are the amended versions (amendment
`1e69947fadbccf04`: precedence fix when `stop is None`; no outcome had been written before the fix).
