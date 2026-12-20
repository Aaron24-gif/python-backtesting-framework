"""Trade economics with every cost line shown separately (contract 4).

Identity, in price units per unit of size, for a filled and resolved trade:

    mid_gross  - spread  - slippage  - commission  + financing  ==  net

* mid_gross   : side * (exit_mid - entry_mid)
* spread      : half spread paid at entry + half at exit (from the bar spreads used)
* slippage    : the adverse price units added to the fill and to stop/time exits
* commission  : per unit round trip, in price units (converted at the trade's own date)
* financing   : signed broker swap per rollover crossed; positive = credit; triple roll on
                the declared weekday

R is net / risk, where risk is |actual fill - initial stop|. Rules without a stop are
reported in basis points of the entry mid instead. Nothing is imputed from the full sample:
a cost input that is unknown at the trade's time leaves the trade's net unknown.
"""
from __future__ import annotations

from datetime import timedelta

from dataclasses import dataclass

import numpy as np

import pandas as pd

from .tz import naive

from .orders import Result


@dataclass(frozen=True)
class CostModel:
    commission_rt: float = 0.0        # price units per unit, round trip, in INSTRUMENT currency
    swap_long: float = 0.0            # price units per unit per night (+ = credit)
    swap_short: float = 0.0
    triple_weekday: int = 2           # Monday=0; Wednesday triple roll by default
    rollover_hm: tuple[int, int] = (17, 0)   # NY wall clock of the daily rollover
    source: str = "assumed"           # "measured" | "assumed"


@dataclass
class Ledger:
    mid_gross: float
    spread: float
    slippage: float
    commission: float
    financing: float
    net: float
    risk: float
    rollovers: int

    @property
    def R(self) -> dict:
        if not np.isfinite(self.risk) or self.risk <= 0:
            raise ValueError("no valid initial risk: report this rule in basis points")
        return {k: getattr(self, k) / self.risk for k in
                ("mid_gross", "spread", "slippage", "commission", "financing", "net")}

    def identity_error(self) -> float:
        return abs(self.mid_gross - self.spread - self.slippage - self.commission + self.financing - self.net)


def count_rollovers(entry_ny_wall: int, exit_ny_wall: int, cm: CostModel) -> tuple[int, int]:
    """(nights crossed, financing units incl. triple roll) between two NY wall epochs."""
    if exit_ny_wall <= entry_ny_wall:
        return 0, 0
    a, e = naive(entry_ny_wall), naive(exit_ny_wall)
    roll = timedelta(hours=cm.rollover_hm[0], minutes=cm.rollover_hm[1])
    first = a.replace(hour=0, minute=0, second=0, microsecond=0) + roll
    if first <= a:
        first += timedelta(days=1)
    nights = units = 0
    d = first
    while d <= e:
        if d.weekday() < 5:            # no rollover Saturday/Sunday
            nights += 1
            units += 3 if d.weekday() == cm.triple_weekday else 1
        d += timedelta(days=1)
    return nights, units


def ledger(res: Result, sp_entry: float, sp_exit: float, slip: float, cm: CostModel,
           entry_ny_wall: int | None = None, exit_ny_wall: int | None = None,
           fx_at_trade: float = 1.0) -> Ledger:
    """Decompose one filled, resolved trade. `fx_at_trade` converts commission into price
    units at the trade's own date (pass the contemporaneous rate, never a terminal one)."""
    if not res.resolved:
        raise ValueError(f"trade not resolved ({res.status}/{res.reason}); no economic ledger")
    if not (np.isfinite(sp_entry) and np.isfinite(sp_exit)):
        raise ValueError("spread unknown at trade time; net is unknown")
    s = res.side
    mid_gross = s * (res.exit_mid - res.fill_mid)
    spread = 0.5 * sp_entry + 0.5 * sp_exit
    exit_slipped = res.exit_px != res.exit_px_noslip
    slippage = slip * (1 + int(exit_slipped))
    commission = cm.commission_rt * fx_at_trade
    nights = units = 0
    if entry_ny_wall is not None and exit_ny_wall is not None:
        nights, units = count_rollovers(entry_ny_wall, exit_ny_wall, cm)
    financing = units * (cm.swap_long if s > 0 else cm.swap_short)
    exec_gross = s * (res.exit_px - res.fill_px)
    net = exec_gross - commission + financing
    return Ledger(mid_gross, spread, slippage, commission, financing, net, res.risk, nights)


def exec_gross_R(res: Result) -> float:
    """Gross R on the executable bid/ask path, before commission and financing."""
    return res.side * (res.exit_px - res.fill_px) / res.risk


def breakeven_slip(net_per_trade: np.ndarray, exits_slipped: np.ndarray) -> float:
    """Per-side slippage (price units) that takes the mean net to zero.

    Each trade pays slippage on entry and, where the exit was a stop/time exit, on exit."""
    sides = 1.0 + np.asarray(exits_slipped, float)
    m = float(np.mean(net_per_trade))
    k = float(np.mean(sides))
    return m / k if k > 0 else np.nan


def causal_spread_fill(sp: np.ndarray, known: np.ndarray, max_age: int) -> tuple[np.ndarray, np.ndarray]:
    """Forward-fill unknown spreads from the PAST only, up to `max_age` bars.

    Returns (spread, age). Bars with no valid prior spread inside the window stay NaN; no
    full-sample median or future value is ever used."""
    out = np.full(len(sp), np.nan)
    age = np.full(len(sp), -1, dtype=np.int64)
    last_v, last_i = np.nan, -10**12
    for i in range(len(sp)):
        if known[i]:
            last_v, last_i = sp[i], i
            out[i], age[i] = sp[i], 0
        elif i - last_i <= max_age:
            out[i], age[i] = last_v, i - last_i
    return out, age


def bp(res: Result) -> float:
    """Executable return in basis points of the entry mid (for rules without a stop)."""
    return 1e4 * res.side * (res.exit_px - res.fill_px) / res.fill_mid
