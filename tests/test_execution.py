import numpy as np

from src.execution import CostModel, Side, fill_at_next_open, resolve_exit


def make_costs(tick_size=1.0, entry_min=0.0, stop_min=0.0, exit_min=0.0, commission=0.0):
    return CostModel(
        tick_size=tick_size,
        commission_per_roundturn_usd=commission,
        entry_slip_atr_factor=0.0, entry_slip_min_ticks=entry_min,
        stop_slip_atr_factor=0.0, stop_slip_min_ticks=stop_min,
        exit_slip_atr_factor=0.0, exit_slip_min_ticks=exit_min,
    )


def test_fill_at_next_open_no_slippage():
    open_ = np.array([100.0, 101.0, 102.0])
    idx, price = fill_at_next_open(open_, len(open_), 0, Side.LONG, make_costs(), atr_value=1.0)
    assert idx == 1
    assert price == 101.0


def test_fill_at_next_open_slippage_is_adverse():
    open_ = np.array([100.0, 101.0])
    costs = make_costs(entry_min=2.0)
    _, price_long = fill_at_next_open(open_, len(open_), 0, Side.LONG, costs, atr_value=None)
    _, price_short = fill_at_next_open(open_, len(open_), 0, Side.SHORT, costs, atr_value=None)
    assert price_long == 103.0   # worse (higher) fill for a long entry
    assert price_short == 99.0   # worse (lower) fill for a short entry


def test_fill_at_next_open_out_of_bars():
    open_ = np.array([100.0])
    idx, price = fill_at_next_open(open_, len(open_), 0, Side.LONG, make_costs(), atr_value=1.0)
    assert idx == -1
    assert price is None


def test_pessimistic_resolves_stop_when_both_touched_same_bar():
    open_ = np.array([100.0, 100.0])
    high = np.array([100.0, 105.0])
    low = np.array([100.0, 95.0])
    close = np.array([100.0, 100.0])
    atr_arr = np.array([1.0, 1.0])
    reason, price, idx = resolve_exit(open_, high, low, close, atr_arr, 2, 0, 100.0, Side.LONG,
                                       stop_price=97.0, tp_price=103.0, breakeven_atr_mult=0.0,
                                       max_hold_bars=0, intrabar_method="pessimistic", costs=make_costs())
    assert reason == "STOP"
    assert idx == 1


def test_optimistic_resolves_tp_when_both_touched_same_bar():
    open_ = np.array([100.0, 100.0])
    high = np.array([100.0, 105.0])
    low = np.array([100.0, 95.0])
    close = np.array([100.0, 100.0])
    atr_arr = np.array([1.0, 1.0])
    reason, price, idx = resolve_exit(open_, high, low, close, atr_arr, 2, 0, 100.0, Side.LONG,
                                       stop_price=97.0, tp_price=103.0, breakeven_atr_mult=0.0,
                                       max_hold_bars=0, intrabar_method="optimistic", costs=make_costs())
    assert reason == "TP"


def test_gap_through_fills_at_open_not_stop_level():
    open_ = np.array([100.0, 90.0])
    high = np.array([100.0, 92.0])
    low = np.array([100.0, 88.0])
    close = np.array([100.0, 90.0])
    atr_arr = np.array([1.0, 1.0])
    reason, price, idx = resolve_exit(open_, high, low, close, atr_arr, 2, 0, 100.0, Side.LONG,
                                       stop_price=95.0, tp_price=110.0, breakeven_atr_mult=0.0,
                                       max_hold_bars=0, intrabar_method="pessimistic", costs=make_costs())
    assert reason == "STOP"
    assert price == 90.0  # gapped below stop; filled at the open, not the unreachable stop price


def test_breakeven_moves_stop_to_entry():
    open_ = np.array([100.0, 100.0, 100.0])
    high = np.array([100.0, 110.0, 100.0])
    low = np.array([100.0, 105.0, 97.0])
    close = np.array([100.0, 108.0, 98.0])
    atr_arr = np.array([1.0, 1.0, 1.0])
    reason, price, idx = resolve_exit(open_, high, low, close, atr_arr, 3, 0, 100.0, Side.LONG,
                                       stop_price=90.0, tp_price=200.0, breakeven_atr_mult=2.0,
                                       max_hold_bars=0, intrabar_method="pessimistic", costs=make_costs())
    assert reason == "BE_STOP"
    assert price == 100.0
    assert idx == 2


def test_max_hold_forces_close_at_close_price():
    open_ = np.array([100.0, 100.0, 100.0])
    high = np.array([100.0, 100.0, 100.0])
    low = np.array([100.0, 100.0, 100.0])
    close = np.array([100.0, 100.0, 100.0])
    atr_arr = np.array([1.0, 1.0, 1.0])
    reason, price, idx = resolve_exit(open_, high, low, close, atr_arr, 3, 0, 100.0, Side.LONG,
                                       stop_price=50.0, tp_price=150.0, breakeven_atr_mult=0.0,
                                       max_hold_bars=1, intrabar_method="pessimistic", costs=make_costs())
    assert reason == "MAX_HOLD"
    assert idx == 1  # fill_idx (0) + max_hold_bars (1)
