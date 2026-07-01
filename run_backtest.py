"""CLI entry point for running backtests.

Usage:
    python run_backtest.py --config config.yaml
    python run_backtest.py --config config.yaml --out results/my_run
    python run_backtest.py --config config.yaml --prop-sim
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from src import data as data_mod
from src import engine as engine_mod
from src import report as report_mod
from src import prop_sim as prop_sim_mod


CODE_VERSION = "1.0.0"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    if not path.exists():
        return "missing"
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_strategy(cfg: dict):
    """Dynamically load the strategy class specified in config."""
    module_path = cfg["strategy_module"]
    class_name = cfg["strategy_class"]
    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)
    return cls()


def main():
    ap = argparse.ArgumentParser(description="Python Backtesting Framework")
    ap.add_argument("--config", default="config.yaml", help="Path to YAML config file")
    ap.add_argument("--out", default=None, help="Output directory override")
    ap.add_argument("--prop-sim", action="store_true", help="Run prop firm simulation after backtest")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    inst = cfg["instrument"]
    data_cfg = cfg["data"]

    print(f"[1/4] Loading data from {data_cfg['primary_csv']}")
    bars = data_mod.load_bars(
        csv_path=data_cfg["primary_csv"],
        col_map=data_cfg["csv_columns"],
        tz_source=data_cfg["timezone_source"],
        tz_target=data_cfg["timezone_target"],
        tick_size=float(inst["tick_size"]),
    )

    start = pd.Timestamp(cfg["dates"]["start"], tz=data_cfg["timezone_target"])
    end = pd.Timestamp(cfg["dates"]["end"], tz=data_cfg["timezone_target"])
    bars = bars[(bars.index >= start) & (bars.index <= end)]
    print(f"      {len(bars):,} bars after date clip ({start.date()} .. {end.date()})")

    if len(bars) == 0:
        print("ERROR: no bars in date range.")
        return

    holidays = data_mod.load_holiday_calendar(cfg.get("calendars", {}).get("holidays_csv"))
    bars = data_mod.apply_non_trading_filter(bars, holidays)

    if cfg.get("sessions"):
        sess_cfg = data_mod.SessionConfig.from_dict(cfg["sessions"])
        bars = data_mod.tag_sessions(bars, sess_cfg)

    strategy = load_strategy(cfg)

    print(f"[2/4] Running backtest ({inst['symbol']}, intrabar={cfg['intrabar']['method']})")
    closed = engine_mod.run_backtest(bars, cfg, strategy)
    print(f"      {len(closed):,} trades")

    out_dir = Path(args.out) if args.out else (
        Path(cfg["reporting"]["output_dir"]) / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    caveats = []
    if cfg["intrabar"]["method"] != "primary":
        caveats.append(
            f"Intrabar resolution = {cfg['intrabar']['method']}. "
            "Sub-minute data not used; results may differ from tick-level execution."
        )

    run_meta = {
        "run_ts": datetime.now().isoformat(timespec="seconds"),
        "data_hash": file_sha256(Path(data_cfg["primary_csv"])),
        "config_hash": file_sha256(cfg_path),
        "code_version": CODE_VERSION,
        "strategy": cfg.get("strategy_class", "unknown"),
        "caveats": caveats,
    }

    is_period = oos_period = None
    if cfg["dates"].get("oos_start"):
        oos_start = pd.Timestamp(cfg["dates"]["oos_start"], tz=data_cfg["timezone_target"])
        is_period = (start, oos_start - pd.Timedelta(days=1))
        oos_period = (oos_start, end)

    print(f"[3/4] Writing report to {out_dir}")
    report_mod.write_report(
        trades=closed, cfg=cfg, out_dir=out_dir, run_meta=run_meta,
        is_period=is_period, oos_period=oos_period,
    )

    if args.prop_sim:
        starting_eq = float(cfg["position"]["starting_equity_usd"])
        prop_sim_mod.run_prop_sim(closed, starting_balance=starting_eq)

    print(f"[4/4] Done.")


if __name__ == "__main__":
    main()
