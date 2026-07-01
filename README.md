# Python Backtesting Framework

[![Tests](https://github.com/Aaron24-gif/python-backtesting-framework/actions/workflows/tests.yml/badge.svg)](https://github.com/Aaron24-gif/python-backtesting-framework/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular Python backtesting framework for systematic trading research featuring event-driven execution, risk analytics, performance reporting, and prop firm simulation.

![Equity Curve and Drawdown](docs/equity_curve.png)

*Output of the included MA Crossover demo strategy on the synthetic dataset shipped in this repo
(`config.yaml` defaults) — a crossover strategy has no real edge on a pure random walk, so it loses
money net of costs. That's expected and intentional: it's a pipeline demo, not a live strategy.*

## Features

- **Pluggable Strategy Interface** — implement the `Strategy` base class to test any trading logic; includes a Moving Average Crossover demo strategy
- **Realistic Execution Model** — ATR-scaled adverse slippage, OCO brackets (SL/TP), gap-through detection, configurable intrabar resolution (pessimistic/optimistic)
- **Performance Analytics** — Sharpe, Sortino, Calmar ratios, max drawdown, equity curve, R-multiple distribution, monthly return decomposition, win/loss streaks
- **Bootstrap Confidence Intervals** — BCa (bias-corrected and accelerated) CIs for profit factor, expectancy, and win rate
- **In-Sample / Out-of-Sample Split** — walk-forward validation with separate tear sheets
- **Prop Firm Simulator** — simulate funded account challenges (Phase 1 & Phase 2) against backtest results
- **YAML Configuration** — instrument specs, cost model, strategy parameters, date ranges
- **Synthetic Data Generator** — seeded random-walk data for pipeline testing without market data

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Core | Python 3.10+ |
| Data | pandas, NumPy |
| Visualization | matplotlib |
| Statistics | SciPy (bootstrap CIs) |
| Configuration | PyYAML |
| Testing | pytest (20 tests) |

## Project Structure

```
python-backtesting-framework/
├── run_backtest.py              # CLI entry point
├── generate_synthetic_data.py   # Synthetic data generator
├── config.yaml                  # Example config (MA Crossover on NQ futures)
├── requirements.txt
│
├── src/                         # Core framework
│   ├── engine.py                # Event-driven backtest loop
│   ├── execution.py             # Slippage, brackets, fill simulation
│   ├── indicators.py            # Technical indicators (ATR, SMA, EMA)
│   ├── metrics.py               # Performance metrics and analytics
│   ├── bootstrap.py             # BCa bootstrap confidence intervals
│   ├── report.py                # Tear sheet and report generation
│   ├── prop_sim.py              # Prop firm challenge simulator
│   ├── data.py                  # Data loading and preprocessing
│   └── strategy.py              # Strategy base class
│
├── strategies/                  # Example strategies
│   └── ma_crossover.py          # Moving Average Crossover demo strategy
│
├── tests/                       # Test suite
│   ├── test_engine.py           # Integration tests
│   ├── test_execution.py        # Execution model unit tests
│   ├── test_indicators.py       # Indicator unit tests
│   └── test_metrics.py          # Metrics unit tests
│
└── data/                        # Market data (CSV)
    └── synthetic_nq_1min.csv    # Included sample dataset
```

## Quick Start

```bash
git clone https://github.com/Aaron24-gif/python-backtesting-framework.git
cd python-backtesting-framework
pip install -r requirements.txt
python run_backtest.py --config config.yaml
```

The included synthetic dataset (`data/synthetic_nq_1min.csv`) lets you run a backtest immediately after cloning — no external data required.

### Run with prop firm simulation

```bash
python run_backtest.py --config config.yaml --prop-sim
```

### Run tests

```bash
python -m pytest tests/ -v
```

### Regenerate synthetic data

```bash
python generate_synthetic_data.py
```

## Creating a Custom Strategy

Implement the `Strategy` base class and drop your file into `strategies/`:

```python
from src.strategy import Strategy
from src.execution import Signal, Side

class MyStrategy(Strategy):
    def initialize(self, bars, cfg):
        # Precompute indicators, set up state
        pass

    def on_bar(self, idx, bars, cfg):
        # Return a Signal to enter, or None to skip
        if your_entry_condition:
            return Signal(side=Side.LONG, stop_ticks=20, tp_ticks=30, tag="my_signal")
        return None
```

Then point your config at it:

```yaml
strategy_module: strategies.my_strategy
strategy_class: MyStrategy
```

The framework handles execution, position management, slippage, reporting, and analytics — you just define when to enter and which direction.

## Report Output

Each backtest generates a timestamped report directory:

| File | Description |
|------|-------------|
| `report.txt` | Full tear sheet with all metrics and bootstrap CIs |
| `summary.json` | Machine-readable metrics for programmatic analysis |
| `trade_log.csv` | Every trade with entry/exit details, P&L, R-multiple |
| `equity_curve.png` | Equity curve and drawdown visualization |
| `long_vs_short.csv` | Performance breakdown by trade direction |
| `monthly_returns.csv` | P&L decomposed by month |
| `r_multiple_histogram.csv` | Distribution of risk-adjusted returns |

## Configuration

See [`config.yaml`](config.yaml) for all options:

- **Instrument** — symbol, tick size, tick value
- **Cost model** — commission, ATR-scaled slippage factors with configurable minimums
- **Strategy parameters** — indicator periods, stop/TP multipliers, max hold duration
- **Date ranges** — backtest window with in-sample / out-of-sample split
- **Execution** — intrabar resolution method (pessimistic or optimistic)
- **Reporting** — bootstrap iterations, output directory

## License

[MIT](LICENSE)
