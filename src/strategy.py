"""Strategy base class. Implement this to plug custom entry logic into the engine."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.execution import Signal


class Strategy:
    def initialize(self, bars: pd.DataFrame, cfg: dict) -> None:
        """Precompute indicators / state over the full bar set. Called once before the run."""
        raise NotImplementedError

    def on_bar(self, idx: int, bars: pd.DataFrame, cfg: dict) -> Optional[Signal]:
        """Called once per bar while flat. Must only use bars[0..idx] -- never bars[idx+1:].

        Return a Signal to request an entry, or None to skip this bar.
        """
        raise NotImplementedError
