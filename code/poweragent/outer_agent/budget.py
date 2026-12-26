"""Budget accounting for the hierarchical optimization loop."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BudgetManager:
    """Tracks evaluation budget across exploration and refinement phases."""

    N_max: int = 150
    n_brief: int = 30
    n_full_min: int = 30
    n_used: int = 0

    @property
    def remaining(self) -> int:
        return self.N_max - self.n_used

    def consume(self, n: int):
        if n > self.remaining:
            raise ValueError(
                f"Cannot consume {n} evaluations: only {self.remaining} remaining"
            )
        self.n_used += n

    def can_probe_another(self) -> bool:
        """D3: Check if budget allows one more probe plus final refinement."""
        return self.remaining >= self.n_brief + self.n_full_min

    def to_dict(self) -> dict:
        return {
            "N_max": self.N_max,
            "n_brief": self.n_brief,
            "n_full_min": self.n_full_min,
            "n_used": self.n_used,
            "remaining": self.remaining,
        }
