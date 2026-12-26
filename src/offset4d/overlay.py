"""Hit-level pile-up overlay from `pileup_only_pu0`, normalised for empty collisions, drawn without replacement.

The pileup_only_pu0 tables have one row per collision that left at least one tracker hit: a shard of 10,000 generated
collisions holds 7,323 rows (event_id 3..9998, not contiguous; ColliderML#25).  Overlaying N collisions therefore
means drawing K ~ Binomial(N, 0.7323) non-empty rows.  With that normalisation the per-collision hit counts close
against the pile-up inside the official ttbar_pu200 within +0.2%..+1.6% per detector group and -0.3%..+2.0% per
barrel layer (reviews/round2_fable/logs/r2c_overlay.log + r2h_derived.log).

Rows are never reused: every overlaid event gets fresh collisions, so events are independent for the event-level
bootstrap.  The pool raises when it runs out instead of silently recycling rows.
"""
from __future__ import annotations

import numpy as np

from .constants import F_NONEMPTY


class PileupPool:
    """Rows of one or more pileup_only shards, consumed in a seeded random order, without replacement."""

    def __init__(self, row_keys: np.ndarray, seed: int, f_nonempty: float = F_NONEMPTY):
        self.keys = np.asarray(row_keys)
        if len(np.unique(self.keys, axis=0)) != len(self.keys):
            raise ValueError("row keys must be unique (shard, row)")
        self.rng = np.random.default_rng([int(seed), 0x0B1A])
        self.order = self.rng.permutation(len(self.keys))
        self.next = 0
        self.f = float(f_nonempty)

    @property
    def remaining(self) -> int:
        return len(self.keys) - self.next

    def n_nonempty(self, n_collisions: int) -> int:
        """Number of non-empty rows that stand for n_collisions generated collisions."""
        return int(self.rng.binomial(int(n_collisions), self.f))

    def take(self, k: int) -> np.ndarray:
        """k fresh rows (keys), never returned before."""
        if k > self.remaining:
            raise RuntimeError(f"pile-up pool exhausted: need {k}, {self.remaining} left; add shards")
        sel = self.order[self.next:self.next + k]
        self.next += k
        return self.keys[sel]

    def draw_event(self, mu: float = 200.0, n_collisions: int | None = None) -> tuple[int, np.ndarray]:
        """Pile-up of one overlaid event: N ~ Poisson(mu) collisions (or the given N), K ~ Binom(N, f) rows."""
        n = int(self.rng.poisson(mu)) if n_collisions is None else int(n_collisions)
        return n, self.take(self.n_nonempty(n))


def closure(per_row_counts: np.ndarray, pu200_counts: np.ndarray, n_pu_vertices: float,
            f_nonempty: float = F_NONEMPTY) -> np.ndarray:
    """Relative closure (pu200 / overlay - 1) per category.

    per_row_counts : mean hits per stored pileup_only row, per category
    pu200_counts   : total pile-up hits in the ttbar_pu200 events, per category
    n_pu_vertices  : total number of pile-up vertices with stored particles in those events
    """
    expected = np.asarray(per_row_counts, dtype=np.float64) * f_nonempty * n_pu_vertices
    return np.asarray(pu200_counts, dtype=np.float64) / expected - 1.0
