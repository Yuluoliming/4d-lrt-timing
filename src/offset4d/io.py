"""Event loading with mandatory hit-row shuffling, and the 25 ns readout window with out-of-time folding.

Row order leaks truth: in the released tracker_hits table rows are sorted by (detector, layer, surface) and 6.3% of
adjacent rows belong to the same particle, 93% are time-ordered (reviews/round1_fable/logs/a9_roworder.log).
`load_event` therefore always returns the rows of one event in a seeded random order; the permutation depends only
on (seed, event_id), so a run is reproducible and two tables of the same event are not shuffled alike by accident.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .constants import BX_NS

DEFAULT_SEED = 20261218


def event_permutation(n: int, event_id: int, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Seeded permutation of n rows for one event."""
    return np.random.default_rng([int(seed), int(event_id), 0x5A17]).permutation(n)


def adjacent_same_rate(ids: np.ndarray) -> float:
    """Fraction of adjacent rows that share an id (the row-order leakage metric of a9_roworder.py)."""
    ids = np.asarray(ids)
    if len(ids) < 2:
        return 0.0
    return float(np.mean(ids[1:] == ids[:-1]))


@dataclass
class EventTable:
    """One parquet file with one row per event and list columns (ColliderML layout)."""

    path: str
    columns: list[str] | None = None
    seed: int = DEFAULT_SEED
    _t: object = field(default=None, repr=False)

    def __post_init__(self):
        self._t = pq.read_table(self.path, columns=None if self.columns is None else ["event_id", *[c for c in self.columns if c != "event_id"]])
        self.event_ids = np.asarray(self._t.column("event_id").to_numpy(), dtype=np.int64)

    def __len__(self) -> int:
        return self._t.num_rows

    def row_of(self, event_id: int) -> int:
        k = np.where(self.event_ids == event_id)[0]
        if len(k) == 0:
            raise KeyError(event_id)
        return int(k[0])

    def load(self, row: int, shuffle: bool = True) -> dict:
        """All list columns of one event as numpy arrays, rows shuffled with the event permutation."""
        out = {}
        n = None
        for name in self._t.column_names:
            if name == "event_id":
                continue
            v = self._t.column(name)[row].values
            nested = pa.types.is_list(v.type) or pa.types.is_large_list(v.type)
            out[name] = v if nested else v.to_numpy(zero_copy_only=False)   # list<list<>> (tracks.hit_ids) stays arrow
            if n is None and isinstance(out[name], np.ndarray):
                n = len(out[name])
        eid = int(self.event_ids[row])
        out["event_id"] = eid
        if shuffle and n:
            perm = event_permutation(n, eid, self.seed)
            for k, v in out.items():
                if isinstance(v, np.ndarray) and len(v) == n:
                    out[k] = v[perm]
            out["_perm"] = perm
        return out


def load_hits(table: EventTable, row: int) -> dict:
    """Hits of one event, always shuffled (the only entry point analyses may use)."""
    return table.load(row, shuffle=True)


def load_particles(table: EventTable, row: int) -> dict:
    """Particles of one event (order carries no hit-level information; kept as stored)."""
    return table.load(row, shuffle=False)


# ----------------------------------------------------------------------------------------- readout window
def in_time(t: np.ndarray, window: float = BX_NS) -> np.ndarray:
    """Hits read out in the crossing that produced them: Geant4 time t < 25 ns (negative t from the beam spot included)."""
    return np.asarray(t) < window


def fold_time(t: np.ndarray, window: float = BX_NS) -> np.ndarray:
    """Time of a late hit as seen in the window of the later crossing that reads it out: t mod 25 ns."""
    return np.mod(np.asarray(t, dtype=np.float64), window)


def readout_window(own: dict, donor: dict | None, window: float = BX_NS, time_key: str = "time") -> dict:
    """Hits seen in one 25 ns window of a filled bunch train.

    own   : hits of the crossing of interest; only its in-time hits (t < 25 ns) are kept, its late hits belong to
            later crossings.
    donor : hits of an independent crossing standing in for the earlier crossings of the train; its late hits
            (t >= 25 ns) are folded modulo 25 ns into the window (steady state, every bunch filled, same <mu>).
            None gives the isolated-crossing baseline (no out-of-time pile-up).
    Returns the concatenated arrays plus `oot` (True for folded donor hits) and `t_window` (time in the window).
    Implements round 2's regime A (reviews/round2_fable/scripts/r2b_triplets.py, pass 2).
    """
    keys = [k for k, v in own.items() if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == len(own[time_key])
            and not k.startswith("_")]
    m_own = in_time(own[time_key], window)
    out = {k: own[k][m_own] for k in keys}
    out["t_window"] = np.asarray(own[time_key][m_own], dtype=np.float64)
    out["oot"] = np.zeros(int(m_own.sum()), bool)
    if donor is not None:
        m_late = ~in_time(donor[time_key], window)
        for k in keys:
            out[k] = np.concatenate([out[k], donor[k][m_late]])
        out["t_window"] = np.concatenate([out["t_window"], fold_time(donor[time_key][m_late], window)])
        out["oot"] = np.concatenate([out["oot"], np.ones(int(m_late.sum()), bool)])
    return out
