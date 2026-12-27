"""Compact hit stores (pile-up shards, ttbar reference, signal blocks) and the 25 ns readout windows built from them.

Store layout (one directory per source, numpy .npy files, memory-mapped): per hit x, y, z, tx, ty, tz, t [ns],
det, lid (dense layer index, offset4d.layers), mod (module key volume << 32 | layer << 20 | surface), used (hit on a
first-pass prompt track of its own collision / event), pid (particle id within its event); per row `off` (CSR) and
`event_id`.  Rows are stored in the file order of their table; every load goes through the seeded row permutation
(io.event_permutation) before anything else sees the hits.

Overlay window of signal event g (frozen rule, configs/prereg_v3_1.json):
  in-time hits (t < 25 ns) of signal g and of its K_g pile-up rows, plus the late hits (t >= 25 ns, folded mod 25 ns)
  of signal g+1 and of its K_{g+1} rows (the donor = next event of the sample, cyclic).  Rows come from the overlay
  manifest (PileupPool: N ~ Poisson(200), K ~ Binomial(N, 0.7323), without replacement).
ttbar reference window j: in-time hits of ttbar_pu200 event j + late hits of event j+1, folded.
owner codes: 0 own signal / own ttbar event, 1 own pile-up rows, 2 donor signal / donor ttbar event, 3 donor pile-up.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .constants import BX_NS
from .io import DEFAULT_SEED, event_permutation
from .layers import layer_index

HIT_COLS = ("x", "y", "z", "tx", "ty", "tz", "t", "det", "lid", "mod", "used", "pid")
DTYPES = {"x": np.float32, "y": np.float32, "z": np.float32, "tx": np.float32, "ty": np.float32, "tz": np.float32,
          "t": np.float32, "det": np.int8, "lid": np.int8, "mod": np.int64, "used": np.bool_, "pid": np.int64}


def module_key(volume, layer, surface) -> np.ndarray:
    return (np.asarray(volume, np.int64) << 32) | (np.asarray(layer, np.int64) << 20) | np.asarray(surface, np.int64)


def write_store(dst, rows: list[dict], event_ids) -> None:
    """rows: list of per-row dicts with released-layout arrays (x, y, z, true_x/y/z, time, detector, layer_id,
    volume_id, surface_id, particle_id, used)."""
    dst = Path(dst); dst.mkdir(parents=True, exist_ok=True)
    n = np.array([len(r["x"]) for r in rows], np.int64)
    np.save(dst / "off.npy", np.concatenate([[0], np.cumsum(n)]))
    np.save(dst / "event_id.npy", np.asarray(event_ids, np.int64))
    cat = lambda k: np.concatenate([np.asarray(r[k]) for r in rows]) if rows else np.zeros(0)  # noqa: E731
    cols = {"x": cat("x"), "y": cat("y"), "z": cat("z"), "tx": cat("true_x"), "ty": cat("true_y"), "tz": cat("true_z"),
            "t": cat("time"), "det": cat("detector"), "lid": layer_index(cat("detector"), cat("layer_id")),
            "mod": module_key(cat("volume_id"), cat("layer_id"), cat("surface_id")), "used": cat("used"),
            "pid": cat("particle_id").astype(np.int64)}
    for k, v in cols.items():
        np.save(dst / f"{k}.npy", v.astype(DTYPES[k]))


class Store:
    """Memory-mapped compact store; row(i) returns the hits of row i, shuffled."""

    def __init__(self, path, seed: int = DEFAULT_SEED, salt: int = 0):
        self.path = Path(path)
        self.off = np.load(self.path / "off.npy")
        self.event_id = np.load(self.path / "event_id.npy")
        self.c = {k: np.load(self.path / f"{k}.npy", mmap_mode="r") for k in HIT_COLS}
        self.seed = seed
        self.salt = salt

    def __len__(self):
        return len(self.event_id)

    def row(self, i: int) -> dict:
        a, b = int(self.off[i]), int(self.off[i + 1])
        perm = event_permutation(b - a, (self.salt << 32) + int(self.event_id[i]), self.seed)
        return {k: np.asarray(v[a:b])[perm] for k, v in self.c.items()}


def _concat(parts):
    keys = list(parts[0][1].keys())
    out = {k: np.concatenate([p[k] for _, p, _ in parts]) for k in keys}
    out["owner"] = np.concatenate([np.full(len(p["t"]), o, np.int8) for o, p, _ in parts])
    out["oot"] = np.concatenate([np.full(len(p["t"]), late, bool) for _, p, late in parts])
    out["src"] = np.concatenate([np.full(len(p["t"]), j, np.int32) for j, (_, p, _) in enumerate(parts)])  # part index
    return out


def _part(h, late: bool):
    t = h["t"].astype(np.float64)
    m = t >= BX_NS if late else t < BX_NS
    d = {k: v[m] for k, v in h.items()}
    d["t_window"] = np.mod(t[m], BX_NS) if late else t[m]
    return d


def overlay_window(g: int, sig: "Store", pu: dict, manifest: dict, n_events: int, seed: int = DEFAULT_SEED) -> dict:
    """Window of signal event g.  pu: {shard: Store}; manifest: {'off', 'shard', 'row'} (CSR of rows per event)."""
    def rows_of(e):
        a, b = manifest["off"][e], manifest["off"][e + 1]
        return [pu[int(s)].row(int(r)) for s, r in zip(manifest["shard"][a:b], manifest["row"][a:b])]
    d = (g + 1) % n_events
    parts = [(0, _part(sig.row(g), False), False)]
    parts += [(1, _part(h, False), False) for h in rows_of(g)]
    parts += [(2, _part(sig.row(d), True), True)]
    parts += [(3, _part(h, True), True) for h in rows_of(d)]
    w = _concat(parts)
    perm = event_permutation(len(w["t"]), (0x0E7 << 32) + g, seed)
    return {k: v[perm] for k, v in w.items()}


def ttbar_window(j: int, tt: "Store", seed: int = DEFAULT_SEED) -> dict:
    d = (j + 1) % len(tt)
    w = _concat([(0, _part(tt.row(j), False), False), (2, _part(tt.row(d), True), True)])
    perm = event_permutation(len(w["t"]), (0x77 << 32) + j, seed)
    return {k: v[perm] for k, v in w.items()}
