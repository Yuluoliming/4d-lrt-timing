"""P1.1: the overlay manifest -- which pileup_only rows go into which signal event, drawn once and saved.

Pool: all (shard, row) keys of pileup_only_pu0 shards 0..10 (80,601 rows), PileupPool(seed 20261218): permutation
rng([seed, 0x0B1A]); per event g = 0..499 in order: N_g ~ Poisson(200) collisions, K_g ~ Binomial(N_g, 0.7323) rows
taken without replacement (frozen rule, configs/prereg_v3_1.json overlay).  Checks: no (shard, row) key twice,
pool not exhausted; K_g / N_g against 0.7323.
Output: data/phase1/overlay_manifest.npz (off, shard, row, N, K) + outputs/phase1/overlay_manifest.json (summary).
Usage: python -I scripts/phase1/p1_manifest.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
from offset4d.constants import F_NONEMPTY  # noqa: E402
from offset4d.overlay import PileupPool  # noqa: E402

SEED = 20261218
N_EV = 500
N_SHARDS = 11
keys = []
for s in range(N_SHARDS):
    n = len(np.load(ROOT / f"data/phase1/pileup_only/compact/shard_{s:02d}/event_id.npy"))
    keys.append(np.stack([np.full(n, s), np.arange(n)], 1))
keys = np.concatenate(keys)
pool = PileupPool(keys, SEED)
N, K, rows = [], [], []
for g in range(N_EV):
    n, k = pool.draw_event(200.0)
    N.append(n); K.append(len(k)); rows.append(k)
rows_all = np.concatenate(rows)
dup = len(rows_all) - len(np.unique(rows_all, axis=0))
off = np.concatenate([[0], np.cumsum(K)])
out = ROOT / "data/phase1/overlay_manifest.npz"
np.savez(out, off=off, shard=rows_all[:, 0], row=rows_all[:, 1], N=np.array(N), K=np.array(K))
summ = {"pool_rows": int(len(keys)), "shards": N_SHARDS, "events": N_EV, "rows_used": int(len(rows_all)),
        "rows_left": int(pool.remaining), "duplicate_keys": int(dup), "N_mean": float(np.mean(N)), "K_mean": float(np.mean(K)),
        "K_over_N": float(np.sum(K) / np.sum(N)), "f_nonempty": F_NONEMPTY,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "file": str(out.relative_to(ROOT))}
(ROOT / "outputs/phase1/overlay_manifest.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
assert dup == 0
