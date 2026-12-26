"""W1.4: closure of the pile-up overlay (pileup_only_pu0, 0.7323 normalisation, rows drawn without replacement)
against the pile-up inside the official ttbar_pu200, per barrel layer and per detector group.

Pile-up side : pileup_only_pu0_tracker_hits shard 0, read remotely into memory (detector, layer_id, time only).
ttbar side   : the 25 local ttbar_pu200 events of the round-1 archive; pile-up hits are hits whose particle is not from
               the hard-scatter vertex (largest sum pT^2); N = pile-up vertices with stored particles per event.
Closure      : ttbar pile-up hits / (mean hits per pileup_only row x 0.7323 x N) - 1    (analytic, the frozen gate)
               ttbar pile-up hits / (hits of an actual overlay with K_i ~ Binom(N_i, 0.7323) fresh rows) - 1 (realised)
Uncertainty  : bootstrap over ttbar events and pileup_only rows independently (2000 resamples).
Counts       : all hits = in-time hits + late hits folded mod 25 ns (steady-state readout window with OOT folding).
Usage: python -I scripts/phase0/w14_overlay_closure.py
"""
import json, sys, time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: F401  (locks caches to E:)
from offset4d.constants import BARREL_LAYERS, F_NONEMPTY
from offset4d.hfremote import open_shard
from offset4d.overlay import PileupPool, closure

SEED = 20261218
LAYERS = list(BARREL_LAYERS.items())
GROUPS = [("pixel barrel", (1,)), ("pixel endcaps", (0, 2)), ("short-strip barrel", (4,)), ("short-strip endcaps", (3, 5)),
          ("long-strip barrel", (7,)), ("long-strip endcaps", (6, 8)), ("all", tuple(range(9)))]
t0 = time.time()

def cats(det, lay, t):
    """Counts per category: barrel layers (all, in-time) and groups (all)."""
    c_all = [((det == d) & (lay == l)).sum() for _, (d, l) in LAYERS]
    c_in = [((det == d) & (lay == l) & (t < 25)).sum() for _, (d, l) in LAYERS]
    c_grp = [np.isin(det, ds).sum() for _, ds in GROUPS]
    return np.array(c_all + c_in + c_grp, dtype=np.float64)
NAMES = [f"{n} all" for n, _ in LAYERS] + [f"{n} in-time" for n, _ in LAYERS] + [g for g, _ in GROUPS]

# ---------------- pile-up only, shard 0, in memory
pf, f = open_shard("pileup_only_pu0_tracker_hits", 0)
tb = pf.read(columns=["event_id", "detector", "layer_id", "time"])
det = tb.column("detector").combine_chunks(); lay = tb.column("layer_id").combine_chunks(); tim = tb.column("time").combine_chunks()
off = det.offsets.to_numpy(); dv = det.values.to_numpy(); lv = lay.values.to_numpy(); tv = tim.values.to_numpy().astype(np.float64)
rows = np.array([cats(dv[off[i]:off[i + 1]], lv[off[i]:off[i + 1]], tv[off[i]:off[i + 1]]) for i in range(len(off) - 1)])
evid = np.array(tb.column("event_id").to_pylist())
print(f"pileup_only_pu0 shard 0: {len(rows)} rows, event_id {evid.min()}..{evid.max()}, fetched {f.nbytes/1e6:.1f} MB (memory only)")

# ---------------- ttbar_pu200, 25 local events
D = ROOT / "reviews/round1_fable/data/ttbar_pu200"
P = pq.read_table(D / "particles_s0_n25.parquet", columns=["particle_id", "vertex_primary", "px", "py"])
H = pq.read_table(D / "hits_s0_n25.parquet", columns=["particle_id", "detector", "layer_id", "time"])
col = lambda T, n, i: T.column(n)[i].values.to_numpy(zero_copy_only=False)
ev_counts, ev_n = [], []
for i in range(P.num_rows):
    pid = col(P, "particle_id", i); vp = col(P, "vertex_primary", i).astype(np.int64)
    pt = np.hypot(col(P, "px", i).astype(np.float64), col(P, "py", i).astype(np.float64))
    hp = col(H, "particle_id", i); so = np.argsort(pid); hv = vp[so[np.searchsorted(pid[so], hp)]]
    hsv = int(np.argmax(np.bincount(vp, weights=pt * pt)))
    pu = hv != hsv
    ev_counts.append(cats(col(H, "detector", i)[pu], col(H, "layer_id", i)[pu], col(H, "time", i).astype(np.float64)[pu]))
    ev_n.append(len(np.setdiff1d(np.unique(vp), [0, hsv])))
ev_counts = np.array(ev_counts); ev_n = np.array(ev_n, dtype=np.float64)
print(f"ttbar_pu200: {len(ev_n)} events, pile-up vertices with stored particles {ev_n.mean():.1f}/event")

# ---------------- analytic closure + bootstrap
clo = closure(rows.mean(0), ev_counts.sum(0), ev_n.sum())
rng = np.random.default_rng([SEED, 0xC105])
B = 2000; boot = np.empty((B, len(NAMES)))
for b in range(B):
    ie = rng.integers(0, len(ev_n), len(ev_n)); ir = rng.integers(0, len(rows), len(rows))
    boot[b] = closure(rows[ir].mean(0), ev_counts[ie].sum(0), ev_n[ie].sum())
lo68, hi68 = np.percentile(boot, [16, 84], axis=0); lo95, hi95 = np.percentile(boot, [2.5, 97.5], axis=0)

# ---------------- realised overlay: K_i ~ Binom(N_i, f) fresh rows per event, without replacement
pool = PileupPool(np.arange(len(rows)), seed=SEED)
used, ov = [], np.zeros(len(NAMES))
for n in ev_n.astype(int):
    _, keys = pool.draw_event(n_collisions=n)
    used.append(keys); ov += rows[keys].sum(0)
used = np.concatenate(used)
assert len(np.unique(used)) == len(used), "a pile-up row was reused"
clo_real = ev_counts.sum(0) / ov - 1.0
print(f"realised overlay: {len(used)} distinct rows for {int(ev_n.sum())} collisions "
      f"(fraction {len(used)/ev_n.sum():.4f}; expected {F_NONEMPTY}); pool left {pool.remaining}")

print("\n%-26s %9s %9s %18s %18s %10s" % ("category", "analytic", "+-68%", "68% interval", "95% interval", "realised"))
for k, n in enumerate(NAMES):
    print("%-26s %+8.2f%% %8.2f%% [%+6.2f%%, %+6.2f%%] [%+6.2f%%, %+6.2f%%] %+9.2f%%" % (
        n, 100 * clo[k], 50 * (hi68[k] - lo68[k]), 100 * lo68[k], 100 * hi68[k], 100 * lo95[k], 100 * hi95[k], 100 * clo_real[k]))
nb = len(LAYERS)
worst = int(np.argmax(np.abs(clo[:nb])))
gate = bool(np.all(np.abs(clo[:nb]) <= 0.02))
print(f"\nGATE (|analytic closure| <= 2.0% for every barrel layer, all hits): {'PASS' if gate else 'FAIL'}; "
      f"worst {NAMES[worst]} {100*clo[worst]:+.2f}% (68% interval {100*lo68[worst]:+.2f}..{100*hi68[worst]:+.2f}%)")
res = {"f_nonempty": F_NONEMPTY, "seed": SEED, "pileup_rows": int(len(rows)), "pileup_bytes_fetched": int(f.nbytes),
       "ttbar_events": int(len(ev_n)), "pu_vertices_per_event": float(ev_n.mean()),
       "categories": NAMES, "closure_analytic": clo.tolist(), "ci68": [lo68.tolist(), hi68.tolist()],
       "ci95": [lo95.tolist(), hi95.tolist()], "closure_realised": clo_real.tolist(),
       "realised_rows_used": int(len(used)), "realised_rows_unique": True,
       "gate_barrel_layer_abs_le_0p02": gate, "worst_barrel_layer": NAMES[worst], "worst_value": float(clo[worst]),
       "runtime_s": time.time() - t0}
out = ROOT / "outputs/phase0/w14/overlay_closure.json"
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
