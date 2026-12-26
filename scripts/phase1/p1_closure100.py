"""P1.1: overlay closure with 100 ttbar_pu200 events (Phase 0: 25 events, bootstrap 68% half-width ~2.4%), every
tracker layer (48), plus the OOT fraction of the 500 production windows and the 0-duplicate check of the manifest.

Pile-up side : all rows of pileup_only_pu0 shards 0..10 (compact stores, 80,601 rows); per-row counts per category.
ttbar side   : the 100 events of ttbar_pu200 shard 0; pile-up hits = hits whose particle is not from the hard-scatter
               vertex (largest sum pT^2); N = pile-up vertices with stored particles (Phase 0 definition).
Closure      : analytic   ttbar pile-up hits / (mean hits per row x 0.7323 x N) - 1           (the frozen gate: <= 2%)
               realised   ttbar pile-up hits / (hits of an actual overlay, K_i ~ Binom(N_i, 0.7323) fresh rows) - 1,
                          drawn from its own pool (seed 20261219), never from the production manifest
Uncertainty  : bootstrap over ttbar events and pile-up rows independently (2000 resamples).
Counts       : all hits = in-time + late (folded mod 25 ns), as in Phase 0.
OOT fraction : per production window g (manifest): late hits (signal g+1 + rows of g+1, folded) / all hits.
Output: outputs/phase1/closure/closure100.json
Usage: python -I scripts/phase1/p1_closure100.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
from offset4d.constants import F_NONEMPTY  # noqa: E402
from offset4d.layers import LAYER_IS_BARREL, LAYER_NAMES, N_LAYERS  # noqa: E402
from offset4d.overlay import PileupPool, closure  # noqa: E402

SEED = 20261218
D1 = ROOT / "data/phase1"
OUT = ROOT / "outputs/phase1/closure"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
BARREL = [k for k in range(N_LAYERS) if LAYER_IS_BARREL[k]]
GROUPS = [("pixel barrel", (1,)), ("pixel endcaps", (0, 2)), ("short-strip barrel", (4,)), ("short-strip endcaps", (3, 5)),
          ("long-strip barrel", (7,)), ("long-strip endcaps", (6, 8)), ("all", tuple(range(9)))]
NAMES = [f"{LAYER_NAMES[k]} all" for k in range(N_LAYERS)] + [f"{LAYER_NAMES[k]} in-time" for k in BARREL] + [g for g, _ in GROUPS]
NC = len(NAMES)


def cat_matrix(det, lid, t, row):
    """(n_rows, NC) counts from flat hit arrays with a row index."""
    nr = int(row.max()) + 1 if len(row) else 0
    M = np.zeros((nr, NC))
    M[:, :N_LAYERS] = np.bincount(row * N_LAYERS + lid, minlength=nr * N_LAYERS).reshape(nr, N_LAYERS)
    intime = t < 25.0
    for j, k in enumerate(BARREL):
        m = intime & (lid == k)
        M[:, N_LAYERS + j] = np.bincount(row[m], minlength=nr)
    for j, (_, ds) in enumerate(GROUPS):
        m = np.isin(det, ds)
        M[:, N_LAYERS + len(BARREL) + j] = np.bincount(row[m], minlength=nr)
    return M


def store_cols(d, names):
    return {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in names}, np.load(d / "off.npy"), np.load(d / "event_id.npy")


# ---------------- pile-up rows (all 11 shards) + in-time / late counts per row
rows, keys, pu_in, pu_late = [], [], [], []
for s in range(11):
    c, off, eid = store_cols(D1 / f"pileup_only/compact/shard_{s:02d}", ["det", "lid", "t"])
    det = np.asarray(c["det"]).astype(np.int64); lid = np.asarray(c["lid"]).astype(np.int64); t = np.asarray(c["t"]).astype(np.float64)
    row = np.repeat(np.arange(len(off) - 1), np.diff(off))
    rows.append(cat_matrix(det, lid, t, row))
    keys.append(np.stack([np.full(len(off) - 1, s), np.arange(len(off) - 1)], 1))
    pu_in.append(np.bincount(row[t < 25], minlength=len(off) - 1)); pu_late.append(np.bincount(row[t >= 25], minlength=len(off) - 1))
rows = np.concatenate(rows); keys = np.concatenate(keys)
pu_in = np.concatenate(pu_in).astype(np.float64); pu_late = np.concatenate(pu_late).astype(np.float64)
print(f"pileup_only_pu0: {len(rows)} rows in 11 shards, {rows[:, -1].mean():.1f} hits/row", flush=True)

# ---------------- ttbar_pu200: 100 events
H, hoff, heid = store_cols(D1 / "ttbar_pu200_n100/compact/hits", ["det", "lid", "t", "pid"])
P, poff, peid = store_cols(D1 / "ttbar_pu200_n100/compact/particles", ["particle_id", "vertex_primary", "px", "py"])
assert np.array_equal(heid, peid)
ev_counts, ev_n, unmatched = [], [], 0
for i in range(len(heid)):
    pid = np.asarray(P["particle_id"][poff[i]:poff[i + 1]]).astype(np.int64)
    vp = np.asarray(P["vertex_primary"][poff[i]:poff[i + 1]]).astype(np.int64)
    pt = np.hypot(np.asarray(P["px"][poff[i]:poff[i + 1]], np.float64), np.asarray(P["py"][poff[i]:poff[i + 1]], np.float64))
    hp = np.asarray(H["pid"][hoff[i]:hoff[i + 1]]).astype(np.int64)
    so = np.argsort(pid); j = np.clip(np.searchsorted(pid[so], hp), 0, len(pid) - 1); ok = pid[so[j]] == hp
    unmatched += int((~ok).sum())
    hv = np.where(ok, vp[so[j]], -1)
    hsv = int(np.argmax(np.bincount(vp, weights=pt * pt)))
    pu = ok & (hv != hsv)
    det = np.asarray(H["det"][hoff[i]:hoff[i + 1]]).astype(np.int64)[pu]
    lid = np.asarray(H["lid"][hoff[i]:hoff[i + 1]]).astype(np.int64)[pu]
    t = np.asarray(H["t"][hoff[i]:hoff[i + 1]]).astype(np.float64)[pu]
    ev_counts.append(cat_matrix(det, lid, t, np.zeros(len(det), np.int64))[0])
    ev_n.append(len(np.setdiff1d(np.unique(vp), [0, hsv])))
ev_counts = np.array(ev_counts); ev_n = np.array(ev_n, np.float64)
print(f"ttbar_pu200: {len(ev_n)} events, {ev_n.mean():.1f} pile-up vertices/event, unmatched hits {unmatched}", flush=True)

# ---------------- analytic closure + bootstrap
clo = closure(rows.mean(0), ev_counts.sum(0), ev_n.sum())
rng = np.random.default_rng([SEED, 0xC105, 100])
B = 2000
boot = np.empty((B, NC))
for b in range(B):
    ie = rng.integers(0, len(ev_n), len(ev_n)); ir = rng.integers(0, len(rows), len(rows))
    boot[b] = closure(rows[ir].mean(0), ev_counts[ie].sum(0), ev_n[ie].sum())
lo68, hi68 = np.percentile(boot, [16, 84], axis=0); lo95, hi95 = np.percentile(boot, [2.5, 97.5], axis=0)
hw68 = (hi68 - lo68) / 2

# ---------------- realised overlay from an independent pool (not the production manifest)
pool = PileupPool(keys, SEED + 1)
used, ov = [], np.zeros(NC)
row_of = {(int(a), int(b)): i for i, (a, b) in enumerate(keys)}
for n in ev_n.astype(int):
    _, kk = pool.draw_event(n_collisions=n)
    idx = np.array([row_of[(int(a), int(b))] for a, b in kk], np.int64)
    used.append(idx); ov += rows[idx].sum(0)
used = np.concatenate(used)
assert len(np.unique(used)) == len(used), "a pile-up row was reused"
clo_real = ev_counts.sum(0) / ov - 1.0

# ---------------- production manifest: duplicates and OOT fraction per window
man = np.load(D1 / "overlay_manifest.npz")
mkeys = np.stack([man["shard"], man["row"]], 1)
dup = len(mkeys) - len(np.unique(mkeys, axis=0))
sig_in, sig_late = [], []
for k in range(10):
    c, off, eid = store_cols(D1 / f"signal_hp_pu0_n500/compact/block_{k}/hits", ["t"])
    t = np.asarray(c["t"]).astype(np.float64); row = np.repeat(np.arange(len(off) - 1), np.diff(off))
    o = np.argsort(eid)                       # g = 50 k + rank of event_id (as in the event loop)
    sig_in += list(np.bincount(row[t < 25], minlength=len(off) - 1)[o]); sig_late += list(np.bincount(row[t >= 25], minlength=len(off) - 1)[o])
sig_in = np.array(sig_in, np.float64); sig_late = np.array(sig_late, np.float64)
mi = np.array([row_of[(int(a), int(b))] for a, b in mkeys], np.int64)
G = len(man["N"])
w_in = np.array([sig_in[g] + pu_in[mi[man["off"][g]:man["off"][g + 1]]].sum() for g in range(G)])
w_late = np.array([sig_late[(g + 1) % G] + pu_late[mi[man["off"][(g + 1) % G]:man["off"][(g + 1) % G + 1]]].sum() for g in range(G)])
oot = w_late / (w_in + w_late)
tt_late = float(np.mean([np.mean(np.asarray(H["t"][hoff[i]:hoff[i + 1]]) >= 25) for i in range(len(heid))]))
pu_late_frac = float(pu_late.sum() / (pu_late.sum() + pu_in.sum()))

nb = len(BARREL)
gate_barrel = bool(np.all(np.abs(clo[BARREL]) <= 0.02))
gate_all = bool(np.all(np.abs(clo[:N_LAYERS]) <= 0.02))
worst_b = BARREL[int(np.argmax(np.abs(clo[BARREL])))]
worst_a = int(np.argmax(np.abs(clo[:N_LAYERS])))
print("\n%-22s %9s %8s %20s %10s" % ("category", "analytic", "+-68%", "95% interval", "realised"))
for k, n in enumerate(NAMES):
    print("%-22s %+8.2f%% %7.2f%% [%+6.2f%%, %+6.2f%%] %+9.2f%%" % (n, 100 * clo[k], 100 * hw68[k], 100 * lo95[k], 100 * hi95[k],
                                                                100 * clo_real[k]))
print(f"\nbarrel layers: gate {'PASS' if gate_barrel else 'FAIL'}, worst {LAYER_NAMES[worst_b]} {100*clo[worst_b]:+.2f}%, "
      f"68% half-width mean {100*hw68[BARREL].mean():.2f}% max {100*hw68[BARREL].max():.2f}%")
print(f"all 48 layers: {'PASS' if gate_all else 'FAIL'}, worst {LAYER_NAMES[worst_a]} {100*clo[worst_a]:+.2f}%, "
      f"68% half-width mean {100*hw68[:N_LAYERS].mean():.2f}% max {100*hw68[:N_LAYERS].max():.2f}%")
print(f"manifest duplicates {dup}; OOT fraction per window mean {oot.mean():.4f} (sd {oot.std():.4f}); "
      f"released late fraction ttbar {tt_late:.4f}, pileup rows {pu_late_frac:.4f}")
res = {"f_nonempty": F_NONEMPTY, "seed": SEED, "pileup_rows": int(len(rows)), "ttbar_events": int(len(ev_n)),
       "pu_vertices_per_event": float(ev_n.mean()), "unmatched_hits": unmatched, "categories": NAMES,
       "closure_analytic": clo.tolist(), "ci68": [lo68.tolist(), hi68.tolist()], "ci95": [lo95.tolist(), hi95.tolist()],
       "halfwidth68": hw68.tolist(), "closure_realised": clo_real.tolist(), "realised_rows_used": int(len(used)),
       "realised_pool_seed": SEED + 1,
       "barrel": {"gate_abs_le_0p02": gate_barrel, "worst": LAYER_NAMES[worst_b], "worst_value": float(clo[worst_b]),
                  "halfwidth68_mean": float(hw68[BARREL].mean()), "halfwidth68_max": float(hw68[BARREL].max())},
       "all_layers": {"abs_le_0p02": gate_all, "worst": LAYER_NAMES[worst_a], "worst_value": float(clo[worst_a]),
                      "halfwidth68_mean": float(hw68[:N_LAYERS].mean()), "halfwidth68_max": float(hw68[:N_LAYERS].max()),
                      "n_layers_abs_gt_0p02": int(np.sum(np.abs(clo[:N_LAYERS]) > 0.02))},
       "phase0_reference": {"ttbar_events": 25, "halfwidth68_mean_barrel": 0.024},
       "manifest": {"duplicate_keys": int(dup), "windows": int(G)},
       "oot": {"per_window_mean": float(oot.mean()), "per_window_sd": float(oot.std()), "per_window_min": float(oot.min()),
               "per_window_max": float(oot.max()), "released_ttbar_late_frac": tt_late, "pileup_rows_late_frac": pu_late_frac},
       "runtime_s": time.time() - t0}
(OUT / "closure100.json").write_text(json.dumps(res, indent=1))
print("wrote", OUT / "closure100.json", f"({time.time() - t0:.0f} s)")
