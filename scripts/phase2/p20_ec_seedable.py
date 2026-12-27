"""P2.0 step 3: are endcap long-strip triplets seedable with 2D space points?  End-to-end efficiency of the S0 kernel
on true triplets whose edge pair (B, C) is one of the 35 endcap long-strip pairs of the Phase 1 map.

Production-style windows (window.ttbar_window / overlay_window: OOT folding, shuffled hits).  Per window:
  hit level  true consecutive triplets (first hit per layer, time order) of the selected particles; those on the 35 pairs
             are the denominator.  Reference: the Phase 1 S0 bits of the same triplets (strip centres, Phase 1 map).
  SP level   spacepoints.build on the window, true triplets of the same particles, S0 seed_masks with the space-point map
             (outputs/phase2/calibration/map_cal_sp.npz).  A hit-level triplet is found when the same particle has a
             found space-point triplet on the same three layers.
  particles  fraction of selected particles with >= 1 hit-level triplet on the 35 pairs that have >= 1 found
             space-point triplet with B or C on an endcap long-strip layer (Phase 1 reference: >= 1 found such triplet);
             and the fraction of them (and of all selected particles with a true in-map triplet) seeded anywhere.
Selections: ttbar  -- charged, truth pT > 1 GeV, |d0| < 300 mm (the calibration definition) of the in-time event;
            signal -- the prereg signal particles (H -> ss daughters, pT > 1 GeV, r_prod <= 260 mm) of the signal event.
Output: outputs/phase2/calibration/ec_ls_seedable_<sample>.json
Usage: python -I scripts/phase2/p20_ec_seedable.py ttbar FIRST LAST | signal FIRST LAST     (inclusive window indices)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
from offset4d.layers import LAYER_NAMES, consecutive_triples, first_hits_by_layer  # noqa: E402
from offset4d.p1event import MapCal, daughters  # noqa: E402
from offset4d.scenarios_p1 import Layout, unpack  # noqa: E402
from offset4d.spacepoints import SP_SIGMA_ALONG, build, load_default  # noqa: E402
from offset4d.strips import along_dir, sigma_along  # noqa: E402
from offset4d.triplets import seed_masks  # noqa: E402
from offset4d.truth import helix_params  # noqa: E402
from offset4d.window import Store, overlay_window, ttbar_window  # noqa: E402

D1 = ROOT / "data/phase1"
MC1 = MapCal(ROOT / "outputs/phase1/calibration/map_cal.npz")
MC2 = MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
GEO = load_default(ROOT)
EC_LS_LAYERS = {i for i, n in enumerate(LAYER_NAMES) if n.startswith(("LN", "LP"))}
PAIRS35 = {p for p in MC1.pairs if p[0] in EC_LS_LAYERS or p[1] in EC_LS_LAYERS}
assert len(PAIRS35) == 35, len(PAIRS35)
L = Layout(["S0"])
B_LRT, B_PR = L.bit("S0", "full", "LRT"), L.bit("S0", "full", "prompt")


def s0_bits(w, is_sp, sel, mc):
    """True consecutive triplets of the selected rows that are in map mc, with their S0 bits (LRT, prompt)."""
    lid = w["lid"].astype(np.int64)
    ps, ls, hs, ts = first_hits_by_layer(w["pid"], lid, w["t_window"].astype(np.float64), sel)
    tr = consecutive_triples(ps, ls, hs)
    if not len(tr):
        return np.zeros((0, 6), np.int64), np.zeros((0, 2), bool)
    inmap = np.array([tuple(t) in mc.tidx for t in tr[:, :3]], bool)
    tr = tr[inmap]
    if not len(tr):
        return tr, np.zeros((0, 2), bool)
    k = np.array([mc.tidx[tuple(t)] for t in tr[:, :3]], np.int64)
    det = w["det"].astype(np.int64)
    x, y, z = (w[c].astype(np.float64) for c in ("x", "y", "z"))
    ux, uy, uz = along_dir(det, x, y)
    sal = np.where(is_sp, SP_SIGMA_ALONG, sigma_along(det))
    X = np.ascontiguousarray(np.stack([x, y, z, np.arctan2(y, x), ux, uy, uz, sal], 1))
    n = len(x)
    T = np.full((n, 1), np.nan); SG = np.full((n, 1), np.nan)
    KEEP = L.keep_words([np.ones(n, bool)], np.ones(n, bool))
    mk = seed_masks(X, T, SG, KEEP, L.SCM, L.k, L.slack, tr[:, 3].copy(), tr[:, 4].copy(), tr[:, 5].copy(), k,
                    mc.CAL, mc.DPHIOUT, mc.DZOUT)
    bits = unpack(mk, 4)
    return tr, np.stack([bits[:, B_LRT], bits[:, B_PR]], 1).astype(bool)


def one(w, selected_pid):
    own0 = w["owner"] == 0
    sel = own0 & np.isin(w["pid"], selected_pid)
    tr1, b1 = s0_bits(w, np.zeros(len(sel), bool), sel, MC1)
    on35 = np.array([(int(t[1]), int(t[2])) in PAIRS35 for t in tr1], bool) if len(tr1) else np.zeros(0, bool)
    w2, info = build(w, GEO)
    sel2 = (w2["owner"] == 0) & np.isin(w2["pid"], selected_pid)
    tr2, b2 = s0_bits(w2, w2["is_sp"], sel2, MC2)
    pid1 = w["pid"][tr1[:, 3]] if len(tr1) else np.zeros(0, np.int64)
    pid2 = w2["pid"][tr2[:, 3]] if len(tr2) else np.zeros(0, np.int64)
    found2 = {(int(p), *map(int, t[:3])) for p, t, b in zip(pid2, tr2, b2) if b[0]}
    found2p = {(int(p), *map(int, t[:3])) for p, t, b in zip(pid2, tr2, b2) if b[1]}
    exist2 = {(int(p), *map(int, t[:3])) for p, t in zip(pid2, tr2)}
    r = {"n35": int(on35.sum()), "p1_LRT": int(b1[on35, 0].sum()), "p1_prompt": int(b1[on35, 1].sum())}
    keys = [(int(p), *map(int, t[:3])) for p, t in zip(pid1[on35], tr1[on35])]
    r["sp_exists"] = sum(k in exist2 for k in keys)
    r["sp_LRT"] = sum(k in found2 for k in keys)
    r["sp_prompt"] = sum(k in found2p for k in keys)
    # particle level
    parts = {int(p) for p in pid1[on35]}
    ec2 = {int(p) for p, t, b in zip(pid2, tr2, b2) if b[0] and (int(t[1]) in EC_LS_LAYERS or int(t[2]) in EC_LS_LAYERS)}
    ec1 = {int(p) for p, t, b in zip(pid1, tr1, b1) if b[0] and (int(t[1]), int(t[2])) in PAIRS35}
    r["particles"] = len(parts); r["particles_sp_LRT"] = len(parts & ec2); r["particles_p1_LRT"] = len(parts & ec1)
    # the same particles seeded anywhere (any found triplet of the map, S0 LRT)
    any2 = {int(p) for p, b in zip(pid2, b2) if b[0]}
    any1 = {int(p) for p, b in zip(pid1, b1) if b[0]}
    r["particles_any_sp_LRT"] = len(parts & any2); r["particles_any_p1_LRT"] = len(parts & any1)
    allp = {int(p) for p in pid1} | {int(p) for p in pid2}
    r["all_particles_with_triplets"] = len(allp)
    r["all_particles_any_sp_LRT"] = len(allp & any2); r["all_particles_any_p1_LRT"] = len(allp & any1)
    r["sp_info"] = info
    return r


def main():
    sample, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    T0 = time.time()
    rows = []
    if sample == "ttbar":
        D = D1 / "ttbar_pu200_n100/compact"
        tt = Store(D / "hits", salt=0x77)
        P = {k: np.load(D / "particles" / f"{k}.npy") for k in ("particle_id", "charge", "vx", "vy", "vz", "px", "py", "pz")}
        Poff = np.load(D / "particles/off.npy")
        for j in range(a, b + 1):
            w = ttbar_window(j, tt)
            s, e = Poff[j], Poff[j + 1]
            hx = helix_params(*(P[c][s:e] for c in ("vx", "vy", "vz", "px", "py", "pz", "charge")))
            good = (np.abs(P["charge"][s:e]) > 0.5) & (hx["pt"] > 1.0) & (hx["abs_d0"] < 300)
            rows.append(one(w, P["particle_id"][s:e][good].astype(np.int64)))
            print(f"tt {j}: {rows[-1]}  {time.time() - T0:.0f} s", flush=True)
    else:
        sys.path.insert(0, str(ROOT / "scripts/phase1"))
        from p1_controls import Signal  # noqa: E402  (module level: map + output dir only)
        sig = Signal()
        pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
        man = dict(np.load(D1 / "overlay_manifest.npz"))
        for g in range(a, b + 1):
            w = overlay_window(g, sig, pu, man, 500)
            p, _ = sig.particles(g)
            sel, kin = daughters(p)
            keep = sel & (kin["pt"] > 1.0) & (kin["r_prod"] <= 260.0)
            rows.append(one(w, kin["pid"][keep]))
            print(f"sig {g}: {rows[-1]}  {time.time() - T0:.0f} s", flush=True)
    tot = {k: int(sum(r[k] for r in rows)) for k in rows[0] if k != "sp_info"}
    eff = {"sp_level_LRT": tot["sp_LRT"] / max(tot["n35"], 1), "sp_level_prompt": tot["sp_prompt"] / max(tot["n35"], 1),
           "sp_triplet_exists": tot["sp_exists"] / max(tot["n35"], 1), "phase1_LRT": tot["p1_LRT"] / max(tot["n35"], 1),
           "phase1_prompt": tot["p1_prompt"] / max(tot["n35"], 1),
           "particle_sp_LRT": tot["particles_sp_LRT"] / max(tot["particles"], 1),
           "particle_phase1_LRT": tot["particles_p1_LRT"] / max(tot["particles"], 1),
           "particle_any_seed_sp_LRT": tot["particles_any_sp_LRT"] / max(tot["particles"], 1),
           "particle_any_seed_phase1_LRT": tot["particles_any_p1_LRT"] / max(tot["particles"], 1),
           "all_particles_any_seed_sp_LRT": tot["all_particles_any_sp_LRT"] / max(tot["all_particles_with_triplets"], 1),
           "all_particles_any_seed_phase1_LRT": tot["all_particles_any_p1_LRT"] / max(tot["all_particles_with_triplets"], 1)}
    out = {"sample": sample, "windows": [a, b], "n_windows": len(rows), "totals": tot, "efficiency": eff,
           "sp_per_window": float(np.mean([r["sp_info"]["n_sp"] for r in rows])),
           "ec_ls_hits_per_window": float(np.mean([r["sp_info"]["n_ec_hits"] for r in rows])),
           "seconds": time.time() - T0}
    (ROOT / f"outputs/phase2/calibration/ec_ls_seedable_{sample}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
