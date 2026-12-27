"""P2.0 step 2: validate the endcap long-strip space points (offset4d.spacepoints) on the calibration sample
(100 ttbar_pu200 events, all hits of each event).

  efficiency  per crossing of an endcap long-strip disk by a charged particle with pT > 1 GeV and |d0| < 300 mm:
              fraction with a true space point (both hits from that particle) in that layer
  resolution  space point - mean true position of its two hits: radial, r*phi, and z (mid-plane)
  ghosts      space points whose two hits come from different particles, per event and as a fraction
Output: outputs/phase2/calibration/ec_ls_sp_validation.json
Usage: python -I scripts/phase2/p20_sp_validate.py [n_events]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d.spacepoints import EC_LS_DET, LAMBDA_TOL, build, load_default  # noqa: E402
from offset4d.truth import helix_params  # noqa: E402
from offset4d.window import Store  # noqa: E402

D = ROOT / "data/phase1/ttbar_pu200_n100/compact"
HT = Store(D / "hits", salt=0x77)
P = {k: np.load(D / "particles" / f"{k}.npy") for k in ("particle_id", "charge", "vx", "vy", "vz", "px", "py", "pz")}
Poff = np.load(D / "particles/off.npy")
geo = load_default(ROOT)
NE = int(sys.argv[1]) if len(sys.argv) > 1 else 100
# scan of the strip-end tolerance on events 0, 5, ..., 95 (scratch run 2026-12-19, clip on): per-crossing efficiency,
# space points per event, ghost fraction, radial rms of true pT > 1 GeV space points [mm]
TOL_SCAN = {"2": [0.8810, 13799, 0.663, 18.4], "10": [0.9203, 15045, 0.668, 18.4], "20": [0.9494, 16614, 0.674, 18.3],
            "40": [0.9609, 19500, 0.687, 18.3], "80": [0.9630, 24635, 0.717, 18.3], "160": [0.9637, 33555, 0.773, 18.4]}

n_cross = n_cross_sp = 0; n_cross_2side = 0
dr, drphi, dz = [], [], []
nsp, ntrue, ncand = [], [], []
for j in range(NE):
    h = HT.row(j)
    h["t_window"] = h["t"].astype(np.float64)
    a, b = Poff[j], Poff[j + 1]
    pid = P["particle_id"][a:b].astype(np.int64)
    hx = helix_params(*(P[c][a:b] for c in ("vx", "vy", "vz", "px", "py", "pz", "charge")))
    good = set(pid[(np.abs(P["charge"][a:b]) > 0.5) & (hx["pt"] > 1.0) & (hx["abs_d0"] < 300)].tolist())
    w2, info = build(h, geo)
    sp = w2["is_sp"]
    nsp.append(info["n_sp"]); ntrue.append(info["n_true_sp"]); ncand.append(info["n_candidates"])
    # crossings: (particle, layer) with >= 1 endcap long-strip hit
    ec = np.isin(h["det"], EC_LS_DET) & np.isin(h["pid"], list(good))
    cr = set(zip(h["pid"][ec].tolist(), h["lid"][ec].tolist()))
    zs = {}
    for p_, l_, z_ in zip(h["pid"][ec].tolist(), h["lid"][ec].tolist(), np.round(np.abs(h["z"][ec]), 1).tolist()):
        zs.setdefault((p_, l_), set()).add(z_)
    two = {k for k, v in zs.items() if any(abs(abs(x - y) - 5.0) < 0.3 for x in v for y in v)}
    spt = sp & (w2["pid"] > 0)
    have = set(zip(w2["pid"][spt].tolist(), w2["lid"][spt].tolist()))
    n_cross += len(cr); n_cross_2side += len(two); n_cross_sp += len(cr & have)
    # resolution of true space points
    x = w2["x"][spt].astype(np.float64); y = w2["y"][spt].astype(np.float64)
    tx = w2["tx"][spt].astype(np.float64); ty = w2["ty"][spt].astype(np.float64)
    r, rt = np.hypot(x, y), np.hypot(tx, ty)
    sel1 = np.isin(w2["pid"][spt], list(good))
    dr.append((r - rt)[sel1]); drphi.append((rt * np.angle(np.exp(1j * (np.arctan2(y, x) - np.arctan2(ty, tx)))))[sel1])
    dz.append((w2["z"][spt].astype(np.float64) - w2["tz"][spt].astype(np.float64))[sel1])
    if j % 20 == 0:
        print(f"event {j}: {info}", flush=True)
dr = np.concatenate(dr); drphi = np.concatenate(drphi); dz = np.concatenate(dz)
q = lambda v: {f"p{p}": float(np.percentile(v, p)) for p in (1, 16, 50, 84, 99)} | {"rms": float(np.std(v))}  # noqa: E731
out = {"sample": f"ttbar_pu200 shard 0, first {NE} events, all hits", "geometry": "outputs/phase2/calibration/ec_ls_geometry.npz",
       "crossings_pt1_d0lt300": n_cross, "with_hits_on_both_sides": n_cross_2side, "with_true_space_point": n_cross_sp,
       "sp_efficiency": n_cross_sp / n_cross, "sp_efficiency_given_both_sides": n_cross_sp / max(n_cross_2side, 1),
       "per_event": {"candidates": float(np.mean(ncand)), "space_points": float(np.mean(nsp)), "true_space_points": float(np.mean(ntrue))},
       "ghost_fraction": 1.0 - float(np.sum(ntrue) / np.sum(nsp)),
       "resolution_mm_true_sp_of_pt1_d0lt300_particles": {"radial": q(dr), "rphi": q(drphi), "z_midplane_minus_truth": q(dz)},
       "single_hit_radial_rms_mm": 45.0, "lambda_tol_mm": LAMBDA_TOL, "clip_to_strip": True,
       "tolerance_scan_20_events": TOL_SCAN}
(ROOT / "outputs/phase2/calibration/ec_ls_sp_validation.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
