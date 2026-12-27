"""P2.0 step 1: geometry of the endcap long-strip sensors from the calibration sample (100 ttbar_pu200 events; never
the signal sample).

Finding that motivates it (outputs/phase2/p20_endcap_decision.md): every endcap long-strip disk has 8 sensor planes,
2 rings x 2 staggered rows x 2 sides 5 mm apart; for pT > 1 GeV particles 97% of disk crossings leave a hit on both
sides, and the strips of the two sides are tilted by about +-20 mrad: the modules are double-sided stereo modules.

Per sensor (module key `mod` = volume << 32 | layer << 20 | surface) this script measures
  z       plane position [mm] (stored hit z, identical for all hits of the sensor)
  u       strip direction in the transverse plane: median direction of (true - stored) position over its hits with
          |true - stored| > 20 mm (the stored position is the strip centre, so true - stored lies along the strip);
          cross-checked without truth: the stored strip centres of one sensor lie on a line perpendicular to u
  c, h    centre of the strip-centre line and strip half-length (max |projection of true - stored on u|)
  partner the sensor on the other side of the same module: most frequent sensor hit by the same particle at
          |dz| = 5 mm in the same layer
Output: outputs/phase2/calibration/ec_ls_geometry.npz (+ .json summary)
Usage: python -I scripts/phase2/p20_ec_geometry.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d.window import Store  # noqa: E402

OUT = ROOT / "outputs/phase2/calibration"
OUT.mkdir(parents=True, exist_ok=True)
HT = Store(ROOT / "data/phase1/ttbar_pu200_n100/compact/hits", salt=0x77)
EC_LS = (6, 8)

acc = []
co = defaultdict(Counter)
for j in range(len(HT)):
    h = HT.row(j)
    s = np.where(np.isin(h["det"], EC_LS))[0]
    x, y, z = (h[c][s].astype(np.float64) for c in ("x", "y", "z"))
    tx, ty = h["tx"][s].astype(np.float64), h["ty"][s].astype(np.float64)
    mod = h["mod"][s]; pid = h["pid"][s]; lid = h["lid"][s].astype(np.int64)
    acc.append(np.column_stack([mod.astype(np.float64), x, y, z, tx - x, ty - y]))
    # partners: same particle, same layer, |dz| = 5 mm
    key = pid.astype(np.int64) * 64 + lid
    o = np.argsort(key, kind="stable")
    ks = key[o]
    st = np.r_[0, np.where(ks[1:] != ks[:-1])[0] + 1, len(ks)]
    for a, b in zip(st[:-1], st[1:]):
        if b - a < 2 or pid[o[a]] <= 0:
            continue
        idx = o[a:b]
        for u in range(len(idx)):
            for v in range(u + 1, len(idx)):
                if abs(abs(z[idx[u]] - z[idx[v]]) - 5.0) < 0.3:
                    co[int(mod[idx[u]])][int(mod[idx[v]])] += 1
                    co[int(mod[idx[v]])][int(mod[idx[u]])] += 1
    if j % 20 == 0:
        print(f"event {j}", flush=True)
ACC = np.concatenate(acc)
MODS = ACC[:, 0].astype(np.int64)
o = np.argsort(MODS, kind="stable"); ACC = ACC[o]; MODS = MODS[o]
st = np.r_[0, np.where(MODS[1:] != MODS[:-1])[0] + 1, len(MODS)]
ctr, zz, dirs, hl = {}, {}, {}, {}
for a, b in zip(st[:-1], st[1:]):
    m = int(MODS[a]); blk = ACC[a:b]
    ctr[m] = blk[:, 1:3]; zz[m] = blk[:, 3]
    dn = np.hypot(blk[:, 4], blk[:, 5]); ok = dn > 20
    dirs[m] = blk[ok, 4:6] / dn[ok, None]; hl[m] = dn[ok]
mods = sorted(ctr)
rows = []
for m in mods:
    pts = ctr[m]; zp = float(np.median(zz[m]))
    if len(dirs[m]) >= 3:
        D = np.array(dirs[m])
        ref = D[0]
        D = D * np.sign(D @ ref)[:, None]
        u = np.median(D, 0); u /= np.hypot(*u)
        if u[0] * pts[:, 0].mean() + u[1] * pts[:, 1].mean() < 0:
            u = -u                                   # point outwards
        half = float(np.percentile(hl[m], 99.5))
    else:
        u = np.array([np.nan, np.nan]); half = np.nan
    # truth-free check: principal axis of the stored centres (needs >= 2 distinct strips)
    if len(pts) >= 5 and np.ptp(pts, 0).max() > 1.0:
        q = pts - pts.mean(0)
        w, V = np.linalg.eigh(q.T @ q)
        perp = V[:, 1]
        ortho = float(abs(perp @ u)) if np.isfinite(u).all() else np.nan    # ~0 if the centres line is perpendicular to u
    else:
        ortho = np.nan
    partner = co[m].most_common(1)[0][0] if co[m] else -1
    n_pair = co[m].most_common(1)[0][1] if co[m] else 0
    rows.append((m, zp, u[0], u[1], pts[:, 0].mean(), pts[:, 1].mean(), half, partner, n_pair, len(pts), len(dirs[m]), ortho))
A = np.array(rows, dtype=np.float64)
mod_arr = np.array([r[0] for r in rows], np.int64); partner = np.array([r[7] for r in rows], np.int64)
pidx = {m: i for i, m in enumerate(mod_arr)}
mutual = np.array([partner[i] >= 0 and partner[pidx.get(int(partner[i]), i)] == mod_arr[i] if int(partner[i]) in pidx else False
                   for i in range(len(mod_arr))])
r_c = np.hypot(A[:, 4], A[:, 5])
radial = np.stack([A[:, 4], A[:, 5]], 1) / r_c[:, None]
ang = np.arctan2(radial[:, 0] * A[:, 3] - radial[:, 1] * A[:, 2], (radial * A[:, 2:4]).sum(1))
stereo = []
for i in range(len(mod_arr)):
    j = pidx.get(int(partner[i]))
    if j is not None and np.isfinite(A[i, 2]) and np.isfinite(A[j, 2]):
        stereo.append(abs(np.arcsin(np.clip(A[i, 2] * A[j, 3] - A[i, 3] * A[j, 2], -1, 1))))
stereo = np.array(stereo)
np.savez(OUT / "ec_ls_geometry.npz", mod=mod_arr, z=A[:, 1], ux=A[:, 2], uy=A[:, 3], cx=A[:, 4], cy=A[:, 5], half=A[:, 6],
         partner=partner, n_pair=A[:, 8].astype(np.int64), mutual=mutual)
summ = {"sample": "ttbar_pu200 shard 0, 100 events (calibration sample)", "n_sensors": int(len(mod_arr)),
        "sensors_with_direction": int(np.isfinite(A[:, 2]).sum()), "mutual_partner_frac": float(mutual.mean()),
        "half_length_mm": {"median": float(np.nanmedian(A[:, 6])), "p5": float(np.nanpercentile(A[:, 6], 5)), "p95": float(np.nanpercentile(A[:, 6], 95))},
        "strip_angle_to_local_radial_mrad": {"p5": float(np.nanpercentile(ang, 5) * 1e3), "p50": float(np.nanpercentile(np.abs(ang), 50) * 1e3), "p95": float(np.nanpercentile(ang, 95) * 1e3)},
        "stereo_angle_between_sides_mrad": {"median": float(np.median(stereo) * 1e3), "p5": float(np.percentile(stereo, 5) * 1e3), "p95": float(np.percentile(stereo, 95) * 1e3)},
        "truth_free_check_|perp_axis.u|": {"median": float(np.nanmedian(A[:, 11])), "p95": float(np.nanpercentile(A[:, 11], 95))},
        "planes_z_mm": sorted({round(float(v), 1) for v in A[:, 1] if v > 0})[:16]}
(OUT / "ec_ls_geometry.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
