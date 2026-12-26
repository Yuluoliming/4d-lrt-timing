"""P2.0 side check (scope note for QA): are the barrel long strips double-sided stereo modules too?
Per crossing of a barrel long-strip layer (det 7) by a charged pT > 1 GeV, |d0| < 300 mm particle (ttbar calibration
events 0..19): number of hits, radial gap between them, and the angle between the strip directions of the two
sensors (from true - stored positions: the stored point is the strip centre).
Output: outputs/phase2/calibration/barrel_ls_check.json.  Usage: python -I scripts/phase2/p20_barrel_ls_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d.truth import helix_params  # noqa: E402
from offset4d.window import Store  # noqa: E402

D = ROOT / "data/phase1/ttbar_pu200_n100/compact"
HT = Store(D / "hits", salt=0x77)
P = {k: np.load(D / "particles" / f"{k}.npy") for k in ("particle_id", "charge", "vx", "vy", "vz", "px", "py", "pz")}
Poff = np.load(D / "particles/off.npy")
nh = []; gaps = []; angs = []
for j in range(20):
    h = HT.row(j)
    a, b = Poff[j], Poff[j + 1]
    hx = helix_params(*(P[c][a:b] for c in ("vx", "vy", "vz", "px", "py", "pz", "charge")))
    good = set(P["particle_id"][a:b][(np.abs(P["charge"][a:b]) > 0.5) & (hx["pt"] > 1) & (hx["abs_d0"] < 300)].tolist())
    s = np.where((h["det"] == 7) & np.isin(h["pid"], list(good)))[0]
    key = h["pid"][s].astype(np.int64) * 64 + h["lid"][s]
    o = np.argsort(key, kind="stable"); s = s[o]; key = key[o]
    st = np.r_[0, np.where(key[1:] != key[:-1])[0] + 1, len(key)]
    for u, v in zip(st[:-1], st[1:]):
        idx = s[u:v]; nh.append(len(idx))
        if len(idx) == 2:
            r = np.hypot(h["x"][idx], h["y"][idx]).astype(float)
            gaps.append(abs(r[1] - r[0]))
            d = np.stack([h["tx"][idx] - h["x"][idx], h["ty"][idx] - h["y"][idx], h["tz"][idx] - h["z"][idx]], 1).astype(float)
            n = np.linalg.norm(d, axis=1)
            if (n > 20).all():
                d /= n[:, None]
                # strip direction tilt from the z axis in the local (rphi, z) plane, per sensor
                phi = np.arctan2(h["y"][idx], h["x"][idx]).astype(float)
                rphi = -d[:, 0] * np.sin(phi) + d[:, 1] * np.cos(phi)
                angs.append(np.sort(np.arctan2(rphi * np.sign(d[:, 2]), np.abs(d[:, 2]))))
nh = np.array(nh); gaps = np.array(gaps); angs = np.array(angs)
out = {"crossings": int(len(nh)), "frac_two_hits": float(np.mean(nh == 2)), "frac_one_hit": float(np.mean(nh == 1)),
       "frac_more": float(np.mean(nh > 2)), "radial_gap_mm_median": float(np.median(gaps)),
       "tilt_mrad_sensor_lo_median": float(np.median(angs[:, 0]) * 1e3), "tilt_mrad_sensor_hi_median": float(np.median(angs[:, 1]) * 1e3),
       "stereo_mrad_median": float(np.median(np.abs(angs[:, 1] - angs[:, 0])) * 1e3), "n_angle_pairs": int(len(angs))}
(ROOT / "outputs/phase2/calibration/barrel_ls_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
