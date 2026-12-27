"""P2.0: 2D space points from the double-sided endcap long-strip modules (decision in outputs/phase2/p20_endcap_decision.md).

ColliderML's ODD endcap long-strip modules are two sensors 5 mm apart in z whose 155 mm strips are tilted by +-20 mrad
from the module axis (stereo angle 40.0 mrad; geometry measured on the calibration sample by
scripts/phase2/p20_ec_geometry.py -> outputs/phase2/calibration/ec_ls_geometry.npz).  A hit stores the strip centre c;
the hit lies on the line c + lambda u, |lambda| <= h (strip half-length).  Two hits on the two sensors of one module
define a space point: the intersection of their strip lines (2x2 solve in the transverse plane), placed at the module
mid-plane z.  For a track crossing both sensors this is the midpoint of its two crossing points; any pair whose
intersection lies on both strips (|lambda_i| <= h + LAMBDA_TOL) is kept, so combinatorial ghosts in pile-up are kept too
(truth id -1).  The construction is purely geometric (no time), so every timing scenario sees the same space points.

Hits of the endcap long-strip sensors that do not pair are dropped from seeding; all other hits pass unchanged.
A space point carries the indices of its two hits (`sp_h1`, `sp_h2`): per-hit measured times are combined after the
time model (combine_times: mean time, sigma / sqrt(2) for equal sigmas, keep = keep_1 and keep_2).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

EC_LS_DET = (6, 8)
LAMBDA_TOL = 40.0         # mm beyond the strip end; the estimate is then clipped to the strip (scan: outputs/phase2/calibration/ec_ls_sp_validation.json)
SP_SIGMA_ALONG = 18.5     # mm, radial (along-strip) rms of true space points of pT > 1 GeV particles (same file)


class ECGeometry:
    def __init__(self, path):
        z = np.load(path)
        self.mod = z["mod"]; self.z = z["z"]; self.u = np.stack([z["ux"], z["uy"]], 1)
        self.half = z["half"]; self.partner = z["partner"]
        o = np.argsort(self.mod)
        self._sorted = self.mod[o]; self._o = o

    def index(self, mods):
        mods = np.asarray(mods, np.int64)
        k = np.clip(np.searchsorted(self._sorted, mods), 0, len(self._sorted) - 1)
        i = self._o[k]
        return np.where(self._sorted[k] == mods, i, -1)


def build(w: dict, geo: ECGeometry, tol: float = None, clip: bool = True):
    """Replace the endcap long-strip hits of window w by space points.

    Returns (w2, info): w2 has the same keys as w (per-row arrays) plus `sp_h1`, `sp_h2` (indices into w of the two hits,
    -1 for ordinary hits) and `is_sp`; rows = all non-endcap-long-strip hits of w (same order) followed by the space points.
    """
    det = np.asarray(w["det"]).astype(np.int64)
    ec = np.isin(det, EC_LS_DET)
    idx = np.where(ec)[0]
    gi = geo.index(w["mod"][idx])
    ok = gi >= 0
    idx, gi = idx[ok], gi[ok]
    z_s = geo.z[gi]
    p_gi = geo.index(geo.partner[gi])
    front = np.abs(z_s) < np.abs(geo.z[np.maximum(p_gi, 0)])
    key = np.where(front, geo.mod[gi], geo.partner[gi])          # module key = front sensor
    f_idx, f_key = idx[front], key[front]
    b_idx, b_key = idx[~front], key[~front]
    ob = np.argsort(b_key, kind="stable")
    b_idx, b_key = b_idx[ob], b_key[ob]
    lo = np.searchsorted(b_key, f_key, "left"); hi = np.searchsorted(b_key, f_key, "right")
    n = hi - lo
    h1 = np.repeat(f_idx, n)
    starts = np.repeat(lo, n)
    offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    h2 = b_idx[starts + offs]
    g1 = geo.index(w["mod"][h1]); g2 = geo.index(w["mod"][h2])
    x1 = np.stack([w["x"][h1], w["y"][h1]], 1).astype(np.float64)
    x2 = np.stack([w["x"][h2], w["y"][h2]], 1).astype(np.float64)
    u1 = geo.u[g1]; u2 = geo.u[g2]
    # x1 + l1 u1 = x2 + l2 u2  ->  [u1, -u2] (l1, l2) = x2 - x1
    det2 = u1[:, 0] * (-u2[:, 1]) - u1[:, 1] * (-u2[:, 0])
    d = x2 - x1
    l1 = (d[:, 0] * (-u2[:, 1]) - d[:, 1] * (-u2[:, 0])) / det2
    l2 = (u1[:, 0] * d[:, 1] - u1[:, 1] * d[:, 0]) / det2
    tol = LAMBDA_TOL if tol is None else tol
    good = (np.abs(l1) <= geo.half[g1] + tol) & (np.abs(l2) <= geo.half[g2] + tol)
    h1, h2, l1, l2 = h1[good], h2[good], l1[good], l2[good]
    if clip:                                   # the true position lies on both strips: clip to the strip extent
        l1 = np.clip(l1, -geo.half[g1[good]], geo.half[g1[good]])
        l2 = np.clip(l2, -geo.half[g2[good]], geo.half[g2[good]])
    p = 0.5 * ((x1[good] + l1[:, None] * u1[good]) + (x2[good] + l2[:, None] * u2[good]))
    keep_rows = np.where(~ec)[0]
    nsp = len(h1)
    out = {}
    for k, v in w.items():
        v = np.asarray(v)
        if k in ("x", "y"):
            spv = p[:, 0 if k == "x" else 1].astype(v.dtype)
        elif k == "z":
            spv = (0.5 * (v[h1].astype(np.float64) + v[h2].astype(np.float64))).astype(v.dtype)
        elif k in ("tx", "ty", "tz"):
            spv = (0.5 * (v[h1].astype(np.float64) + v[h2].astype(np.float64))).astype(v.dtype)
        elif k in ("t", "t_window"):
            spv = np.minimum(v[h1], v[h2])
        elif k == "pid":                        # truth id only if both hits come from one particle of one sub-event
            same = v[h1] == v[h2]
            for kk in ("owner", "src"):
                if kk in w:
                    same &= np.asarray(w[kk])[h1] == np.asarray(w[kk])[h2]
            spv = np.where(same, v[h1], -1).astype(v.dtype)
        elif k == "used":
            spv = (v[h1] | v[h2])
        elif k == "oot":
            spv = v[h1] & v[h2]
        else:                                   # det, lid, mod, owner, src: from the front hit
            spv = v[h1]
        out[k] = np.concatenate([v[keep_rows], spv])
    out["sp_h1"] = np.concatenate([np.full(len(keep_rows), -1, np.int64), h1])
    out["sp_h2"] = np.concatenate([np.full(len(keep_rows), -1, np.int64), h2])
    out["orig_row"] = np.concatenate([keep_rows, np.full(nsp, -1, np.int64)])
    out["is_sp"] = np.concatenate([np.zeros(len(keep_rows), bool), np.ones(nsp, bool)])
    info = {"n_ec_hits": int(ec.sum()), "n_front": int(len(f_idx)), "n_back": int(len(b_idx)), "n_candidates": int(n.sum()),
            "n_sp": int(nsp), "n_true_sp": int((out["pid"][len(keep_rows):] > 0).sum()) if nsp else 0,
            "lambda_tol_mm": float(tol)}
    return out, info


def combine_times(t, sg, keep, w2):
    """Per-row measured time, test sigma and keep for the rows of a space-point window from per-hit arrays of the
    original window (t, sg, keep: (n_orig,) or (n_orig, NS)).  Space point: mean time, sigma sqrt(s1^2 + s2^2) / 2,
    keep = keep_1 & keep_2 (NaN sigma stays NaN: no time on that class)."""
    orow = w2["orig_row"]; h1 = w2["sp_h1"]; h2 = w2["sp_h2"]; sp = w2["is_sp"]
    t = np.asarray(t); sg = np.asarray(sg); keep = np.asarray(keep)
    a = np.where(sp, h1, orow); b = np.where(sp, h2, orow)
    T = 0.5 * (t[a] + t[b])
    S = 0.5 * np.sqrt(sg[a] ** 2 + sg[b] ** 2)
    S = np.where(sp if T.ndim == 1 else sp[:, None], S, sg[a])
    T = np.where(sp if T.ndim == 1 else sp[:, None], T, t[a])
    K = keep[a] & keep[b]
    return T, S, K


def load_default(root) -> ECGeometry:
    return ECGeometry(Path(root) / "outputs/phase2/calibration/ec_ls_geometry.npz")
