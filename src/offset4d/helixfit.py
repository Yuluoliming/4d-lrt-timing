"""Prototype 3D helix fit that treats long strips as 1D measurements.

Each hit contributes two residuals in its own measurement frame:
  barrel  (cylinder r = r_hit):  r * dphi  [sigma_rphi]   and  dz  [sigma_along: 31.3 mm on long strips]
  endcap  (plane    z = z_hit):  r * dphi  [sigma_rphi]   and  dr  [sigma_along: 45.0 mm on long strips]
so a long-strip centre pulls the helix only across the strip.  `naive=True` gives the wrong alternative (strip centre
used as a 2D point with the short-strip along-strip error) for comparison.

Parameters (ACTS perigee about the z axis): d0 [mm], z0 [mm], phi0, cot(theta), q/pT [1/GeV].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .constants import B_TESLA, DET_IS_BARREL, SIGMA_ALONG, SIGMA_RPHI
from .truth import KAPPA


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _circle(p, b_tesla):
    d0, z0, phi0, cot, qopt = p
    s = 1.0 if qopt >= 0 else -1.0
    R = 1.0 / max(abs(qopt) * KAPPA * b_tesla, 1e-12)
    px0, py0 = -d0 * np.sin(phi0), d0 * np.cos(phi0)
    cx, cy = px0 + s * R * np.sin(phi0), py0 - s * R * np.cos(phi0)
    a0 = np.arctan2(py0 - cy, px0 - cx)
    return s, R, cx, cy, a0


def predict(p, x, y, z, barrel, b_tesla=B_TESLA):
    """Predicted (phi, z) on barrel cylinders and (phi, r) on endcap planes; also returns the path angle psi."""
    d0, z0, phi0, cot, qopt = p
    s, R, cx, cy, a0 = _circle(p, b_tesla)
    rm = np.hypot(x, y)
    phim = np.arctan2(y, x)
    D = max(np.hypot(cx, cy), 1e-12)
    ex, ey = cx / D, cy / D
    out_phi = np.empty(len(x))
    out_b = np.empty(len(x))          # z (barrel) or r (endcap)
    psi_all = np.empty(len(x))
    # barrel: circle / cylinder intersection, the one closest in phi to the hit
    a = (rm * rm - R * R + D * D) / (2.0 * D)
    h2 = rm * rm - a * a
    ok = h2 >= 0.0
    h = np.sqrt(np.maximum(h2, 0.0))
    p1x, p1y = a * ex - h * ey, a * ey + h * ex
    p2x, p2y = a * ex + h * ey, a * ey - h * ex
    f1, f2 = np.arctan2(p1y, p1x), np.arctan2(p2y, p2x)
    use1 = np.abs(_wrap(f1 - phim)) <= np.abs(_wrap(f2 - phim))
    bx = np.where(use1, p1x, p2x)
    by = np.where(use1, p1y, p2y)
    # no crossing: closest point of the circle to the hit (penalised by the residual itself)
    tx, ty = x - cx, y - cy
    tn = np.maximum(np.hypot(tx, ty), 1e-12)
    bx = np.where(ok, bx, cx + R * tx / tn)
    by = np.where(ok, by, cy + R * ty / tn)
    psi_b = np.mod(s * (a0 - np.arctan2(by - cy, bx - cx)), 2.0 * np.pi)
    # endcap: path angle from z
    psi_e = (z - z0) / (R * cot) if abs(cot) > 1e-9 else np.full(len(x), np.nan)
    ae = a0 - s * psi_e
    exx, eyy = cx + R * np.cos(ae), cy + R * np.sin(ae)
    out_phi = np.where(barrel, np.arctan2(by, bx), np.arctan2(eyy, exx))
    out_b = np.where(barrel, z0 + R * psi_b * cot, np.hypot(exx, eyy))
    psi_all = np.where(barrel, psi_b, psi_e)
    return out_phi, out_b, psi_all


@dataclass
class FitResult:
    params: np.ndarray
    cov: np.ndarray
    chi2: float
    ndf: int
    success: bool


def initial_guess(x, y, z, barrel, sig_along, b_tesla=B_TESLA):
    """Circle through the innermost, a middle and the outermost hit; line in (s, z) from well-measured coordinates."""
    r = np.hypot(x, y)
    o = np.argsort(r)
    i, m, k = o[0], o[len(o) // 2], o[-1]
    ax, ay, bx, by = x[i] - x[m], y[i] - y[m], x[k] - x[m], y[k] - y[m]
    det = 2.0 * (ax * by - ay * bx)
    det = det if abs(det) > 1e-9 else 1e-9
    a2, b2 = ax * ax + ay * ay, bx * bx + by * by
    cx = x[m] + (a2 * by - b2 * ay) / det
    cy = y[m] + (b2 * ax - a2 * bx) / det
    R = np.hypot(x[m] - cx, y[m] - cy)
    # sense of rotation from inner to outer hit: clockwise -> positive charge
    cross = (x[m] - x[i]) * (y[k] - y[m]) - (y[m] - y[i]) * (x[k] - x[m])
    s = 1.0 if cross < 0 else -1.0
    cn = np.hypot(cx, cy)
    d0 = s * (R - cn)
    ux, uy = -cx / cn, -cy / cn
    phi0 = np.arctan2(-s * ux, s * uy)
    pt = KAPPA * b_tesla * R
    # z line: use hits whose z is well measured (barrel non-long strips) or endcap hits
    good = ~barrel | (sig_along < 5.0)
    ang = np.mod(s * (np.arctan2(-cy, -cx) - np.arctan2(y - cy, x - cx)), 2 * np.pi)
    sarc = R * ang
    if good.sum() >= 2:
        A = np.vstack([np.ones(good.sum()), sarc[good]]).T
        z0, cot = np.linalg.lstsq(A, z[good], rcond=None)[0]
    else:
        z0, cot = 0.0, 0.0
    return np.array([d0, z0, phi0, cot, s / pt])


def fit_helix(x, y, z, det, naive: bool = False, p0=None, b_tesla=B_TESLA) -> FitResult:
    x, y, z = (np.asarray(a, dtype=np.float64) for a in (x, y, z))
    det = np.asarray(det, dtype=np.int64)
    barrel = DET_IS_BARREL[det]
    s_rphi = SIGMA_RPHI[det]
    s_al = SIGMA_ALONG[det].copy()
    if naive:
        s_al = np.where(s_al > 5.0, np.where(barrel, SIGMA_ALONG[4], SIGMA_ALONG[3]), s_al)
    rm = np.hypot(x, y)
    phim = np.arctan2(y, x)

    def res(p):
        ph, b, _ = predict(p, x, y, z, barrel, b_tesla)
        r1 = rm * _wrap(phim - ph) / s_rphi
        r2 = (np.where(barrel, z, rm) - b) / s_al
        out = np.concatenate([r1, r2])
        return np.where(np.isfinite(out), out, 1e3)

    p0 = initial_guess(x, y, z, barrel, s_al, b_tesla) if p0 is None else np.asarray(p0, dtype=np.float64)
    sol = least_squares(res, p0, method="lm", x_scale=np.array([1.0, 10.0, 1e-3, 1e-2, 1e-2]), max_nfev=400)
    J = sol.jac
    try:
        cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((5, 5), np.nan)
    chi2 = float(np.sum(sol.fun ** 2))
    return FitResult(sol.x, cov, chi2, 2 * len(x) - 5, bool(sol.success))
