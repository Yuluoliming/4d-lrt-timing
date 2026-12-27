"""P2.1: compiled closed-form helix fit of a track candidate (3 T solenoid, uniform field).

Transverse plane: weighted Karimaki circle fit (Karimaki 1991, NIM A305 187: closed-form minimisation of the
linearised chi2), done in the frame of the weighted hit centroid so that its small-|d rho| approximation holds for
displaced tracks too; the circle is then expressed about the origin with the project's conventions (offset4d.truth):
R, centre C, charge sign s from the hit order (outgoing track), d0 = s (R - |C|), phi0, pT = KPT R.
Longitudinal: arc length s_i of each hit from the perigee along the motion, then the weighted straight line
z = z0 + cot(theta) s (weights 1 / sigma_z^2: a barrel long strip measures z with L / sqrt(12)).
Fit only after ambiguity resolution (offset4d.chain).  Checked against a scipy geometric least-squares fit in
tests/test_phase2.py.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from .constants import KPT


@nb.njit(cache=True)
def circle_fit(x, y, w):
    """Weighted Karimaki fit.  Returns (xc, yc, R, chi2) with chi2 = sum w (|p - C| - R)^2."""
    n = len(x)
    sw = 0.0
    for i in range(n):
        sw += w[i]
    x0 = 0.0; y0 = 0.0
    for i in range(n):
        x0 += w[i] * x[i]; y0 += w[i] * y[i]
    x0 /= sw; y0 /= sw
    mx = 0.0; my = 0.0; mxx = 0.0; mxy = 0.0; myy = 0.0; mr = 0.0; mxr = 0.0; myr = 0.0; mrr = 0.0
    for i in range(n):
        u = x[i] - x0; v = y[i] - y0; r2 = u * u + v * v; ww = w[i] / sw
        mx += ww * u; my += ww * v; mxx += ww * u * u; mxy += ww * u * v; myy += ww * v * v
        mr += ww * r2; mxr += ww * u * r2; myr += ww * v * r2; mrr += ww * r2 * r2
    cxx = mxx - mx * mx; cxy = mxy - mx * my; cyy = myy - my * my
    cxr = mxr - mx * mr; cyr = myr - my * mr; crr = mrr - mr * mr
    q1 = crr * cxy - cxr * cyr
    q2 = crr * (cxx - cyy) - cxr * cxr + cyr * cyr
    phi = 0.5 * math.atan2(2.0 * q1, q2)
    sp = math.sin(phi); cp = math.cos(phi)
    kappa = (sp * cxr - cp * cyr) / crr
    delta = -kappa * mr + sp * mx - cp * my
    disc = 1.0 - 4.0 * delta * kappa
    if disc <= 0.0 or abs(kappa) < 1e-15:
        return np.nan, np.nan, np.inf, np.inf
    rho = 2.0 * kappa / math.sqrt(disc)
    d = 2.0 * delta / (1.0 + math.sqrt(disc))
    # circle: centre ((1/rho + d) sin phi, -(1/rho + d) cos phi) in the centroid frame, radius 1/|rho|
    h = 1.0 / rho + d
    xc = x0 + h * sp; yc = y0 - h * cp
    R = 1.0 / abs(rho)
    chi2 = 0.0
    for i in range(n):
        e = math.hypot(x[i] - xc, y[i] - yc) - R
        chi2 += w[i] * e * e
    return xc, yc, R, chi2


@nb.njit(cache=True)
def helix_fit(x, y, z, wxy, wz):
    """Hits in time order (inner to outer).  Returns (pt, d0, phi0, z0, cot_theta, q, chi2_xy, chi2_z, xc, yc, R)."""
    n = len(x)
    xc, yc, R, chi2 = circle_fit(x, y, wxy)
    out = np.full(11, np.nan)
    if not np.isfinite(R):
        return out
    # charge sign: positive charges turn clockwise (offset4d.truth: C = V + s R (py, -px) / pT)
    ang0 = math.atan2(y[0] - yc, x[0] - xc); ang1 = math.atan2(y[n - 1] - yc, x[n - 1] - xc)
    dang = ang1 - ang0
    while dang > math.pi:
        dang -= 2 * math.pi
    while dang < -math.pi:
        dang += 2 * math.pi
    s = 1.0 if dang < 0.0 else -1.0
    cn = math.hypot(xc, yc)
    d0 = s * (R - cn)
    # perigee point P = C + R (-C / |C|); momentum direction there: s (u_y, -u_x) with u = (P - C)/R
    ux = -xc / max(cn, 1e-12); uy = -yc / max(cn, 1e-12)
    phi0 = math.atan2(-s * ux, s * uy)
    aP = math.atan2(uy, ux)
    # arc length of each hit from the perigee along the motion (clockwise for s = +1)
    S = np.empty(n)
    prev = 0.0
    for i in range(n):
        ai = math.atan2(y[i] - yc, x[i] - xc)
        da = -s * (ai - aP)
        while da < 0.0:
            da += 2 * math.pi
        while da >= 2 * math.pi:
            da -= 2 * math.pi
        if i > 0:
            while da < prev - math.pi:
                da += 2 * math.pi       # keep the arc monotonic for a curler
        if i == 0 and da > math.pi:
            da -= 2 * math.pi           # first hit just before the perigee (displaced, incoming arc)
        S[i] = R * da
        prev = da
    sw = 0.0; ss = 0.0; szz = 0.0; sss = 0.0; ssz = 0.0
    for i in range(n):
        sw += wz[i]; ss += wz[i] * S[i]; szz += wz[i] * z[i]; sss += wz[i] * S[i] * S[i]; ssz += wz[i] * S[i] * z[i]
    det = sw * sss - ss * ss
    if abs(det) < 1e-30:
        return out
    cot = (sw * ssz - ss * szz) / det
    z0 = (szz - cot * ss) / sw
    chiz = 0.0
    for i in range(n):
        e = z[i] - z0 - cot * S[i]
        chiz += wz[i] * e * e
    out[0] = KPT * R; out[1] = d0; out[2] = phi0; out[3] = z0; out[4] = cot; out[5] = s
    out[6] = chi2; out[7] = chiz; out[8] = xc; out[9] = yc; out[10] = R
    return out


@nb.njit(parallel=True, cache=True)
def fit_all_ms(hits, start, X, sig_rphi, sig_z, a_ms):
    """Two-pass fit with a multiple-scattering term: the first fit gives pT and cot(theta); every hit's errors are then
    widened by sigma_ms = a_ms sqrt(1 + cot^2) / pT [mm] (r-phi) and a_ms (1 + cot^2) / pT (z) and the candidate is
    refitted.  a_ms [mm GeV] is one calibration constant (tuning set only).  a_ms = 0 gives fit_all."""
    nc = len(start) - 1
    res = np.full((nc, 11), np.nan)
    for i in nb.prange(nc):
        a = start[i]; b = start[i + 1]
        h = hits[a:b]
        x = X[h, 0].copy(); y = X[h, 1].copy(); z = X[h, 2].copy()
        wxy = 1.0 / (sig_rphi[h] * sig_rphi[h]); wz = 1.0 / (sig_z[h] * sig_z[h])
        r1 = helix_fit(x, y, z, wxy, wz)
        if a_ms > 0.0 and np.isfinite(r1[0]) and r1[0] > 0.0:
            c2 = 1.0 + r1[4] * r1[4]
            ms = a_ms * math.sqrt(c2) / r1[0]
            msz = a_ms * c2 / r1[0]
            for j in range(len(h)):
                wxy[j] = 1.0 / (sig_rphi[h[j]] ** 2 + ms * ms)
                wz[j] = 1.0 / (sig_z[h[j]] ** 2 + msz * msz)
            res[i] = helix_fit(x, y, z, wxy, wz)
        else:
            res[i] = r1
    return res


@nb.njit(parallel=True, cache=True)
def fit_all(hits, start, X, sig_rphi, sig_z):
    """Fit every candidate (CSR hits / start; X columns x, y, z).  Returns (n_cand, 11)."""
    nc = len(start) - 1
    res = np.full((nc, 11), np.nan)
    for i in nb.prange(nc):
        a = start[i]; b = start[i + 1]
        h = hits[a:b]
        x = X[h, 0].copy(); y = X[h, 1].copy(); z = X[h, 2].copy()
        wxy = 1.0 / (sig_rphi[h] * sig_rphi[h]); wz = 1.0 / (sig_z[h] * sig_z[h])
        res[i] = helix_fit(x, y, z, wxy, wz)
    return res


@nb.njit(cache=True)
def _pulls2(x, y, z, wxy, wz, f):
    """Squared transverse + longitudinal pull of every hit w.r.t. the fitted helix f (helix_fit output)."""
    n = len(x)
    out = np.empty(n)
    xc = f[8]; yc = f[9]; R = f[10]; s = f[5]; z0 = f[3]; cot = f[4]
    cn = math.hypot(xc, yc)
    ux = -xc / max(cn, 1e-12); uy = -yc / max(cn, 1e-12)
    aP = math.atan2(uy, ux)
    prev = 0.0
    for i in range(n):
        e = math.hypot(x[i] - xc, y[i] - yc) - R
        ai = math.atan2(y[i] - yc, x[i] - xc)
        da = -s * (ai - aP)
        while da < 0.0:
            da += 2 * math.pi
        while da >= 2 * math.pi:
            da -= 2 * math.pi
        if i > 0:
            while da < prev - math.pi:
                da += 2 * math.pi
        if i == 0 and da > math.pi:
            da -= 2 * math.pi
        prev = da
        ez = z[i] - z0 - cot * R * da
        out[i] = wxy[i] * e * e + wz[i] * ez * ez
    return out


@nb.njit(parallel=True, cache=True)
def fit_all_clean(hits, start, X, sig_rphi, sig_z, chi2_max, max_drop, min_keep):
    """fit_all with outlier-hit rejection: while chi2/ndf > chi2_max, at most max_drop times and keeping at least
    min_keep hits, the hit whose removal lowers the chi2 most (exact leave-one-out refit; the largest pull is not
    used because a wrong outer hit pulls the fit towards itself) is removed.  Returns the fits (n_cand, 11) and a
    keep mask over the CSR hits (False = rejected outlier)."""
    nc = len(start) - 1
    res = np.full((nc, 11), np.nan)
    keep = np.ones(len(hits), np.bool_)
    for i in nb.prange(nc):
        a = start[i]; b = start[i + 1]
        idx = np.arange(a, b)
        for it in range(max_drop + 1):
            h = hits[idx]
            x = X[h, 0].copy(); y = X[h, 1].copy(); z = X[h, 2].copy()
            wxy = 1.0 / (sig_rphi[h] * sig_rphi[h]); wz = 1.0 / (sig_z[h] * sig_z[h])
            f = helix_fit(x, y, z, wxy, wz)
            res[i] = f
            n = len(h)
            if it == max_drop or n - 1 < min_keep or not np.isfinite(f[0]):
                break
            if (f[6] + f[7]) / max(2 * n - 5, 1) <= chi2_max:
                break
            j = -1
            best = np.inf
            for jj in range(n):
                sub = np.concatenate((np.arange(jj), np.arange(jj + 1, n)))
                fj = helix_fit(x[sub], y[sub], z[sub], wxy[sub], wz[sub])
                cj = fj[6] + fj[7]
                if np.isfinite(fj[0]) and cj < best:
                    best = cj
                    j = jj
            if j < 0:
                break
            keep[idx[j]] = False
            idx = np.concatenate((idx[:j], idx[j + 1:]))
    return res, keep
