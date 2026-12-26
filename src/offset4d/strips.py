"""1D long strips in the time and geometry tests.

Short strips in ColliderML Release 1 are effectively 2D (0.34 mm along z in the barrel, 0.41 mm along r in the
endcaps).  Long strips are 1D: the stored position is the strip centre, so the along-strip coordinate is uniform
within the strip length L, sigma = L/sqrt(12) = 31.3 mm along z (barrel) and 45.0 mm along r (endcaps).

For a hit pair the chord d = |x_j - x_i| enters the time-of-flight test; the along-strip uncertainty of hit k moves
d by sigma_d,k = |n_hat . u_hat_k| * sigma_along,k, with n_hat the chord direction and u_hat_k the strip direction.
The pair residual  Delta = (t_j - t_i) - d/c  then has variance
    sigma_Delta^2 = sigma_t,i^2 + sigma_t,j^2 + (sigma_d,i^2 + sigma_d,j^2) / c^2 .

That is the first-order (linear) form.  It fails when the along-strip spread is comparable to the chord's own
along-strip extent (two long strips on consecutive layers): n_hat is then taken from the strip centres and can be
far from the true chord direction (Phase 0: 14% of true long-strip L1->L2 pairs outside 3 sigma with ideal times).
`chord_moments` evaluates the same model exactly - the 1D hit uniform over its strip, L = sqrt(12) sigma_along -
with 5-point Gauss-Legendre quadrature per 1D hit; it returns the mean chord E[d] (used in the residual) and its
standard deviation (used in sigma_Delta).  In the linear regime it reduces to the formula above.
"""
from __future__ import annotations

import numpy as np

from .constants import C_MM_PER_NS, DET_CLASS, DET_IS_BARREL, SIGMA_ALONG, SIGMA_RPHI


def hit_class(det) -> np.ndarray:
    """0 pixel, 1 short strip, 2 long strip."""
    return DET_CLASS[np.asarray(det, dtype=np.int64)]


def is_barrel(det) -> np.ndarray:
    return DET_IS_BARREL[np.asarray(det, dtype=np.int64)]


def along_dir(det, x, y):
    """Unit vector of the poorly measured (along-strip) direction: z in the barrel, r in the endcaps."""
    det = np.asarray(det, dtype=np.int64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    r = np.maximum(np.hypot(x, y), 1e-9)
    bar = DET_IS_BARREL[det]
    ux = np.where(bar, 0.0, x / r)
    uy = np.where(bar, 0.0, y / r)
    uz = np.where(bar, 1.0, 0.0)
    return ux, uy, uz


def sigma_along(det, true_along: bool = False) -> np.ndarray:
    """Along-strip position uncertainty [mm]; 0 with the true position (scenario S5, '2D-pixelated limit')."""
    s = SIGMA_ALONG[np.asarray(det, dtype=np.int64)]
    return np.zeros_like(s) if true_along else s


def sigma_rphi(det) -> np.ndarray:
    return SIGMA_RPHI[np.asarray(det, dtype=np.int64)]


def sigma_d(xi, yi, zi, xj, yj, zj, ui, sig_i):
    """Projection of one hit's along-strip uncertainty on the chord to the other hit: |n_hat . u_hat| sigma_along."""
    dx, dy, dz = (np.asarray(xj) - xi), (np.asarray(yj) - yi), (np.asarray(zj) - zi)
    d = np.maximum(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
    cos = np.abs(dx * ui[0] + dy * ui[1] + dz * ui[2]) / d
    return cos * sig_i


GL5_X = np.array([-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640])
GL5_W = np.array([0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891]) / 2.0
LONG_SIGMA_MM = 1.0   # sigma_along above this: a 1D hit, uniform along its strip


def chord_moments(xi, yi, zi, xj, yj, zj, ui, sal_i, uj, sal_j):
    """Mean and standard deviation [mm] of the chord |x_j - x_i| with 1D hits (sigma_along > 1 mm) uniform along
    their strips (half length sqrt(3) sigma_along, 5-point Gauss-Legendre) and 2D hits by first-order propagation
    |n_hat . u_hat| sigma_along.  Reduces to sqrt(sigma_d,i^2 + sigma_d,j^2) when the strips are short against the
    chord's along-strip extent."""
    dx = np.asarray(xj, dtype=np.float64) - xi
    dy = np.asarray(yj, dtype=np.float64) - yi
    dz = np.asarray(zj, dtype=np.float64) - zi
    si = np.broadcast_to(np.asarray(sal_i, dtype=np.float64), dx.shape)
    sj = np.broadcast_to(np.asarray(sal_j, dtype=np.float64), dx.shape)
    li, lj = si > LONG_SIGMA_MM, sj > LONG_SIGMA_MM
    hi, hj = np.where(li, si * np.sqrt(3.0), 0.0), np.where(lj, sj * np.sqrt(3.0), 0.0)
    m1 = np.zeros(dx.shape); m2 = np.zeros(dx.shape)
    for a in range(5):
        for b in range(5):
            ea, eb = hi * GL5_X[a], hj * GL5_X[b]
            cx = dx + eb * uj[0] - ea * ui[0]
            cy = dy + eb * uj[1] - ea * ui[1]
            cz = dz + eb * uj[2] - ea * ui[2]
            dd = np.sqrt(cx * cx + cy * cy + cz * cz)
            w = GL5_W[a] * GL5_W[b]
            m1 += w * dd; m2 += w * dd * dd
    var = np.maximum(m2 - m1 * m1, 0.0)
    d0 = np.maximum(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
    ci = (dx * ui[0] + dy * ui[1] + dz * ui[2]) / d0
    cj = (dx * uj[0] + dy * uj[1] + dz * uj[2]) / d0
    var = var + np.where(li, 0.0, (ci * si) ** 2) + np.where(lj, 0.0, (cj * sj) ** 2)
    return m1, np.sqrt(var)


def pair_residual(ti, tj, xi, yi, zi, xj, yj, zj):
    """Delta = (t_j - t_i) - |x_j - x_i| / c  [ns]: zero for a beta = 1 particle going from i to j (chord distance)."""
    d = np.sqrt((np.asarray(xj) - xi) ** 2 + (np.asarray(yj) - yi) ** 2 + (np.asarray(zj) - zi) ** 2)
    return (np.asarray(tj) - ti) - d / C_MM_PER_NS, d


def pair_sigma(sti, stj, sdi, sdj):
    """sigma_Delta [ns] with the 1D-strip term; sti, stj in ns, sdi, sdj in mm."""
    return np.sqrt(np.asarray(sti) ** 2 + np.asarray(stj) ** 2 + (np.asarray(sdi) ** 2 + np.asarray(sdj) ** 2) / C_MM_PER_NS ** 2)


def pair_test(delta, sigma, k: float = 3.0, d=None, beta_min: float | None = None):
    """Pointing-free time-of-flight test.

    symmetric (beta = 1):  |Delta| <= k sigma
    asymmetric (beta < 1): -k sigma <= Delta <= k sigma + (1/beta_min - 1) d / c   (slow particles arrive late)
    """
    delta = np.asarray(delta)
    lo = -k * np.asarray(sigma)
    hi = k * np.asarray(sigma)
    if beta_min is not None:
        hi = hi + (1.0 / beta_min - 1.0) * np.asarray(d) / C_MM_PER_NS
    return (delta >= lo) & (delta <= hi)


def tof_ip_residual(ti, tj, ri, rj):
    """The origin-referenced alternative (acts#5610 style): (t_j - t_i) - (|x_j| - |x_i|)/c.  Kept only to quantify
    its pointing bias against the chord distance; never used as a selection."""
    return (np.asarray(tj) - ti) - (np.asarray(rj) - ri) / C_MM_PER_NS
