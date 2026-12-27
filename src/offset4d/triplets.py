"""Compiled (numba) phi-sectorised triplet enumeration on consecutive barrel layers.

A triplet (inner, mid, outer) is kept if the circle through the three hits has pT above threshold, the hits are in
order along it, the mid hit lies on the s-z line of the other two, and |d0|, |z0| of the circle are inside the
acceptance.  A mid->outer edge is "supported" if at least one inner hit completes such a triplet: the logic of a
module map with exact geometry (round 2, reviews/round2_fable/scripts/r2b_triplets.py, which sampled 100-120 mid hits
per event in numpy; this module enumerates every mid hit).

Time (scenarios S2-S6) enters as the pointing-free pair test on both doublets, with chord distance and the 1D long-strip
term:  |(t_b - t_a) - d/c| <= k sigma_Delta,  sigma_Delta^2 = st_a^2 + st_b^2 + (sd_a^2 + sd_b^2)/c^2,
sd = |n_hat . u_hat| sigma_along.  A hit without a time (NaN) passes every pair test.

Each layer is binned in N_SEC phi sectors (CSR layout); a mid hit scans only the sectors that overlap its phi window.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from .constants import C_MM_PER_NS, KPT

N_SEC = 128
DPHI = 0.60      # loose phi window [rad] (round 2 value)
DZ = 500.0       # loose z window [mm] (round 2 value)


def sector_layout(phi: np.ndarray, n_sec: int = N_SEC):
    """Order of hits by phi sector and the CSR start offsets."""
    sec = np.floor((phi + np.pi) / (2 * np.pi) * n_sec).astype(np.int64)
    sec = np.clip(sec, 0, n_sec - 1)
    order = np.argsort(sec, kind="stable")
    starts = np.zeros(n_sec + 1, np.int64)
    np.add.at(starts, sec + 1, 1)
    return order, np.cumsum(starts)


@nb.njit(cache=True, fastmath=False)
def _wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


@nb.njit(cache=True)
def _pair_ok(ta, tb, sta, stb, xa, ya, za, xb, yb, zb, uax, uay, uaz, sala, ubx, uby, ubz, salb, ksig, slack):
    if math.isnan(sta) or math.isnan(stb):
        return True
    dm, vd = _chord_moments(xb - xa, yb - ya, zb - za, uax, uay, uaz, sala, ubx, uby, ubz, salb)
    if dm < 1e-9:
        return True
    sig = math.sqrt(sta * sta + stb * stb + vd / (C_MM_PER_NS * C_MM_PER_NS))
    delta = (tb - ta) - dm / C_MM_PER_NS
    return (delta >= -ksig * sig) and (delta <= ksig * sig + slack * dm / C_MM_PER_NS)


_GLX = (-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640)
_GLW = (0.11846344252809454, 0.23931433524968324, 0.28444444444444444, 0.23931433524968324, 0.11846344252809454)


@nb.njit(cache=True)
def _chord_moments(dx, dy, dz, uax, uay, uaz, sala, ubx, uby, ubz, salb):
    """Mean and variance [mm, mm^2] of the chord: strips.chord_moments for one pair (1D hit = sigma_along > 1 mm,
    uniform over half length sqrt(3) sigma_along, 5-point Gauss-Legendre; 2D hit = first-order term)."""
    d0 = math.sqrt(dx * dx + dy * dy + dz * dz)
    la = sala > 1.0; lb = salb > 1.0
    var2d = 0.0
    if d0 > 1e-12:
        if not la:
            ca = (dx * uax + dy * uay + dz * uaz) / d0 * sala
            var2d += ca * ca
        if not lb:
            cb = (dx * ubx + dy * uby + dz * ubz) / d0 * salb
            var2d += cb * cb
    if not la and not lb:
        return d0, var2d
    ha = sala * 1.7320508075688772 if la else 0.0
    hb = salb * 1.7320508075688772 if lb else 0.0
    na = 5 if la else 1
    nb_ = 5 if lb else 1
    m1 = 0.0; m2 = 0.0
    for i in range(na):
        ea = ha * _GLX[i] if la else 0.0
        wa = _GLW[i] if la else 1.0
        for j in range(nb_):
            eb = hb * _GLX[j] if lb else 0.0
            wb = _GLW[j] if lb else 1.0
            cx = dx + eb * ubx - ea * uax
            cy = dy + eb * uby - ea * uay
            cz = dz + eb * ubz - ea * uaz
            dd = math.sqrt(cx * cx + cy * cy + cz * cz)
            m1 += wa * wb * dd; m2 += wa * wb * dd * dd
    v = m2 - m1 * m1
    if v < 0.0:
        v = 0.0
    return m1, v + var2d


@nb.njit(cache=True)
def _dbl_ok(xa, ya, za, xb, yb, zb, dmax, zmax, kmax):
    """Straight-line feasibility of a doublet (round 2's mid->outer test): impact parameter of the line, with room
    for curvature, and the z of the line at r = 0."""
    ra = math.hypot(xa, ya); rb = math.hypot(xb, yb)
    lx = xb - xa; ly = yb - ya
    ln = math.hypot(lx, ly)
    if ln < 1e-9:
        return False
    dl = abs(xa * yb - ya * xb) / ln
    if dl >= dmax + 0.5 * ra * rb * kmax:
        return False
    dr = rb - ra
    if abs(dr) < 1e-6:
        return False
    z0l = za - ra * (zb - za) / dr
    return abs(z0l) < zmax


@nb.njit(cache=True)
def _triplet_ok(xi, yi, zi, xm, ym, zm, xo, yo, zo, ptc, tolz, dmax, zmax):
    ax = xi - xm; ay = yi - ym; bx = xo - xm; by = yo - ym
    if ax * bx + ay * by >= 0.0:           # mid hit must lie between the other two
        return False
    a2 = ax * ax + ay * ay; b2 = bx * bx + by * by
    det = 2.0 * (ax * by - ay * bx)
    if abs(det) < 1e-9:
        det = 1e-9
    cx = (a2 * by - b2 * ay) / det; cy = (b2 * ax - a2 * bx) / det
    R = math.hypot(cx, cy)
    if KPT * R <= ptc:
        return False
    Cx = xm + cx; Cy = ym + cy; Cn = math.hypot(Cx, Cy)
    dlt = (xm * xm + ym * ym + 2.0 * (xm * cx + ym * cy)) / (Cn + R)    # |C| - R
    if abs(dlt) >= dmax:
        return False
    ca = math.sqrt(a2); cb = math.sqrt(b2)
    s1 = 2.0 * R * math.asin(min(ca / (2.0 * R), 1.0))
    s2 = 2.0 * R * math.asin(min(cb / (2.0 * R), 1.0))
    slope = (zo - zi) / (s1 + s2)
    if abs(zm - (zi + slope * s1)) >= tolz:
        return False
    px_ = Cx * dlt / max(Cn, 1e-12); py_ = Cy * dlt / max(Cn, 1e-12)
    cp = math.hypot(xi - px_, yi - py_)
    sp = 2.0 * R * math.asin(min(cp / (2.0 * R), 1.0))
    z0 = zi - slope * sp
    return abs(z0) < zmax


@nb.njit(parallel=True, cache=True)
def enumerate_layer_triple(
        A, Aord, Astart, B, C, Cord, Cstart,
        n_sec, dphi, dzw, ptc, tolz, dmax, zmax, kmax, use_time, ksig, slack):
    """Count doublets, triplets and supported edges for every mid hit.

    A, B, C: float64 arrays (n, 12) with columns x, y, z, phi, t, sigma_t, ux, uy, uz, sigma_along, unused, unused.
    Returns int64 (nB, 8): n_in_window, n_out_window, n_dbl_in, n_dbl_out, n_candidates, n_triplets,
    n_supported_out, n_supported_in.
    """
    nB = B.shape[0]
    out = np.zeros((nB, 8), np.int64)
    w = 2 * math.pi / n_sec
    nsc = int(math.ceil(dphi / w)) + 1
    for m in nb.prange(nB):
        xm = B[m, 0]; ym = B[m, 1]; zm = B[m, 2]; pm = B[m, 3]
        sm = int(math.floor((pm + math.pi) / w))
        # ---- inner candidates
        cap = 0
        for k in range(-nsc, nsc + 1):
            s = (sm + k) % n_sec
            cap += Astart[s + 1] - Astart[s]
        inn = np.empty(cap, np.int64); ni = 0; nwin_i = 0
        for k in range(-nsc, nsc + 1):
            s = (sm + k) % n_sec
            for q in range(Astart[s], Astart[s + 1]):
                a = Aord[q]
                if abs(_wrap(A[a, 3] - pm)) >= dphi or abs(A[a, 2] - zm) >= dzw:
                    continue
                nwin_i += 1
                if not _dbl_ok(A[a, 0], A[a, 1], A[a, 2], xm, ym, zm, dmax, zmax, kmax):
                    continue
                if use_time and not _pair_ok(A[a, 4], B[m, 4], A[a, 5], B[m, 5], A[a, 0], A[a, 1], A[a, 2], xm, ym, zm,
                                             A[a, 6], A[a, 7], A[a, 8], A[a, 9], B[m, 6], B[m, 7], B[m, 8], B[m, 9], ksig, slack):
                    continue
                inn[ni] = a; ni += 1
        # ---- outer candidates
        cap = 0
        for k in range(-nsc, nsc + 1):
            s = (sm + k) % n_sec
            cap += Cstart[s + 1] - Cstart[s]
        ou = np.empty(cap, np.int64); no = 0; nwin_o = 0
        for k in range(-nsc, nsc + 1):
            s = (sm + k) % n_sec
            for q in range(Cstart[s], Cstart[s + 1]):
                c = Cord[q]
                if abs(_wrap(C[c, 3] - pm)) >= dphi or abs(C[c, 2] - zm) >= dzw:
                    continue
                nwin_o += 1
                if not _dbl_ok(xm, ym, zm, C[c, 0], C[c, 1], C[c, 2], dmax, zmax, kmax):
                    continue
                if use_time and not _pair_ok(B[m, 4], C[c, 4], B[m, 5], C[c, 5], xm, ym, zm, C[c, 0], C[c, 1], C[c, 2],
                                             B[m, 6], B[m, 7], B[m, 8], B[m, 9], C[c, 6], C[c, 7], C[c, 8], C[c, 9], ksig, slack):
                    continue
                ou[no] = c; no += 1
        sup_o = np.zeros(no, np.bool_)
        ntrip = 0; nsup_i = 0
        for ii in range(ni):
            a = inn[ii]; hit = False
            for oo in range(no):
                c = ou[oo]
                if _triplet_ok(A[a, 0], A[a, 1], A[a, 2], xm, ym, zm, C[c, 0], C[c, 1], C[c, 2], ptc, tolz, dmax, zmax):
                    ntrip += 1; sup_o[oo] = True; hit = True
            if hit:
                nsup_i += 1
        out[m, 0] = nwin_i; out[m, 1] = nwin_o; out[m, 2] = ni; out[m, 3] = no
        out[m, 4] = ni * no; out[m, 5] = ntrip; out[m, 6] = sup_o.sum(); out[m, 7] = nsup_i
    return out


def layer_array(x, y, z, t, sig_t, ux, uy, uz, sig_al) -> np.ndarray:
    n = len(x)
    A = np.zeros((n, 12), np.float64)
    A[:, 0], A[:, 1], A[:, 2] = x, y, z
    A[:, 3] = np.arctan2(y, x)
    A[:, 4], A[:, 5] = t, sig_t
    A[:, 6], A[:, 7], A[:, 8], A[:, 9] = ux, uy, uz, sig_al
    return A


def count_triple(A, B, C, cal, dmax, zmax, use_time=False, ksig=3.0, beta_min=None,
                 n_sec=N_SEC, dphi=DPHI, dzw=DZ):
    """Run the kernel for one layer triple.  cal = (ptc, tolz, d0_margin, z0_margin) from true triplets."""
    ptc, tolz, md, mz = cal
    Aord, Ast = sector_layout(A[:, 3], n_sec)
    Cord, Cst = sector_layout(C[:, 3], n_sec)
    slack = 0.0 if beta_min is None else (1.0 / beta_min - 1.0)
    return enumerate_layer_triple(A, Aord, Ast, B, C, Cord, Cst, n_sec, dphi, dzw, ptc, tolz, dmax + md, zmax + mz,
                                  KPT / ptc, bool(use_time), float(ksig), float(slack))


def fit3(xi, yi, zi, xm, ym, zm, xo, yo, zo):
    """Vectorised numpy version of the triplet geometry (round 2 `fit3`), used to calibrate the tolerances on true
    triplets.  Returns pT [GeV], |d0| [mm], z residual of the mid hit [mm], z0 [mm], ordering flag."""
    ax = xi - xm; ay = yi - ym; bx = xo - xm; by = yo - ym
    a2 = ax * ax + ay * ay; b2 = bx * bx + by * by
    det = 2.0 * (ax * by - ay * bx)
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    cx = (a2 * by - b2 * ay) / det; cy = (b2 * ax - a2 * bx) / det
    R = np.hypot(cx, cy); Cx = xm + cx; Cy = ym + cy; Cn = np.hypot(Cx, Cy)
    dlt = (xm * xm + ym * ym + 2.0 * (xm * cx + ym * cy)) / (Cn + R)
    ca = np.sqrt(a2); cb = np.sqrt(b2)
    s1 = 2.0 * R * np.arcsin(np.minimum(ca / (2.0 * R), 1.0)); s2 = 2.0 * R * np.arcsin(np.minimum(cb / (2.0 * R), 1.0))
    slope = (zo - zi) / (s1 + s2)
    dz = zm - (zi + slope * s1)
    px_ = Cx * dlt / np.maximum(Cn, 1e-12); py_ = Cy * dlt / np.maximum(Cn, 1e-12)
    cp = np.hypot(xi - px_, yi - py_); sp = 2.0 * R * np.arcsin(np.minimum(cp / (2.0 * R), 1.0))
    z0 = zi - slope * sp
    return KPT * R, np.abs(dlt), dz, z0, (ax * bx + ay * by) < 0


# ================================================================================================================
# Phase 1: full detector (barrel + endcaps + transitions), every scenario in one geometric pass.
#
# Each doublet carries a bit mask over (scenario-pipeline sp, acceptance a): bit 2 sp + a, a = 0 prompt, 1 LRT.
# A bit is set when the doublet passes that acceptance's geometric test, the scenario's pair time test and both hits
# exist in that scenario-pipeline (dead modules, arrival window, hits removed by the first pass).  A triplet's mask is
# the AND of its two doublet masks, restricted by its own acceptance tests; per bit the counts are exactly those of
# running the Phase 0 kernel (enumerate_layer_triple) once per scenario and acceptance (tests/test_phase1.py).
# The geometry, window and time tests are the same arithmetic as _dbl_ok, _triplet_ok and _pair_ok.
# ================================================================================================================
ACC_L = np.uint64(0xAAAAAAAAAAAAAAAA)   # odd bits: LRT acceptance
ACC_P = np.uint64(0x5555555555555555)   # even bits: prompt acceptance
_DB = np.uint64(0x03F79D71B4CB0A89)
_DB_TAB = np.array([0, 1, 48, 2, 57, 49, 28, 3, 61, 58, 50, 42, 38, 29, 17, 4, 62, 55, 59, 36, 53, 51, 43, 22, 45, 39,
                    33, 30, 24, 18, 12, 5, 63, 47, 56, 27, 60, 41, 37, 16, 54, 35, 52, 21, 44, 32, 23, 11, 46, 26, 40,
                    15, 34, 20, 31, 10, 25, 14, 19, 9, 13, 8, 7, 6], dtype=np.int64)
# CAL columns of a layer triple: ptc, tolz, d LRT (= 300 + d0 margin), z LRT (= 500 + z0 margin), d prompt (3 + d0
# margin), z prompt (200 + z0 margin), kmax (= KPT / ptc), primary (1 if A is the most frequent inner layer of (B, C)),
# inner phi window [rad] and inner z window [mm] of the triple (|phi_A - phi_B|, |z_A - z_B| pre-filter)
CAL_COLS = ("ptc", "tolz", "dL", "zL", "dP", "zP", "kmax", "primary", "dphi_in", "dz_in")


@nb.njit(cache=True)
def _dbl_geo(xa, ya, za, xb, yb, zb):
    """_dbl_ok split into its numbers: (valid, line impact parameter, 0.5 ra rb, |z of the line at r = 0|)."""
    ra = math.hypot(xa, ya); rb = math.hypot(xb, yb)
    lx = xb - xa; ly = yb - ya
    ln = math.hypot(lx, ly)
    if ln < 1e-9:
        return False, 0.0, 0.0, 0.0
    dl = abs(xa * yb - ya * xb) / ln
    hrr = 0.5 * ra * rb
    dr = rb - ra
    if abs(dr) < 1e-6:
        return False, 0.0, 0.0, 0.0
    z0l = za - ra * (zb - za) / dr
    return True, dl, hrr, abs(z0l)


@nb.njit(cache=True)
def _triplet_geo(xi, yi, zi, xm, ym, zm, xo, yo, zo, ptc, tolz):
    """_triplet_ok split: (passes ordering / pT / s-z line, |d0| of the circle, z0).  Acceptance is then
    |d0| < dmax and |z0| < zmax, the same boolean as _triplet_ok."""
    ax = xi - xm; ay = yi - ym; bx = xo - xm; by = yo - ym
    if ax * bx + ay * by >= 0.0:
        return False, 0.0, 0.0
    a2 = ax * ax + ay * ay; b2 = bx * bx + by * by
    det = 2.0 * (ax * by - ay * bx)
    if abs(det) < 1e-9:
        det = 1e-9
    cx = (a2 * by - b2 * ay) / det; cy = (b2 * ax - a2 * bx) / det
    R = math.hypot(cx, cy)
    if KPT * R <= ptc:
        return False, 0.0, 0.0
    Cx = xm + cx; Cy = ym + cy; Cn = math.hypot(Cx, Cy)
    dlt = (xm * xm + ym * ym + 2.0 * (xm * cx + ym * cy)) / (Cn + R)
    ca = math.sqrt(a2); cb = math.sqrt(b2)
    s1 = 2.0 * R * math.asin(min(ca / (2.0 * R), 1.0))
    s2 = 2.0 * R * math.asin(min(cb / (2.0 * R), 1.0))
    slope = (zo - zi) / (s1 + s2)
    if abs(zm - (zi + slope * s1)) >= tolz:
        return False, 0.0, 0.0
    px_ = Cx * dlt / max(Cn, 1e-12); py_ = Cy * dlt / max(Cn, 1e-12)
    cp = math.hypot(xi - px_, yi - py_)
    sp = 2.0 * R * math.asin(min(cp / (2.0 * R), 1.0))
    z0 = zi - slope * sp
    return True, abs(dlt), z0


@nb.njit(cache=True)
def _time_bits(ha, hb, X, T, SG, SCM, sc_k, sc_slack, out):
    """OR into out the bits of every scenario whose pair test a -> b passes (_pair_ok, chord moments computed once)."""
    NS = T.shape[1]; W = out.shape[0]
    done = False; dm = 0.0; vd = 0.0
    for s in range(NS):
        sta = SG[ha, s]; stb = SG[hb, s]
        ok = True
        if not (math.isnan(sta) or math.isnan(stb)):
            if not done:
                dm, vd = _chord_moments(X[hb, 0] - X[ha, 0], X[hb, 1] - X[ha, 1], X[hb, 2] - X[ha, 2],
                                        X[ha, 4], X[ha, 5], X[ha, 6], X[ha, 7], X[hb, 4], X[hb, 5], X[hb, 6], X[hb, 7])
                done = True
            if dm >= 1e-9:
                sig = math.sqrt(sta * sta + stb * stb + vd / (C_MM_PER_NS * C_MM_PER_NS))
                delta = (T[hb, s] - T[ha, s]) - dm / C_MM_PER_NS
                ok = (delta >= -sc_k[s] * sig) and (delta <= sc_k[s] * sig + sc_slack[s] * dm / C_MM_PER_NS)
        if ok:
            for w in range(W):
                out[w] |= SCM[s, w]


@nb.njit(cache=True)
def _arc_over_chord(u):
    """Upper bound of s / c = asin(u) / u for chords with c / 2R < u (u capped at 1 as in _triplet_geo)."""
    if u >= 1.0:
        return math.pi / 2.0
    if u < 1e-8:
        return 1.0
    return math.asin(u) / u


@nb.njit(cache=True)
def _add_bits(row, w, v):
    while v != np.uint64(0):
        lb = v & (~v + np.uint64(1))
        row[w * 64 + _DB_TAB[np.int64((lb * _DB) >> np.uint64(58))]] += 1
        v ^= lb


@nb.njit(parallel=True, cache=True)
def pair_kernel(X, T, SG, KEEP, SCM, sc_k, sc_slack, mids, inn, inn_k, inn_ord, inn_start, out, out_ord, out_start,
                n_sec, dphi_out, dzw_out, CAL, n_chunks):
    """Count, for the edge layer pair (B, C), doublets, triplets and supported edges per bit.

    X     : (n, 8) x, y, z, phi, ux, uy, uz, sigma_along of every hit of the window
    T, SG : (n, NS) measured time and its sigma per scenario (sigma NaN: no time, every pair test passes)
    KEEP  : (n, W) uint64, both bits of sp set where the hit exists in scenario-pipeline sp
    SCM   : (NS, W) uint64, bits of the scenario-pipelines that use scenario s
    mids, inn, out : hit indices of layer B, of the inner layers A (all A of the pair) and of layer C
    inn_k : local triple index (row of CAL) of each inner hit; its inner window is CAL[k, 8:10]
    inn_ord / inn_start, out_ord / out_start : phi-sector CSR (positions into inn / out)
    dphi_out, dzw_out : window of the outer hits around the mid hit (one per pair)
    Returns int64 (n_chunks, 5, 64 W): inner doublets, outer doublets, triplets, supported edges (any A),
    supported edges (primary A); sum over axis 0.
    """
    W = KEEP.shape[1]
    K = CAL.shape[0]
    res = np.zeros((n_chunks, 5, 64 * W), np.int64)
    nM = len(mids)
    wsec = 2 * math.pi / n_sec
    dmx = dphi_out
    for k in range(K):
        dmx = max(dmx, CAL[k, 8])
    nsc = int(math.ceil(dmx / wsec)) + 1
    for ch in nb.prange(n_chunks):
        acc = res[ch]
        tb = np.zeros(W, np.uint64)
        comb = np.zeros(W, np.uint64)
        for im in range(ch * nM // n_chunks, (ch + 1) * nM // n_chunks):
            hm = mids[im]
            xm = X[hm, 0]; ym = X[hm, 1]; zm = X[hm, 2]; pm = X[hm, 3]
            sm = int(math.floor((pm + math.pi) / wsec))
            # ---- inner doublets (a -> m)
            cap = 0
            for kk in range(-nsc, nsc + 1):
                s = (sm + kk) % n_sec
                cap += inn_start[s + 1] - inn_start[s]
            isel = np.empty(cap, np.int64); ik = np.empty(cap, np.int64)
            imask = np.zeros((cap, W), np.uint64); ni = 0
            for kk in range(-nsc, nsc + 1):
                s = (sm + kk) % n_sec
                for q in range(inn_start[s], inn_start[s + 1]):
                    pos = inn_ord[q]; a = inn[pos]
                    k = inn_k[pos]
                    if abs(_wrap(X[a, 3] - pm)) >= CAL[k, 8] or abs(X[a, 2] - zm) >= CAL[k, 9]:
                        continue
                    ok, dl, hrr, az0 = _dbl_geo(X[a, 0], X[a, 1], X[a, 2], xm, ym, zm)
                    if not ok:
                        continue
                    if dl >= CAL[k, 2] + hrr * CAL[k, 6] or az0 >= CAL[k, 3]:
                        continue
                    pr = (dl < CAL[k, 4] + hrr * CAL[k, 6]) and (az0 < CAL[k, 5])
                    tb[:] = 0
                    _time_bits(a, hm, X, T, SG, SCM, sc_k, sc_slack, tb)
                    nz = False
                    for w in range(W):
                        v = tb[w] & KEEP[a, w] & KEEP[hm, w]
                        if not pr:
                            v &= ACC_L
                        imask[ni, w] = v
                        if v != np.uint64(0):
                            nz = True
                    if not nz:
                        continue
                    isel[ni] = a; ik[ni] = k; ni += 1
            # ---- outer doublets (m -> c)
            cap = 0
            for kk in range(-nsc, nsc + 1):
                s = (sm + kk) % n_sec
                cap += out_start[s + 1] - out_start[s]
            osel = np.empty(cap, np.int64); okk = np.zeros(cap, np.uint64)
            omask = np.zeros((cap, W), np.uint64); no = 0
            for kk in range(-nsc, nsc + 1):
                s = (sm + kk) % n_sec
                for q in range(out_start[s], out_start[s + 1]):
                    c = out[out_ord[q]]
                    if abs(_wrap(X[c, 3] - pm)) >= dphi_out or abs(X[c, 2] - zm) >= dzw_out:
                        continue
                    ok, dl, hrr, az0 = _dbl_geo(xm, ym, zm, X[c, 0], X[c, 1], X[c, 2])
                    if not ok:
                        continue
                    kb = np.uint64(0); anyp = False
                    for k in range(K):
                        if dl < CAL[k, 2] + hrr * CAL[k, 6] and az0 < CAL[k, 3]:
                            kb |= np.uint64(1) << np.uint64(2 * k + 1)
                            if dl < CAL[k, 4] + hrr * CAL[k, 6] and az0 < CAL[k, 5]:
                                kb |= np.uint64(1) << np.uint64(2 * k)
                                anyp = True
                    if kb == np.uint64(0):
                        continue
                    tb[:] = 0
                    _time_bits(hm, c, X, T, SG, SCM, sc_k, sc_slack, tb)
                    nz = False
                    for w in range(W):
                        v = tb[w] & KEEP[hm, w] & KEEP[c, w]
                        if not anyp:
                            v &= ACC_L
                        omask[no, w] = v
                        if v != np.uint64(0):
                            nz = True
                    if not nz:
                        continue
                    osel[no] = c; okk[no] = kb; no += 1
            # ---- triplets.  Exact pre-filter on the s-z line test of _triplet_geo: with chord slopes
            # tau_in = (z_m - z_a)/c_a, tau_out = (z_c - z_m)/c_b (xy chords c) and arc/chord ratios f = asin(u)/u in
            # [1, f_max] (u = c / 2R < c / 2R_min once the pT test passes), |r| < tolz requires
            # |tau_in/f_a - tau_out/f_c| < tolz (1/c_a + 1/c_b) <= tolz (1/c_a + 1/c_b,min) =: delta, i.e. tau_out
            # inside an interval; outer doublets are sorted by tau_out and only that interval is tested.  A skipped
            # candidate fails _triplet_geo, so every count is unchanged (tests/test_phase1.py).
            tau = np.empty(no); cbmin = 1e300; cbmax = 0.0
            for oo in range(no):
                c = osel[oo]
                cb = math.hypot(X[c, 0] - xm, X[c, 1] - ym)
                if cb < 1e-9:
                    tau[oo] = 1e300          # ordering test fails for it anyway
                else:
                    tau[oo] = (X[c, 2] - zm) / cb
                    cbmin = min(cbmin, cb); cbmax = max(cbmax, cb)
            srt = np.argsort(tau)
            tau = tau[srt]; osel = osel[srt]; okk = okk[srt]
            om2 = np.empty((no, W), np.uint64)
            for oo in range(no):
                for w in range(W):
                    om2[oo, w] = omask[srt[oo], w]
            omask = om2
            supa = np.zeros((no, W), np.uint64); supp = np.zeros((no, W), np.uint64)
            for ii in range(ni):
                a = isel[ii]; k = ik[ii]
                bl = np.uint64(1) << np.uint64(2 * k + 1); bp = np.uint64(1) << np.uint64(2 * k)
                xa = X[a, 0]; ya = X[a, 1]; za = X[a, 2]
                prim = CAL[k, 7] > 0.5
                ca = math.hypot(xa - xm, ya - ym)
                if ca < 1e-9 or cbmax <= 0.0:
                    continue                 # ordering test fails for every outer hit
                rmin2 = 2.0 * CAL[k, 0] / KPT
                fm1 = _arc_over_chord(ca / rmin2)
                fm2 = _arc_over_chord(cbmax / rmin2)
                tin = (zm - za) / ca
                dl_ = CAL[k, 1] * (1.0 / ca + 1.0 / cbmin) * (1.0 + 1e-9) + 1e-12
                l1 = min(tin, tin / fm1) - dl_; h1 = max(tin, tin / fm1) + dl_
                lo = min(l1, l1 * fm2); hi = max(h1, h1 * fm2)
                o_lo = np.searchsorted(tau, lo, side="left"); o_hi = np.searchsorted(tau, hi, side="right")
                for oo in range(o_lo, o_hi):
                    kb = okk[oo]
                    if (kb & bl) == np.uint64(0):
                        continue
                    nz = False
                    for w in range(W):
                        v = imask[ii, w] & omask[oo, w]
                        if (kb & bp) == np.uint64(0):
                            v &= ACC_L
                        comb[w] = v
                        if v != np.uint64(0):
                            nz = True
                    if not nz:
                        continue
                    c = osel[oo]
                    ok, ad0, z0 = _triplet_geo(xa, ya, za, xm, ym, zm, X[c, 0], X[c, 1], X[c, 2], CAL[k, 0], CAL[k, 1])
                    if not ok or not (ad0 < CAL[k, 2] and abs(z0) < CAL[k, 3]):
                        continue
                    if not (ad0 < CAL[k, 4] and abs(z0) < CAL[k, 5]):
                        nz = False
                        for w in range(W):
                            comb[w] &= ACC_L
                            if comb[w] != np.uint64(0):
                                nz = True
                        if not nz:
                            continue
                    for w in range(W):
                        _add_bits(acc[2], w, comb[w])
                        supa[oo, w] |= comb[w]
                        if prim:
                            supp[oo, w] |= comb[w]
            for ii in range(ni):
                for w in range(W):
                    _add_bits(acc[0], w, imask[ii, w])
            for oo in range(no):
                for w in range(W):
                    _add_bits(acc[1], w, omask[oo, w])
                    _add_bits(acc[3], w, supa[oo, w])
                    _add_bits(acc[4], w, supp[oo, w])
    return res


@nb.njit(parallel=True, cache=True)
def seed_masks(X, T, SG, KEEP, SCM, sc_k, sc_slack, SA, SB, SC, SK, CALG, DPHIOUT, DZOUT):
    """Bit mask of the scenario-pipelines and acceptances in which each true triplet (SA -> SB -> SC, layer triple
    SK, a row of CALG) is enumerated and kept by pair_kernel: same window, doublet, time and triplet tests.
    DPHIOUT / DZOUT: outer window of the triple's edge pair."""
    n = len(SA); W = KEEP.shape[1]
    res = np.zeros((n, W), np.uint64)
    for i in nb.prange(n):
        a = SA[i]; m = SB[i]; c = SC[i]; k = SK[i]
        pm = X[m, 3]; zm = X[m, 2]
        if abs(_wrap(X[a, 3] - pm)) >= CALG[k, 8] or abs(X[a, 2] - zm) >= CALG[k, 9]:
            continue
        if abs(_wrap(X[c, 3] - pm)) >= DPHIOUT[k] or abs(X[c, 2] - zm) >= DZOUT[k]:
            continue
        ok, dl, hrr, az0 = _dbl_geo(X[a, 0], X[a, 1], X[a, 2], X[m, 0], X[m, 1], X[m, 2])
        if not ok or dl >= CALG[k, 2] + hrr * CALG[k, 6] or az0 >= CALG[k, 3]:
            continue
        pin = (dl < CALG[k, 4] + hrr * CALG[k, 6]) and (az0 < CALG[k, 5])
        ok, dl, hrr, az0 = _dbl_geo(X[m, 0], X[m, 1], X[m, 2], X[c, 0], X[c, 1], X[c, 2])
        if not ok or dl >= CALG[k, 2] + hrr * CALG[k, 6] or az0 >= CALG[k, 3]:
            continue
        pout = (dl < CALG[k, 4] + hrr * CALG[k, 6]) and (az0 < CALG[k, 5])
        ok, ad0, z0 = _triplet_geo(X[a, 0], X[a, 1], X[a, 2], X[m, 0], X[m, 1], X[m, 2], X[c, 0], X[c, 1], X[c, 2],
                                   CALG[k, 0], CALG[k, 1])
        if not ok or not (ad0 < CALG[k, 2] and abs(z0) < CALG[k, 3]):
            continue
        ptr = (ad0 < CALG[k, 4]) and (abs(z0) < CALG[k, 5])
        t1 = np.zeros(W, np.uint64); t2 = np.zeros(W, np.uint64)
        _time_bits(a, m, X, T, SG, SCM, sc_k, sc_slack, t1)
        _time_bits(m, c, X, T, SG, SCM, sc_k, sc_slack, t2)
        for w in range(W):
            v = t1[w] & t2[w] & KEEP[a, w] & KEEP[m, w] & KEEP[c, w]
            if not (pin and pout and ptr):
                v &= ACC_L
            res[i, w] = v
    return res
