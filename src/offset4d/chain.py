"""P2.1: end-to-end triplet chaining (prototype).

1. emit      the accepted triplets of one scenario (Layout with one scenario: 4 bits = full / residual x prompt / LRT),
             with exactly the doublet, time and triplet tests of triplets.pair_kernel (same arithmetic, copied below;
             per pair the number emitted with bit b equals pair_kernel's triplet count for b: tests/test_phase2.py).
2. graph     nodes = doublets (a, m) that occur in an emitted triplet; links = triplets (a, m) -> (m, c).
3. CA        state(node) = length of the longest chain of links ending in it (relaxation, at most MAX_ITER sweeps);
             a candidate is grown backwards from every node that is the end of a longest chain (no successor of
             state + 1), choosing at each step the predecessor of state - 1 whose triplet bends most like the
             candidate so far (smallest |delta curvature|).
4. fit       offset4d.fit (closed-form circle + weighted linear z(s)) on the candidates, after ambiguity resolution.
5. ambiguity greedy: candidates ordered by (hits desc, chi2/ndf asc); a candidate is kept when it shares at most
             MAX_SHARED hits with the candidates kept before it.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from .constants import KPT
from .triplets import ACC_L, _arc_over_chord, _dbl_geo, _time_bits, _triplet_geo, _wrap, sector_layout, N_SEC

MAX_ITER = 24
MAX_SHARED = 1


@nb.njit(parallel=True, cache=True)
def emit_pair_kernel(X, T, SG, KEEP, SCM, sc_k, sc_slack, mids, inn, inn_k, inn_ord, inn_start, out, out_ord,
                     out_start, n_sec, dphi_out, dzw_out, CAL, n_chunks, cap):
    """pair_kernel with the triplets written out: per chunk up to `cap` triplets (a, m, c, k, bits of word 0).
    Returns (A, M, Cc, Kk, Bits) of shape (n_chunks, cap) and the number of triplets per chunk (may exceed cap: then
    nothing beyond cap is written and the caller retries with a larger cap)."""
    W = KEEP.shape[1]
    K = CAL.shape[0]
    oa = np.empty((n_chunks, cap), np.int32); om = np.empty((n_chunks, cap), np.int32)
    oc = np.empty((n_chunks, cap), np.int32); ok_ = np.empty((n_chunks, cap), np.int16)
    ob = np.empty((n_chunks, cap), np.uint8)
    cnt = np.zeros(n_chunks, np.int64)
    nM = len(mids)
    wsec = 2 * math.pi / n_sec
    dmx = dphi_out
    for k in range(K):
        dmx = max(dmx, CAL[k, 8])
    nsc = int(math.ceil(dmx / wsec)) + 1
    for ch in nb.prange(n_chunks):
        tb = np.zeros(W, np.uint64)
        comb = np.zeros(W, np.uint64)
        n_out = 0
        for im in range(ch * nM // n_chunks, (ch + 1) * nM // n_chunks):
            hm = mids[im]
            xm = X[hm, 0]; ym = X[hm, 1]; zm = X[hm, 2]; pm = X[hm, 3]
            sm = int(math.floor((pm + math.pi) / wsec))
            cap_i = 0
            for kk in range(-nsc, nsc + 1):
                s = (sm + kk) % n_sec
                cap_i += inn_start[s + 1] - inn_start[s]
            isel = np.empty(cap_i, np.int64); ik = np.empty(cap_i, np.int64)
            imask = np.zeros((cap_i, W), np.uint64); ni = 0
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
            cap_o = 0
            for kk in range(-nsc, nsc + 1):
                s = (sm + kk) % n_sec
                cap_o += out_start[s + 1] - out_start[s]
            osel = np.empty(cap_o, np.int64); okk = np.zeros(cap_o, np.uint64)
            omask = np.zeros((cap_o, W), np.uint64); no = 0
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
            tau = np.empty(no); cbmin = 1e300; cbmax = 0.0
            for oo in range(no):
                c = osel[oo]
                cb = math.hypot(X[c, 0] - xm, X[c, 1] - ym)
                if cb < 1e-9:
                    tau[oo] = 1e300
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
            for ii in range(ni):
                a = isel[ii]; k = ik[ii]
                bl = np.uint64(1) << np.uint64(2 * k + 1); bp = np.uint64(1) << np.uint64(2 * k)
                xa = X[a, 0]; ya = X[a, 1]; za = X[a, 2]
                ca = math.hypot(xa - xm, ya - ym)
                if ca < 1e-9 or cbmax <= 0.0:
                    continue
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
                    if n_out < cap:
                        oa[ch, n_out] = a; om[ch, n_out] = hm; oc[ch, n_out] = c; ok_[ch, n_out] = k
                        ob[ch, n_out] = np.uint8(comb[0] & np.uint64(0xFF))
                    n_out += 1
        cnt[ch] = n_out
    return oa, om, oc, ok_, ob, cnt


def emit(lay, X, T, SG, KEEP, lid, mc, n_chunks, cap0=1 << 16):
    """All triplets of the window accepted in any bit of the (one-scenario) layout.  Returns int32 a, m, c, the pair
    index of each triplet, uint8 bits, and the per-pair triplet counts per bit (for the consistency test)."""
    assert lay.W == 1 and 2 * lay.NSP <= 8
    from .layers import N_LAYERS
    order = np.argsort(lid, kind="stable")
    st = np.searchsorted(lid[order], np.arange(N_LAYERS + 1))
    of_layer = [order[st[k]:st[k + 1]] for k in range(N_LAYERS)]
    sect = {}
    parts = []
    per_pair = np.zeros((len(mc.pairs), 8), np.int64)
    cap = cap0
    for ip, (b, c) in enumerate(mc.pairs):
        rows = mc.pair_rows[(b, c)]
        mids = of_layer[b]; outer = of_layer[c]
        if len(mids) == 0 or len(outer) == 0:
            continue
        inn = np.concatenate([of_layer[mc.triples[r][0]] for r in rows])
        inn_k = np.concatenate([np.full(len(of_layer[mc.triples[r][0]]), j, np.int64) for j, r in enumerate(rows)])
        if len(inn) == 0:
            continue
        io, ist = sector_layout(X[inn, 3])
        if c not in sect:
            sect[c] = sector_layout(X[outer, 3])
        oo, ost = sect[c]
        while True:
            A, M, Cc, Kk, Bt, cnt = emit_pair_kernel(X, T, SG, KEEP, lay.SCM, lay.k, lay.slack, mids, inn, inn_k, io, ist,
                                                     outer, oo, ost, N_SEC, float(mc.DPHIOUT[rows[0]]),
                                                     float(mc.DZOUT[rows[0]]), mc.CAL[rows], n_chunks, cap)
            if cnt.max() <= cap:
                break
            cap = int(cnt.max() * 1.25) + 1024
        sel = [slice(0, int(n)) for n in cnt]
        a = np.concatenate([A[i, s] for i, s in enumerate(sel)])
        bits = np.concatenate([Bt[i, s] for i, s in enumerate(sel)])
        parts.append((a, np.concatenate([M[i, s] for i, s in enumerate(sel)]),
                      np.concatenate([Cc[i, s] for i, s in enumerate(sel)]), np.full(len(a), ip, np.int16), bits))
        for bb in range(8):
            per_pair[ip, bb] = int(np.count_nonzero(bits & np.uint8(1 << bb)))
        del A, M, Cc, Kk, Bt
    if not parts:
        z = np.zeros(0, np.int32)
        return z, z, z, np.zeros(0, np.int16), np.zeros(0, np.uint8), per_pair
    return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]),
            np.concatenate([p[4] for p in parts]), per_pair)


# ---------------------------------------------------------------------------------------------------- CA chaining
@nb.njit(cache=True)
def _curv(xa, ya, xb, yb, xc, yc):
    """Signed curvature of the circle through three points [1/mm]."""
    ax = xb - xa; ay = yb - ya; bx = xc - xb; by = yc - yb
    cr = ax * by - ay * bx
    la = math.hypot(ax, ay); lb = math.hypot(bx, by); lc = math.hypot(xc - xa, yc - ya)
    d = la * lb * lc
    if d < 1e-12:
        return 0.0
    return 2.0 * cr / d


@nb.njit(cache=True)
def _relax(src, dst, n_nodes, max_iter):
    state = np.zeros(n_nodes, np.int32)
    for it in range(max_iter):
        changed = False
        for l in range(len(src)):
            v = state[src[l]] + 1
            if v > state[dst[l]]:
                state[dst[l]] = v
                changed = True
        if not changed:
            break
    return state


@nb.njit(cache=True)
def _grow(state, src, dst, la, lm, lc, pred_start, pred_links, has_next_longer, X, min_links, out_hits, out_start):
    """Grow one candidate backwards from each terminal node; hits written into out_hits (CSR out_start)."""
    n_nodes = len(state)
    nc = 0; pos = 0
    out_start[0] = 0
    for v in range(n_nodes):
        if state[v] < min_links or has_next_longer[v]:
            continue
        # walk back: links into v with state[src] == state[v] - 1
        cur = v; buf = np.empty(state[v] + 2, np.int64); nb_ = 0
        last_link = -1; kprev = 0.0; first = True
        while True:
            best = -1; bestd = 1e300
            for q in range(pred_start[cur], pred_start[cur + 1]):
                l = pred_links[q]
                if state[src[l]] != state[cur] - 1:
                    continue
                kk = _curv(X[la[l], 0], X[la[l], 1], X[lm[l], 0], X[lm[l], 1], X[lc[l], 0], X[lc[l], 1])
                d = 0.0 if first else abs(kk - kprev)
                if d < bestd:
                    bestd = d; best = l
                    if first:
                        break
            if best < 0:
                break
            if first:
                buf[nb_] = lc[best]; nb_ += 1
                buf[nb_] = lm[best]; nb_ += 1
                first = False
            buf[nb_] = la[best]; nb_ += 1
            kprev = _curv(X[la[best], 0], X[la[best], 1], X[lm[best], 0], X[lm[best], 1], X[lc[best], 0], X[lc[best], 1])
            cur = src[best]
            if state[cur] == 0:
                break
        if nb_ >= min_links + 2:
            if pos + nb_ > len(out_hits):
                return nc, pos, False
            for i in range(nb_):
                out_hits[pos + i] = buf[nb_ - 1 - i]       # inner to outer
            pos += nb_; nc += 1
            out_start[nc] = pos
    return nc, pos, True


def candidates(a, m, c, X, min_hits=5, max_iter=MAX_ITER):
    """CA candidates from triplets (a, m, c).  Returns (hits CSR: flat int64, start offsets), node/link counts."""
    if len(a) == 0:
        return np.zeros(0, np.int64), np.zeros(1, np.int64), {"nodes": 0, "links": 0}
    n = int(max(a.max(), m.max(), c.max())) + 1
    kin = a.astype(np.int64) * n + m
    kout = m.astype(np.int64) * n + c
    keys, inv = np.unique(np.concatenate([kin, kout]), return_inverse=True)
    del keys
    src = inv[:len(a)].astype(np.int32); dst = inv[len(a):].astype(np.int32)
    del inv, kin, kout
    n_nodes = int(max(src.max(), dst.max())) + 1
    state = _relax(src, dst, n_nodes, max_iter)
    # terminal nodes: no successor with state + 1
    has_next = np.zeros(n_nodes, bool)
    longer = state[dst] == state[src] + 1
    has_next[src[longer]] = True
    order = np.argsort(dst, kind="stable")
    pred_start = np.zeros(n_nodes + 1, np.int64)
    np.add.at(pred_start, dst.astype(np.int64) + 1, 1)
    pred_start = np.cumsum(pred_start)
    cap = max(1 << 20, 8 * n_nodes)
    while True:
        out_hits = np.empty(cap, np.int64); out_start = np.zeros(n_nodes + 1, np.int64)
        nc, pos, ok = _grow(state, src, dst, a, m, c, pred_start, order.astype(np.int64), has_next, X,
                            max(min_hits - 2, 1), out_hits, out_start)
        if ok:
            break
        cap *= 2
    return out_hits[:pos], out_start[:nc + 1], {"nodes": n_nodes, "links": len(src), "max_state": int(state.max())}


@nb.njit(cache=True)
def resolve(hits, start, quality, n_hits_total, max_shared):
    """Greedy ambiguity resolution: candidates ordered by quality (ascending = better); keep a candidate when at most
    max_shared of its hits are already on kept candidates.  Returns the kept mask."""
    used = np.zeros(n_hits_total, np.uint8)
    order = np.argsort(quality)
    keep = np.zeros(len(start) - 1, np.bool_)
    for o in order:
        sh = 0
        for q in range(start[o], start[o + 1]):
            sh += used[hits[q]] > 0
        if sh <= max_shared:
            keep[o] = True
            for q in range(start[o], start[o + 1]):
                used[hits[q]] = 1
    return keep


@nb.njit(cache=True)
def resolve_trim(hits, start, quality, n_hits_total, max_shared, min_keep):
    """Greedy ambiguity resolution with trimming: candidates in quality order (ascending = better); a candidate with at
    most max_shared hits already on kept candidates is kept whole; otherwise its already-used hits are removed and it
    is kept if at least min_keep hits remain.  Returns (kept candidate mask, kept-hit mask over the CSR entries)."""
    used = np.zeros(n_hits_total, np.uint8)
    order = np.argsort(quality)
    keep = np.zeros(len(start) - 1, np.bool_)
    hk = np.ones(len(hits), np.bool_)
    for o in order:
        sh = 0
        for q in range(start[o], start[o + 1]):
            sh += used[hits[q]] > 0
        n = start[o + 1] - start[o]
        if sh <= max_shared:
            keep[o] = True
        elif n - sh >= min_keep:
            keep[o] = True
            for q in range(start[o], start[o + 1]):
                if used[hits[q]] > 0:
                    hk[q] = False
        if keep[o]:
            for q in range(start[o], start[o + 1]):
                if hk[q]:
                    used[hits[q]] = 1
    return keep, hk


# ------------------------------------------------------------------------------------------- chain v2 (Phase 2 tuning)
# The prototype walk (_grow) took the first predecessor link of a terminal node and then only predecessors of state - 1;
# in S0, junk links inflate the states, so the longest path through a true track's nodes often leaves the track
# (p21_stress_test.md, section 7).  v2 keeps the CA states only to choose where candidates start (terminal nodes) and
# follows, at every step, the predecessor link whose triplet continues the current one best (pointing-free: transverse
# curvature and cot(theta) consistency of two triplets that share a doublet), at any state, while the link score stays
# below s_cut.  The first link of a terminal node is chosen with a one-step lookahead.

@nb.njit(cache=True)
def _link_score(i0, i1, i2, i3, X, SR, SZ, k_ms, t_ms):
    """Compatibility of triplet (i0, i1, i2) followed by (i1, i2, i3): chi2-like sum of the squared curvature and
    cot(theta) differences over their expected spread (hit errors of each triplet + a multiple-scattering term
    proportional to the mean curvature)."""
    x0 = X[i0, 0]; y0 = X[i0, 1]; x1 = X[i1, 0]; y1 = X[i1, 1]; x2 = X[i2, 0]; y2 = X[i2, 1]; x3 = X[i3, 0]; y3 = X[i3, 1]
    k1 = _curv(x0, y0, x1, y1, x2, y2); k2 = _curv(x1, y1, x2, y2, x3, y3)
    c1 = math.hypot(x2 - x0, y2 - y0); c2 = math.hypot(x3 - x1, y3 - y1)
    if c1 < 1e-6 or c2 < 1e-6:
        return 1e30
    s1 = (64.0 * SR[i1] ** 2 + 16.0 * (SR[i0] ** 2 + SR[i2] ** 2)) / c1 ** 4
    s2 = (64.0 * SR[i2] ** 2 + 16.0 * (SR[i1] ** 2 + SR[i3] ** 2)) / c2 ** 4
    kb = 0.5 * (abs(k1) + abs(k2))
    dk = k2 - k1
    sk = s1 + s2 + (k_ms * kb) ** 2 + 1e-12
    t1 = (X[i2, 2] - X[i0, 2]) / c1; t2 = (X[i3, 2] - X[i1, 2]) / c2
    st = (SZ[i0] ** 2 + SZ[i2] ** 2) / c1 ** 2 + (SZ[i1] ** 2 + SZ[i3] ** 2) / c2 ** 2 + (t_ms * kb) ** 2 + 1e-8
    dt = t2 - t1
    return dk * dk / sk + dt * dt / st


@nb.njit(parallel=True, cache=True)
def _grow_v2_count(state, src, dst, la, lm, lc, pred_start, pred_links, terminal, X, SR, SZ, k_ms, t_ms, s_cut, max_len,
                   path_link):
    """Pass 1: for every terminal node, walk back and store the chosen links (path_link[t, :]); returns lengths."""
    nt = len(terminal)
    nlinks = np.zeros(nt, np.int32)
    for t in nb.prange(nt):
        v = terminal[t]
        # first link: lookahead over the predecessors of its source node
        best = -1; bests = 1e300
        for q in range(pred_start[v], pred_start[v + 1]):
            l = pred_links[q]
            u = src[l]
            bs = 1e299
            for q2 in range(pred_start[u], pred_start[u + 1]):
                l2 = pred_links[q2]
                s = _link_score(la[l2], lm[l2], lc[l2], lc[l], X, SR, SZ, k_ms, t_ms)
                if s < bs:
                    bs = s
            if bs < bests:
                bests = bs; best = l
        if best < 0:
            continue
        n = 0
        path_link[t, n] = best; n += 1
        cur = best
        while n < max_len:
            u = src[cur]
            nb_ = -1; ns = s_cut
            for q in range(pred_start[u], pred_start[u + 1]):
                l = pred_links[q]
                s = _link_score(la[l], lm[l], lc[l], lc[cur], X, SR, SZ, k_ms, t_ms)
                if s < ns:
                    ns = s; nb_ = l
            if nb_ < 0:
                break
            path_link[t, n] = nb_; n += 1
            cur = nb_
        nlinks[t] = n
    return nlinks


@nb.njit(cache=True)
def _path_hits(path_link, nlinks, la, lm, lc, min_links, X, SR, SZ, k_ms, t_ms):
    """Pass 2: links -> hits (inner to outer), candidates with >= min_links links; mean link score per candidate."""
    nt = len(nlinks)
    tot = 0; nc = 0
    for t in range(nt):
        if nlinks[t] >= min_links:
            tot += nlinks[t] + 2; nc += 1
    hits = np.empty(tot, np.int64); start = np.zeros(nc + 1, np.int64); msc = np.zeros(nc)
    pos = 0; c = 0
    for t in range(nt):
        n = nlinks[t]
        if n < min_links:
            continue
        # path_link[t, 0] is the outermost link; walk to the innermost
        l = path_link[t, n - 1]
        hits[pos] = la[l]; hits[pos + 1] = lm[l]; hits[pos + 2] = lc[l]
        p = pos + 3
        for i in range(n - 2, -1, -1):
            hits[p] = lc[path_link[t, i]]; p += 1
        s = 0.0
        for i in range(pos, p - 3):
            s += _link_score(hits[i], hits[i + 1], hits[i + 2], hits[i + 3], X, SR, SZ, k_ms, t_ms)
        msc[c] = s / max(p - pos - 3, 1)
        pos = p; c += 1
        start[c] = pos
    return hits, start, msc


def build_graph(a, m, c, max_iter=MAX_ITER):
    """CA graph of the triplets (a, m, c): nodes = doublets, links = triplets, longest-chain states."""
    n = int(max(a.max(), m.max(), c.max())) + 1
    kin = a.astype(np.int64) * n + m
    kout = m.astype(np.int64) * n + c
    keys, inv = np.unique(np.concatenate([kin, kout]), return_inverse=True)
    del keys, kin, kout
    src = inv[:len(a)].astype(np.int32); dst = inv[len(a):].astype(np.int32)
    del inv
    n_nodes = int(max(src.max(), dst.max())) + 1
    state = _relax(src, dst, n_nodes, max_iter)
    has_next = np.zeros(n_nodes, bool)
    has_next[src[state[dst] == state[src] + 1]] = True
    order = np.argsort(dst, kind="stable").astype(np.int64)
    pred_start = np.zeros(n_nodes + 1, np.int64)
    np.add.at(pred_start, dst.astype(np.int64) + 1, 1)
    pred_start = np.cumsum(pred_start)
    return {"src": src, "dst": dst, "state": state, "has_next": has_next, "pred_start": pred_start, "pred_links": order,
            "n_nodes": n_nodes}


def candidates_v2(G, a, m, c, X, SR, SZ, min_hits=5, k_ms=0.1, t_ms=2.0, s_cut=25.0, max_len=40):
    """v2 candidates from a graph of build_graph.  Returns (hits CSR, start, mean link score per candidate)."""
    state = G["state"]
    terminal = np.where((state >= max(min_hits - 3, 0)) & ~G["has_next"])[0].astype(np.int64)
    out_h, out_s, out_q = [], [np.zeros(1, np.int64)], []
    off = 0
    for b0 in range(0, len(terminal), 1 << 21):              # bounded memory for the link paths
        tb = terminal[b0:b0 + (1 << 21)]
        path = np.empty((len(tb), max_len), np.int64)
        nl = _grow_v2_count(state, G["src"], G["dst"], a, m, c, G["pred_start"], G["pred_links"], tb, X, SR, SZ,
                            k_ms, t_ms, s_cut, max_len, path)
        h, s, q = _path_hits(path, nl, a, m, c, max(min_hits - 2, 1), X, SR, SZ, k_ms, t_ms)
        del path
        out_h.append(h); out_s.append(s[1:] + off); out_q.append(q); off += len(h)
    return (np.concatenate(out_h) if out_h else np.zeros(0, np.int64), np.concatenate(out_s),
            np.concatenate(out_q) if out_q else np.zeros(0))
