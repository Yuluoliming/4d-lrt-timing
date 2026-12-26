"""Phase 1 addendum: the round-4 control scenarios (offset4d.controls) on a subset of the signal windows.

Windows are rebuilt exactly as in production (offset4d.window.overlay_window, same manifest, same seeds) and run through
the same kernel (offset4d.p1event.run_group / offset4d.triplets.seed_masks) with the control layouts LAYOUT_CA (measured
positions) and LAYOUT_CB (long strips at the true along-strip position).  The reference controls (S0, S2_50, S3b,
S5_center, S5, S5_jit50, S5_tail500) must reproduce the production counts and seed masks bit for bit; the check is done
here for every window and the result is stored in the output file.
One compressed npz per window in data/phase1/controls/ (resumable, atomic).
Usage: python -I scripts/phase1/p1_controls.py [step] [offset] [first] [last]   windows g = offset, offset + step, ...
       (default: every 5th window, g = 0, 5, ..., 495; env OFFSET4D_THREADS, default 16)
"""
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
import numba as nb  # noqa: E402

from offset4d.constants import LONG_STRIP  # noqa: E402
from offset4d.controls import LAYOUT_CA, LAYOUT_CB, REFERENCE, measure  # noqa: E402
from offset4d.layers import consecutive_triples, first_hits_by_layer  # noqa: E402
from offset4d.p1event import LAYOUT_A, LAYOUT_B, MapCal, _X, daughters, run_group  # noqa: E402
from offset4d.timing import crn_draws  # noqa: E402
from offset4d.triplets import seed_masks  # noqa: E402
from offset4d.window import Store, overlay_window  # noqa: E402

NTH = int(os.environ.get("OFFSET4D_THREADS", "16"))
nb.set_num_threads(NTH)
NCH = 4 * NTH
D1 = ROOT / "data/phase1"
EV = D1 / "events"
OUT = D1 / "controls"
OUT.mkdir(parents=True, exist_ok=True)
mc = MapCal(ROOT / "outputs/phase1/calibration/map_cal.npz")
PC = ["particle_id", "pdg_id", "charge", "vx", "vy", "vz", "px", "py", "pz", "gen_status", "from36"]


class Signal:   # as in p1_run.py
    def __init__(self):
        self.h = [Store(D1 / f"signal_hp_pu0_n500/compact/block_{k}/hits", salt=0x5160 + k) for k in range(10)]
        self.p = []
        for k in range(10):
            d = D1 / f"signal_hp_pu0_n500/compact/block_{k}/particles"
            c = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in PC}
            off = np.load(d / "off.npy"); eid = np.load(d / "event_id.npy")
            self.p.append((c, off, eid))

    def row(self, g):
        return self.h[g // 50].row(g % 50)

    def particles(self, g):
        c, off, eid = self.p[g // 50]
        i = g % 50
        return {n: np.asarray(v[off[i]:off[i + 1]]) for n, v in c.items()}, int(eid[i])


def arrays(lay, w, x, y, z, event_key):
    n = len(x)
    det = w["det"].astype(np.int64)
    draws = crn_draws(n, event_key)
    T = np.empty((n, lay.NS)); SG = np.empty((n, lay.NS)); keeps = []
    for s, c in enumerate(lay.controls):
        t, sg, kp = measure(c, w["t_window"], det, w["mod"], x, y, z, draws)
        T[:, s] = t; SG[:, s] = sg; keeps.append(kp)
    return T, SG, lay.keep_words(keeps, ~w["used"].astype(bool))


def seeds_of(w, parts):
    """The production truth seeds (p1event.signal_truth, first part)."""
    sel, kin = daughters(parts)
    dpid = kin["pid"][sel]
    is_d = (w["owner"] == 0) & np.isin(w["pid"], dpid)
    lid = w["lid"].astype(np.int64)
    ps, ls, hs, ts = first_hits_by_layer(w["pid"], lid, w["t_window"], is_d)
    tr = consecutive_triples(ps, ls, hs)
    inmap = np.array([tuple(t) in mc.tidx for t in tr[:, :3]], bool) if len(tr) else np.zeros(0, bool)
    s = tr[inmap]
    k = np.array([mc.tidx[tuple(t)] for t in s[:, :3]], np.int64) if len(s) else np.zeros(0, np.int64)
    return s, k


def bits_equal(cnt_ctl, lay_c, cnt_ref, lay_r, name_c, name_r):
    ok = True
    for pipe in ("full", "residual"):
        for acc in ("prompt", "LRT"):
            ok &= bool(np.array_equal(cnt_ctl[:, :, lay_c.bit(name_c, pipe, acc)], cnt_ref[:, :, lay_r.bit(name_r, pipe, acc)]))
    return ok


def seedbits_equal(m_ctl, lay_c, m_ref, lay_r, name_c, name_r):
    from offset4d.scenarios_p1 import unpack
    if len(m_ctl) == 0:
        return len(m_ref) == 0
    uc = unpack(m_ctl, 2 * lay_c.NSP); ur = unpack(m_ref, 2 * lay_r.NSP)
    ok = True
    for pipe in ("full", "residual"):
        for acc in ("prompt", "LRT"):
            ok &= bool(np.array_equal(uc[:, lay_c.bit(name_c, pipe, acc)], ur[:, lay_r.bit(name_r, pipe, acc)]))
    return ok


def run_one(g, sig, pu, man):
    t0 = time.perf_counter()
    w = overlay_window(g, sig, pu, man, 500)
    parts, eid = sig.particles(g)
    det = w["det"].astype(np.int64); lid = w["lid"].astype(np.int64)
    x, y, z = (w[c].astype(np.float64) for c in ("x", "y", "z"))
    long_ = np.isin(det, LONG_STRIP)
    xb = np.where(long_, w["tx"], x).astype(np.float64)
    yb = np.where(long_, w["ty"], y).astype(np.float64)
    zb = np.where(long_, w["tz"], z).astype(np.float64)
    XA = _X(det, x, y, z, False); XB = _X(det, xb, yb, zb, True)
    aA = arrays(LAYOUT_CA, w, x, y, z, g); aB = arrays(LAYOUT_CB, w, xb, yb, zb, g)
    cA, sA = run_group(LAYOUT_CA, XA, *aA, lid, mc, NCH)
    cB, sB = run_group(LAYOUT_CB, XB, *aB, lid, mc, NCH)
    seeds, k = seeds_of(w, parts)
    res = {"countsCA": cA, "countsCB": cB, "secsCA": sA, "secsCB": sB, "seed_triple": k,
           "seed_hits": seeds[:, 3:6] if len(seeds) else np.zeros((0, 3), np.int64)}
    for tag, lay, X, (T, SG, KEEP) in (("CA", LAYOUT_CA, XA, aA), ("CB", LAYOUT_CB, XB, aB)):
        if len(seeds):
            res[f"seed_mask{tag}"] = seed_masks(X, T, SG, KEEP, lay.SCM, lay.k, lay.slack, seeds[:, 3].copy(),
                                                seeds[:, 4].copy(), seeds[:, 5].copy(), k, mc.CAL, mc.DPHIOUT, mc.DZOUT)
        else:
            res[f"seed_mask{tag}"] = np.zeros((0, lay.W), np.uint64)
    # bit-for-bit check against production
    z = np.load(EV / f"sig_{g:03d}.npz")
    same_seeds = np.array_equal(z["seed_triple"], k) and np.array_equal(z["seed_hits"], res["seed_hits"])
    chk = {"seeds_identical": same_seeds}
    for cn, (grp, pn) in REFERENCE.items():
        lay_c, cc, mcn = (LAYOUT_CA, cA, res["seed_maskCA"]) if grp == "A" else (LAYOUT_CB, cB, res["seed_maskCB"])
        lay_r, cr, mr = (LAYOUT_A, z["countsA"], z["seed_maskA"]) if grp == "A" else (LAYOUT_B, z["countsB"], z["seed_maskB"])
        chk[cn] = bits_equal(cc, lay_c, cr, lay_r, cn, pn) and (not same_seeds or seedbits_equal(mcn, lay_c, mr, lay_r, cn, pn))
    res["check_names"] = np.array(list(chk.keys()))
    res["check_ok"] = np.array(list(chk.values()), bool)
    res["t_total"] = time.perf_counter() - t0
    return res, {"g": g, "event_id": eid, "block": g // 50}


def main():
    step = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    last = int(sys.argv[4]) if len(sys.argv) > 4 else 499
    gs = [g for g in range(offset, 500, step) if first <= g <= last]
    todo = [g for g in gs if not (OUT / f"sig_{g:03d}.npz").exists()]
    print(f"{len(gs)} windows requested, {len(todo)} to do, threads {NTH}", flush=True)
    sig = Signal()
    pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    man = dict(np.load(D1 / "overlay_manifest.npz"))
    t_start = time.time(); done = 0; failed = []
    for g in todo:
        try:
            res, meta = run_one(g, sig, pu, man)
            tmp = OUT / f"sig_{g:03d}.tmp.npz"
            np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in res.items()}, **meta)
            os.replace(tmp, OUT / f"sig_{g:03d}.npz")
        except Exception:
            failed.append(g)
            print(f"FAILED {g}\n{traceback.format_exc()}", flush=True)
            continue
        done += 1
        bad = [str(n) for n, o in zip(res["check_names"], res["check_ok"]) if not o]
        el = time.time() - t_start
        print(f"sig {g:3d}: {res['t_total']:6.1f} s, seeds {len(res['seed_triple'])}, reference check "
              f"{'OK' if not bad else 'FAIL ' + ','.join(bad)} | {done}/{len(todo)}, ETA {el / done * (len(todo) - done) / 3600:.2f} h",
              flush=True)
    print(f"finished: {done} written, failed {failed}, {(time.time() - t_start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
