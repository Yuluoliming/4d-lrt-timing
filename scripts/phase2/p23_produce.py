"""Phase 2 Step 3: production on the test windows with the FROZEN chainer (configs/prereg_phase2_v1.json).

Sets:   test    signal overlay windows g = 400-499 (blocks 8-9 of the Phase 1 signal sample, Phase 1 manifest)
        slow    slow-LLP overlay windows g = 0-99 (data/phase2/slow_llp_hp_pu0_n100, slow_llp_overlay_manifest.npz;
                CRN event keys 200000 + g)
        ttbar   released ttbar_pu200 events j = 50-99 (prompt acceptance, full pipeline) + the ACTS CKF yardstick
        tune / tune_ttbar   signal g = 0-49 / ttbar j = 0-24 (tuning set: smoke runs and the working points)
Before anything else the script checks that the prereg is frozen (status FROZEN, .sha256 matches) and that the code
files listed in it have the frozen sha256; it refuses to run otherwise (test, slow and ttbar sets).
Per window: truth.npz (denominators and per-particle truth) and one <control>.npz per control with, per run
(pipeline-acceptance): counts (triplets, graph nodes/links, candidates, kept, outlier hits), the kept candidates
(hits, fit parameters, chi2/ndf, majority particle, purity) and the stage times (prep, emit, chain, ambiguity, fit).
Resumable and atomic (written as .tmp, renamed).  Usage:
  python -I scripts/phase2/p23_produce.py SET FIRST LAST CONTROL[,CONTROL...] [PIPES]
  PIPES: full,residual (default for signal sets) or full
Env: OFFSET4D_THREADS (default 16), P23_OUT (default data/phase2/production)
"""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
import numba as nb  # noqa: E402

from offset4d import p2run as R  # noqa: E402
from offset4d.constants import C_MM_PER_NS  # noqa: E402
from offset4d.io import DEFAULT_SEED, event_permutation  # noqa: E402
from offset4d.p1event import MapCal, daughters  # noqa: E402
from offset4d.spacepoints import load_default  # noqa: E402
from offset4d.truth import helix_params  # noqa: E402
from offset4d.window import Store, overlay_window  # noqa: E402

NTH = int(os.environ.get("OFFSET4D_THREADS", "16"))
nb.set_num_threads(NTH)
NCH = 4 * NTH
D1 = ROOT / "data/phase1"
D2 = ROOT / "data/phase2"
OUT = Path(os.environ.get("P23_OUT", str(D2 / "production")))
PRE = ROOT / "configs/prereg_phase2_v1.json"
HOST = f"{platform.system()}-{platform.machine()}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_freeze(set_name):
    pre = json.loads(PRE.read_text(encoding="utf-8"))
    if set_name in ("tune", "tune_ttbar"):
        return pre
    want = Path(str(PRE) + ".sha256").read_text().split()[0]
    assert pre["status"].startswith("FROZEN"), "prereg not frozen: no test-set window may be processed"
    assert sha(PRE) == want, "prereg sha256 mismatch"
    for f, h in pre["frozen_code_sha256"].items():
        assert sha(ROOT / f) == h, f"code differs from the frozen version: {f}"
    for k, v in pre["chainer"]["settings"].items():
        assert R.CHAIN[k] == v, f"CHAIN[{k}] = {R.CHAIN[k]} != frozen {v}"
    return pre


def peak_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**30
    except ImportError:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**30 if platform.system() == "Darwin" else r / 2**20


def save_npz(path, **arrs):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


def signal_truth(w, p):
    """Denominator particles (H -> ss daughters, charged, pT > 1 GeV, r_prod <= 260 mm) with their truth and layers."""
    sel, kin = daughters(p)
    ok = sel & (kin["pt"] > 1.0) & (kin["r_prod"] <= 260.0)
    order = np.argsort(kin["pid"][ok].astype(np.int64))
    keys = kin["pid"][ok].astype(np.int64)[order]
    k0 = R.hit_keys(w)
    nl = R.n_layers(k0, w["lid"], keys)
    nlu = R.n_layers(k0, w["lid"], keys, ~w["used"].astype(bool))
    # arrival delay of the first hit of each particle: t - |x_true| / c (signal part only)
    on = np.isin(k0, keys)
    r3 = np.sqrt(w["tx"].astype(np.float64) ** 2 + w["ty"] ** 2 + w["tz"] ** 2)
    dl = w["t_window"].astype(np.float64) - r3 / C_MM_PER_NS
    delay = np.full(len(keys), np.nan)
    if on.any():
        kk = k0[on]; rr = r3[on]; dd = dl[on]
        o = np.lexsort((rr, kk))
        first = np.r_[True, kk[o][1:] != kk[o][:-1]]
        delay[np.searchsorted(keys, kk[o][first])] = dd[o][first]
    t = {f: np.asarray(kin[f])[ok][order] for f in ("pt", "eta", "d0", "abs_d0", "z0", "r_prod", "species", "pdg")}
    return {"keys": keys, "n_layers": nl, "n_layers_unused": nlu, "delay_first_hit_ns": delay, **t}


def run_controls(w, ev_key, ctl_names, pipes, wdir, geo, mc, extra_meta):
    for cn in ctl_names:
        f = wdir / f"{cn}.npz"
        if f.exists():
            continue
        ctl = R.control(cn)
        P = R.prepare(w, ctl, ev_key, geo)
        (a, m, c, ip, bits, _), t_emit = R.emit_triplets(P, mc, NCH)
        arrs = {"meta": np.array(json.dumps({"control": cn, "host": HOST, "threads": NTH, "n_rows": P["n_rows"],
                                             "n_sp": int(P["n_sp"]), "keep_frac": P["keep_frac"], "t_prep": P["t_prep"],
                                             "t_emit": t_emit, "n_triplets_any": int(len(a)), **extra_meta}))}
        info = {}
        for pipe, acc in pipes:
            r = R.chain_run(P, a, m, c, bits, pipe, acc)
            k = f"{pipe}-{acc}"
            fz = r["fits"]
            info[k] = {"n_triplets": r["n_triplets"], "graph": r["graph"], "n_candidates": r["n_candidates"],
                       "n_kept": r["n_kept"], "n_outlier_hits": r["n_outlier_hits"], "time": r["time"]}
            arrs[f"{k}/nh"] = r["nh"].astype(np.int16)
            arrs[f"{k}/hits"] = r["hits"].astype(np.int32)
            arrs[f"{k}/fit"] = fz[:, [0, 1, 2, 3, 4, 5]].astype(np.float32)    # pt, d0, phi0, z0, cot, q
            arrs[f"{k}/chi2ndf"] = r["chi2ndf"].astype(np.float32)
            arrs[f"{k}/maj"] = r["maj"]
            arrs[f"{k}/pur"] = r["pur"].astype(np.float32)
            del r
        meta = json.loads(str(arrs["meta"]))
        meta.update({"runs": info, "peak_gb": peak_gb()})
        arrs["meta"] = np.array(json.dumps(meta))
        save_npz(f, **arrs)
        tt = sum(v["time"]["chain"] + v["time"]["ambiguity"] + v["time"]["fit"] for v in info.values())
        print(f"  {wdir.name} {cn:15s}: triplets {len(a):11d} | " + " | ".join(
            f"{k}: kept {v['n_kept']:6d}" for k, v in info.items()) + f" | prep {P['t_prep']:.1f} emit {t_emit:.1f} "
            f"chain+amb+fit {tt:.1f} s | peak {peak_gb():.1f} GB", flush=True)
        del a, m, c, ip, bits, P


def main():
    set_name, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ctls = sys.argv[4].split(",")
    pre = check_freeze(set_name)
    geo = load_default(ROOT)
    mc = MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
    pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    if set_name in ("test", "slow", "tune"):
        pipes_s = sys.argv[5].split(",") if len(sys.argv) > 5 else ["full", "residual"]
        if set_name == "slow":
            sig = R.SignalSample(D2 / "slow_llp_hp_pu0_n100/compact", 2, 0x5260)
            man = dict(np.load(D2 / "slow_llp_overlay_manifest.npz")); n_ev, key0, lo, hi = 100, 200000, 0, 99
        else:
            sig = R.SignalSample(D1 / "signal_hp_pu0_n500/compact", 10, 0x5160)
            man = dict(np.load(D1 / "overlay_manifest.npz")); n_ev, key0 = 500, 0
            lo, hi = (400, 499) if set_name == "test" else (0, 49)
        assert lo <= first <= last <= hi, f"{set_name}: windows {lo}-{hi} only"
        for g in range(first, last + 1):
            wdir = OUT / set_name / f"g{g:03d}"
            wdir.mkdir(parents=True, exist_ok=True)
            w = overlay_window(g, sig, pu, man, n_ev)
            if not (wdir / "truth.npz").exists():
                p, eid = sig.particles(g)
                save_npz(wdir / "truth.npz", event_id=eid, **signal_truth(w, p))
            run_controls(w, key0 + g, ctls, [(pp, "LRT") for pp in pipes_s], wdir, geo, mc, {"set": set_name, "g": g})
    else:
        import pyarrow.parquet as pq
        assert set_name in ("ttbar", "tune_ttbar")
        lo, hi = (50, 99) if set_name == "ttbar" else (0, 24)
        assert lo <= first <= last <= hi
        D = D1 / "ttbar_pu200_n100/compact"
        tt = Store(D / "hits", salt=0x77)
        Pp = {k: np.load(D / "particles" / f"{k}.npy") for k in ("particle_id", "charge", "vx", "vy", "vz", "px", "py", "pz")}
        Poff = np.load(D / "particles/off.npy")
        tracks = pq.read_table(D1 / "ttbar_pu200_n100/tracks/train-00000-of-01000.parquet").to_pylist()
        tr_by_eid = {int(t["event_id"]): t for t in tracks}
        for j in range(first, last + 1):
            wdir = OUT / set_name / f"j{j:03d}"
            wdir.mkdir(parents=True, exist_ok=True)
            h = tt.row(j)
            h["t_window"] = h["t"].astype(np.float64)
            h["owner"] = np.zeros(len(h["t"]), np.int8); h["oot"] = np.zeros(len(h["t"]), bool)
            h["src"] = np.zeros(len(h["t"]), np.int32)
            if not (wdir / "truth.npz").exists():
                s, e = Poff[j], Poff[j + 1]
                hx = helix_params(*(Pp[cc][s:e] for cc in ("vx", "vy", "vz", "px", "py", "pz", "charge")))
                good = (np.abs(Pp["charge"][s:e]) > 0.5) & (hx["pt"] > 1.0) & (hx["abs_d0"] < 3.0)
                cand = np.sort(Pp["particle_id"][s:e][good].astype(np.int64))
                keys0 = R.hit_keys(h)
                nl = R.n_layers(keys0, h["lid"], cand)
                eid = int(tt.event_id[j]); n = len(h["t"])
                perm = event_permutation(n, (0x77 << 32) + eid, DEFAULT_SEED)
                inv = np.empty(n, np.int64); inv[perm] = np.arange(n)
                t = tr_by_eid[eid]
                th = [inv[np.asarray(x, np.int64)] for x in t["hit_ids"]]
                st = np.r_[0, np.cumsum([len(x) for x in th])]
                assert np.array_equal(np.unique(np.concatenate(th)), np.where(h["used"])[0])
                maj, pur = R.truth_match(np.concatenate(th), st, keys0)
                qop = np.asarray(t["qop"], np.float64); theta = np.asarray(t["theta"], np.float64)
                save_npz(wdir / "truth.npz", event_id=eid, keys=cand, n_layers=nl,
                         acts_pt=np.sin(theta) / np.abs(qop), acts_d0=np.asarray(t["d0"], np.float64), acts_maj=maj,
                         acts_pur=pur, acts_nh=np.diff(st))
            run_controls(h, 100000 + j, ctls, [("full", "prompt")], wdir, geo, mc, {"set": set_name, "j": j})


if __name__ == "__main__":
    main()
