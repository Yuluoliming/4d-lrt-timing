"""Phase 2 Step 1: chainer tuning on the TUNING SET only (signal g = 0-49, ttbar events j = 0-24).

For each window and control, triplets are emitted once; each chainer variant (offset4d.p2run.CHAIN overrides) is run on
the same triplets (v2 variants share one CA graph).  Per variant: efficiency on the prereg denominators (all kept
candidates, purity >= 0.5 / 0.75), fake / duplicate rates, the frontier grid, the found particle keys (for paired
comparisons between controls) and the stage times.
Refuses any window outside the tuning set.
Output: outputs/phase2/tuning/<tag>/<sample>_<w>_<control>.json
Usage: python -I scripts/phase2/p22_tune.py TAG signal|ttbar FIRST LAST CONTROL[,CONTROL] VARIANT[,VARIANT] [PIPES]
       PIPES: full (default) or full,residual (signal only)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
import numba as nb  # noqa: E402

from offset4d import p2run as R  # noqa: E402
from offset4d.io import DEFAULT_SEED, event_permutation  # noqa: E402
from offset4d.p1event import MapCal, daughters  # noqa: E402
from offset4d.spacepoints import load_default  # noqa: E402
from offset4d.truth import helix_params  # noqa: E402
from offset4d.window import Store, overlay_window  # noqa: E402

NTH = int(os.environ.get("OFFSET4D_THREADS", "16"))
nb.set_num_threads(NTH)
NCH = 4 * NTH
D1 = ROOT / "data/phase1"
MC2 = MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
GEO = load_default(ROOT)

VARIANTS = {
    "v1": {"grow": "v1", "outlier_max_drop": 0},
    "v1o": {"grow": "v1"},
    "v1f": {"grow": "v1", "order": "fit", "outlier_max_drop": 0},
    "v1f5": {"grow": "v1", "order": "fit", "amb_chi2": 5.0, "outlier_max_drop": 0},
    "v1f30": {"grow": "v1", "order": "fit", "amb_chi2": 30.0, "outlier_max_drop": 0},
    "v1fo": {"grow": "v1", "order": "fit"},
    "v1fo1": {"grow": "v1", "order": "fit", "outlier_max_drop": 1},
    "v1f_ms2": {"grow": "v1", "order": "fit", "max_shared": 2, "outlier_max_drop": 0},
    "v1t": {"grow": "v1", "ambiguity": "trim", "outlier_max_drop": 0},
    "v1ft": {"grow": "v1", "order": "fit", "ambiguity": "trim", "outlier_max_drop": 0},
    "v1to": {"grow": "v1", "ambiguity": "trim"},
    "v1to1": {"grow": "v1", "ambiguity": "trim", "outlier_max_drop": 1},
    "v1f100": {"grow": "v1", "order": "fit", "amb_chi2": 100.0, "outlier_max_drop": 0},
    "v2": {},
    "v2_ms2": {"max_shared": 2},
    "v2_score": {"order": "score", "w_hits": 1.0},
    "v2_score3": {"order": "score", "w_hits": 3.0},
    "v2_cut9": {"s_cut": 9.0},
    "v2_cut100": {"s_cut": 100.0},
    "v2_kms03": {"k_ms": 0.3},
    "v2_tms5": {"t_ms": 5.0},
    "v2_noout": {"outlier_max_drop": 0},
}
GRID_H = (5, 6, 7, 8)
GRID_C = (2.0, 5.0, 10.0, 30.0, 100.0, np.inf)


def peak_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**30
    except ImportError:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def summarise(run, denom, extra_denoms=None):
    fits = run["fits"]; ok = np.isfinite(fits[:, 0])
    rd0 = np.abs(fits[:, 1]); nh = run["nh"]; c2 = run["chi2ndf"]
    out = {"n_candidates": run["n_candidates"], "n_kept": run["n_kept"], "n_outlier_hits": run["n_outlier_hits"],
           "time": run["time"]}
    for thr in R.PUR:
        f, fk, dp, n = R.efficiency(run, denom, ok, thr)
        out[f"all_pur{int(thr * 100)}"] = {"eff": float(f.mean()) if len(denom) else None, "found": int(f.sum()),
                                           "den": int(len(denom)), "fake": fk, "dup": dp, "n": n,
                                           "found_keys": denom[f].tolist()}
        for nm, dd in (extra_denoms or {}).items():
            f2, _, _, _ = R.efficiency(run, dd, ok, thr)
            out[f"all_pur{int(thr * 100)}"][f"eff_{nm}"] = float(f2.mean()) if len(dd) else None
            out[f"all_pur{int(thr * 100)}"][f"found_keys_{nm}"] = dd[f2].tolist()
    fr = []
    for mh in GRID_H:
        for cut in GRID_C:
            s_ = ok & (nh >= mh) & (c2 < cut)
            row = {"min_hits": mh, "chi2": cut}
            for thr in R.PUR:
                f, fk, dp, n = R.efficiency(run, denom, s_, thr)
                good = s_ & (run["pur"] >= thr) & (run["maj"] >= 0)
                dsel = s_ & (rd0 > 3.0)
                row[f"p{int(thr * 100)}"] = [float(f.mean()) if len(denom) else None, fk, dp, n,
                                             float(1 - (good & dsel).sum() / max(dsel.sum(), 1)), int(dsel.sum())]
            fr.append(row)
    out["frontier"] = fr          # per point: [eff, fake, dup, n, displaced fake (reco |d0| > 3 mm), n displaced]
    return out


def run_window(w, ev_key, ctl_names, variants, pipes, denom, extra, tag_file):
    for cn in ctl_names:
        ctl = R.control(cn)
        P = R.prepare(w, ctl, ev_key, GEO)
        (a, m, c, ip, bits, _), t_emit = R.emit_triplets(P, MC2, NCH)
        res = {"control": cn, "n_rows": P["n_rows"], "n_sp": int(P["n_sp"]), "t_prep": P["t_prep"], "t_emit": t_emit,
               "n_triplets_any": int(len(a)), "runs": {}}
        for pipe, acc in pipes:
            aa, mm, cc = R.select_bit(P, a, m, c, bits, pipe, acc)
            key = f"{pipe}-{acc}"
            res["runs"][key] = {"n_triplets": int(len(aa))}
            dd = denom[pipe] if isinstance(denom, dict) else denom
            G = None
            V1 = None
            for vn in sorted(variants, key=lambda v: VARIANTS[v].get("grow", "v2") != "v1"):     # v1 first
                cfg = dict(R.CHAIN, **VARIANTS[vn])
                t0 = time.perf_counter()
                if cfg["grow"] == "v1":
                    if V1 is None:                       # v1 candidates do not depend on the ambiguity / fit settings
                        V1 = R.chain_candidates(P, aa, mm, cc, cfg)[:4]
                    hits, start, msc, ginfo = V1
                else:
                    if G is None:
                        tg = time.perf_counter()
                        G = R.build_graph(aa, mm, cc, cfg["max_iter"])
                        res["runs"][key]["t_graph"] = time.perf_counter() - tg
                    hits, start, msc, ginfo, G = R.chain_candidates(P, aa, mm, cc, cfg, G)
                tc = time.perf_counter() - t0
                run = R.chain_finish(P, hits, start, msc, cfg)
                run["time"]["chain"] = tc
                del hits, start, msc
                sm = summarise(run, dd, extra.get(pipe) if extra else None)
                sm["graph"] = ginfo
                res["runs"][key][vn] = sm
                a50 = sm["all_pur50"]
                wp = [r for r in sm["frontier"] if r["min_hits"] == 7 and r["chi2"] == 10.0][0]["p50"]
                print(f"  {cn:10s} {key:13s} {vn:10s}: kept {run['n_kept']:6d} eff {a50['eff']} ({a50['found']}/{a50['den']}) "
                      f"fake {a50['fake']:.3f} | WP1 eff {wp[0]} fake {wp[1]:.3f} dfake {wp[4]:.3f} | chain {tc:.1f}s "
                      f"peak {peak_gb():.1f} GB", flush=True)
            del G, V1, aa, mm, cc
        res["peak_gb"] = peak_gb()
        tag_file(cn).write_text(json.dumps(res))
        del a, m, c, ip, bits, P


def main():
    tag, sample, first, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    ctls = sys.argv[5].split(","); variants = sys.argv[6].split(",")
    pipes_s = sys.argv[7].split(",") if len(sys.argv) > 7 else ["full"]
    out = ROOT / "outputs/phase2/tuning" / tag
    out.mkdir(parents=True, exist_ok=True)
    if sample == "signal":
        assert 0 <= first <= last <= 49, "tuning set only: signal g = 0-49"
        sys.path.insert(0, str(ROOT / "scripts/phase1"))
        sig = R.SignalSample(D1 / "signal_hp_pu0_n500/compact", 10, 0x5160)
        pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
        man = dict(np.load(D1 / "overlay_manifest.npz"))
        for g in range(first, last + 1):
            if all((out / f"signal_g{g:03d}_{c}.json").exists() for c in ctls):
                continue
            w = overlay_window(g, sig, pu, man, 500)
            p, eid = sig.particles(g)
            sel, kin = daughters(p)
            ok = sel & (kin["pt"] > 1.0) & (kin["r_prod"] <= 260.0)
            cand = np.sort(kin["pid"][ok].astype(np.int64))
            keys0 = R.hit_keys(w)
            denom = cand[R.n_layers(keys0, w["lid"], cand) >= 5]
            unused = ~w["used"].astype(bool)
            den_res = cand[R.n_layers(keys0, w["lid"], cand, unused) >= 5]
            print(f"sig {g}: denominator {len(denom)}, residual {len(den_res)}", flush=True)
            run_window(w, g, ctls, variants, [(pp, "LRT") for pp in pipes_s],
                       {"full": denom, "residual": den_res}, {"residual": {"resden": den_res}},
                       lambda c: out / f"signal_g{g:03d}_{c}.json")
    else:
        assert 0 <= first <= last <= 24, "tuning set only: ttbar j = 0-24"
        import pyarrow.parquet as pq
        D = D1 / "ttbar_pu200_n100/compact"
        tt = Store(D / "hits", salt=0x77)
        Pp = {k: np.load(D / "particles" / f"{k}.npy") for k in ("particle_id", "charge", "vx", "vy", "vz", "px", "py", "pz")}
        Poff = np.load(D / "particles/off.npy")
        tracks = pq.read_table(D1 / "ttbar_pu200_n100/tracks/train-00000-of-01000.parquet").to_pylist()
        tr_by_eid = {int(t["event_id"]): t for t in tracks}
        for j in range(first, last + 1):
            if all((out / f"ttbar_j{j:03d}_{c}.json").exists() for c in ctls):
                continue
            h = tt.row(j)
            h["t_window"] = h["t"].astype(np.float64)
            h["owner"] = np.zeros(len(h["t"]), np.int8); h["oot"] = np.zeros(len(h["t"]), bool)
            h["src"] = np.zeros(len(h["t"]), np.int32)
            s, e = Poff[j], Poff[j + 1]
            hx = helix_params(*(Pp[cc][s:e] for cc in ("vx", "vy", "vz", "px", "py", "pz", "charge")))
            good = (np.abs(Pp["charge"][s:e]) > 0.5) & (hx["pt"] > 1.0) & (hx["abs_d0"] < 3.0)
            cand = np.sort(Pp["particle_id"][s:e][good].astype(np.int64))
            keys0 = R.hit_keys(h)
            denom = cand[R.n_layers(keys0, h["lid"], cand) >= 5]
            eid = int(tt.event_id[j]); n = len(h["t"])
            perm = event_permutation(n, (0x77 << 32) + eid, DEFAULT_SEED)
            inv = np.empty(n, np.int64); inv[perm] = np.arange(n)
            t = tr_by_eid[eid]
            th = [inv[np.asarray(x, np.int64)] for x in t["hit_ids"]]
            st = np.r_[0, np.cumsum([len(x) for x in th])]
            maj, pur = R.truth_match(np.concatenate(th), st, keys0)
            qop = np.asarray(t["qop"], np.float64); theta = np.asarray(t["theta"], np.float64)
            apt = np.sin(theta) / np.abs(qop); ad0 = np.abs(np.asarray(t["d0"], np.float64))
            acts = {}
            for nm, sl in (("all", np.ones(len(apt), bool)), ("pt_gt1_absd0_lt3", (apt > 1.0) & (ad0 < 3.0))):
                rr = {"fits": np.c_[apt], "pur": pur, "maj": maj}
                f, fk, dp, nn = R.efficiency(rr, denom, sl, 0.5)
                acts[nm] = {"eff": float(f.mean()), "fake": fk, "dup": dp, "n": nn}
            (out / f"ttbar_j{j:03d}_acts.json").write_text(json.dumps(acts))
            print(f"tt {j}: denominator {len(denom)}, ACTS {acts['pt_gt1_absd0_lt3']}", flush=True)
            run_window(h, 100000 + j, ctls, variants, [("full", "prompt")], denom, None,
                       lambda c: out / f"ttbar_j{j:03d}_{c}.json")


if __name__ == "__main__":
    main()
