"""Numbers behind outputs/phase2_r5_polish/paper_ready_tables.md (list A, items 1-4), recomputed from the production npz.

Three kinds of numbers, tagged in the output:
  prereg     quantities defined in the frozen prereg (all / WP1 / WP2 / frontier at 5 %, paired differences); every one that
             is also in phase2_metrics_body.json is asserted equal to it (efficiency and both interval ends, 1e-12)
  post-hoc   other limits, cross-validation, detector-region split, merged delay bins, standard prompt denominators
  exploratory  gate-edge variants (B4), only if their files are present
Output: outputs/phase2_r5_polish/r5_numbers.json
Usage: python -I scripts/phase2_exploratory/r5_numbers.py [test|slow|ttbar ...]   (sections run independently, one file each)
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r5lib import EXP, POL, PROD, ROOT, WP, Sample, cp, load, np, pstr

MAIN = ["S0", "S0_true_along", "S0_gate", "G100_gate", "S0_hw2", "S2_50", "P50_gate", "S3b", "S3b_gate", "S3a", "S4", "S5_center", "S5"]
SLOW = ["S0", "S0_gate", "G100_gate", "P50_gate", "S3b", "S4", "S5_center", "S5"]
B4 = ["G100_gate_up3ns", "G100_gate_up5ns"]
LIMS = (0.02, 0.03, 0.05, 0.20)
BODY = json.loads((ROOT / "outputs/phase2/phase2_metrics_body.json").read_text())


def check(S, R, set_name, names):
    n = 0
    for c in names:
        for w in WP:
            a = S.eff(R[c], WP[w]); b = BODY[set_name]["controls"][c]["full-LRT"]["points"][w]["pur50"]["full"]
            assert np.allclose(a, b["eff"], rtol=0, atol=1e-12), (c, w, a, b["eff"]); n += 3
            f = S.fakes(R[c], WP[w])
            assert np.allclose(f["dfake"], [np.nan if v is None else v for v in b["displaced_fake"]], rtol=0, atol=1e-12, equal_nan=True), (c, w); n += 3
        for ref in ("S0", "S0_gate"):
            o = BODY[set_name]["controls"][c]["full-LRT"].get(f"vs_{ref}")
            if o and c != ref:
                for w in WP:
                    assert np.allclose(S.diff(R[c], WP[w], R[ref], WP[w])[:3], o[f"d_eff_{w}_pur50_full"][:3], rtol=0, atol=1e-12), (c, ref, w); n += 3
    return n


def basics(S, R, names):
    out = {}
    for c in names:
        r = R[c]; o = {"points": {}, "limits": {}}
        for w in WP:
            o["points"][w] = {"eff": S.eff(r, WP[w]), **S.fakes(r, WP[w])}
        for l in LIMS:
            f = S.frontier(r, l)
            o["limits"][str(l)] = None if f is None else {"point": pstr(f[0]), "eff": S.eff(r, f[0]), **S.fakes(r, f[0])}
        i = r["info"]
        o["triplets"] = float(np.mean([x["n_triplets"] for x in i])) if "n_triplets" in i[0] else None
        o["kept"] = float(np.mean([x["n_kept"] for x in i])) if "n_kept" in i[0] else None
        out[c] = o
    return out


def pairs(S, R, lst, m=None, lims=(0.05,)):
    out = {}
    for a, b in lst:
        o = {w: S.diff(R[a], WP[w], R[b], WP[w], m) for w in WP}
        for l in lims:
            fa, fb = S.frontier(R[a], l), S.frontier(R[b], l)
            o[f"frontier{100 * l:g}"] = None if fa is None or fb is None else S.diff(R[a], fa[0], R[b], fb[0], m)
        out[f"{a} - {b}"] = o
    return out


def groups(S):
    """Detector parts of every truth particle from the in-time hits of its own signal event (definition of review b26)."""
    D = ROOT / "data/phase1/signal_hp_pu0_n500/compact"; blk = {}
    ec, ls, bl = (np.zeros(len(S.win), bool) for _ in range(3)); p = 0
    for i, w in enumerate(S.names):
        k, r = divmod(int(w[1:]), 50)
        if k not in blk:
            h = D / f"block_{k}/hits"; blk[k] = {c: np.load(h / f"{c}.npy", mmap_mode="r") for c in ("pid", "det", "t", "off")}
        q = blk[k]; a, b = int(q["off"][r]), int(q["off"][r + 1])
        pid = np.asarray(q["pid"][a:b]).astype(np.int64); det = np.asarray(q["det"][a:b]).astype(int); it = np.asarray(q["t"][a:b]) < 25.0
        for key in S.T["keys"][S.win == i]:
            d = det[it & (pid == key)]
            ec[p] = np.isin(d, (0, 2, 3, 5, 6, 8)).any(); ls[p] = np.isin(d, (6, 8)).any(); bl[p] = (d == 7).any(); p += 1
    assert p == len(S.win)
    ae = np.abs(S.T["eta"])
    return {"barrel only (no endcap hit)": ~ec, "with an endcap long-strip hit": ls, "endcap hits, none in the long strips": ec & ~ls,
            "any endcap hit": ec, "|eta| < 1 (for reference)": ae < 1}


def test():
    S = Sample("test"); R = {c: load("test", c) for c in MAIN}
    out = {"n_checked_against_metrics": check(S, R, "test", MAIN), "n": int(S.full.sum()), "controls": basics(S, R, MAIN)}
    P = [("S0_gate", "S0"), ("S2_50", "S0"), ("P50_gate", "S0"), ("S3b", "S0"), ("S3a", "S0"), ("S4", "S0"), ("S5_center", "S0"), ("S5", "S0_true_along"),
         ("S0_true_along", "S0"), ("S5", "S0"), ("S0_gate", "S0_true_along"), ("S3b", "S0_true_along"), ("S4", "S0_true_along"), ("S5_center", "S0_true_along"), ("S5", "S5_center"),
         ("S2_50", "S0_gate"), ("P50_gate", "S0_gate"), ("S3b", "S0_gate"), ("S3b_gate", "S0_gate"), ("S3a", "S0_gate"), ("S4", "S0_gate"), ("S5_center", "S0_gate"), ("S5", "S0_gate"),
         ("G100_gate", "S0_gate"), ("S0_hw2", "S0_gate"), ("S3b", "S3b_gate"), ("S3b", "P50_gate"), ("S4", "G100_gate"), ("G100_gate", "S0")]
    out["pairs"] = pairs(S, R, P, lims=LIMS)
    h = np.arange(S.n) % 2 == 0; cv = {}
    for c in MAIN:                                              # two-fold: choose on even / odd windows, evaluate on the other half
        from r5lib import GRID
        k = nd = nf = 0; pts = []; d = np.abs(R[c]["d0"]) > 3; bad = ~((R[c]["pur"] >= 0.5) & (R[c]["maj"] >= 0))
        for A in (h, ~h):
            best = None
            for p in GRID:
                s = S.sel(R[c], p) & d; sa = s & A[R[c]["win"]]
                df = (sa & bad).sum() / max(sa.sum(), 1); e = (S.found(R[c], p) & A[S.win]).sum()
                if df <= 0.05 and (best is None or e > best[1]):
                    best = (p, e)
            p = best[0]; pts.append(pstr(p)); k += int((S.found(R[c], p) & ~A[S.win]).sum())
            sb = S.sel(R[c], p) & d & ~A[R[c]["win"]]; nd += int(sb.sum()); nf += int((sb & bad).sum())
        cv[c] = {"in_sample": S.frontier(R[c])[1], "out_of_sample": k / int(S.full.sum()), "points": pts, "dfake_out": nf / nd}
    out["cross_validation"] = cv
    G = groups(S); out["regions"] = {}
    RP = [("S0_gate", "S0"), ("S3b", "S0"), ("S4", "S0"), ("S5_center", "S0"), ("S3b", "S0_gate"), ("S4", "S0_gate"), ("S5_center", "S0_gate"), ("S0_true_along", "S0"),
          ("S0_gate", "S0_true_along"), ("S3b", "S0_true_along"), ("S4", "S0_true_along"), ("S5", "S0_true_along"), ("S4", "G100_gate")]
    for g, m in G.items():
        out["regions"][g] = {"n": int((m & S.full).sum()), "pairs": pairs(S, R, RP, m),
                             "eff": {c: {"all": S.eff(R[c], None, m), "WP2": S.eff(R[c], WP["WP2"], m), "frontier5": S.eff(R[c], S.frontier(R[c])[0], m)} for c in MAIN}}
    t = S.T; out["species"] = {k: int((S.full & (np.abs(t["pdg"]) == v)).sum()) for k, v in (("pi", 211), ("K", 321), ("p", 2212))} if "pdg" in t else None
    return out


def slow():
    S = Sample("slow"); R = {c: load("slow", c) for c in SLOW}; names = list(SLOW)
    W = EXP / "b4_gate_edge/windows"
    if all((W / f"g{g:03d}/{c}.npz").exists() for g in range(100) for c in B4):
        for c in B4:
            R[c] = load("slow", c, base=W); names.append(c)
    out = {"n_checked_against_metrics": check(S, R, "slow", SLOW), "n": int(S.full.sum()), "controls": basics(S, R, names), "has_B4": names != SLOW}
    P = [("S0_gate", "S0"), ("S3b", "S0"), ("S4", "S0"), ("S5_center", "S0"), ("S5_center", "S0_gate"), ("G100_gate", "S0"), ("G100_gate", "S0_gate"), ("P50_gate", "S0_gate"), ("S3b", "S0_gate"), ("S4", "S0_gate"), ("S4", "G100_gate"), ("S5", "S5_center"), ("S5", "S0_gate")]
    if names != SLOW:
        P += [(c, "G100_gate") for c in B4] + [("S4", c) for c in B4] + [(c, "S0_gate") for c in B4] + [(c, "S0") for c in B4]
    d = S.T["delay_first_hit_ns"]
    assert np.isfinite(d[S.full]).all()
    B = {"all": np.ones(len(d), bool), "< 1 ns": d < 1, "1-2 ns": (d >= 1) & (d < 2), ">= 1 ns": d >= 1, ">= 2 ns": d >= 2,
         "< 0.25 ns": d < 0.25, "0.25-0.5 ns": (d >= 0.25) & (d < 0.5), "0.5-1 ns": (d >= 0.5) & (d < 1)}
    out["pairs"] = pairs(S, R, P, lims=(0.05,)); out["bins"] = {}
    for b, m in B.items():
        x = m & S.full; n = int(x.sum())
        o = {"n": n, "windows": int((S.pw(x) > 0).sum()), "per_window": sorted(np.bincount(S.win[x])[np.bincount(S.win[x]) > 0].tolist(), reverse=True)[:12], "eff": {}, "pairs": {}}
        for c in names:
            o["eff"][c] = {}
            for w, p in (("all", None), ("WP2", WP["WP2"]), ("frontier5", S.frontier(R[c])[0])):
                k = int((S.found(R[c], p) & m).sum())
                o["eff"][c][w] = {"k": k, "eff": k / n, "boot": S.eff(R[c], p, m)[1:], "cp": cp(k, n)}
        for a, c in P:
            o["pairs"][f"{a} - {c}"] = {"all": S.diff(R[a], None, R[c], None, m), "WP2": S.diff(R[a], WP["WP2"], R[c], WP["WP2"], m),
                                         "frontier5": S.diff(R[a], S.frontier(R[a])[0], R[c], S.frontier(R[c])[0], m)}
        out["bins"][b] = o
    return out


def ttbar():
    import pyarrow.parquet as pq
    Bd = ROOT / "data/phase1/ttbar_pu200_n100"
    tab = lambda d, cols: pq.ParquetFile(sorted(glob.glob(str(Bd / d / "*.parquet")))[0]).read_row_group(0, columns=cols)
    H = tab("tracker_hits", ["event_id", "particle_id", "volume_id", "layer_id", "time"])
    Pq = tab("particles", ["event_id", "particle_id", "charge", "px", "py", "pz", "vx", "vy", "primary"])
    L = lambda t, n, i: t.column(n).chunk(0)[i].values.to_numpy(zero_copy_only=False)
    CT = ["S0", "S0_gate", "P50_gate", "S3b", "S4", "S5"]
    ev = H.column("event_id").to_numpy(); acc = {}; late = [0, 0]
    for j in range(50, 100):
        i = int(np.where(ev == j)[0][0]); d = PROD / f"ttbar/j{j:03d}"; tr = dict(np.load(d / "truth.npz")); assert int(tr["event_id"]) == j
        hp = L(H, "particle_id", i).astype(np.int64); lay = L(H, "volume_id", i).astype(np.int64) * 100000 + L(H, "layer_id", i).astype(np.int64)
        tm = L(H, "time", i); late[0] += int((tm >= 25).sum()); late[1] += len(tm)
        pid = L(Pq, "particle_id", i).astype(np.int64); ch = L(Pq, "charge", i); px, py, pz, vx, vy = (L(Pq, k, i).astype(float) for k in ("px", "py", "pz", "vx", "vy"))
        ppt = np.hypot(px, py); eta = np.arcsinh(pz / np.maximum(ppt, 1e-12)); prim = L(Pq, "primary", i).astype(bool); ok = hp > 0
        u, nl_ = np.unique(np.unique(np.stack([hp[ok], lay[ok]], 1), axis=0)[:, 0], return_counts=True)
        q = np.clip(np.searchsorted(u, pid), 0, len(u) - 1); nl = np.where(u[q] == pid, nl_[q], 0); base = (ch != 0) & (ppt > 1)
        dens = {"i": tr["keys"][tr["n_layers"] >= 5], "ii": pid[base & (np.abs(eta) < 3) & prim & (nl >= 7)], "iii": pid[base & (np.abs(eta) < 2.5) & (np.hypot(vx, vy) < 1) & (nl >= 9)]}
        g = tr["acts_pur"] >= 0.5; cut = (tr["acts_pt"] > 1) & (np.abs(tr["acts_d0"]) < 3)
        sets = {"ACTS CKF|sel": tr["acts_maj"][g & cut], "ACTS CKF|all": tr["acts_maj"][g]}
        for c in CT:
            z = np.load(d / f"{c}.npz"); f = z["full-prompt/fit"]; maj = z["full-prompt/maj"]
            w = np.isfinite(f[:, 0]) & (z["full-prompt/nh"] >= 7) & (z["full-prompt/chi2ndf"] < 10) & (z["full-prompt/pur"] >= 0.5) & (maj >= 0)
            sets[f"{c}|all"] = maj[w]; sets[f"{c}|sel"] = maj[w & (f[:, 0] > 1) & (np.abs(f[:, 1]) < 3)]
        for k, v in dens.items():
            for s, w in sets.items():
                a = acc.setdefault(f"{k}|{s}", []); a.append((int(np.isin(v, w).sum()), len(v)))
    rng = np.random.default_rng([20261218, 0xB007]); C = np.stack([np.bincount(r, minlength=50) for r in rng.integers(0, 50, size=(1000, 50))]).astype(float)
    out = {"late_hits_fraction": late[0] / late[1], "table": {}, "minus_acts_pp": {}, "definitions": {
        "i": "project denominator: charged, pT > 1 GeV, |d0| < 3 mm, >= 5 layers", "ii": "charged primary, pT > 1 GeV, |eta| < 3, >= 7 layers",
        "iii": "charged, pT > 1 GeV, production radius < 1 mm, |eta| < 2.5, >= 9 layers"}}
    for k, v in acc.items():
        a = np.array(v, float); b = (C @ a[:, 0]) / (C @ a[:, 1])
        out["table"][k] = {"found": int(a[:, 0].sum()), "n": int(a[:, 1].sum()), "eff": [a[:, 0].sum() / a[:, 1].sum(), *np.percentile(b, [2.5, 97.5])]}
        den, s = k.split("|", 1); name, sel = s.split("|")
        if name != "ACTS CKF":
            z = np.array(acc[f"{den}|ACTS CKF|{sel}"], float); b = (C @ (a[:, 0] - z[:, 0])) / (C @ a[:, 1])
            out["minus_acts_pp"][k] = [100 * x for x in ((a[:, 0] - z[:, 0]).sum() / a[:, 1].sum(), *np.percentile(b, [2.5, 97.5]))]
    T = BODY["ttbar"]
    for c in CT:
        assert abs(out["table"][f"i|{c}|sel"]["eff"][0] - T["controls"][c]["WP1_pt_d0"]["pur50"]["eff"][0]) < 1e-12
        assert abs(out["table"][f"i|{c}|all"]["eff"][0] - T["controls"][c]["WP1"]["pur50"]["eff"][0]) < 1e-12
    out["fake"] = {"ACTS CKF|sel": T["acts_ckf"]["pt_gt1_absd0_lt3"]["pur50"]["fake"], **{f"{c}|{s}": T["controls"][c][k]["pur50"]["fake"] for c in CT for s, k in (("all", "WP1"), ("sel", "WP1_pt_d0"))}}
    return out


if __name__ == "__main__":
    POL.mkdir(parents=True, exist_ok=True)
    for s in sys.argv[1:] or ("test", "slow", "ttbar"):
        o = globals()[s]()
        (POL / f"r5_numbers_{s}.json").write_text(json.dumps(o, indent=1, default=float))
        print(s, "written;", o.get("n_checked_against_metrics", "-"), "values asserted equal to phase2_metrics_body.json", flush=True)
