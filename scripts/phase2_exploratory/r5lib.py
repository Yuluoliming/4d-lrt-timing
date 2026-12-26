"""Shared helpers of the round-5 follow-up (post-freeze): candidate cache of the production files, selections, frontier,
paired window bootstrap.  Reads data/phase2/production only; the cache goes to E:/Q4D-LRT/.cache/r5 (rebuildable).

Definitions are those of scripts/phase2/p24_analysis.py and the prereg: efficiency = share of denominator particles
(>= 5 layers) with a kept candidate of purity >= 0.5; displaced fake rate = share of candidates with fitted |d0| > 3 mm
that have purity < 0.5; frontier = best efficiency over the 24 grid points (min hits {5,6,7,8} x chi2/ndf max
{2,5,10,30,100,inf}) with displaced fake rate <= limit; bootstrap = 1000 window resamples, seed [20261218, 0xB007].
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT / "data/phase2/production"
CACHE = ROOT / ".cache/r5"
EXP = ROOT / "outputs/phase2_exploratory"
POL = ROOT / "outputs/phase2_r5_polish"
GRID = [(h, c) for h in (5, 6, 7, 8) for c in (2.0, 5.0, 10.0, 30.0, 100.0, np.inf)]
WP = {"all": None, "WP1": (7, 10.0), "WP2": (7, 2.0)}
N_BOOT = 1000
FINE = np.round(np.geomspace(0.02, 100.0, 120), 4)


def _read(args):
    f, k = args
    z = np.load(f)
    m = json.loads(str(z["meta"]))
    fit = z[f"{k}/fit"]
    return (z[f"{k}/nh"].astype(np.int16), fit[:, 0], fit[:, 1], fit[:, 4], z[f"{k}/chi2ndf"], z[f"{k}/maj"],
            z[f"{k}/pur"], json.dumps({"meta": {q: m[q] for q in ("n_triplets_any", "keep_frac", "host")}, **m["runs"][k]}))


def load(set_name, control, base=PROD, run=None):
    """Candidates of one control over all windows of a set: dict of flat arrays + 'win' + per-window 'info'."""
    run = run or ("full-prompt" if set_name == "ttbar" else "full-LRT")
    tag = "prod" if base == PROD else Path(base).name
    f = CACHE / f"{tag}_{set_name}_{control}_{run}.npz"
    if f.exists():
        z = np.load(f)
        d = {k: z[k] for k in z.files if k != "info"}
        d["info"] = [json.loads(s) for s in z["info"]]
        return d
    wins = sorted((Path(base) / set_name if base == PROD else Path(base)).glob("[gj]*"))
    with ProcessPoolExecutor(6) as ex:
        r = list(ex.map(_read, [(w / f"{control}.npz", run) for w in wins], chunksize=4))
    d = {n: np.concatenate([x[i] for x in r]) for i, n in enumerate(("nh", "pt", "d0", "cot", "chi2", "maj", "pur"))}
    d["win"] = np.repeat(np.arange(len(wins)), [len(x[0]) for x in r])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, info=np.array([x[7] for x in r]), **d)
    d["info"] = [json.loads(x[7]) for x in r]
    return d


def cp(k, n, a=0.05):
    from scipy.stats import beta
    return (0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k)))


class Sample:
    """Truth denominators of one signal set and all efficiency / fake / paired-difference arithmetic."""

    def __init__(self, set_name, wins=None):
        ws = sorted((PROD / set_name).glob("g*")) if wins is None else wins
        tr = [dict(np.load(w / "truth.npz")) for w in ws]
        self.names = [w.name for w in ws]
        self.n = len(ws)
        self.T = {f: np.concatenate([t[f] for t in tr]) for f in tr[0] if f != "event_id"}
        self.T["win"] = np.repeat(np.arange(self.n), [len(t["keys"]) for t in tr])
        self.full = self.T["n_layers"] >= 5
        self.win = self.T["win"]
        rng = np.random.default_rng([20261218, 0xB007])
        self.C = np.stack([np.bincount(r, minlength=self.n) for r in rng.integers(0, self.n, size=(N_BOOT, self.n))]).astype(float)
        self._o = np.lexsort((self.T["keys"], self.win))
        assert np.array_equal(self._o, np.arange(len(self.win)))
        self._memo = {}

    def sel(self, r, pt):
        ok = np.isfinite(r["pt"])
        return ok if pt is None else ok & (r["nh"] >= pt[0]) & (r["chi2"] < pt[1])

    def found(self, r, pt, thr=0.5):
        """Found flag of every denominator particle."""
        k = (id(r), pt, thr)
        if k not in self._memo:
            g = self.sel(r, pt) & (r["pur"] >= thr) & (self.index(r) >= 0)
            out = np.zeros(len(self.win), bool)
            out[self.index(r)[g]] = True
            self._memo[k] = out & self.full
        return self._memo[k]

    def index(self, r):
        """Row in the truth table of every candidate's majority particle (-1: not a listed particle); stored in r."""
        if "pidx" not in r:
            x = np.full(len(r["maj"]), -1, np.int64)
            for w in range(self.n):
                a, b = np.searchsorted(self.win, [w, w + 1]); i, j = np.searchsorted(r["win"], [w, w + 1])
                k = self.T["keys"][a:b]
                if len(k):
                    q = np.clip(np.searchsorted(k, r["maj"][i:j]), 0, len(k) - 1)
                    x[i:j] = np.where(k[q] == r["maj"][i:j], a + q, -1)
            r["pidx"] = x
        return r["pidx"]

    def fine_frontier(self, r, lim=0.05):
        """Frontier on a fine post-hoc grid: min hits {5,6,7,8} x FINE chi2/ndf cuts.  Same return as frontier()."""
        k = (id(r), "fine")
        if k not in self._memo:
            idx = self.index(r); ok = np.isfinite(r["pt"]); d = np.abs(r["d0"]) > 3
            good = (r["pur"] >= 0.5) & (r["maj"] >= 0); g = {}
            for h in (5, 6, 7, 8):
                s = ok & (r["nh"] >= h)
                best = np.full(len(self.win), np.inf)
                m = s & good & (idx >= 0)
                np.minimum.at(best, idx[m], r["chi2"][m])
                best = np.sort(best[self.full]); cd = np.sort(r["chi2"][s & d]); cb = np.sort(r["chi2"][s & d & ~good])
                for c in FINE:
                    n = np.searchsorted(cd, c, "left"); b = np.searchsorted(cb, c, "left")
                    g[(h, float(c))] = (b / n if n else 0.0, np.searchsorted(best, c, "left") / self.full.sum())
            self._memo[k] = g
        out = None
        for p, (df, e) in self._memo[k].items():
            if df <= lim and (out is None or e > out[1]):
                out = (p, float(e), float(df))
        return out

    def pw(self, m):
        return np.bincount(self.win[m], minlength=self.n).astype(float)

    def ci(self, num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (self.C @ num) / (self.C @ den)
        return [float(num.sum() / den.sum()) if den.sum() else np.nan, float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]

    def eff(self, r, pt, m=None, thr=0.5):
        m = np.ones(len(self.win), bool) if m is None else m
        return self.ci(self.pw(self.found(r, pt, thr) & m), self.pw(self.full & m))

    def diff(self, r1, p1, r2, p2, m=None, thr=0.5):
        """Paired difference [value, lo, hi, only-1, only-2] (fractions)."""
        m = np.ones(len(self.win), bool) if m is None else m
        a = self.found(r1, p1, thr) & m; b = self.found(r2, p2, thr) & m
        return self.ci(self.pw(a) - self.pw(b), self.pw(self.full & m)) + [int((a & ~b).sum()), int((b & ~a).sum())]

    def fakes(self, r, pt, thr=0.5):
        """(fake rate, displaced fake rate, selected / window, displaced selected / window), with intervals on the rates."""
        s = self.sel(r, pt); d = np.abs(r["d0"]) > 3
        good = s & (r["pur"] >= thr) & (r["maj"] >= 0)
        B = lambda m: np.bincount(r["win"][m], minlength=self.n).astype(float)
        ns, ng, nd, ndg = B(s), B(good), B(s & d), B(good & d)
        return {"fake": self.ci(ns - ng, ns), "dfake": self.ci(nd - ndg, nd), "n_sel": float(ns.mean()), "n_dsel": float(nd.mean())}

    def frontier(self, r, lim=0.05):
        """(point, efficiency, displaced fake rate) of the frontier at one limit; None if no point qualifies."""
        best = None
        if (id(r), "grid") not in self._memo:
            d = np.abs(r["d0"]) > 3
            bad = ~((r["pur"] >= 0.5) & (r["maj"] >= 0))
            g = {}
            for p in GRID:
                s = self.sel(r, p) & d
                g[p] = (float((s & bad).sum() / s.sum()) if s.any() else 0.0, float(self.found(r, p).sum() / self.full.sum()))
            self._memo[(id(r), "grid")] = g
        for p, (df, e) in self._memo[(id(r), "grid")].items():
            if df <= lim and (best is None or e > best[1]):
                best = (p, e, df)
        return best


def pstr(p):
    return "all" if p is None else f"({p[0]}, {'inf' if np.isinf(p[1]) else format(p[1], 'g')})"
