"""POST-FREEZE EXPLORATORY (list B1), step 4: the region splice of the round-5 review (b28_dfake_region.py) redone with the
refitted chi2.  A construct, not a run: candidates (by fitted |eta|) and particles (by true |eta|) of one region are taken
from S0_true_along and the rest from S0, and the frontier is searched again.  a_ms = 0 on the prereg grid must give the
review's numbers (0.421, 0.403, 0.443, 0.523); the refits are read on the fine grid.
Output: outputs/phase2_exploratory/b1_refit_ms/b1_splice.json      Usage: python -I b1_splice.py
"""
import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from r5lib import CACHE, EXP, FINE, GRID, Sample, load, np

S = Sample("test"); n = int(S.full.sum()); part_in = np.abs(S.T["eta"]) < 1
cal = json.loads((EXP / "b1_refit_ms/calibration.json").read_text())["a_ms"]
out = {}
for a in (0.0, 0.2, cal):
    T = {}
    for c in ("S0", "S0_true_along"):
        r = load("test", c); q = np.load(CACHE / f"b1_{c}.npz"); idx = S.index(r)
        with np.errstate(invalid="ignore"):
            cin = np.abs(np.arcsinh(r["cot"].astype(float))) < 1
        chi, d = q[f"chi2|{a}"], np.abs(q[f"d0|{a}"]) > 3
        ok = np.isfinite(r["pt"]); good = (r["pur"] >= 0.5) & (r["maj"] >= 0)
        for h in (5, 6, 7, 8):
            s = ok & (r["nh"] >= h); m = s & good & (idx >= 0)
            best = np.full(len(S.win), np.inf); np.minimum.at(best, idx[m], chi[m])
            for reg, cm, pm in (("in", cin, part_in), ("out", ~cin, ~part_in)):
                T[c, h, reg] = (np.sort(best[S.full & pm]), np.sort(chi[s & d & cm]), np.sort(chi[s & d & cm & ~good]))
    for grid, pts in (("prereg", GRID), ("fine", [(h, float(c)) for h in (5, 6, 7, 8) for c in FINE])):
        for lab, i, o in (("S0", "S0", "S0"), ("true position at |eta| < 1 only", "S0_true_along", "S0"), ("true position at |eta| >= 1 only", "S0", "S0_true_along"), ("S0_true_along", "S0_true_along", "S0_true_along")):
            for lim in (0.05, 0.06, 0.10):
                best = None
                for h, c in pts:
                    x = [T[i, h, "in"], T[o, h, "out"]]
                    e, nd, nb = (sum(np.searchsorted(v[k], c, "left") for v in x) for k in range(3))
                    if nd and nb / nd <= lim and (best is None or e / n > best[0]):
                        best = (e / n, h, c if np.isfinite(c) else "inf", nb / nd)
                out[f"a_ms={a}|{grid}|{lim}|{lab}"] = best
        print(f"a_ms {a:5.3f} {grid:6s} 5%: " + "   ".join(f"{k.split('|', 3)[3]}: {'none' if v is None else f'{v[0]:.3f} ({v[1]}, {v[2]})'}" for k, v in out.items() if k.startswith(f"a_ms={a}|{grid}|0.05|")))
(EXP / "b1_refit_ms/b1_splice.json").write_text(json.dumps(out, indent=1, default=float))
