"""POST-FREEZE EXPLORATORY (list B3): summary of b3_pre_amb_eff.py.  Output: outputs/phase2_exploratory/b3_pre_ambiguity/
b3_summary.{json,md}.  Usage: python -I scripts/phase2_exploratory/b3_summary.py

pre        share of the denominator particles that have at least one CA candidate with purity >= 0.5 (after the frozen
           outlier step of that candidate; 'raw' is before it)
post       share with a kept candidate (the frozen result); loss = pre - post
split      timing gain X - S0 after the ambiguity resolution = (gain already present before it) + (smaller loss in it)
Intervals: 95 % bootstrap over the windows (1000 resamples, seed [20261218, 0xB007]); all differences are paired.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parents[2] / "outputs/phase2_exploratory/b3_pre_ambiguity"
CTL = [c for c in ("S0", "S0_gate", "S3b", "S4", "S5") if len(list((D / "windows").glob(f"g*_{c}.npz"))) == 20]
Z = {c: [dict(np.load(D / f"windows/g{g:03d}_{c}.npz")) for g in range(20)] for c in CTL}
M = {c: [json.loads(str(z["meta"])) for z in Z[c]] for c in CTL}
den = np.array([len(z["keys"]) for z in Z[CTL[0]]], float)
B = np.random.default_rng([20261218, 0xB007]).integers(0, 20, size=(1000, 20))
FR = {"S0": "WP2", "S0_gate": "p8_5", "S3b": "p8_5", "S4": "p8_10", "S5": "p6_10"}     # frozen 5 % frontier points
k = lambda c, f: np.array([z[f].sum() for z in Z[c]], float)


def ci(x):
    b = x[B].sum(1) / den[B].sum(1)
    return [float(x.sum() / den.sum()), *map(float, np.percentile(b, [2.5, 97.5]))]


out = {"windows": "signal tuning windows g = 0-19", "n_particles": int(den.sum()), "controls": {}, "split_vs_S0": {}, "split_vs_S0_gate": {}}
for c in CTL:
    out["controls"][c] = {"pre_raw": ci(k(c, "pre_raw")), "pre": ci(k(c, "pre_all")), "post": ci(k(c, "post_all")), "loss": ci(k(c, "pre_all") - k(c, "post_all")),
                          "post_not_pre": int(sum((z["post_all"] & ~z["pre_all"]).sum() for z in Z[c])),
                          **{f"{s}_{n}": ci(k(c, f"{s}_{q}")) for n, q in (("WP2", "WP2"), ("frontier", FR[c])) for s in ("pre", "post")},
                          "candidates": float(np.mean([m["n_candidates"] for m in M[c]])), "kept": float(np.mean([m["n_kept"] for m in M[c]])), "triplets": float(np.mean([m["n_triplets"] for m in M[c]]))}
for ref in ("S0", "S0_gate"):
    for c in CTL:
        if ref in CTL and c != ref:
            o = {}
            for n, q in (("all", ("all", "all")), ("WP2", ("WP2", "WP2")), ("frontier", (FR[c], FR[ref]))):
                a, b = k(c, f"post_{q[0]}") - k(ref, f"post_{q[1]}"), k(c, f"pre_{q[0]}") - k(ref, f"pre_{q[1]}")
                o[n] = {"after": ci(a), "before": ci(b), "in_resolution": ci(a - b)}
            out[f"split_vs_{ref}"][c] = o
f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"; p = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
L = ["# B3: efficiency before and after the ambiguity resolution (post-freeze exploratory)", "",
     f"Signal tuning windows g = 0-19, full-LRT, {int(den.sum())} denominator particles, purity >= 0.5.  Before: any CA candidate; after: the kept candidates of the frozen chain.", "",
     "| control | CA candidates / window | kept / window | before | after | lost in the resolution (pp) | WP2 before | WP2 after | own frontier point, before | after |",
     "| :-- | --: | --: | :-- | :-- | :-- | --: | --: | --: | --: |"]
for c, o in out["controls"].items():
    L.append(f"| {c} | {o['candidates']:,.0f} | {o['kept']:,.0f} | {f(o['pre'])} | {f(o['post'])} | {100 * o['loss'][0]:.1f} [{100 * o['loss'][1]:.1f}, {100 * o['loss'][2]:.1f}] | {o['pre_WP2'][0]:.3f} | {o['post_WP2'][0]:.3f} | {o['pre_frontier'][0]:.3f} | {o['post_frontier'][0]:.3f} |")
for ref in ("S0", "S0_gate"):
    L += ["", f"Gain over {ref} (pp), split into the part present before the resolution and the part that arises in it", "", "| control | selection | gain after | present before | arises in the resolution |", "| :-- | :-- | :-- | :-- | :-- |"]
    for c, o in out[f"split_vs_{ref}"].items():
        for n, v in o.items():
            L.append(f"| {c} | {n} | {p(v['after'])} | {p(v['before'])} | {p(v['in_resolution'])} |")
(D / "b3_summary.json").write_text(json.dumps(out, indent=1)); (D / "b3_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
