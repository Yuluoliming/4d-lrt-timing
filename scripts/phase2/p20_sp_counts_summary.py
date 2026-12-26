"""P2.0 step 4 summary: per-window counts with endcap space points (data/phase2/p20_sp_counts) vs the Phase 1
production counts of the same windows (data/phase1/events, strip centres).  Edge pairs split into: the endcap
long-strip pairs (B or C an LN / LP layer: 35 in the Phase 1 map), the inner-4 STOP #3 pairs, and the others.
Output: outputs/phase2/calibration/sp_counts_summary.json
Usage: python -I scripts/phase2/p20_sp_counts_summary.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d.layers import LAYER_NAMES  # noqa: E402
from offset4d.p1event import LAYOUT_A, LAYOUT_B, MapCal  # noqa: E402
from offset4d.scenarios_p1 import Layout  # noqa: E402

MC1 = MapCal(ROOT / "outputs/phase1/calibration/map_cal.npz")
MC2 = MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
LA2 = Layout(["S0", "S2_50", "S3b", "S4", "S5_center"]); LB2 = Layout(["S5"])
EC = {i for i, n in enumerate(LAYER_NAMES) if n.startswith(("LN", "LP"))}
INNER4 = {("P4", "S1"), ("S1", "S2"), ("S2", "S3"), ("S3", "S4")}


def groups(mc):
    g = {"all": [], "ec_ls": [], "other": [], "inner4": []}
    for i, (b, c) in enumerate(mc.pairs):
        g["all"].append(i)
        g["ec_ls" if (b in EC or c in EC) else "other"].append(i)
        if (LAYER_NAMES[b], LAYER_NAMES[c]) in INNER4:
            g["inner4"].append(i)
    return g


G1, G2 = groups(MC1), groups(MC2)
names = sorted(p.stem for p in (ROOT / "data/phase2/p20_sp_counts").glob("*.npz"))
out = {"windows": names, "n_pairs": {"phase1": {k: len(v) for k, v in G1.items()}, "sp": {k: len(v) for k, v in G2.items()}},
       "per_window_mean": {}}
acc = {}
for nm in names:
    sp = np.load(ROOT / f"data/phase2/p20_sp_counts/{nm}.npz")
    p1 = np.load(ROOT / f"data/phase1/events/{nm}.npz")
    for sc in ("S0", "S2_50", "S3b", "S4", "S5_center", "S5"):
        for pipe in ("full", "residual"):
            for accn in ("prompt", "LRT"):
                if sc == "S5":
                    b1, c1 = LAYOUT_B.bit(sc, pipe, accn), p1["countsB"]; b2, c2 = LB2.bit(sc, pipe, accn), sp["countsB"]
                else:
                    b1, c1 = LAYOUT_A.bit(sc, pipe, accn), p1["countsA"]; b2, c2 = LA2.bit(sc, pipe, accn), sp["countsA"]
                for cat, ci in (("triplets", 2), ("edges", 3), ("edges_primary", 4)):
                    for g in ("all", "ec_ls", "other", "inner4"):
                        for tag, c, G, b in (("phase1", c1, G1, b1), ("sp", c2, G2, b2)):
                            key = (tag, sc, pipe, accn, cat, g)
                            acc.setdefault(key, []).append(float(c[G[g], ci, b].sum()))
mean = {k: float(np.mean(v)) for k, v in acc.items()}
rows = []
for k, v in sorted(mean.items()):
    out["per_window_mean"]["|".join(k)] = v
# headline table: full pipeline, LRT, triplets and edges
print(f"{'':10s} {'':8s} {'phase1 trip':>12s} {'SP trip':>12s} {'ratio':>6s}   {'phase1 edge':>12s} {'SP edge':>12s} {'ratio':>6s}")
for pipe in ("full", "residual"):
    for g in ("all", "ec_ls", "other", "inner4"):
        for sc in ("S0", "S3b", "S4", "S5"):
            a1 = mean[("phase1", sc, pipe, "LRT", "triplets", g)]; a2 = mean[("sp", sc, pipe, "LRT", "triplets", g)]
            e1 = mean[("phase1", sc, pipe, "LRT", "edges", g)]; e2 = mean[("sp", sc, pipe, "LRT", "edges", g)]
            print(f"{pipe[:4]}-{g:6s} {sc:8s} {a1/1e6:11.2f}M {a2/1e6:11.2f}M {a2/max(a1,1):6.3f}   {e1/1e6:11.3f}M {e2/1e6:11.3f}M {e2/max(e1,1):6.3f}")
# S0/X ratios (edges, primary for inner4), full LRT
rat = {}
for tag in ("phase1", "sp"):
    for g, cat in (("inner4", "edges_primary"), ("all", "edges"), ("all", "triplets"), ("ec_ls", "triplets"), ("other", "edges")):
        for sc in ("S2_50", "S3b", "S4", "S5_center", "S5"):
            r = mean[(tag, "S0", "full", "LRT", cat, g)] / mean[(tag, sc, "full", "LRT", cat, g)]
            rat[f"{tag}|{g}|{cat}|S0/{sc}"] = r
out["ratios_full_LRT"] = rat
for k, v in rat.items():
    print(f"  {k:40s} {v:7.3f}")
(ROOT / "outputs/phase2/calibration/sp_counts_summary.json").write_text(json.dumps(out, indent=1))
