"""POST-FREEZE EXPLORATORY (list B4): summary of the gate-edge scan -> outputs/phase2_exploratory/b4_gate_edge/b4_summary.{json,md}.
All numbers come from outputs/phase2_r5_polish/r5_numbers_slow.json (r5_numbers.py slow).
Usage: python -I scripts/phase2_exploratory/b4_summary.py"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs/phase2_exploratory/b4_gate_edge"
S = json.loads((ROOT / "outputs/phase2_r5_polish/r5_numbers_slow.json").read_text()); assert S["has_B4"]
G = {"G100_gate": "+2.3 (frozen)", "G100_gate_up3ns": "+3.3", "G100_gate_up5ns": "+5.3"}
REF = {"S0": "no gate", "S0_gate": "1 ns gate", "S4": "pair time cut"}
BINS = ("< 1 ns", "1-2 ns", ">= 1 ns", ">= 2 ns")
t0 = S["controls"]["G100_gate"]["triplets"]
row = lambda c: {"triplets_per_window": S["controls"][c]["triplets"], "triplets_over_frozen_gate": S["controls"][c]["triplets"] / t0, "kept_per_window": S["controls"][c]["kept"],
                 "displaced_fake": {w: S["controls"][c]["points"][w]["dfake"] for w in ("all", "WP1", "WP2")}, "eff": {w: S["controls"][c]["points"][w]["eff"] for w in ("all", "WP1", "WP2")},
                 "frontier5": S["controls"][c]["limits"]["0.05"], "bins": {b: S["bins"][b]["eff"][c] for b in BINS}}
out = {"n": S["n"], "bin_sizes": {b: {"n": S["bins"][b]["n"], "windows": S["bins"][b]["windows"]} for b in BINS}, "controls": {c: row(c) for c in (*G, *REF)},
       "pairs": {k: {b: S["bins"][b]["pairs"][k] for b in ("all", *BINS)} for k in S["bins"]["all"]["pairs"] if "_up" in k}}
(D / "b4_summary.json").write_text(json.dumps(out, indent=1))
f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
pp = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
L = ["# B4: upper edge of the per-hit arrival-time gate (post-freeze exploratory)", "",
     f"100 slow-LLP windows, {S['n']} denominator particles, full-LRT; 100 ps gate with 3 sigma margins, only the upper edge changes.  Bins: arrival delay of the first hit relative to the nominal bunch crossing.  "
     "Intervals: event bootstrap (95 %).", "", "| upper edge (ns) | triplets / window | relative | " + " | ".join(f"{b} ({out['bin_sizes'][b]['n']})" for b in BINS) + " | all particles | displaced fake WP1 | WP2 |",
     "| :-- | --: | --: |" + " :-- |" * 5 + " --: | --: |"]
for c in (*G, *REF):
    q = out["controls"][c]
    L.append(f"| {G.get(c) or REF[c]} | {q['triplets_per_window'] / 1e6:.1f} M | {q['triplets_over_frozen_gate']:.2f} | " + " | ".join(f"{q['bins'][b]['all']['k']}: {f([q['bins'][b]['all']['eff'], *q['bins'][b]['all']['boot']])}" for b in BINS)
             + f" | {f(q['eff']['all'])} | {q['displaced_fake']['WP1'][0]:.3f} | {q['displaced_fake']['WP2'][0]:.4f} |")
L += ["", "Paired differences (pp, all candidates)", "", "| comparison | all | " + " | ".join(BINS) + " |", "| :-- |" + " :-- |" * 5]
L += [f"| {k} | " + " | ".join(pp(v[b]["all"]) for b in ("all", *BINS)) + " |" for k, v in out["pairs"].items()]
L += ["", "The 27 particles at >= 2 ns come from 6 events: qualitative only.  A bootstrap interval [0, 0] for 0 found particles is not an uncertainty; the Clopper-Pearson upper limit is 0.128."]
(D / "b4_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
