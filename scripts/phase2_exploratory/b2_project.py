"""Projected single-thread wall time of the whole of B2 from the speed test (S0, g400).  Exit code 0 if it is below 6 h.
The stage times of the published 16-thread table are scaled by the ratios measured on this one window."""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
x = json.loads((R / "outputs/phase2_exploratory/b2_cpu_seconds/t1/g400_S0.json").read_text())["stages"]
P = {c: v["s_per_window_mean"] for c, v in json.loads((R / "outputs/phase2/phase2_timing.json").read_text())["controls"].items()}
ke, kc = x["emit"]["wall"] / P["S0"]["emit"], (x["chain"]["wall"] + x["finish"]["wall"]) / P["S0"]["chain+ambiguity"]
h = {c: 10 * (ke * P[c]["emit"] + kc * P[c]["chain+ambiguity"]) / 3600 for c in ("S0", "S0_gate", "S2_50", "P50_gate", "S3b", "S4", "S5")}
t = sum(h.values())
print(f"PROJECTION emit x{ke:.1f} chain x{kc:.2f} -> " + ", ".join(f"{c} {v:.2f}" for c, v in h.items()) + f" h; total {t:.2f} h")
sys.exit(0 if t <= 6 else 4)
