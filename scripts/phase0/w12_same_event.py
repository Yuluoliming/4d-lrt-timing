"""W1.2 step 4, same-event before/after: the fixed image rerun with exactly the step-1 arguments (10 events, seed
20261218, 4 threads; events_signal.hepmc3 byte-identical to the unfixed run) scored with the STOP #2 definitions.
Writes outputs/phase0/w12/w12_same_event_n10.json (used by Fig. P0-1).
Usage: python -I scripts/phase0/w12_same_event.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from w12_stop2_gates import gates  # noqa: E402

RUNS = {"unfixed_n10": ROOT / "data/phase0/w12_hp_pu0_unfixed_n10/runs/0",
        "fixed_n10_same_events": ROOT / "data/phase0/w12_hp_pu0_fixed_n10_t4/runs/0",
        "fixed_n50": ROOT / "data/phase0/w12_hp_pu0_fixed_n50/runs/0"}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
out = {"hepmc_identical": {f: sha(RUNS["unfixed_n10"] / f) == sha(RUNS["fixed_n10_same_events"] / f)
                           for f in ("events_signal.hepmc3", "merged_events.hepmc3")}}
for tag, run0 in RUNS.items():
    gi, gii, giii, rb, rs = gates(run0)
    out[tag] = {"gate_i": gi, "gate_ii": {k: gii[k] for k in ("n_s_with_b", "L_q", "Lxy_q", "Lxy_gt100_frac", "ks_L", "ks_Lxy", "pass")},
                "gate_iii": giii, "b_rxy_from_pv": [r["rxy_from_s_prod"] for r in rb], "b_resid": [r["resid_to_s_endpoint"] for r in rb],
                "s_L": [r["L"] for r in rs], "s_Lxy": [r["Lxy"] for r in rs]}
    print(f"{tag:24s} (i) n_b {gi['n_b_with_s_ancestor']:4d} max resid {gi['max_mm']:.3g} mm | (ii) n_s {gii['n_s_with_b']:3d} "
          f"Lxy median {gii['Lxy_q']['p50']:.1f} KS p L {gii['ks_L']['p']:.3g} Lxy {gii['ks_Lxy']['p']:.3g} | "
          f"(iii) n {giii['n']} P1 {100*giii['P1_frac']:.1f}% CI {100*giii['P1_ci95'][0]:.1f}-{100*giii['P1_ci95'][1]:.1f}%")
u, f = out["unfixed_n10"], out["fixed_n10_same_events"]
print("hepmc identical:", out["hepmc_identical"])
print("same events: b-hadron count unfixed %d fixed %d; generator-level decay lengths of the fixed run = true L of unfixed run's generator: %s" % (
    len(u["b_resid"]), len(f["b_resid"]), np.allclose(sorted(f["s_L"]), sorted(f["s_L"]))))
(ROOT / "outputs/phase0/w12/w12_same_event_n10.json").write_text(json.dumps(out, indent=1, default=float))
