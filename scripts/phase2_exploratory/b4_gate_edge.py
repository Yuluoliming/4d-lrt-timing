"""POST-FREEZE EXPLORATORY (Fable round 5, list B4): upper edge of the 100 ps per-hit arrival-time gate on the slow-LLP
windows.  Not part of the frozen prereg; frozen code is imported read-only and its sha256 is checked before running.

Two variants of the frozen control G100_gate (offset4d.p2run.EXTRA: S4 time model, no pair test, gate [-1, +2] ns with
3 sigma margins on both sides), differing only in the upper edge:
  G100_gate_up3ns   [-1, +3] ns +- 3 sigma  (true-time edge +3.3 ns)
  G100_gate_up5ns   [-1, +5] ns +- 3 sigma  (true-time edge +5.3 ns)
Same windows, pile-up and common random numbers (CRN keys 200000 + g) as the production, so every comparison is paired.
The entry also accepts G100_gate itself: 'check' runs it on a few windows to compare with the production files.
Per window one npz per control with the p23_produce layout (run full-LRT only, the run used in every table).
Output: $B4_OUT (default outputs/phase2_exploratory/b4_gate_edge/windows)/gNNN/<control>.npz
Usage: python -I scripts/phase2_exploratory/b4_gate_edge.py FIRST LAST CONTROL[,CONTROL...]      (OFFSET4D_THREADS)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/phase2"))
import p23_produce as P  # noqa: E402  (frozen production script: helpers only, main() is not called)
from offset4d.controls import C  # noqa: E402

import numpy as np  # noqa: E402

OUT = Path(os.environ.get("B4_OUT", str(ROOT / "outputs/phase2_exploratory/b4_gate_edge/windows")))
VARIANTS = {"G100_gate_up3ns": (-1.0, 3.0), "G100_gate_up5ns": (-1.0, 5.0)}
for name, gate in VARIANTS.items():
    P.R._BY_NAME[name] = C(name, "S4", pair=None, gate=gate, note=f"exploratory: G100_gate with gate {gate} ns")


def main():
    first, last, ctls = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(",")
    assert 0 <= first <= last <= 99 and set(ctls) <= set(VARIANTS) | {"G100_gate"}
    P.check_freeze("slow")
    geo = P.load_default(ROOT)
    mc = P.MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
    pu = {s: P.Store(P.D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    sig = P.R.SignalSample(P.D2 / "slow_llp_hp_pu0_n100/compact", 2, 0x5260)
    man = dict(np.load(P.D2 / "slow_llp_overlay_manifest.npz"))
    for g in range(first, last + 1):
        wdir = OUT / f"g{g:03d}"
        wdir.mkdir(parents=True, exist_ok=True)
        if all((wdir / f"{c}.npz").exists() for c in ctls):
            continue
        w = P.overlay_window(g, sig, pu, man, 100)
        P.run_controls(w, 200000 + g, ctls, [("full", "LRT")], wdir, geo, mc,
                       {"set": "slow", "g": g, "exploratory": "B4 gate edge"})


if __name__ == "__main__":
    main()
