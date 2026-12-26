"""POST-FREEZE EXPLORATORY (list B2): timing windows squeezed by memory.  Rule, fixed on 2026-12-21 before the first rerun:
system time > 10 % of the CPU time of the window (undisturbed windows: 1-6 %).  Prints one line "THREADS WINDOW CONTROL RUN" for
every flagged window that has a rerun left (2 for the single-thread runs, 1 for the 16-thread runs); RUN is the number of
the run to be archived.
Usage: python -I scripts/phase2_exploratory/b2_rerun_flags.py
"""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "outputs/phase2_exploratory/b2_cpu_seconds"
LIMIT, RERUNS = 0.10, {1: 2, 16: 1}
for t in (1, 16):
    for f in sorted((D / f"t{t}").glob("g4*.json")):
        x = json.loads(f.read_text())
        done = len(list((D / f"squeezed/t{t}").glob(f"{f.stem}_run*.json")))
        if x["total"]["sys"] / x["cpu_s"] > LIMIT and done < RERUNS[t]:
            print(t, x["g"], x["control"], done + 1)
