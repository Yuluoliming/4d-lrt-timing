"""Run the frozen production chain with the post-freeze gate-plus-pairs control."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/phase2_exploratory/plan_b"
os.environ["Q4D_ROOT"] = str(ROOT)
os.environ["P23_OUT"] = str(OUT / "production")
tmpdir = ROOT / ".cache/tmp"
tmpdir.mkdir(parents=True, exist_ok=True)
for variable in ("TEMP", "TMP", "TMPDIR"):
    os.environ[variable] = str(tmpdir)
os.environ.setdefault("OFFSET4D_THREADS", "16")
os.environ["NUMBA_NUM_THREADS"] = os.environ["OFFSET4D_THREADS"]
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "scripts/phase2"), str(ROOT / "src")]

import p23_produce as P
from offset4d.controls import C

COMBINED = "G100_gate_pairs"
CONTROL = C(COMBINED, "S4", gate=(-1.0, 2.0))
assert COMBINED not in P.R._BY_NAME
P.R._BY_NAME[COMBINED] = CONTROL  # register for this process only


def main():
    sample, first, last = sys.argv[1:]
    pipes = {"test": "full,residual", "slow": "full"}[sample]
    sys.argv[1:] = [sample, first, last, COMBINED, pipes]
    P.main()


if __name__ == "__main__":
    main()
