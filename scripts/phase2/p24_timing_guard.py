"""Core-placement guard for the Windows timing reruns (rule fixed 2026-12-21, after attempt 1 of S0_hw2
had shown the jump -- the rule rejects it -- and before every rerun it accepted).

The chain stage is almost single-threaded.  On this host (i9-13980HX, 8 P + 16 E cores, Windows 10) it takes 1.5-1.7 times
longer when the thread runs on E cores (measured by pinning S0_hw2 g406-408: data/phase2/timing_diag).  None of the
clean original benchmark runs shows such a jump, so a rerun that contains one is not comparable with them.
Rule: chain time of every run (10 windows x full-LRT, residual-LRT) divided by a trend in the work done (log-log in the
number of triplets and graph links), fitted once on the 15 original controls that finished before 08:35:21 and are not
re-timed.  A rerun is accepted if no value exceeds LIMIT; otherwise the whole control is run again (one process), at
most 3 times, and every attempt is kept.  The rule looks at speed for the work done only, never at a ratio of controls.
Usage: python -I scripts/phase2/p24_timing_guard.py fit | check CONTROL     (check: exit 0 accepted, 4 rejected)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TIM = ROOT / "data/phase2/timing/test"
DST = ROOT / "outputs/phase2/crosscheck/timing_trend.json"
LIMIT = 1.25
CLEAN = ("S0", "S0_true_along", "S2_50", "S3a", "S3b", "S4", "S5_center", "S5", "S0_gate", "P50_gate", "S3b_gate",
         "G100_gate", "S3b_k4.0", "S3b_k5.0", "S4_k4.0")
WINS = [f"g{g}" for g in range(400, 410)]
RUNS = ("full-LRT", "residual-LRT")


def rows(c, base=TIM):
    out = []
    for w in WINS:
        f = base / w / f"{c}.npz"
        if f.exists():
            m = json.loads(str(np.load(f)["meta"]))
            out += [(w, r, m["runs"][r]["time"]["chain"], m["runs"][r]["n_triplets"], m["runs"][r]["graph"]["links"]) for r in RUNS]
    return out


def design(rs):
    a, b = np.log([r[3] for r in rs]), np.log([r[4] for r in rs])
    return np.c_[np.ones(len(rs)), a, b, a ** 2]


def rel_speed(rs, coef):
    return np.exp(np.log([r[2] for r in rs]) - design(rs) @ np.asarray(coef))


def fit():
    rs = [r for c in CLEAN for r in rows(c)]
    assert len(rs) == len(CLEAN) * 20
    coef, *_ = np.linalg.lstsq(design(rs), np.log([r[2] for r in rs]), rcond=None)
    q = rel_speed(rs, coef)
    d = {"rule": f"accept a rerun if max(chain time / trend) <= {LIMIT} over 20 runs", "limit": LIMIT, "coef": coef.tolist(),
         "terms": "log t = c0 + c1 log(triplets) + c2 log(links) + c3 log(triplets)^2", "clean_controls": CLEAN,
         "clean_rel_min": float(q.min()), "clean_rel_max": float(q.max()), "n": len(rs)}
    DST.write_text(json.dumps(d, indent=1))
    print("fit", len(rs), "clean runs: rel min", round(q.min(), 3), "max", round(q.max(), 3), "limit", LIMIT)
    return 0


def check(c, base=TIM):
    d = json.loads(DST.read_text())
    rs = rows(c, base)
    q = rel_speed(rs, d["coef"])
    return {"n": len(rs), "rel": [round(float(x), 3) for x in q], "max": float(q.max()), "n_over": int((q > d["limit"]).sum()),
            "accepted": len(rs) == 20 and bool((q <= d["limit"]).all())}


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        sys.exit(fit())
    r = check(sys.argv[2])
    print(f"guard {sys.argv[2]}: n {r['n']} max {r['max']:.3f} over_limit {r['n_over']} rel {r['rel']}")
    sys.exit(0 if r["accepted"] else 4)
