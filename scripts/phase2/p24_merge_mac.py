"""Merge the Mac production (pulled into data/phase2/production_mac) into data/phase2/production.

Both hosts write truth.npz for the windows they touch (test and slow sets): a window's truth.npz from the Mac must agree
array by array with the Windows one under the prereg cross-host rule (same arrays, shapes and dtypes; integer arrays and NaN
positions identical; finite floats within 1e-9 relative), otherwise the merge stops.  The Windows truth is kept; the
largest relative difference per array is recorded (x86 vs Apple libm differ in the last bits of eta, d0, z0).  Control files are moved only where the
production has none; a control present on both hosts must agree (integer arrays exactly, floats within 1e-9 relative,
meta counts equal) and the Windows copy is kept.  Writes outputs/phase2/crosscheck/merge_check.json.
Usage: python -I scripts/phase2/p24_merge_mac.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/phase2/production_mac"
DST = ROOT / "data/phase2/production"
OUT = ROOT / "outputs/phase2/crosscheck"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p24_crosshost import compare_npz  # noqa: E402


REL_TOL = 1e-9


def truth_diff(a, b):
    """None if the two truth files disagree beyond the prereg rule, else {array: [n values differing, max rel diff]}."""
    za, zb = np.load(a), np.load(b)
    if sorted(za.files) != sorted(zb.files):
        return None
    out = {}
    for k in za.files:
        x, y = za[k], zb[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            return None
        if x.dtype.kind == "f":
            nx, ny = np.isnan(x), np.isnan(y)
            if not np.array_equal(nx, ny):
                return None
            m = ~nx & (x != y)
            if m.any():
                r = np.abs(x[m] - y[m]) / np.maximum(np.abs(x[m]), np.abs(y[m]))
                if float(r.max()) > REL_TOL:
                    return None
                out[k] = [int(m.sum()), float(r.max())]
        elif not np.array_equal(x, y):
            return None
    return out


def same_file(a, b):
    return a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()


def main():
    rep = {"rule": "truth: integers and NaN positions identical, finite floats rel <= 1e-9; controls: compare_npz",
           "truth_compared": 0, "truth_bit_identical": 0, "truth_copied": 0, "truth_float_diffs": {},
           "controls_moved": 0, "controls_already_merged": 0, "controls_on_both_hosts": [], "problems": []}
    worst = {}
    for set_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):
        for wd in sorted(p for p in set_dir.iterdir() if p.is_dir()):
            dd = DST / set_dir.name / wd.name
            dd.mkdir(parents=True, exist_ok=True)
            t_src, t_dst = wd / "truth.npz", dd / "truth.npz"
            if t_src.exists():
                if t_dst.exists():
                    rep["truth_compared"] += 1
                    d = truth_diff(t_src, t_dst)
                    if d is None:
                        rep["problems"].append(f"truth differs: {set_dir.name}/{wd.name}")
                    elif not d:
                        rep["truth_bit_identical"] += 1
                    for k, (n, r) in (d or {}).items():
                        w = worst.setdefault(k, {"windows": 0, "values": 0, "max_rel": 0.0})
                        w["windows"] += 1
                        w["values"] += n
                        w["max_rel"] = max(w["max_rel"], r)
                else:
                    shutil.copy2(t_src, t_dst)
                    rep["truth_copied"] += 1
            for f in sorted(wd.glob("*.npz")):
                if f.name == "truth.npz" or f.name.endswith(".tmp.npz"):
                    continue
                g = dd / f.name
                if g.exists():
                    if same_file(f, g):
                        rep["controls_already_merged"] += 1
                        continue
                    c = compare_npz(g, f)
                    rep["controls_on_both_hosts"].append({"file": f"{set_dir.name}/{wd.name}/{f.name}", **c})
                    if not c["agree"]:
                        rep["problems"].append(f"control differs: {set_dir.name}/{wd.name}/{f.name}")
                else:
                    shutil.copy2(f, g)
                    rep["controls_moved"] += 1
    rep["truth_float_diffs"] = worst
    rep["controls_from_mac"] = rep["controls_moved"] + rep["controls_already_merged"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "merge_check.json").write_text(json.dumps(rep, indent=1))
    print({k: (v if not isinstance(v, list) else len(v)) for k, v in rep.items()})
    if rep["problems"]:
        sys.exit("PROBLEMS: " + "; ".join(rep["problems"][:10]))


if __name__ == "__main__":
    main()
