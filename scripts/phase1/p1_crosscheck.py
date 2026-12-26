"""Cross-host check of p1_run.py output: the same window computed on two machines (here Windows x86_64 and the
Apple M4 arm64 Mac mini) must agree array by array, apart from the timing fields.
Usage: python -I scripts/phase1/p1_crosscheck.py <dir_reference> <dir_other> <out.json> name [name ...]
       (name = window file stem, e.g. sig_000)
Integer, unsigned and string arrays must be identical; float arrays are compared exactly and the largest absolute and
relative differences are reported.
"""
import json
import sys
from pathlib import Path

import numpy as np

TIMING = {"secsA", "secsB", "t_prep", "t_groupA", "t_groupB", "t_total"}


def compare(a, b):
    out = {"files": {}, "all_identical": True}
    keys = sorted(set(a.files) | set(b.files))
    for k in keys:
        if k in TIMING:
            continue
        if k not in a.files or k not in b.files:
            out["files"][k] = {"missing_in": "reference" if k not in a.files else "other"}
            out["all_identical"] = False
            continue
        x, y = a[k], b[k]
        r = {"dtype": str(x.dtype), "shape": list(x.shape)}
        if x.shape != y.shape or x.dtype != y.dtype:
            r.update(identical=False, note=f"shape/dtype differ: {y.dtype} {y.shape}")
        elif x.dtype.kind == "f":
            eq = (x == y) | (np.isnan(x) & np.isnan(y))
            d = np.abs(x - y)[~eq] if (~eq).any() else np.zeros(0)
            r.update(identical=bool(eq.all()), n_diff=int((~eq).sum()),
                     max_abs_diff=float(d.max()) if d.size else 0.0,
                     max_rel_diff=float((d / np.maximum(np.abs(x[~eq]), 1e-300)).max()) if d.size else 0.0)
        else:
            eq = x == y
            r.update(identical=bool(np.all(eq)), n_diff=int(np.size(eq) - np.sum(eq)))
            if x.dtype.kind in "iu" and x.size > 1:
                r["sum_reference"] = int(x.astype(np.int64).sum()) if x.dtype.kind == "i" else None
        out["files"][k] = r
        out["all_identical"] &= r["identical"]
    out["timing_s"] = {"reference": {k: float(np.sum(a[k])) for k in TIMING if k in a.files},
                       "other": {k: float(np.sum(b[k])) for k in TIMING if k in b.files}}
    return out


def main():
    ref, oth, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    res = {"reference_dir": str(ref), "other_dir": str(oth), "windows": {}}
    for n in sys.argv[4:]:
        with np.load(ref / f"{n}.npz") as a, np.load(oth / f"{n}.npz") as b:
            res["windows"][n] = compare(a, b)
    res["all_identical"] = all(w["all_identical"] for w in res["windows"].values())
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1))
    for n, w in res["windows"].items():
        bad = {k: v for k, v in w["files"].items() if not v.get("identical", False)}
        t = w["timing_s"]
        print(f"{n}: {'IDENTICAL' if w['all_identical'] else 'DIFFERENT'} ({len(w['files'])} arrays compared, timing excluded); "
              f"t_total reference {t['reference'].get('t_total', float('nan')):.1f} s, other {t['other'].get('t_total', float('nan')):.1f} s")
        for k, v in bad.items():
            print("   ", k, v)
    print("all identical:", res["all_identical"])


if __name__ == "__main__":
    main()
