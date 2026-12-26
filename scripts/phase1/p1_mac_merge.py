"""Merge the windows computed on the Mac mini (Apple M4, arm64) into data/phase1/events/ and record provenance.
Before this: the .npz files were copied into data/phase1/events_mac_staging/, and the Mac's own sha256 list
(SHA256SUMS_mac) and environment dump (mac_env.json) into outputs/phase1/crosscheck/mac_run/.
Checks per file: sha256 equal to the Mac's, zip integrity, kind/index equal to the file name, and the target not yet
present in events/ (never overwritten). Then the bin-edge margin of every truth quantity the analysis bins on, to show
that the last-ulp float differences seen in the x86_64 vs arm64 check (|d0| <= 1.2e-13 mm) cannot move any particle
across a bin or acceptance edge.
Usage: python -I scripts/phase1/p1_mac_merge.py <first_sig> [--dry-run]
Writes outputs/phase1/production_hosts.json.
"""
import hashlib
import json
import os
import platform
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "data/phase1/events"
STG = ROOT / "data/phase1/events_mac_staging"
RUN = ROOT / "outputs/phase1/crosscheck/mac_run"
PRE = json.loads((ROOT / "configs/prereg_v3_1.json").read_text())["binning"]
MARGIN = 1e-9      # 1e4 x the largest cross-host difference seen in a truth float (1.1e-13 mm on d0; 4.9e-12 mm on z0)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    first = int(sys.argv[1]); dry = "--dry-run" in sys.argv
    expect = [f"sig_{g:03d}" for g in range(first, 500)] + [f"tt_{j:03d}" for j in range(100)]
    mac_sha = {}
    for line in (RUN / "SHA256SUMS_mac").read_text().splitlines():
        h, n = line.split(maxsplit=1)
        mac_sha[Path(n.strip()).stem] = h
    assert sorted(mac_sha) == sorted(expect), f"Mac list differs: {set(mac_sha) ^ set(expect)}"
    rows, bad = {}, []
    for n in expect:
        f = STG / f"{n}.npz"
        h = sha(f)
        ok = h == mac_sha[n]
        with zipfile.ZipFile(f) as z:
            ok &= z.testzip() is None
        with np.load(f) as d:
            idx = int(d["g"]) if n.startswith("sig") else int(d["j"])
            ok &= str(d["kind"]) == n[:3].rstrip("_") and idx == int(n[-3:])
        ok &= not (EV / f"{n}.npz").exists()
        rows[n] = h
        if not ok:
            bad.append(n)
    assert not bad, f"checks failed for {bad}"

    # bin-edge margins over every daughter row of every Mac window (signal windows carry the truth rows)
    # lower edge 0 left out: |d0| and r_prod are >= 0, so nothing can cross it
    edges = {"d_abs_d0": sorted((set(PRE["abs_d0_truth_mm"]) | {1, 3, 10, 30, 60, 100, 200, 300}) - {0}),
             "abs_d_z0": [200.0, 500.0], "d_pt": PRE["pt_truth_gev"][:-1], "d_r_prod": [e for e in PRE["r_prod_mm"] if e > 0]}
    mins = {k: np.inf for k in edges}
    near = {k: 0 for k in edges}
    nrow = 0
    for n in expect:
        if not n.startswith("sig"):
            continue
        with np.load(STG / f"{n}.npz") as d:
            v = {"d_abs_d0": d["d_abs_d0"], "abs_d_z0": np.abs(d["d_z0"]), "d_pt": d["d_pt"], "d_r_prod": d["d_r_prod"]}
        nrow += len(v["d_pt"])
        for k, e in edges.items():
            dist = np.min(np.abs(v[k][:, None] - np.asarray(e, float)[None, :]), axis=1) if len(v[k]) else np.zeros(0)
            if dist.size:
                mins[k] = min(mins[k], float(dist.min()))
                near[k] += int((dist < MARGIN).sum())
    margin = {"rows_checked": nrow, "margin_mm_or_gev": MARGIN,
              "min_distance_to_edge": mins, "n_within_margin": near, "ok": all(v == 0 for v in near.values())}
    assert margin["ok"], margin

    if not dry:
        for n in expect:
            os.replace(STG / f"{n}.npz", EV / f"{n}.npz")
    import numba, scipy, pyarrow  # noqa: E401
    cc = json.loads((ROOT / "outputs/phase1/crosscheck/mac_vs_windows_t10.json").read_text())
    worst = {}
    for w in cc["windows"].values():
        for k, r in w["files"].items():
            if not r.get("identical", True):
                worst[k] = max(worst.get(k, 0.0), r.get("max_abs_diff", 0.0))
    prov = {
        "windows_total": 600,
        "hosts": {
            "windows_x86_64": {"windows": f"sig_000..sig_{first - 1:03d}", "n": first, "platform": platform.platform(),
                               "machine": platform.machine(), "python": platform.python_version(),
                               "numpy": np.__version__, "numba": numba.__version__, "scipy": scipy.__version__,
                               "pyarrow": pyarrow.__version__, "threads": 16, "log": "outputs/phase1/logs/p1_run.log",
                               "stopped": "worker stopped 2026-12-18T23:17:18-08:00, 2 s after sig_248 was written"},
            "macmini_m4_arm64": {"windows": f"sig_{first:03d}..sig_499 + tt_000..tt_099", "n": len(expect),
                                 **json.loads((RUN / "mac_env.json").read_text()), "threads": 10,
                                 "log": "outputs/phase1/logs/mac/p1_run_mac.log",
                                 "launch": "ulimit -n 4096; Q4D_ROOT=~/offset4d OFFSET4D_THREADS=10 nohup caffeinate -i "
                                           f".venv/bin/python -I scripts/phase1/p1_run.py all {first}",
                                 "code": "528 synced files (src/offset4d, scripts/phase1, configs, tests/test_phase1.py, map, "
                                         "manifest, compact stores) sha256-identical to Windows; no file edited on the Mac "
                                         "(caches redirected by the existing Q4D_ROOT variable of env.py)"},
        },
        "cross_host_check": {"windows": list(cc["windows"]), "file": "outputs/phase1/crosscheck/mac_vs_windows_t10.json",
                             "integer_and_tof_arrays_identical": all(
                                 r.get("identical") for w in cc["windows"].values() for k, r in w["files"].items()
                                 if not k.startswith("d_") or k in ("d_pid", "d_pdg", "d_species", "d_nlayers")),
                             "float_arrays_with_ulp_differences_max_abs": worst},
        "bin_edge_margin_mac_windows": margin,
        "mac_window_sha256": rows,
    }
    out = ROOT / "outputs/phase1/production_hosts.json"
    out.write_text(json.dumps(prov, indent=1))
    print(json.dumps({k: prov[k] for k in ("hosts", "cross_host_check", "bin_edge_margin_mac_windows")}, indent=1))
    print("merged" if not dry else "dry run, nothing moved", len(expect), "windows; wrote", out)


if __name__ == "__main__":
    main()
