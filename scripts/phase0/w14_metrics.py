"""Collect the Phase 0 numbers into outputs/phase0/phase0_metrics.json (+ .sha256), read from the result files.

Usage: python -I scripts/phase0/w14_metrics.py
"""
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402

O = ROOT / "outputs/phase0"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rel = lambda p: str(Path(p).relative_to(ROOT)).replace("\\", "/")
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))

g = J(O / "w12/w12_fixed_n50_gates.json")
se = J(O / "w12/w12_same_event_n10.json")
ref = J(O / "w12/genonly_s_decay_n5000.json")
clo = J(O / "w14/overlay_closure.json")
bm = J(O / "w14/s0_benchmark.json")
junit = ET.parse(O / "logs/pytest_phase0.xml").getroot()
ts = junit if junit.tag == "testsuite" else junit.find("testsuite")
log = (O / "logs/w12_step4c_and_w13.log").read_text(encoding="utf-8", errors="replace")
walls = dict(zip(("gun", "ttbar"), [float(x) for x in re.findall(r"exit 0 wall ([0-9.]+) s", log)[-2:]]))
counts = {}
for line in (O / "w13/event_counts.txt").read_text(encoding="utf-8-sig", errors="replace").splitlines():
    m = re.match(r"\s*(gun|ttbar) evt (\d): (.*)", line)
    if m:
        counts.setdefault(m.group(1), []).append({k: int(v) for k, v in re.findall(r"(\w+) (-?\d+)", m.group(3))})
nlay = 10

M = {
    "phase": "OFFSET-4D Phase 0 (W1-W2)", "date": "2026-12-18",
    "environment": {"wslconfig": {"memory": "12GB", "processors": 16, "swapFile": "E:\\Q4D-LRT\\.wsl\\swap.vhdx"},
                    "distro": "offset4d, VHDX under E:\\Q4D-LRT\\.wsl", "images": ["sw:pr-8 (sha256:31dc2831...)",
                    "localhost/offset4d/sw-pr8-ddg4fix:1 (sha256:3d5ef690...)"], "disk_end": env.disk_snapshot()["drives"],
                    "c_note": "C:\\pagefile.sys (Windows-managed) grew transiently 9.4 -> 24.4 GB during the Phase 0 runs (seen at 14:13) and was back "
                              "to 9.8 GB at the end; no download or cache on C:"},
    "w12_ddg4": {
        "unfixed_n10": {k: g["unfixed_n10"][k] for k in ("gate_i", "gate_ii", "gate_iii")},
        "fixed_n50": {k: g[k] for k in ("gate_i", "gate_ii", "gate_iii")},
        "same_events_n10": {"hepmc_identical": se["hepmc_identical"],
                            "unfixed": {"b_max_resid_mm": se["unfixed_n10"]["gate_i"]["max_mm"], "P1": se["unfixed_n10"]["gate_iii"]["P1_frac"],
                                        "n": se["unfixed_n10"]["gate_iii"]["n"]},
                            "fixed": {"b_max_resid_mm": se["fixed_n10_same_events"]["gate_i"]["max_mm"],
                                      "P1": se["fixed_n10_same_events"]["gate_iii"]["P1_frac"], "n": se["fixed_n10_same_events"]["gate_iii"]["n"],
                                      "ks_L_p": se["fixed_n10_same_events"]["gate_ii"]["ks_L"]["p"],
                                      "ks_Lxy_p": se["fixed_n10_same_events"]["gate_ii"]["ks_Lxy"]["p"]}},
        "reference": {"file": rel(O / "w12/genonly_s_decay_n5000.json"), "sha256": sha(O / "w12/genonly_s_decay_n5000.json"),
                      "L_median": ref["L_q"]["p50"], "Lxy_median": ref["Lxy_q"]["p50"], "Lxy_gt100": ref["Lxy_gt100_frac"],
                      "ctau_mean": ref["ctau_mean"], "rerun_byte_identical": g["reference"]["rerun_json_byte_identical"]},
        "STOP2": g["summary"],
        "backport": {"diff": "outputs/phase0/upstream/dd4hep_a3fdbc4_backport_1717.diff", "lines": "+23 -9",
                     "libDDG4_sha256": "a7f11545007c268378a17084df8d93fe277584e1c6e9b41916d9fb277b75a1c0",
                     "be75511_delete_p4": "not carried: it sits in the world-volume check, absent from a3fdbc4"},
        "sim_wall_s_fixed_n50": {"ddsim": 275.4, "total": 345.5, "threads": 8, "ddsim_max_rss_mb": 4089},
    },
    "w13_acts": {
        "image_acts_commit": "5c4c1b583ed6e7bf6f7e734a2001fde673ae8b48 (murnanedaniel/acts, 2026-06-12; spack 44.99.99-colliderml-arrow)",
        "acts_version_reported": "999.999.999 / UNKNOWN",
        "time_switches": "GridTripletSeedingAlgorithm.Config has no useTimeDoubletCut / useTimeTripletCut (0 headers)",
        "lrt_script_in_image": False,
        "script_source": "acts 5c4c1b5 Examples/Scripts/Python/full_chain_odd_LRT_second_pass.py (13072 B), run unmodified",
        "missing_config": "odd-short-strip-spacepoint-selection.json absent at 5c4c1b5; taken from acts e687f1b (acts#6632, 2026-12-02)",
        "runs": {m: {"events": 5, "wall_s": walls.get(m), "per_event": counts.get(m)} for m in ("gun", "ttbar")},
        "ttbar_mode_note": "ttbar + 200 pile-up generated (~31k particles/event), but each collision vertex drawn from "
                           "r = 50 +- 50 mm, sigma_t = 5 ns and only rho < 24 mm kept: ~2.0k simulated particles, ~15k hits "
                           "per event; Fatras, constant 2 T field. Not comparable to ColliderML <mu> = 200.",
        "deferred_to_phase2": ["acts#6101 useTime* on ACTS main", "strip NaN doublet-pass / triplet-reject test"],
    },
    "w14": {
        "pytest": {"tests": int(ts.get("tests")), "failures": int(ts.get("failures")), "errors": int(ts.get("errors")),
                   "skipped": int(ts.get("skipped")), "log": "outputs/phase0/logs/pytest_phase0.log"},
        "closure": {"per_barrel_layer": dict(zip([c.split()[0] for c in clo["categories"][:nlay]], clo["closure_analytic"][:nlay])),
                    "worst": [clo["worst_barrel_layer"], clo["worst_value"]], "gate_pass": clo["gate_barrel_layer_abs_le_0p02"],
                    "ci68_halfwidth_mean": sum((h - l) / 2 for l, h in zip(clo["ci68"][0][:nlay], clo["ci68"][1][:nlay])) / nlay,
                    "realised": dict(zip([c.split()[0] for c in clo["categories"][:nlay]], clo["closure_realised"][:nlay])),
                    "realised_rows": [clo["realised_rows_used"], clo["realised_rows_unique"]]},
        "s0_benchmark": {"hits_in_window": bm["hits_in_window"], "threads": bm["threads"], "cpu_busy_at_start_pct": bm["cpu"]["busy_percent_at_start"],
                         "runs": [{k: r[k] for k in ("scenario", "acceptance", "wall_s", "cpu_s", "totals", "inner_supported_edges")} for r in bm["runs"]],
                         "extrapolation": bm["extrapolation"], "peak_wset_gb": bm["peak_wset_gb"]},
        "prereg": {"file": "configs/prereg_v3_1.json", "sha256": (ROOT / "configs/prereg_v3_1.json.sha256").read_text().split()[0]},
        "long_strip_finding": "first-order sigma_d with n_hat from strip centres: 12.0% of true cross-layer long-strip pairs "
                              "beyond 3 sigma (ideal times); exact uniform-strip moments: 0.7%; frozen in prereg",
    },
    "files": {rel(p): sha(p) for p in sorted(list((O / "w12").glob("*.json")) + list((O / "w14").glob("*.json"))
                                              + list((O / "figures").glob("*")) + list((O / "upstream").glob("*"))
                                              + [ROOT / "configs/prereg_v3_1.json"])},
}
out = O / "phase0_metrics.json"
out.write_text(json.dumps(M, indent=1, default=float) + "\n", encoding="utf-8")
h = sha(out)
(O / "phase0_metrics.json.sha256").write_text(f"{h}  phase0_metrics.json\n")
print("wrote", out, h)
print(json.dumps({"STOP2": M["w12_ddg4"]["STOP2"], "w13_walls": walls, "pytest": M["w14"]["pytest"]}, indent=1))
