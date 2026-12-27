"""Phase 1 metrics: outputs/phase1/phase1_metrics.json (+ phase1_metrics.sha256), assembled from the result files.
Usage: python -I scripts/phase1/p1_metrics.py   (after p1_analysis.py, p1_figures.py and the pytest run)
"""
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase1"
FROZEN_PREREG_SHA = "76b2e828a50b4d02078f45175cd3a95228d572e15d5995dcc13862efbc86ac95"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load(rel):
    return json.loads((ROOT / rel).read_text())


pre_sha = sha(ROOT / "configs/prereg_v3_1.json")
assert pre_sha == FROZEN_PREREG_SHA, "prereg file differs from the frozen one"
qc = load("outputs/phase1/qc/signal_qc.json")
cl = load("outputs/phase1/closure/closure100.json")
tm = load("outputs/phase1/timing1.json")
cal = load("outputs/phase1/calibration/map_cal.json")
an = load("outputs/phase1/analysis/analysis.json")
man = load("outputs/phase1/overlay_manifest.json")
meta0 = load("data/phase1/signal_hp_pu0_n500/block_0/configs/0/run_metadata.json")

pytest = {}
for tag in ("phase1", "phase0"):
    x = OUT / f"logs/pytest_{tag}.xml"
    if x.exists():
        s = ET.parse(x).getroot()
        s = s if s.tag == "testsuite" else s.find("testsuite")
        pytest[tag] = {k: int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}

core = ["S0", "S2_30", "S2_50", "S3a", "S3b", "S3a_p30", "S3b_p30", "S4", "S5", "S5_center"]
cats = ["triplets", "sup_total", "sup_inner4", "sup_outer_long", "sup_barrel", "sup_endcap", "sup_transition"]
core_table = {}
for sample in ("edges_signal", "edges_ttbar"):
    if an.get(sample) is None:
        continue
    t = {}
    for n in core:
        for pipe in ("full", "residual"):
            for acc in ("prompt", "LRT"):
                e = an[sample][f"{n}|{pipe}|{acc}"]
                t[f"{n}|{pipe}|{acc}"] = {"mean_per_event": {c: e["mean_per_event"][c] for c in cats},
                                          "ratio_to_prompt_S0": {c: e["ratio_to_prompt_S0"][c] for c in cats}}
    core_table[sample] = t
eff_keys = ["LRT_all", "prompt_all", "displaced_30_300"] + [k for k in an["efficiency"] if k.startswith(("d0_", "rprod_", "pt_", "species_"))]
eff = {k: {"n_seeds": an["efficiency"][k]["n_seeds"],
           "by": {f"{n}|{p}": an["efficiency"][k]["by"][f"{n}|{p}"] for n in core + ["S6_S3b_sym", "S6_S5_sym"] for p in ("full", "residual")}}
       for k in eff_keys}

files = sorted([*(ROOT / "src/offset4d").glob("*.py"), *(ROOT / "scripts/phase1").glob("*.py"), *(ROOT / "scripts/phase1/wsl").glob("*.sh"),
                ROOT / "tests/test_phase1.py"])
results = ["outputs/phase1/qc/signal_qc.json", "outputs/phase1/closure/closure100.json", "outputs/phase1/timing1.json",
           "outputs/phase1/calibration/map_cal.json", "outputs/phase1/calibration/map_cal.npz", "outputs/phase1/analysis/analysis.json",
           "outputs/phase1/overlay_manifest.json", "data/phase1/overlay_manifest.npz", "data/phase1/download_manifest.json",
           "outputs/phase1/compact_stats.json", "outputs/phase1/production_hosts.json",
           "outputs/phase1/crosscheck/mac_vs_windows_t10.json"]
figs = sorted((OUT / "figures").glob("fig_p1_*"))
metrics = {
    "phase": "OFFSET-4D Phase 1", "prereg": {"file": "configs/prereg_v3_1.json", "sha256": pre_sha, "matches_frozen": True},
    "image": meta0["sim_image"],
    "signal_qc": {"provenance_ok": qc["provenance"]["all_ok"], "block0_identical_to_phase0": qc["provenance"]["block0_vs_phase0"],
                  "gate_i": {k: qc["gate_i"][k] for k in ("n_b_with_s_ancestor", "n_exact_zero", "n_exceptions", "max_mm", "tolerance_mm",
                                                         "pass", "exceptions_present_in_generator_record")},
                  "gate_i_exceptions": [{k: e[k] for k in ("block", "evt", "pdg", "resid_to_s_endpoint")} for e in qc["gate_i"]["exceptions"]],
                  "gate_ii": {k: qc["gate_ii"][k] for k in ("n_s_in_edm4hep", "n_s_with_b", "n_Lxy_gt100", "Lxy_gt100_frac", "Lxy_gt100_ci95",
                                                          "ref_Lxy_gt100_frac", "n_Lxy_30_300", "Lxy_30_300_frac", "ref_Lxy_30_300_frac",
                                                          "ks_L", "ks_Lxy", "L_q", "Lxy_q", "pass")},
                  "tracks": {k: qc["tracks"][k] for k in ("n_reconstructable", "by_species", "by_species_frac", "by_species_and_abs_d0",
                                                         "n_reconstructable_abs_d0_30_300", "true_seeds_abs_d0_30_300")}},
    "overlay": {"manifest": {k: man[k] for k in man if k in ("pool_rows", "rows_used", "rows_left", "duplicate_keys", "N_mean", "K_mean",
                                                             "K_over_N", "sha256")},
                "closure_100": {"barrel": cl["barrel"], "all_layers": cl["all_layers"], "oot": cl["oot"],
                                "duplicate_keys": cl["manifest"]["duplicate_keys"], "pu_vertices_per_event": cl["pu_vertices_per_event"],
                                "realised_rows_used": cl["realised_rows_used"]}},
    "calibration": {k: cal[k] for k in cal if k not in ("triples", "pairs")},
    "timing_1_event": tm,
    "production": an["sample"],
    "production_hosts": ({k: v for k, v in load("outputs/phase1/production_hosts.json").items() if k != "mac_window_sha256"}
                         if (ROOT / "outputs/phase1/production_hosts.json").exists() else None),
    "stop3": an["stop3"],
    "core_table": core_table,
    "efficiency": eff,
    "s6": an["s6"],
    "tof": an["tof"],
    "bootstrap": an["bootstrap"],
    "pytest": pytest,
    "sha256": {"results": {r: sha(ROOT / r) for r in results if (ROOT / r).exists()},
               "code": {str(f.relative_to(ROOT)).replace("\\", "/"): sha(f) for f in files},
               "figures": {f.name: sha(f) for f in figs}},
}
p = OUT / "phase1_metrics.json"
p.write_text(json.dumps(metrics, indent=1, default=float))
(OUT / "phase1_metrics.sha256").write_text(f"{sha(p)}  phase1_metrics.json\n")
print("wrote", p, sha(p))
