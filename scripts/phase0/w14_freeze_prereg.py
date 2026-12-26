"""Freeze configs/prereg_v3_1.json (+ .sha256): the OFFSET-4D pre-registration before Phase 1 production.

Values are read from the offset4d code and from the Phase 0 result files, not retyped, so the frozen numbers are the
ones the code uses.  Refuses to overwrite an existing frozen file.
Usage: python -I scripts/phase0/w14_freeze_prereg.py
"""
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import constants as C  # noqa: E402
from offset4d.io import DEFAULT_SEED  # noqa: E402
from offset4d.strips import GL5_X, LONG_SIGMA_MM  # noqa: E402
from offset4d.timing import SCENARIOS, s6_variants  # noqa: E402

OUT = ROOT / "configs/prereg_v3_1.json"
if OUT.exists():
    sys.exit(f"{OUT} exists: the pre-registration is frozen; a change needs a new version (prereg_v3_2.json)")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    return str(Path(p).relative_to(ROOT)).replace("\\", "/")


gates = json.loads((ROOT / "outputs/phase0/w12/w12_fixed_n50_gates.json").read_text())
clo = json.loads((ROOT / "outputs/phase0/w14/overlay_closure.json").read_text())
bench = json.loads((ROOT / "outputs/phase0/w14/s0_benchmark.json").read_text())
REF = ROOT / "outputs/phase0/w12/genonly_s_decay_n5000.json"
ref = json.loads(REF.read_text())

scen = {}
for k, s in {**SCENARIOS, "S6": None}.items():
    if s is None:
        scen["S6"] = {n: dataclasses.asdict(v) for n, v in s6_variants().items()}
        continue
    d = dataclasses.asdict(s)
    d["sigma_ns"] = dict(zip(("pixel", "short_strip", "long_strip"), d["sigma_ns"]))
    scen[k] = d
scen["S1"]["computed"] = False
scen["S2_30"]["sigma_ns"]["note"] = "strips untimed"

ex = bench["extrapolation"]
P = {
    "name": "OFFSET-4D pre-registration",
    "version": "3.1",
    "proposal": "project2_proposal_v3.md v3.2 (Phase 0 rulings of 2026-12-18 included)",
    "frozen_on": "2026-12-18",
    "rule": "frozen before Phase 1 production; any change = new version file with a dated reason, never an edit",
    "data_hygiene": {
        "row_shuffle": {"on": "every table load", "permutation": "numpy default_rng([seed, event_id, 0x5A17])",
                        "seed": DEFAULT_SEED, "gate_adjacent_same_particle_rate": 0.0005,
                        "raw_rate_round1": 0.063, "test": "tests/test_phase0.py::test_shuffle_removes_row_order_leak"},
        "oot_folding": {"window_ns": C.BX_NS, "rule": "own hits with t >= 25 ns leave the window; late hits (t >= 25 ns) of the "
                        "previous crossing (donor event = the next event of the sample) enter it at t mod 25 ns",
                        "approximation": "infinite filled train, ideal 25 ns readout window",
                        "late_fraction_round1": 0.127},
        "d0_truth": {"definition": "analytic helix from truth production vertex, momentum and charge in a uniform field",
                     "b_tesla": C.B_TESLA, "perigee_d0": "never used for binning or selection (NULL for ~16-23% of pT > 1 GeV "
                     "charged particles; differs by mm for |vz| > 1 m secondaries and |q| = 2 nuclei)"},
        "long_strips_1d": {
            "sigma_along_mm": {"pixel_barrel": float(C.SIGMA_ALONG[1]), "short_strip_barrel": float(C.SIGMA_ALONG[4]),
                               "short_strip_endcap": float(C.SIGMA_ALONG[3]), "long_strip_barrel_along_z": float(C.SIGMA_ALONG[7]),
                               "long_strip_endcap_along_r": float(C.SIGMA_ALONG[6])},
            "pair_variance": "sigma_Delta^2 = sigma_t,i^2 + sigma_t,j^2 + Var(d)/c^2, Var(d) -> sigma_d,i^2 + sigma_d,j^2 "
                             "with sigma_d = |n.u| L/sqrt(12) in the linear regime",
            "evaluation": f"exact over the strip: 1D hit (sigma_along > {LONG_SIGMA_MM} mm) uniform along its strip, "
                          f"{len(GL5_X)}-point Gauss-Legendre per 1D hit; residual uses E[d]; 2D hits first-order. "
                          "Reason: first-order with n_hat from strip centres puts 12% of true cross-layer long-strip pairs "
                          "outside 3 sigma (exact: 0.7%) - tests/test_phase0.py::test_long_strip_tof_pulls_need_sigma_d",
            "geometry_and_fit": "long strips are 1D measurements in geometric cuts and in the helix fit (offset4d.helixfit)"},
        "signal_definition": {"process": "higgs_portal H -> ss -> bbbb, m_s 55 GeV, c tau 100 mm",
                              "tracks": "charged daughters of the H -> ss decay chain, pT > 1 GeV, >= 5 layers, r_prod <= 260 mm",
                              "species_split": ["pi", "K", "p", "e/mu"],
                              "background_reference": "ttbar_pu200 reported separately (K0S/Lambda 3-30 mm, nuclear "
                                                      "interactions 30-300 mm), never as an LLP proxy"},
        "graphs": ["full-hit", "post-first-pass residual (hits of first-pass prompt tracks removed)"],
    },
    "overlay": {
        "source": "ColliderML pileup_only_pu0, rows drawn without replacement across shards (~10 shards)",
        "f_nonempty": C.F_NONEMPTY, "n_collisions": "Poisson(mu = 200) per event; K ~ Binomial(N, f_nonempty) rows",
        "pool_rng": "numpy default_rng([seed, 0x0B1A]) permutation of (shard, row) keys", "pool_seed": DEFAULT_SEED,
        "exhaustion": "raise (never recycle rows)",
        "closure_gate": {"definition": "per barrel layer, all hits: ttbar_pu200 pile-up hits / (mean hits per row x f_nonempty x "
                                       "pile-up vertices) - 1", "limit_abs": 0.02,
                         "phase0_result": {"file": rel(ROOT / "outputs/phase0/w14/overlay_closure.json"),
                                           "sha256": sha(ROOT / "outputs/phase0/w14/overlay_closure.json"),
                                           "per_layer": dict(zip(clo["categories"][:10], [round(v, 4) for v in clo["closure_analytic"][:10]])),
                                           "pass": True,
                                           "caveat": "68% bootstrap half-width ~2.4% on 25 events: the gate is passed by the "
                                                     "central values, not resolved at 2%"}},
    },
    "sampling": {
        "signal_events": 500, "signal_events_if_stop3_straddles": 1000, "reference_ttbar_pu200_events": 100,
        "signal_generation": "colliderml simulate --channel higgs_portal --pileup 0 with the DDG4-fixed image "
                             "localhost/offset4d/sw-pr8-ddg4fix:1; seeds 20261218 + 1000*k per 50-event block k = 0..9",
        "bootstrap": {"resamples": 1000, "level": "event", "ci": "percentile 95%", "seed": DEFAULT_SEED},
    },
    "binning": {
        "abs_d0_truth_mm": [0, 3, 30, 100, 300],
        "r_prod_mm": [0, 4, 34, 70, 116, 172, 260],
        "pt_truth_gev": [1, 2, 5, 10, 1e9],
        "regions": "by the detector codes of the edge's hits: barrel (1,4,7), endcap (0,2,3,5,6,8), transition (one of each)",
        "transitions": {"inner_strip_inclusive": ["P4->S1", "S1->S2", "S2->S3", "S3->S4"], "outer_long_strip": ["S4->L1", "L1->L2"],
                        "pure_pixel_excluded_from_stop3": ["P3->P4"]},
    },
    "acceptance": {"prompt": {"abs_d0_max_mm": 3.0, "abs_z0_max_mm": 200.0}, "LRT": {"abs_d0_max_mm": 300.0, "abs_z0_max_mm": 500.0}},
    "triplet_calibration": {"source": "true triplets (charged pT > 1 GeV, first hit per layer, truth |d0| < 300 mm)",
                            "ptc": "max(0.5 GeV, 1st percentile of fitted pT)", "tolz": "99th percentile |dz|",
                            "d0_margin": "99th percentile |fitted d0 - truth d0|", "z0_margin": "99th percentile |fitted z0 - truth z0|"},
    "pair_test": {"distance": "chord |x_j - x_i| (pointing-free)", "k_sigma": 3.0,
                  "window": "-k sigma <= Delta <= k sigma + (1/beta_min - 1) d/c, beta_min = 0.8 (default); symmetric "
                            "beta = 1 window only as the S6 'sym' variant",
                  "ip_referenced_tof": "computed only to quantify its pointing bias, never a selection"},
    "scenarios": scen,
    "stop2": {
        "sample": "50 higgs_portal pu0 events, DDG4-fixed image, seed 20261218, 8 threads",
        "i": "b-hadron production vertices coincide with the decay vertex of their PDG 36 ancestor within 1 um (max over all)",
        "ii": {"reference": rel(REF), "reference_sha256": sha(REF), "reference_L_median_mm": round(ref["L_q"]["p50"], 1),
               "reference_Lxy_median_mm": round(ref["Lxy_q"]["p50"], 1), "reference_Lxy_gt100_frac": ref["Lxy_gt100_frac"],
               "rule": "PDG 36 decay vertex from its b-hadrons' production points; L and Lxy quantiles + Lxy > 100 mm "
                       "fraction reported; pass = two-sample KS p > 0.05 on L and on Lxy against the reference arrays "
                       "(byte-identical rerun, genonly_s_decay_n5000_rerun_arrays.npz)",
               "dropped": "the 76 mm upstream-notebook figure is not used"},
        "iii": "generator final-state charged particles (pT > 1 GeV, |eta| < 1, >= 1 tracker SimHit): pixel-L1 first-hit "
               "fraction, 95% Clopper-Pearson upper bound < 0.93",
        "result": {"file": rel(ROOT / "outputs/phase0/w12/w12_fixed_n50_gates.json"),
                   "sha256": sha(ROOT / "outputs/phase0/w12/w12_fixed_n50_gates.json"), **gates["summary"]},
    },
    "stop3": {
        "compare": "S3b vs S0 (LRT acceptance)",
        "quantity": "triplet-supported edges summed over the 4 inner strip-inclusive edges P4->S1, S1->S2, S2->S3, S3->S4",
        "operating_point": "S3b pair-test k raised from 3.0 in steps of 0.5 until >= 95% of truth displaced H -> ss seeds "
                           "(|d0_truth| in [30, 300] mm, pT > 1 GeV) found by S0 survive",
        "statistic": "reduction factor S0 / S3b, 1000-resample event-level bootstrap, percentile 95% CI",
        "verdict": {"ci_upper_below_3.0": "scope down to a short technical note",
                    "ci_straddles_3.0": "scale to 1000 signal events before the verdict",
                    "ci_lower_at_least_3.0": "proceed"},
    },
    "s0_scope": {
        "benchmark": {"file": rel(ROOT / "outputs/phase0/w14/s0_benchmark.json"), "sha256": sha(ROOT / "outputs/phase0/w14/s0_benchmark.json"),
                      "s0_lrt_barrel_cpu_s_per_event": round(bench["s0_lrt_cpu_s"], 1), "threads": bench["threads"]},
        "rule": "full 500 events if (CPU-s per event x endcap factor 3 x 500) / 16 threads <= 24 h wall; otherwise the fixed "
                "subset = the first N events of the generated sample (generation order), N = floor(24 h x 16 / (CPU-s x 3))",
        "endcap_factor": ex["endcap_factor_estimate"], "wall_budget_h": ex["wall_budget_h"],
        "decision": ex["decision"], "extrapolated_wall_h": round(ex["wall_h_full_on_threads"], 2),
    },
    "environment": {
        "wslconfig": {"memory": "12GB", "processors": 16}, "distro": "offset4d (E:\\Q4D-LRT\\.wsl)",
        "image_base": "ghcr.io/opendatadetector/sw@sha256:31dc28312308e87d7406c1b494b1eed46e6ae743c3dc9f9bb239e45e9bc5f08c (sw:pr-8)",
        "image_fixed": {"tag": "localhost/offset4d/sw-pr8-ddg4fix:1",
                        "digest": "sha256:3d5ef690b63d326c074039e51b2d4acdbe72c447a5cafb02f624cd2cf5bf9e63",
                        "libDDG4_sha256": "a7f11545007c268378a17084df8d93fe277584e1c6e9b41916d9fb277b75a1c0",
                        "patch": "outputs/phase0/upstream/dd4hep_a3fdbc4_backport_1717.diff"},
    },
    "figures": {"style": ".agents/skills/hep-plotting/SKILL.md (ODD/ColliderML simulation label, vector .pdf + 300 dpi .png)"},
    "code_at_freeze": {rel(p): sha(p) for p in sorted((ROOT / "src/offset4d").glob("*.py"))},
}
text = json.dumps(P, indent=1, ensure_ascii=False) + "\n"
OUT.write_bytes(text.encode("utf-8"))
h = hashlib.sha256(OUT.read_bytes()).hexdigest()
OUT.with_suffix(".json.sha256").write_text(f"{h}  prereg_v3_1.json\n")
print("frozen", OUT, h)
