"""Freeze configs/prereg_phase2_v1.json (Phase 2 Step 1 end).

Builds the frozen pre-registration from the archived draft (outputs/phase2/prereg_phase2_v1_draft.json, sha256 957bd4c8...)
plus the user's four rulings (proposal v3.6), the tuned chainer (offset4d.p2run.CHAIN; evidence in
outputs/phase2/tuning/), the working points (WP2 computed here from the S0 frontier on the 50 signal tuning windows),
the production plan, the slow-LLP sample, and the sha256 of every code and input file the production depends on.
Writes configs/prereg_phase2_v1.json and configs/prereg_phase2_v1.json.sha256.  Refuses to overwrite a frozen file.
Usage: python -I scripts/phase2/p22_freeze.py
"""
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
from offset4d.p2run import CHAIN  # noqa: E402

PRE = ROOT / "configs/prereg_phase2_v1.json"
DRAFT = ROOT / "outputs/phase2/prereg_phase2_v1_draft.json"
TUN = ROOT / "outputs/phase2/tuning"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    return str(Path(p).relative_to(ROOT)).replace("\\", "/")


def frontier_50(variant="v1to1"):
    """Pooled S0 full-LRT frontier (purity 0.5) on the 50 signal tuning windows of tag explore4."""
    acc = {}
    files = sorted((TUN / "explore4").glob("signal_g*_S0.json"))
    assert len(files) == 50, len(files)
    for f in files:
        v = json.loads(f.read_text())["runs"]["full-LRT"][variant]
        den = v["all_pur50"]["den"]
        for r in v["frontier"]:
            e, fk, dp, n, dfk, nd = r["p50"]
            a = acc.setdefault((r["min_hits"], r["chi2"]), [0.0] * 6)
            a[0] += (e or 0) * den; a[1] += den; a[2] += fk * n; a[3] += n; a[4] += dfk * nd; a[5] += nd
    return {k: {"eff": a[0] / a[1], "fake": a[2] / a[3], "displaced_fake": a[4] / max(a[5], 1), "n_per_window": a[3] / 50,
                "n_displaced_per_window": a[5] / 50, "den": int(a[1])} for k, a in acc.items()}


def main():
    if PRE.exists() and json.loads(PRE.read_text(encoding="utf-8"))["status"].startswith("FROZEN"):
        sys.exit("already frozen: write a new dated file instead")
    assert sha(DRAFT) == "957bd4c861effeeb8b5127fc04a9d342acdeb5e4f1c1aff0648bb9d31b2f049e"
    d = json.loads(DRAFT.read_text(encoding="utf-8"))
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")

    # ---------------------------------------------------------------- working points
    fr = frontier_50()
    ok = {k: v for k, v in fr.items() if v["displaced_fake"] <= 0.05}
    (h2, c2), wp2 = max(ok.items(), key=lambda kv: (kv[1]["eff"], -kv[1]["displaced_fake"]))
    wp1 = fr[(7, 10.0)]
    tt = json.loads((TUN / "explore4_ttbar_summary.json").read_text())
    tt1 = [r for r in tt["rows"] if r["variant"] == "v1to1"][0]
    acts = {"eff": 0.8107, "fake": 0.0755}

    # ---------------------------------------------------------------- slow-LLP store hashes
    comp = ROOT / "data/phase2/slow_llp_hp_pu0_n100/compact"
    lst = ROOT / "data/phase2/slow_llp_hp_pu0_n100/compact_SHA256SUMS.txt"
    lst.write_text("".join(f"{sha(f)}  {rel(f)}\n" for f in sorted(comp.rglob("*")) if f.is_file()))
    qc = json.loads((ROOT / "outputs/phase2/slow_llp/slow_llp_qc.json").read_text())

    d["status"] = ("FROZEN " + now + " by the implementer on the user's instruction (Phase 2 tuning-freeze prompt, rulings of "
                   "proposal v3.6). Test set = signal g = 400-499, ttbar events 50-99, slow-LLP windows 0-99: opened only by "
                   "scripts/phase2/p23_produce.py, which checks this file's sha256, the frozen code hashes and CHAIN.")
    d["frozen_from_draft"] = {"file": rel(DRAFT), "sha256": sha(DRAFT)}
    d["user_rulings_v3_6"] = {
        "1_endcap_long_strips": "endcap long strips (det 6, 8) use the double-sided stereo space points (option A); barrel long "
                                "strips (det 7) stay strict 1D",
        "2_s0_ambiguity_and_pt5": "before the freeze: S0 ambiguity resolution tuned and the pT > 5 GeV large chi2 fixed on the "
                                  "tuning set, keeping ttbar prompt parity with ACTS CKF (chainer.tuning)",
        "3_dual_baselines": "every pair-timing gain is quoted against S0 and against S0_gate (paired differences on the same "
                            "windows, bootstrap CIs)",
        "4_operating_points": "the efficiency-vs-fake frontier is the primary result; WP1 and WP2 as in chainer.working_points"}
    d["deviations_from_v3_1"][0]["phase2"] = ("endcap long strips (det 6, 8) enter seeding and the fit as 2D stereo space "
                                              "points (endcap_long_strips); barrel long strips stay 1D")
    e = d["endcap_long_strips"]
    e.pop("decision_pending", None)
    e["decision"] = "option_A_space_points (user ruling 1, proposal v3.6); option B not used"
    e["option_A_space_points"]["proposed"] = "ADOPTED"
    e["option_A_space_points"]["time"] = ("mean of the two face times, sigma = sqrt(s1^2 + s2^2) / 2 (= sigma / sqrt(2) for "
                                          "equal faces); keep = keep_1 and keep_2")
    e["registered_costs"] = {"signal_endcap_true_triplets_pp": -3.9, "signal_endcap_true_triplets": "87.0% vs 90.9% (strip "
                             "centres), signal tuning windows 0-49, 35 edge pairs", "particle_level_pp": -0.5,
                             "particle_level": "particles seeded anywhere 96.0% vs 96.5%", "nature": "off-axis cost of the "
                             "space-point position (sigma_along 18.5 mm) against strip centres"}
    e["barrel_decision"] = ("barrel long strips stay strict 1D (sigma_d = |n.u| L / sqrt(12)): only 80.8% of barrel crossings "
                            "have both faces (endcap 96.2%), and consistency with Phase 1. Methods must disclose that the barrel "
                            "long strips are 39.6 mrad stereo double-sided modules treated as 1D as a conservative choice.")
    s = d["samples"]
    s["test_set"]["ttbar"] = ("events 50-99 (50 events) of the released ttbar_pu200 shard: prompt yardstick against the "
                              "released ACTS CKF tracks and prompt fake rates; part of the map calibration (truth geometry) "
                              "but never of chainer tuning")
    s["test_set"]["slow_llp"] = "slow-LLP overlay windows g = 0-99 (controls.slow_llp)"
    s["tuning_set"]["use"] = ("chainer settings, WP1 and WP2 fixed on S0 here (signal g = 0-49, ttbar 0-24); runs in "
                              "outputs/phase2/tuning/")

    # ---------------------------------------------------------------- chainer
    c = d["chainer"]
    for k in ("operating_point", "s0_tuning_item"):
        c.pop(k, None)
    c["code"] = "src/offset4d/chain.py, src/offset4d/fit.py, src/offset4d/p2run.py (frozen_code_sha256)"
    c["settings"] = dict(CHAIN)
    c["ca"] = ("prototype walk (grow v1): state relaxation (MAX_ITER = 24); one candidate grown back from every node that "
               "ends a longest chain, following the predecessor of state - 1 with the smallest change of the three-point "
               "curvature; >= 5 hits")
    c["ambiguity"] = ("greedy, fit-free: candidates ordered by hits desc, then rms of consecutive three-point curvature "
                      "differences asc; a candidate with at most MAX_SHARED = 1 hit already on kept candidates is kept "
                      "whole, otherwise its already-used hits are removed (trim) and it is kept if >= 5 hits remain")
    c["fit"] = ("after ambiguity resolution: weighted Karimaki circle fit in the centroid frame + weighted linear z(s); "
                "per-hit sigma_rphi / sigma_z from offset4d.constants (space points 0.73 / 18.5 mm). Outlier rejection: if "
                "chi2/ndf > 10, the one hit whose removal lowers the chi2 most (leave-one-out refit) is removed if >= 5 hits "
                "remain; at most one hit per candidate; hit counts and chi2/ndf are those after the removal")
    c["tuning"] = {
        "sets": "signal g = 0-49 (full-LRT, S0 and S3b), ttbar events 0-24 (full-prompt, S0); the test set was not opened",
        "evidence": {rel(p): sha(p) for p in sorted(TUN.glob("*_summary.*"))},
        "diagnosis": ("S0 losses vs S3b: the true candidate exists before the ambiguity resolution (purity 0.6-1.0) but is "
                      "rejected because long junk candidates (9-10 hits, purity 0.1-0.2), ranked first by hit count, each "
                      "take one of its hits (window g = 4: 9 of 9 losses)"),
        "variants_signal_30_windows_S0_vs_S3b": {
            "v1 (prototype)": "all-candidate eff 0.760 vs 0.870; S3b-not-S0 58 particles, S0-not-S3b 8",
            "v1 + trim": "0.793 vs 0.881; 50 / 10",
            "v1 + trim + 1 outlier (frozen)": "0.789 vs 0.884; 51 / 8; S0 WP1 0.600 / fake 0.077 (prototype 0.521 / 0.096)",
            "v1 + trim + 2 outliers": "S0 WP1 0.659 / fake 0.171 (rejected: doubles the signal fake rate)",
            "v2 walk (curvature + cot theta following, any state)": "0.712 vs 0.788 on 10 windows (rejected)",
            "fit-ordered ambiguity (chi2/ndf < 5, 10, 30, 100 first)": "S0 0.733-0.781 with WP1 fake 0.20-0.48 (rejected)",
            "max_shared = 2": "more kept junk, no efficiency gain (rejected)"},
        "signal_50_windows_S0_vs_S3b": {
            f'{r["control"]} {r["variant"]}': {"eff_all": round(r["eff_all"], 4), "den": r["den"],
                                               "WP1_eff_fake_dfake": [round(x, 4) for x in r["WP1"][:3]],
                                               "best_eff_at_dfake_le_5pct": r["best"]["dfake5"]}
            for r in json.loads((TUN / "explore4_50w_summary.json").read_text())["rows"]},
        "signal_50_windows_S3b_not_S0_vs_S0_not_S3b": json.loads((TUN / "explore4_50w_summary.json").read_text())["nesting"],
        "residual_gap": ("the frozen chain closes about a tenth of the S0-S3b gap on 50 windows (0.747 -> 0.763 vs S3b "
                         "0.865); the rest is the extra combinatorial junk competing in the ambiguity resolution without "
                         "timing, reported as such rather than tuned away on the test set"),
        "ttbar_prompt_parity_25_events": {"frozen_WP1": [round(tt1["WP1"][0], 4), round(tt1["WP1"][1], 4)],
                                          "frozen_best_eff_at_total_fake_le_5pct": tt1["best"]["fake5"],
                                          "prototype_WP1": [0.803, 0.054],
                                          "acts_ckf_pt_gt1_absd0_lt3": [acts["eff"], acts["fake"]],
                                          "note": "our fake rate counts every kept candidate passing the cut (any pT, d0); "
                                                  "the ACTS rate counts ACTS tracks with pT > 1 GeV, |d0| < 3 mm"},
        "pt5_fix": ("pT > 5 GeV large chi2 = one or two wrong outer hits on otherwise clean tracks (Karimaki fit, hit "
                    "order and weights verified: clean candidates chi2/ndf ~ 0.1, ~1% pT resolution); the rest is "
                    "forward tracks with endcap pixels only (lever arm <= 106 mm). ttbar 0-4, true-matched (purity >= "
                    "0.75, >= 7 hits) pT > 5: chi2/ndf > 10 7.4% -> 3.0%, |dpT/pT| > 20% 15.8% -> 11.1%; "
                    "tests/test_phase2.py::test_fit_all_clean_rejects_wrong_outer_hit")}
    c["working_points"] = {
        "frontier": "primary result: min_hits {5, 6, 7, 8} x chi2/ndf max {2, 5, 10, 30, 100, inf}, purity 0.50 and 0.75",
        "WP1": {"min_hits": 7, "chi2ndf_max": 10.0, "rule": "ttbar-anchored, applied unchanged to the signal and every "
                "scenario; report efficiency and total fake rate",
                "tuning_values": {"ttbar_S0_eff_fake": [round(tt1["WP1"][0], 4), round(tt1["WP1"][1], 4)],
                                  "signal_S0_eff_fake_dfake_50w": [round(wp1["eff"], 4), round(wp1["fake"], 4),
                                                                   round(wp1["displaced_fake"], 4)]}},
        "WP2": {"min_hits": int(h2), "chi2ndf_max": (c2 if c2 != float("inf") else "inf"),
                "rule": "fake denominator = kept candidates with reco |d0| > 3 mm; the frontier point with the highest S0 "
                        "full-LRT efficiency (purity >= 0.5) at displaced fake rate <= 5% on the 50 signal tuning windows; "
                        "fixed for every scenario; the total fake rate is tabulated as well",
                "tuning_values": {k: round(v, 4) if isinstance(v, float) else v for k, v in wp2.items()}},
        "tuning_frontier_S0_50w": [{"min_hits": k[0], "chi2ndf_max": (k[1] if k[1] != float("inf") else "inf"),
                                    **{q: round(x, 4) if isinstance(x, float) else x for q, x in v.items()}}
                                   for k, v in sorted(fr.items())]}

    # ---------------------------------------------------------------- metrics
    m = d["metrics"]
    m["frontier_grid"] = {"min_hits": [5, 6, 7, 8], "chi2ndf_max": [2, 5, 10, 30, 100, "inf"]}
    m["displaced_fake_rate"] = "kept candidates passing the cut with reco |d0| > 3 mm and purity below the threshold / those with reco |d0| > 3 mm"
    m["dual_baselines"] = ("every pair-timing gain (S2_50 ... S5, P50_gate) as paired differences against S0 and against "
                           "S0_gate on the same windows: efficiency at all / WP1 / WP2, fake rates, candidate counts "
                           "(ratios), CPU time multiples")
    m["slow_llp_bins"] = {"first_hit_delay_ns": ["-inf", 0.25, 0.5, 1.0, 2.0, "inf"], "r_prod_mm": [0, 10, 50, 100, 200, 260]}

    # ---------------------------------------------------------------- controls / slow LLP
    k = d["controls"]
    k["phase2_additions"] = {"G100_gate": "per-hit gate [-1 - 3 sigma, +2 + 3 sigma] ns at 100 ps for every hit, no pair "
                                          "test (slow-LLP control: the gate edge for strips at 100 ps, not 1 ns)",
                             "k_variants": "S3b, S4, S5 with pair test k = 4 and 5 (names <scenario>_k4.0 / _k5.0)"}
    k["dead_modules"] = ["S0_dead1", "S0_dead5 (smoke-tested; not in the 100-window production: Phase 1 addendum A has "
                         "their triplet-level result)"]
    k["slow_llp"] = {
        "status": "generated 2026-12-19 before the freeze; not analysed before the freeze (only generator-level QC)",
        "physics": "higgs_portal H -> ss, s -> b bbar, m_s = 60 GeV, c tau = 500 mm (36:tau0 = 500, mWidth 3.94654e-16); "
                   "pileup 0; 100 events",
        "generation": "colliderml 0.5.2 simulate, production pipeline-v0.3.3 commit 3c82672 checkout with the config diff, "
                      "image localhost/offset4d/sw-pr8-ddg4fix:1, 2 blocks x 50 events, seeds 20361218 + 1000 k",
        "config_diff": {"file": "data/phase2/slow_llp_hp_pu0_n100/pythia_config_slowllp.diff",
                        "sha256": sha(ROOT / "data/phase2/slow_llp_hp_pu0_n100/pythia_config_slowllp.diff")},
        "compact_stores": {"file": rel(lst), "sha256": sha(lst), "salt": "0x5260 + k"},
        "overlay": {"manifest": "data/phase2/slow_llp_overlay_manifest.npz",
                    "sha256": sha(ROOT / "data/phase2/slow_llp_overlay_manifest.npz"),
                    "rule": "the frozen v3.1 overlay rule (mu = 200, 0.7323 non-empty normalisation, without replacement), "
                            "seed 20361218; the pool excludes every pileup row of main-manifest events 0 and 400-499 (no "
                            "overlap with the test windows)", "event_keys": "200000 + g"},
        "generator_qc": {"s_beta_p16_50_84": qc["slow_llp"]["s_beta_p16_50_84"],
                         "s_decay_r_mm_p16_50_84": qc["slow_llp"]["s_decay_r_mm_p16_50_84"],
                         "daughter_hit_delay_ns_p16_50_84_95": qc["slow_llp"]["hit_delay_ns_p16_50_84_95"],
                         "hit_frac_delay_gt_2ns": round(qc["slow_llp"]["hit_frac_delay_gt_2ns"], 4),
                         "main_sample_hit_frac_delay_gt_2ns": round(qc["main_signal_block0"]["hit_frac_delay_gt_2ns"], 4),
                         "note": "m_s = 60 GeV from a 125 GeV H gives beta = 0.28 in the H frame; lab boosts keep the "
                                 "median beta at 0.87, so the sample is delayed mainly through its larger decay radii"},
        "measurement": "efficiency (all / WP1 / WP2) of S0, S0_gate, G100_gate, P50_gate vs S3b, S4, S5 on the 100 windows, "
                       "full and residual pipelines, binned in r_prod and in the arrival delay of the particle's first hit"}

    # ---------------------------------------------------------------- production plan
    light = ["S3b", "S3a", "S4", "S5_center", "S5", "S0_gate", "P50_gate", "S3b_gate", "S0_hw2", "G100_gate",
             "S3b_k4.0", "S3b_k5.0", "S4_k4.0", "S4_k5.0", "S5_k4.0", "S5_k5.0", "S5_jit50", "S5_jit50_recal",
             "S5_tail500", "S5_tail500_flag", "S3b_t5x", "S3b_t5x_flag", "S5_t5x", "S5_t5x_flag"]
    both = ["full", "residual"]
    d["production"] = {
        "script": "scripts/phase2/p23_produce.py (output data/phase2/production/<set>/<window>/<control>.npz + truth.npz)",
        "test": {"windows": "g = 400-499", "controls": {**{x: {"host": "windows", "pipes": both} for x in
                                                           ("S0", "S0_true_along", "S2_50")},
                                                        **{x: {"host": "mac", "pipes": both} for x in light}}},
        "slow": {"windows": "g = 0-99 (slow-LLP sample)",
                 "controls": {"S0": {"host": "windows", "pipes": both},
                              **{x: {"host": "mac", "pipes": both} for x in
                                 ("S0_gate", "G100_gate", "P50_gate", "S3b", "S4", "S5_center", "S5")}}},
        "ttbar": {"events": "j = 50-99", "controls": {x: {"host": "mac", "pipes": ["full"]} for x in
                                                      ("S0", "S0_gate", "P50_gate", "S3b", "S4", "S5")}},
        "hosts": {"windows": "x86_64, 16 numba threads; S0-like (28-34 GB peak) and S2_50 (> 12 GB)",
                  "mac": "Apple M4 16 GB, 8 numba threads, nohup caffeinate -i; code and inputs synced with sha256 checks"},
        "cross_host": "2 test windows (g = 400, 401) of S3b and S5 run on both hosts: integer arrays identical, floats within "
                      "1e-9 relative; full sha256 provenance list of every production file",
        "timing_benchmark": "Windows only, 10 test windows g = 400-409, 16 threads, one process per scenario and nothing else "
                            "of ours running; stages prep / emit / chain / ambiguity / fit; candidate counts are primary"}
    d["compute"]["production"] = "see production"
    d["compute"]["memory_note"] += ("; frozen chain smoke run (tuning window g = 1): S0 19.9 GB, S3b 4.8 GB, S3b_k5 7.9 GB, "
                                    "S0_gate 6.5 GB (Mac)")

    # ---------------------------------------------------------------- frozen hashes
    code = ["src/offset4d/" + f for f in ("chain.py", "fit.py", "p2run.py", "spacepoints.py", "controls.py", "strips.py",
                                          "constants.py", "timing.py", "scenarios_p1.py", "p1event.py", "window.py",
                                          "truth.py", "io.py", "signal.py", "env.py")] + ["scripts/phase2/p23_produce.py"]
    d["frozen_code_sha256"] = {f: sha(ROOT / f) for f in code}
    inputs = ["outputs/phase2/calibration/map_cal_sp.npz", "outputs/phase2/calibration/ec_ls_geometry.npz",
              "data/phase1/overlay_manifest.npz", "data/phase2/slow_llp_overlay_manifest.npz", rel(lst),
              "data/phase1/ttbar_pu200_n100/tracks/train-00000-of-01000.parquet"]
    d["frozen_input_sha256"] = {f: sha(ROOT / f) for f in inputs}

    PRE.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    h = sha(PRE)
    Path(str(PRE) + ".sha256").write_text(f"{h}  prereg_phase2_v1.json\n")
    print("frozen", h)
    print("WP2:", h2, c2, wp2)
    print("WP1 (signal S0 50w):", wp1)


if __name__ == "__main__":
    main()
