"""Phase 2 tables -> outputs/phase2/phase2_tables.md (from phase2_metrics_body.json, phase2_timing.json, crosscheck/).

Every efficiency is purity >= 0.5 on the full denominator unless stated; brackets are 95% window-bootstrap intervals
(seed [20261218, 0xB007], 1000 resamples).  Paired differences are X - reference on the same windows, with the numbers
of particles found by X and not by the reference / by the reference and not by X.
Env (dry runs only): P24_BODY, P24_TIMING, P24_TABLES.  Usage: python -I scripts/phase2/p24_tables.py
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BODY = json.loads(Path(os.environ.get("P24_BODY", ROOT / "outputs/phase2/phase2_metrics_body.json")).read_text())
TP = Path(os.environ.get("P24_TIMING", ROOT / "outputs/phase2/phase2_timing.json"))
TIMING = json.loads(TP.read_text()) if TP.exists() else None
XH = ROOT / "outputs/phase2/crosscheck/crosshost.json"
MG = ROOT / "outputs/phase2/crosscheck/merge_check.json"
OUT = Path(os.environ.get("P24_TABLES", ROOT / "outputs/phase2/phase2_tables.md"))
PRE = json.loads((ROOT / "configs/prereg_phase2_v1.json").read_text(encoding="utf-8"))
WP = PRE["chainer"]["working_points"]
ORDER = ["S0", "S0_true_along", "S2_50", "S3b", "S3a", "S4", "S5_center", "S5", "S0_gate", "P50_gate", "S3b_gate",
         "G100_gate", "S0_hw2", "S3b_k4.0", "S3b_k5.0", "S4_k4.0", "S4_k5.0", "S5_k4.0", "S5_k5.0", "S5_jit50",
         "S5_jit50_recal", "S5_tail500", "S5_tail500_flag", "S3b_t5x", "S3b_t5x_flag", "S5_t5x", "S5_t5x_flag"]
DESC = {"S0": "no timing", "S0_true_along": "no timing, true along-strip position", "S2_50": "pixels 50 ps",
        "S3b": "pixels 50 ps + strips 1 ns", "S3a": "pixels 50 ps + short strips 0.5 ns", "S4": "100 ps everywhere",
        "S5_center": "30 ps everywhere, strip centre", "S5": "30 ps everywhere", "S0_gate": "per-hit gate only (S3b resolutions)",
        "P50_gate": "pixel 50 ps pairs + gate", "S3b_gate": "S3b pairs + gate", "G100_gate": "per-hit gate at 100 ps",
        "S0_hw2": "ideal window [-1, +2] ns", "S3b_k4.0": "S3b, k = 4", "S3b_k5.0": "S3b, k = 5", "S4_k4.0": "S4, k = 4",
        "S4_k5.0": "S4, k = 5", "S5_k4.0": "S5, k = 4", "S5_k5.0": "S5, k = 5", "S5_jit50": "S5 + 50 ps jitter",
        "S5_jit50_recal": "S5 + 50 ps jitter, recalibrated", "S5_tail500": "S5 + 500 ps tail",
        "S5_tail500_flag": "S5 + 500 ps tail, flagged", "S3b_t5x": "S3b, 5x tails", "S3b_t5x_flag": "S3b, 5x tails, flagged",
        "S5_t5x": "S5, 5x tails", "S5_t5x_flag": "S5, 5x tails, flagged"}


def f3(t, pct=False):
    if t is None or t[0] is None or t[0] != t[0]:
        return "–"
    k = 100.0 if pct else 1.0
    d = 1 if pct else 3
    return f"{t[0] * k:.{d}f} [{t[1] * k:.{d}f}, {t[2] * k:.{d}f}]"


def num(x):
    return f"{x:,.0f}" if x >= 100 else f"{x:.2f}"


def ctls(set_name):
    have = BODY.get(set_name, {}).get("controls", {})
    return [c for c in ORDER if have.get(c)] + [c for c in have if c not in ORDER and have.get(c)]


def signal_tables(set_name, title, run="full-LRT"):
    S = BODY[set_name]
    L = [f"## {title}: {S['n_windows']} windows, {run}", "",
         f"Denominators: full {S['denominators']['full']} particles, residual {S['denominators']['residual']} particles.", "",
         "| control | scenario | eff all | eff WP1 | eff WP2 | fake WP1 | displaced fake WP1 | displaced fake WP2 | dup WP1 | kept / window |",
         "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for c in ctls(set_name):
        o = S["controls"][c].get(run)
        if not o:
            continue
        p = {pt: o["points"][pt]["pur50"]["full"] for pt in ("all", "WP1", "WP2")}
        L.append(f"| {c} | {DESC.get(c, c)} | {f3(p['all']['eff'])} | {f3(p['WP1']['eff'])} | {f3(p['WP2']['eff'])} | "
                 f"{f3(p['WP1']['fake'])} | {f3(p['WP1']['displaced_fake'])} | {f3(p['WP2']['displaced_fake'])} | "
                 f"{f3(p['WP1']['dup'])} | {num(o['counts_per_window_mean']['n_kept'])} |")
    L += ["", f"Paired efficiency differences (purity >= 0.5, full denominator), {run}; in brackets the 95% CI; then "
          "particles found by X only / by the reference only.", ""]
    for ref in ("S0", "S0_gate"):
        L += [f"### against {ref} ({DESC[ref]})", "",
              "| control | d eff all | d eff WP1 | d eff WP2 | ref / X triplets | ref / X kept |", "| :-- | --: | --: | --: | --: | --: |"]
        for c in ctls(set_name):
            o = S["controls"][c].get(run, {}).get(f"vs_{ref}")
            if not o or c == ref:
                continue
            cells = []
            for pt in ("all", "WP1", "WP2"):
                d = o[f"d_eff_{pt}_pur50_full"]
                cells.append(f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] ({d[3]} / {d[4]})")
            L.append(f"| {c} | " + " | ".join(cells) + f" | {f3(o['n_triplets_ratio_ref_over_X'])} | {f3(o['n_kept_ratio_ref_over_X'])} |")
        L.append("")
    # best efficiency at displaced fake <= 5% on the frontier grid
    L += ["Best frontier point at displaced fake rate <= 5% and <= 10% (grid min_hits x chi2/ndf max, purity >= 0.5):", "",
          "| control | eff @ dfake <= 5% (hits, chi2) | eff @ dfake <= 10% (hits, chi2) | eff @ total fake <= 5% (hits, chi2) |",
          "| :-- | --: | --: | --: |"]
    for c in ctls(set_name):
        o = S["controls"][c].get(run)
        if not o:
            continue
        cells = []
        for key, lim in (("displaced_fake", 0.05), ("displaced_fake", 0.10), ("fake", 0.05)):
            ok = [(r["pur50"]["full"]["eff"][0], r["min_hits"], r["chi2ndf_max"], r["pur50"]["full"]["eff"])
                  for r in o["frontier"] if r["pur50"]["full"][key][0] == r["pur50"]["full"][key][0]
                  and r["pur50"]["full"][key][0] <= lim]
            if ok:
                b = max(ok, key=lambda t: t[0])
                cells.append(f"{f3(b[3])} ({b[1]}, {b[2]})")
            else:
                cells.append("–")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L.append("")
    # truth bins
    for var, lab in (("abs_d0", "true |d0| [mm]"), ("r_prod", "true r_prod [mm]"), ("pt", "true pT [GeV]"),
                     ("delay_first_hit_ns", "first-hit arrival delay [ns]")):
        if set_name != "slow" and var == "delay_first_hit_ns":
            continue
        cs = [c for c in ctls(set_name) if f"{c}|{run}" in S["truth_bins"]]
        if not cs:
            continue
        rows = S["truth_bins"][f"{cs[0]}|{run}"]["all"][var]
        L += [f"Efficiency (all candidates) vs {lab}:", "",
              "| control | " + " | ".join(f"{r['lo']}–{r['hi']} (n = {r['n']})" for r in rows) + " |",
              "| :-- | " + " | ".join("--:" for _ in rows) + " |"]
        for c in cs:
            rr = S["truth_bins"][f"{c}|{run}"]["all"][var]
            L.append(f"| {c} | " + " | ".join(f3(r["eff"]) for r in rr) + " |")
        L.append("")
    cs = [c for c in ctls(set_name) if f"{c}|{run}" in S["truth_bins"]]
    if cs:
        sp = S["truth_bins"][f"{cs[0]}|{run}"]["all"]["species"]
        L += ["Efficiency by species (all / WP1):", "",
              "| control | " + " | ".join(f"{r['species']} (n = {r['n']})" for r in sp) + " |",
              "| :-- | " + " | ".join("--:" for _ in sp) + " |"]
        for c in cs:
            a = S["truth_bins"][f"{c}|{run}"]["all"]["species"]; w = S["truth_bins"][f"{c}|{run}"]["WP1"]["species"]
            L.append(f"| {c} | " + " | ".join(f"{f3(x['eff'])} / {f3(y['eff'])}" for x, y in zip(a, w)) + " |")
        L.append("")
    return L


def main():
    L = ["# Phase 2 tables", "",
         f"Frozen prereg `configs/prereg_phase2_v1.json` (sha256 {Path(str(ROOT / 'configs/prereg_phase2_v1.json') + '.sha256').read_text().split()[0]}). "
         f"WP1: >= {WP['WP1']['min_hits']} hits, chi2/ndf < {WP['WP1']['chi2ndf_max']}; WP2: >= {WP['WP2']['min_hits']} hits, "
         f"chi2/ndf < {WP['WP2']['chi2ndf_max']} (displaced fake <= 5% on the S0 tuning frontier). Efficiency: purity >= 0.5, "
         "full denominator; fake = selected candidates with purity < 0.5; displaced fake = the same among candidates with "
         "reco |d0| > 3 mm; dup = (good candidates - matched particles) / good candidates. Brackets: 95% window bootstrap.", ""]
    if "test" in BODY:
        L += signal_tables("test", "Main sample (H -> ss, m_s = 55 GeV, c tau = 100 mm, test windows g = 400-499)")
        L += signal_tables("test", "Main sample, residual run", run="residual-LRT")[:4 + 2 + len(ctls("test")) + 1]
    if "slow" in BODY:
        L += signal_tables("slow", "Slow LLP (m_s = 60 GeV, c tau = 500 mm, windows 0-99)")
    if "ttbar" in BODY:
        T = BODY["ttbar"]
        L += [f"## ttbar prompt yardstick: {T['n_events']} events (50-99), full-prompt", "",
              "| tracks | eff | fake | dup | selected / event |", "| :-- | --: | --: | --: | --: |"]
        for nm, lab in (("pt_gt1_absd0_lt3", "ACTS CKF, pT > 1 GeV, \\|d0\\| < 3 mm"), ("all", "ACTS CKF, all")):
            a = T["acts_ckf"][nm]["pur50"]
            L.append(f"| {lab} | {f3(a['eff'])} | {f3(a['fake'])} | {f3(a['dup'])} | {num(a['n_sel_per_window'])} |")
        for c, o in T["controls"].items():
            for pt, lab in (("all", "all"), ("WP1", "WP1"), ("WP1_pt_d0", "WP1, pT > 1, \\|d0\\| < 3")):
                a = o[pt]["pur50"]
                L.append(f"| {c} ({DESC.get(c, c)}), {lab} | {f3(a['eff'])} | {f3(a['fake'])} | {f3(a['dup'])} | {num(a['n_sel_per_window'])} |")
        L.append("")
    if TIMING:
        L += [f"## Timing benchmark: {len(TIMING['windows'])} test windows, one process per control, {TIMING['run']}", "",
              "| control | prep s | emit s | CA + amb s | fit s | total s | total / S0 | total / S0_gate | kept / S0 | peak GB | host load |",
              "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-- |"]
        for c in [c for c in ORDER if c in TIMING["controls"]]:
            o = TIMING["controls"][c]; s = o["s_per_window_mean"]
            rr, late = o.get("rerun"), o.get("windows_after_foreign_start", [])
            ld = (f"re-timed ({rr['tag']}), foreign CPU max {rr['load']['foreign_cpu_pct_max']:.1f} %" if rr
                  else f"{len(late)} / {len(TIMING['windows'])} windows next to foreign job" if late else "idle")
            L.append(f"| {c} | {s['prep']:.2f} | {s['emit']:.1f} | {s['chain+ambiguity']:.1f} | {s['fit']:.2f} | {s['total']:.1f} | "
                     f"{f3(o.get('multiple_X_over_S0', {}).get('total'))} | {f3(o.get('multiple_X_over_S0_gate', {}).get('total'))} | "
                     f"{f3(o.get('multiple_X_over_S0', {}).get('n_kept'))} | {o.get('peak_gb', float('nan')):.1f} | {ld} |")
        L.append("")
        fj = TIMING.get("foreign_job")
        if fj:
            L += [f"Host load: 'idle' = original run, no foreign CPU job known while the control ran (host load was not logged then); 'windows next to foreign job' = windows that "
                  f"finished after {fj['start_local']}, when the {fj['what']}, started on the same host (its 4 workers use 4 of 32 "
                  f"logical CPUs); their times are not comparable with the idle rows.  Re-timed controls started only after two "
                  f"consecutive minutes without any foreign python process and with total CPU < 5 %.  Foreign CPU = total minus our "
                  f"process, so it includes system work done for it; the sample in which our process exits is left out (its CPU "
                  f"time can no longer be read; raw values in the log and in phase2_timing.json)."]
            for c in [c for c in ORDER if c in TIMING["controls"] and TIMING["controls"][c].get("rerun")]:
                rr = TIMING["controls"][c]["rerun"]; ck = rr["check"]; ld = rr["load"]
                L.append(f"- {c}: re-timed {ld['first']} to {ld['last']} on the idle host (foreign CPU mean "
                         f"{ld['foreign_cpu_pct_mean']:.2f} %, max {ld['foreign_cpu_pct_max']:.2f} % of all logical CPUs, "
                         f"{ld['samples_15s']} samples of 15 s; samples with a foreign python process: {ld['samples_with_foreign_python']}); "
                         f"old files in data/phase2/timing_superseded/{rr['tag']}/; new vs old: every array and count "
                         f"{'identical' if ck['identical_apart_from_times'] else 'DIFFERENT: ' + '; '.join(ck['differences'][:5])}, "
                         f"total time {ck['new_mean_s']:.1f} vs {ck['old_mean_s']:.1f} s per window (new / old {ck['new_over_old']:.3f}); "
                         f"original windows next to the foreign job: {len(rr['original_windows_after_foreign_start'])}; "
                         f"attempt {rr['attempt']}, guard max {rr['guard']['max']:.2f} "
                         f"({'accepted' if rr['guard']['accepted'] else 'NOT ACCEPTED'}).")
                for at in rr["earlier_attempts"]:
                    L.append(f"  - attempt {at['attempt']} {at['outcome']} ({at['n_windows']} windows, arrays "
                             f"{'identical' if at['arrays_identical'] else 'DIFFERENT'}, guard max {at['guard']['max']:.2f}, "
                             f"{at['guard']['n_over']} of {at['guard']['n']} chain runs over the limit, total / original "
                             f"{at['over_original']:.3f}), kept in {at['dir']}/.")
            gd = TIMING.get("guard")
            if gd:
                L += ["", f"Guard: the chain stage is almost single-threaded and takes 1.5-1.7 times longer when Windows places it on "
                      f"E cores (pinning test, data/phase2/timing_diag/).  Chain time over a trend in triplets and links, fitted on the "
                      f"{len(gd['clean_controls'])} clean original controls ({gd['n']} runs, {gd['clean_rel_min']:.2f}-"
                      f"{gd['clean_rel_max']:.2f}), must stay <= {gd['limit']} in all 20 runs of a rerun; otherwise the whole control is "
                      f"timed again (at most 3 times).  Rule fixed after attempt 1 of S0_hw2 had shown the jump and before the accepted reruns."]
            L.append("")
    if XH.exists():
        x = json.loads(XH.read_text())
        e = x["extended"]
        reg = ", ".join(f"{k[:-4]} {'agree' if v else 'DIFFER'}" for k, v in x["registered"]["pairs"].items())
        L += [f"## Cross-host check: {x['n_pairs']} file pairs ({x['n_cross_host_pairs']} Windows vs Mac)", "",
              f"Registered check (prereg production.cross_host: g = 400, 401 of S3b and S5; integer arrays identical, floats "
              f"within 1e-9 relative, meta counts equal): **{'PASS' if x['registered_agree'] else 'FAIL'}** ({reg}).", "",
              f"Extended check (every control on g = 400-409, the Windows timing run against the production file): "
              f"{e['strict_agree']} / {e['n_pairs']} control pairs agree under the same rule; the other "
              f"{e['float_only_differences']} differ only in stored float32 values ({e['float_values_differ']} values in all, "
              f"at most {e['max_ulp']:.0f} float32 ULP, max rel. {e['max_rel_float']:.1e}); integer arrays and meta counts identical "
              f"in every pair: {e['int_and_counts_agree_all']}; analysis cut decisions changed (chi2/ndf, reco |d0|, reco pT "
              f"thresholds): {e['cut_flips']}.", "",
              "| control | strict agree / windows | float-only differences | float values differing | max ULP | cut flips | hosts | max rel. float diff |",
              "| :-- | --: | --: | --: | --: | --: | :-- | --: |"]
        for c, s in x["summary"].items():
            ps = [v for k, v in x["pairs"].items() if k.split("/")[1][:-4] == c]
            nf = sum((not v["agree"]) and v.get("int_and_counts_agree", True) for v in ps)
            nv = sum(v.get("n_float_values_differ", 0) for v in ps)
            mu = max((v.get("max_ulp", 0.0) for v in ps), default=0.0)
            cf = sum(v.get("cut_flips") or 0 for v in ps)
            L.append(f"| {c} | {s['agree']} / {s['windows']} | {nf} | {nv} | {mu:.0f} | {cf} | {', '.join(s['hosts']) or 'Windows (same file)'} "
                     f"| {s['max_rel_float']:.1e} |")
        L.append("")
    if MG.exists():
        m = json.loads(MG.read_text())
        fd = "; ".join(f"{k}: {v['values']} values in {v['windows']} windows, max rel. {v['max_rel']:.1e}"
                       for k, v in m.get("truth_float_diffs", {}).items())
        L += [f"Merge of the Mac production ({m.get('rule', '')}): truth files compared {m['truth_compared']}, bit-identical "
              f"{m.get('truth_bit_identical', 'n/a')}, the rest within the rule ({fd}); truth files copied {m['truth_copied']}; "
              f"control files taken from the Mac {m.get('controls_from_mac', m['controls_moved'])}; problems: {len(m['problems'])}.", ""]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT, len(L), "lines")


if __name__ == "__main__":
    main()
