"""Reproduce the Plan B revision numbers from the frozen and isolated outputs.

    python -B -I scripts/phase2_exploratory/plan_b/plan_b_numbers.py

Use --frozen-only to audit the frozen results while exploratory jobs are running.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontiers import (BASE, COMBINED, GRIDS, LOCAL, MATRIX, OUT, ROBUST, ROOT, bootstrap, candidate_file,
                       candidates, ci, counts, fixed, main_track_fits, n_truth, optimize, paired, ratio, read,
                       residual_and_robustness, truth)
import numpy as np

from slow_delay import slow


def seed_denominators():
    sys.path.insert(0, str(ROOT / "src"))
    from offset4d.scenarios_p1 import GROUP_A, Layout

    layout = Layout(GROUP_A)
    selected = ("S0", "S3b", "S4")
    cuts = ("z0_500", "strict_eligibility")
    windows = ("500", "100_control", "100_test")
    rows = {k: {**{j: np.zeros(5, int) for j in cuts}, "true_seeds": np.zeros(4, int)} for k in windows}
    for g in range(500):
        with np.load(ROOT / f"data/phase1/events/sig_{g:03d}.npz") as data:
            d, pt, n, r, z0, pos, words = [data[k] for k in ("d_abs_d0", "d_pt", "d_nlayers", "d_r_prod", "d_z0", "seed_prow", "seed_maskA")]
        bits = [layout.bit(c, "full", "LRT") for c in selected]
        accepted = [((words[:, k // 64] >> (k % 64)) & 1).astype(bool) for k in bits]
        covered = [np.isin(np.arange(len(d)), pos[x]) for x in accepted]
        displaced = (d >= 30) & (d <= 300) & (pt > 1)
        zcut = np.abs(z0) <= 500
        fid = displaced & (n >= 5) & (r <= 260)
        any_seed = np.isin(np.arange(len(d)), pos)
        seed = (displaced & zcut)[pos]
        for k, take in zip(windows, (True, g % 5 == 0, g >= 400)):
            if not take:
                continue
            for name, s in zip(cuts, (fid & zcut, fid)):
                rows[k][name] += [s.sum(), (s & any_seed).sum(), *((s & found).sum() for found in covered)]
            rows[k]["true_seeds"] += [seed.sum(), *((seed & keep).sum() for keep in accepted)]
    return {k: {j: a.tolist() for j, a in row.items()} for k, row in rows.items()}


def combined_quality():
    """Check that the new control changes only the timing selections."""
    summaries = {}
    for label, gs, pipes in (("test", range(400, 500), ("full-LRT", "residual-LRT")),
                             ("slow", range(100), ("full-LRT",))):
        total = {pipe: np.zeros(3, dtype=np.int64) for pipe in pipes}
        for g in gs:
            metadata = []
            for c in ("G100_gate", "S4", COMBINED):
                with np.load(candidate_file(label, g, c)) as data:
                    metadata.append(json.loads(str(data["meta"])))
            gate, pairs, both = metadata
            assert both["threads"] == 16, (label, g)
            assert all(gate[k] == pairs[k] == both[k] for k in ("n_rows", "n_sp")), (label, g)
            assert both["keep_frac"] == gate["keep_frac"], (label, g)
            for pipe in pipes:
                ns = [x["runs"][pipe]["n_triplets"] for x in metadata]
                assert ns[2] <= min(ns[:2]), (label, g, pipe, ns)
                total[pipe] += ns
        summaries[label] = {"windows_checked": len(gs), "order": ["G100_gate", "S4", COMBINED],
                            "triplets_by_pipeline": {k: v.tolist() for k, v in total.items()}}
    return summaries


def timing(frozen):
    original = read(OUT.parent / "b2_cpu_seconds/b2_summary.json")
    ret = {c: {k: original["controls"][c][k] for k in ("t1", "t16")} for c in ("S0", "S0_gate", "S4")}
    if frozen:
        return ret
    folder = OUT / "cpu_timing"
    load = (folder / "host_load.tsv").read_text(encoding="utf-8").splitlines()
    all_samples = [line.split("\t") for line in load]
    sample_bt = bootstrap(10)
    latest = {}
    for c in ("S0", "S0_gate", "S4", "G100_gate", COMBINED):
        for t in (1, 16):
            if c in ret:
                orig = OUT.parent / f"b2_cpu_seconds/t{t}"
                latest[t, c] = np.asarray([read(orig / f"g{g}_{c}.json")["cpu_s"] for g in range(400, 410)])
    for c in ("G100_gate", COMBINED):
        run = ret[c] = {}
        for t in (1, 16):
            final, initial = [], []
            for g in range(400, 410):
                stem = folder / f"t{t}/g{g}_{c}_run1.json"
                first = read(stem)
                initial.append(first)
                second = stem.with_name(stem.name.replace("run1", "run2"))
                final.append(read(second) if first["sys_share"] > .1 else first)
            latest[t, c] = np.array([x["cpu_s"] for x in final])
            runs = {s[0] for s in all_samples if s[0].startswith(f"{c}#t{t}#")}
            samples = [[x for x in all_samples if x[0] == run_id] for run_id in sorted(runs)]
            # The first poll may start before the worker is classified. The
            # last may finish after it exits. Preserve the raw margins too.
            interior = [s for batch in samples for s in batch[1:-1]]
            edges = [s for batch in samples for s in batch[:1] + batch[-1:]]
            foreign = np.array([float(x[4].split()[1]) for x in interior])
            run[f"t{t}"] = dict(cpu_mean=float(np.mean(latest[t, c])), peak_gb=max(x["peak_gb"] for x in final),
                                user_mean=float(np.mean([x["total"]["user"] for x in final])),
                                wall_mean=float(np.mean([x["total"]["wall"] for x in final])),
                                startup_idle_cpu_max_percent=sorted({x["startup_idle_cpu_max_percent"] for x in final}),
                                cpu_stage_mean={s: float(np.mean([x["stages"][s]["user"] + x["stages"][s]["sys"] for x in final]))
                                                for s in ("prep", "emit", "chain", "finish")},
                                reruns=[x["g"] for x in final if x["attempt"] == 2],
                                still_flagged=[x["g"] for x in final if x["sys_share"] > .1],
                                load=dict(samples=len(foreign), foreign_mean=float(foreign.mean()) if len(foreign) else None,
                                          foreign_max=float(foreign.max()) if len(foreign) else None,
                                          raw_edge_max=max((float(x[4].split()[1]) for x in edges), default=None),
                                          samples_foreign_python=sum(int(x[5].split()[1]) > 0 for x in interior)),
                                cpu_mean_first=float(np.mean([x["cpu_s"] for x in initial])))
    ret["ratios"] = {}
    for a, b in (("G100_gate", "S4"), ("G100_gate", COMBINED), ("S0", "G100_gate"), ("S0", COMBINED)):
        ret["ratios"][f"{a}/{b}"] = {}
        for t in (1, 16):
            x, y = latest[t, a], latest[t, b]
            ret["ratios"][f"{a}/{b}"][f"t{t}"] = [float(x.sum() / y.sum()), *ci(ratio(sample_bt @ x, sample_bt @ y))]
    return ret


def overlay(frozen):
    folder = OUT / "overlay_closure"
    raw = read(folder / "hit_census.json")
    hits = np.sum([x["hits"] for x in raw], axis=0)
    removals = {}
    for c in ("S0_gate", "G100_gate"):
        removed = np.sum([x["removals"][c] for x in raw], axis=0)
        removals[c] = dict(counts=removed.tolist(), own_fraction=float(removed[:2].sum() / removed.sum()),
                           oot_fraction=float(removed[2:].sum() / removed.sum()), removed=int(removed.sum()),
                           keep_fraction=float(1 - removed.sum() / hits.sum()),
                           oot_rejection=float(removed[2:].sum() / hits[2:].sum()))
    result = dict(hits=hits.tolist(), total=int(hits.sum()), removed=removals, negative_signal=sum(x["negative_own_signal"] for x in raw),
                  negative_pileup=sum(x["negative_own_pileup"] for x in raw),
                  negative_signal_at_or_after_collision=sum(x["negative_signal_at_or_after_collision"] for x in raw),
                  negative_signal_t0_nonnegative=sum(x["negative_own_signal"] for x in raw if x["signal_collision_time_ns"] >= 0),
                  negative_share=float(hits[0] / hits.sum()), donor_share=float(hits[2:].sum() / hits.sum()),
                  donor_2plus_share=float(hits[3:].sum() / hits[2:].sum()))
    if frozen:
        return result
    scope = read(folder / "scope.json")
    gs = scope["windows"]
    result["scope"] = scope
    tr = [truth("test", g) for g in gs]
    measurements = [read(folder / f"g{g:03d}/diagnostics.json") for g in gs]
    bt, block = bootstrap(len(gs)), bootstrap(len(gs), block=5)
    modes = ("single", "multi", "own")
    conditions = ("S0", "S0_gate", "G100_gate", "S4", COMBINED)
    picked = {}
    result["measurements"], result["comparisons"] = {}, {}
    for mode in modes:
        mm = [x[mode]["occupancy"] for x in measurements]
        hist = np.sum([np.pad(x["hist"], (0, max(len(t["hist"]) for t in mm) - len(x["hist"]))) for x in mm], axis=0)
        mh = np.repeat(np.arange(len(hist)), hist)
        xp = result["measurements"][mode] = dict(occupancy_q95_q99=np.percentile(mh, [95, 99]).tolist(),
            occupancy_max=int(mh.max()), occupancy_tail_ge30=float(np.mean(mh >= 30)),
            hits_per_window=float(np.mean([x["total_hits"] for x in mm])),
            mean_hits_per_layer=np.mean([x["hits_per_layer"] for x in mm], axis=0).tolist(),
            modules_ge30_per_layer=np.sum([x["modules_per_layer_ge30"] for x in mm], axis=0).tolist(),
            pair_hist=np.sum([x[mode]["pair_hist"] for x in measurements], axis=0).tolist(), tracks={})
        for c in conditions:
            files = [candidate_file("test", g, c, overlay=mode) for g in gs]
            rows = [candidates(p) for p in files]
            triplets = []
            for p in files:
                with np.load(p) as data:
                    triplets.append(json.loads(str(data["meta"]))["runs"]["full-LRT"]["n_triplets"])
            record = xp["tracks"][c] = dict(sum_triplets=int(sum(triplets)), mean_triplets=float(np.mean(triplets)))
            for label, local in (("global", False), ("local", True)):
                arr = np.stack([counts(t, row, .5, local=local) for t, row in zip(tr, rows)])
                den = n_truth(tr, local=local)
                record[label], picked[mode, c, label] = optimize(arr, den, GRIDS["24"], bt)
                record[label + "_WP2"], _ = fixed(arr, den, bt)
        n_trip = xp["tracks"]["S0"]["sum_triplets"]
        for record in xp["tracks"].values():
            record["fraction_triplets_removed"] = 1 - record["sum_triplets"] / n_trip
    baseline = np.asarray(result["measurements"]["single"]["pair_hist"], float)
    baseline /= baseline.sum()
    for summary in result["measurements"].values():
        density = np.asarray(summary["pair_hist"], float)
        density /= density.sum()
        summary["pair_total_variation_from_single"] = float(np.abs(density - baseline).sum() / 2)
        edges = scope["pair_edges_ns"]
        summary["pair_fraction_in_minus1_plus1_ns"] = float(density[edges.index(-1) + 1:edges.index(1) + 1].sum())
    contrasts = [("multi", c, "single", c) for c in conditions]
    contrasts += [(mode, a, mode, b) for mode in modes for a, b in (
        ("S0_gate", "S0"), ("G100_gate", "S0"), ("S4", "S0"), (COMBINED, "S0"), (COMBINED, "G100_gate"), ("S4", "G100_gate"))]
    for m, a, n, b in contrasts:
        for label, local in (("global", False), ("local", True)):
            x, y = picked[m, a, label], picked[n, b, label]
            if x is not None and y is not None:
                den = n_truth(tr, local=local)
                pair = paired(x, y, den, bt)
                pair["block5_fixed_ci95"] = ci(ratio(block @ (x[0] - y[0]), block @ den))
                xstats, ystats = [result["measurements"][q]["tracks"][r][label] for q, r in ((m, a), (n, b))]
                pair["fake_rate_diff"] = xstats["fake_rate"] - ystats["fake_rate"]
                result["comparisons"][f"{m}/{a}-{n}/{b}/{label}"] = pair
    return result


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%" if value is not None else "—"


def interval(pair, digits=2, scale=100):
    return "[" + ", ".join(f"{scale * x:+.{digits}f}" for x in pair) + "]" if pair else "—"


def table(lines, title, headings, rows):
    lines.extend(["", f"## {title}", "", "| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"])
    lines.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)


def render(data):
    lines = ["# Plan B revision numbers", "", "Frozen inputs are evaluated post-hoc. Newly reconstructed controls, separate-BX overlay and fixed-z0 seeds are post-freeze exploratory.",
             "Rates pool counts across windows. The p95 fake multiplicity uses the upper empirical percentile. Intervals pair 1,000 whole-window resamples. Resample re-selection and Pr_boot(fake > 5%) are in-sample stability diagnostics."]
    tracks = data["tracks"]
    table(lines, "Main-sample 100 ps factorial comparison", ("Control", "Global 24-grid eff", "Global 480-grid eff", "Local 24-grid eff", "Local 480-grid eff", "WP2 global eff"),
          [(c, pct(gs["24"]["eff"]), pct(gs["480"]["eff"]), pct(ls["24"]["eff"]), pct(ls["480"]["eff"]), pct(gs["WP2"]["eff"]))
           for c in MATRIX if c in tracks["global"] for gs, ls in [(tracks["global"][c]["0.50"], tracks["local"][c])]])
    table(lines, "Local diagnostics at 24-point global selections", ("Control", "Global efficiency", "30–300 mm found", "Local fake / candidates", "Local fake rate", "Fake / window", "Fake p95", "Fake / window in top 5 by hit occupancy", "100–300 mm found", "100–300 mm WP2"),
          [(c, pct(tracks["global"][c]["0.50"]["24"]["eff"]), f"{r['found']}/{r['den']}", f"{r['fake']}/{r['candidates']}",
            pct(r["fake_rate"]), f"{r['fake_mean']:.2f}", f"{r['fake_p95']:.0f}", f"{r['high_occupancy_fakes_per_window']:.2f}", f"{r['high_found']}/{r['high_den']}",
            f"{rs['WP2']['high_found']}/{r['high_den']}") for c, rs in tracks["at_global"].items() for r in [rs["24"]]])
    table(lines, "Local frontier", ("Control", "Grid", "Min hits", "Max chi2/ndf", "Found", "Efficiency", "Fake / candidates", "Fake rate", "Fake / window", "Fake p95"),
          [(c, grid, *r["point"], f"{r['found']}/{r['den']}", pct(r["eff"]), f"{r['fake']}/{r['candidates']}", pct(r["fake_rate"]),
            f"{r['fake_mean']:.2f}", f"{r['fake_p95']:.0f}") for c, grids in tracks["local"].items() for grid, r in grids.items() if r is not None])
    table(lines, "Global grid, purity and fixed WP2", ("Control", "Purity", "Grid", "Min hits", "Max chi2/ndf", "Found", "Efficiency", "Fake rate", "Pr_boot > 5%"),
          [(c, q, g, *r["point"], f"{r['found']}/{r['den']}", pct(r["eff"]), pct(r["fake_rate"], 2),
            f"{r['pr_boot_fake_gt_5']:.3f}" if "pr_boot_fake_gt_5" in r else "—")
           for c, qs in tracks["global"].items() for q, gs in qs.items() for g, r in gs.items() if r])
    table(lines, "Holdout evaluation", ("Control", "Purity", "Grid", "Split", "Fold", "Eff", "Fake rate", "Fake / window"),
          [(c, q, g, split, label, pct(f["eff"], 2), pct(f["fake_rate"], 2), f"{f['fake_mean']:.2f}")
           for c, qs in tracks["global"].items() for q, gs in qs.items() for g, r in gs.items() if r and "heldout" in r
           for split, s in r["heldout"].items() for label, f in zip(("1", "2", "pooled"), [*s["folds"], s["pooled"]]) if f])
    table(lines, "Paired efficiency changes", ("Domain/purity/grid", "Contrast", "Net", "Difference (pp)", "Fixed CI (pp)", "Reselected CI (pp)"),
          [(h, c, d["net"], f"{100*d['diff']:+.2f}", interval(d["fixed_ci95"]), interval(d["reselected_ci95"]))
           for h, con in tracks["paired"].items() for c, d in con.items()])
    table(lines, "Hybrid gate gain divided by pairs gain", ("Purity/grid", "Ratio", "Fixed interval", "Reselected interval"),
          [(k, pct(r["ratio"]), interval(r["fixed_ci95"]), interval(r["reselected_ci95"])) for k, r in tracks["gate_gain_ratio"].items()])
    table(lines, "Slow sample", ("Hit order", "Bin", "Particles", "Windows", "Largest window", "Choice", "Control", "Found"),
          [(order, zone, r["den"], r["windows"], r["max_window"], wp, c, a) for order in ("nearest", "earliest") for zone, r in data["slow"][order].items()
           for wp in ("all", "WP2", "24", "480") for c, a in r[wp]["found"].items()])
    table(lines, "Slow-sample paired gains", ("Hit order", "Bin", "Choice", "Contrast", "Difference (pp)", "95% interval (pp)"),
          [(order, zone, wp, c, f"{p['pp']:+.1f}", interval(p["ci95_pp"], digits=1, scale=1))
           for order in ("nearest", "earliest") for zone, r in data["slow"][order].items()
           for wp in ("all", "WP2", "24", "480") for c, p in r[wp]["paired"].items()])
    table(lines, "Slow arrival-residual decomposition", ("Hit order", "Bin", "With mother", "Mean residual (ns)", "Collision time", "Mother flight", "Mother subluminal excess", "Downstream excess", "Geometry"),
          [(order, zone, r["components"]["n"], f"{r['components']['residual_mean_ns']:.3f}", *(f"{n:.3f}" for n in r["components"]["mean"].values()))
           for order in ("nearest", "earliest") for zone, r in data["slow"][order].items()])
    table(lines, "Signed shares of the arrival residual", ("Hit order", "Bin", "Collision", "Mother subluminal excess", "Downstream excess", "Geometry"),
          [(order, zone, *(pct(r["components"]["signed_fraction"][k], 2) for k in (
              "collision_time_ns", "mother_slow_excess_ns", "downstream_excess_ns", "geometry_ns")))
           for order in ("nearest", "earliest") for zone, r in data["slow"][order].items()])
    table(lines, "Seed denominators", ("Sample", "Population", "Denominator", "Reference", "No timing", "Hybrid pairs", "100 ps pairs"),
          [(w, p, a[0], a[1], *(f"{n} ({pct(n / a[0], 2)})" for n in a[2:])) if p != "true_seeds" else
           (w, p, a[0], "—", *(f"{n} ({pct(n / a[0], 2)})" for n in a[1:]))
           for w, populations in data["seeds"].items() for p, a in populations.items()])
    table(lines, "Residual hit subset", ("Control", "Choice", "Found", "Efficiency", "Fake rate", "Fake / window"),
          [(c, wp, f"{r['found']}/{r['den']}", pct(r["eff"]), pct(r["fake_rate"], 2), f"{r['fake_mean']:.2f}")
           for c, rr in data["residual"].items() for wp, r in rr.items()])
    table(lines, "Track robustness", ("Systematic", "Control", "WP2 found", "WP2 efficiency", "WP2 fake", "Frontier found", "Frontier efficiency", "Frontier fake"),
          [(effect, c, r["WP2"]["found"], pct(r["WP2"]["eff"][0], 2), pct(r["WP2"]["displaced_fake"][0], 2),
            r["24"]["found"], pct(r["24"]["eff"][0], 2), pct(r["24"]["displaced_fake"][0], 2))
           for effect, rows in data["robustness"].items() for c, r in rows.items() if isinstance(r, dict)])
    lines.append(f"\nCalibrated offset minus nominal WP2: {100 * data['robustness']['ideal_30ps_offset']['treated_minus_nominal_WP2']:+.2f} pp.")
    table(lines, "CPU and memory", ("Control", "Threads", "CPU s", "Wall s", "Peak GiB"),
          [(c, t[1:], f"{r['cpu_mean']:.1f}", f"{r['wall_mean']:.1f}", f"{r['peak_gb']:.1f}")
           for c, rr in data["timing"].items() if c != "ratios" for t, r in rr.items()])
    if "ratios" in data["timing"]:
        table(lines, "Same-host CPU ratios", ("Contrast", "Threads", "Ratio", "Paired 95% interval"),
              [(name, t[1:], f"{v[0]:.2f}", interval(v[1:], scale=1)) for name, tts in data["timing"]["ratios"].items() for t, v in tts.items()])
        lines.append("\nLoad summaries use interior samples. The startup and exit samples are retained in the host log and can misattribute worker CPU before process classification or after exit.")
        table(lines, "New timing load and repeats", ("Control", "Threads", "Startup host % ceiling", "Interior samples", "Mean foreign CPU %", "Max foreign CPU %", "Raw edge max %", "Samples with foreign Python", "Retimed windows", "Final system >10%"),
              [(c, t[1:], ", ".join(f"{n:g}" for n in r["startup_idle_cpu_max_percent"]), r["load"]["samples"],
                f"{r['load']['foreign_mean']:.1f}" if r["load"]["foreign_mean"] is not None else "—",
                f"{r['load']['foreign_max']:.1f}" if r["load"]["foreign_max"] is not None else "—",
                f"{r['load']['raw_edge_max']:.1f}" if r["load"]["raw_edge_max"] is not None else "—",
                r["load"]["samples_foreign_python"], ", ".join(map(str, r["reruns"])) or "none",
                ", ".join(map(str, r["still_flagged"])) or "none")
               for c in ("G100_gate", COMBINED) for t, r in data["timing"][c].items()])
    o = data["overlay"]
    lines.append(f"\n{sum(o['hits']):,} hits, {o['hits'][0]:,} negative ({pct(o['negative_share'], 2)}). "
                 f"{o['negative_signal']:,} own-signal negative hits, {o['negative_signal_at_or_after_collision']:,} at or after a negative vertex time; "
                 f"{o['negative_pileup']:,} own pile-up negative hits. Donor share {pct(o['donor_share'], 2)}, multi-BX share {pct(o['donor_2plus_share'], 2)} among donor hits.")
    table(lines, "Per-hit gate removals by source", ("Control", "Removed", "Retained", "Own origin", "Donor origin", "Donor rejection"),
          [(c, f"{r['removed']:,}", pct(r["keep_fraction"], 2), pct(r["own_fraction"], 2), pct(r["oot_fraction"], 2), pct(r["oot_rejection"], 2))
           for c, r in o["removed"].items()])
    if "scope" in o:
        table(lines, "Separate-BX closure", ("Window type", "Hits/window", "Occ p95", "Occ p99", "Max", "Modules >=30 hits", "Pair hist. total variation", "Pair residual within ±1 ns"),
              [(m, f"{r['hits_per_window']:.1f}", *r["occupancy_q95_q99"], r["occupancy_max"], pct(r["occupancy_tail_ge30"], 2),
                f"{r['pair_total_variation_from_single']:.4f}", pct(r["pair_fraction_in_minus1_plus1_ns"], 2))
               for m, r in o["measurements"].items()])
        table(lines, "OOT reconstruction", ("Window type", "Control", "Triplets/window", "Removed", "Global eff", "Global fake", "Local eff", "Local fake"),
              [(m, c, f"{r['mean_triplets'] / 1e6:.2f} M", pct(r["fraction_triplets_removed"]),
                *(pct(r[k][v]) if r[k] else "—" for k in ("global", "local") for v in ("eff", "fake_rate")))
               for m, s in o["measurements"].items() for c, r in s["tracks"].items()])
        table(lines, "Paired OOT changes", ("Contrast", "Efficiency difference (pp)", "Fake difference (pp)", "Fixed 95% interval", "Reselected 95% interval", "Contiguous 5-window block interval"),
              [(k, f"{100*r['diff']:+.2f}", f"{100*r['fake_rate_diff']:+.2f}", interval(r["fixed_ci95"]),
                interval(r["reselected_ci95"]), interval(r["block5_fixed_ci95"])) for k, r in o["comparisons"].items()])
    if "seed_geometry" in data:
        geom = data["seed_geometry"]
        lines.append(f"\nFixed-z0 decomposition on {len(geom['windows'])} control windows.")
        table(lines, "Seed geometry", ("Acceptance", "Inner four edges", "All support", "All triplets"),
              [(m, *(f"{n:.2f}" for n in geom[m]["over_prompt"])) for m in ("prompt", "transverse_only", "lrt")])
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen-only", action="store_true")
    p.add_argument("--output-dir", type=Path, default=OUT)
    a = p.parse_args()
    target = a.output_dir.resolve()
    assert target.is_relative_to(OUT), "Keep output under the isolated exploration folder"
    controls = [c for c in LOCAL if not (a.frozen_only and c == COMBINED)]
    matrix = [c for c in MATRIX if c in controls]
    residual, robustness = residual_and_robustness([c for c in ("S0", "S0_gate", "S3b", "G100_gate", "S4", COMBINED) if c in controls])
    data = dict(tracks=main_track_fits(controls), slow=slow(matrix), seeds=seed_denominators(), residual=residual,
                robustness=robustness, overlay=overlay(a.frozen_only), timing=timing(a.frozen_only))
    if not a.frozen_only:
        data["seed_geometry"] = read(OUT / "seed_geometry/summary.json")
        data["combined_quality"] = combined_quality()
    name = "frozen_posthoc" if a.frozen_only else "plan_b_numbers"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{name}.md").write_text(render(data), encoding="utf-8")
    (target / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
