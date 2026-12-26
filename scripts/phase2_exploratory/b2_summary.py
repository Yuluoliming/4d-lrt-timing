"""POST-FREEZE EXPLORATORY (list B2): summary of b2_cpu_seconds.py -> outputs/phase2_exploratory/b2_cpu_seconds/
b2_summary.{json,md}.  Usage: python -I scripts/phase2_exploratory/b2_summary.py

Ratios are ratios of sums over the 10 windows; intervals are a bootstrap over the windows (1000 resamples, the seed of the
published timing table).  user1 = user CPU time only (no paging or other kernel work).  Windows flagged by the rule (system time > 10 %
of the CPU time, b2_rerun_flags.py) were rerun; the first measurements are kept in squeezed/ and listed here.  The load columns
come from b2_load.log; the last sample of a run is left out (our process has
exited by then and its CPU time would be counted as foreign), as in the published table.
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs/phase2_exploratory/b2_cpu_seconds"
CTL = ["S0", "S0_gate", "S2_50", "P50_gate", "S3b", "S4", "S5"]
PUB = json.loads((ROOT / "outputs/phase2/phase2_timing.json").read_text())["controls"]
R = {(t, c): [json.loads((D / f"t{t}/g{g}_{c}.json").read_text()) for g in range(400, 410)] for t in (1, 16) for c in CTL}
B = np.random.default_rng([20261218, 0xB007]).integers(0, 10, size=(1000, 10))
cpu = lambda s: s["user"] + s["sys"]
col = lambda t, c, k: np.array([x["cpu_s"] if k == "cpu" else x["total"][k] for x in R[t, c]])


def ratio(a, b):
    r = a[B].sum(1) / b[B].sum(1)
    return [float(a.sum() / b.sum()), *map(float, np.percentile(r, [2.5, 97.5]))]


def load(label):
    rows = [ln.split("\t") for ln in (D.parent / "logs/b2_load.log").read_text().splitlines() if ln.startswith(label + "\t")]
    at = [dt.datetime.fromisoformat(r[1]) for r in rows]            # drop the last sample of every run of this label
    rows = [r for r, a, b in zip(rows, at, at[1:]) if (b - a).total_seconds() < 60]
    fr = [float(r[4].split()[1]) for r in rows]
    return {"samples": len(rows), "foreign_cpu_mean": float(np.mean(fr)), "foreign_cpu_max": float(np.max(fr)), "samples_foreign_python": sum(bool(r[6]) for r in rows)}


out = {"controls_order": CTL, "controls": {}}
for c in CTL:
    o = {}
    for t in (1, 16):
        x = R[t, c]; assert all(v["same_as_production"] for v in x)
        st = {s: float(np.mean([cpu(v["stages"][s]) for v in x])) for s in ("prep", "emit", "chain", "finish")}
        sw = {s: float(np.mean([v["stages"][s]["wall"] for v in x])) for s in st}
        for q in (st, sw):
            q["chain+finish"] = q["chain"] + q["finish"]
        o[f"t{t}"] = {"cpu_mean": float(col(t, c, "cpu").mean()), "wall_mean": float(col(t, c, "wall").mean()), "user_mean": float(col(t, c, "user").mean()), "sys_share": float(sum(v["total"]["sys"] for v in x) / col(t, c, "cpu").sum()),
                      "cpu_stage_mean": st, "wall_stage_mean": sw, "peak_gb": max(v["peak_gb"] for v in x), "load": load(f"{c}#t{t}")}
    o["wall16_published"] = PUB[c]["s_per_window_mean"]["total"]
    out["controls"][c] = o
for c in CTL:
    for ref in ("S0", "S0_gate"):
        m = PUB[c].get(f"multiple_X_over_{ref}", {}).get("total")
        inv = [1.0] * 3 if c == ref else [1 / m[0], 1 / m[2], 1 / m[1]]
        out["controls"][c][f"{ref}_over_X"] = {"cpu1": ratio(col(1, ref, "cpu"), col(1, c, "cpu")), "user1": ratio(col(1, ref, "user"), col(1, c, "user")), "cpu16": ratio(col(16, ref, "cpu"), col(16, c, "cpu")),
                                               "wall16": ratio(col(16, ref, "wall"), col(16, c, "wall")), "wall16_published": inv}
memlog = [(a[0], dt.datetime.fromisoformat(a[1]), float(a[2].split()[1])) for a in (ln.split("\t") for ln in (D.parent / "logs/b2_mem.log").read_text().splitlines())]


def min_avail(x):
    """Lowest available physical memory (GB) while this window was measured; None before the memory log existed."""
    e = dt.datetime.fromisoformat(x["end"]); b = e - dt.timedelta(seconds=x["total"]["wall"])
    v = [m for lab, at, m in memlog if lab == f"{x['control']}#t{x['threads']}" and b <= at <= e]
    return min(v) if v else None


rr = []                                                             # reruns: every earlier run and the final one
R0 = {k: list(v) for k, v in R.items()}                             # the first runs kept where memory was not short
for t in (1, 16):
    for a in sorted((D / f"squeezed/t{t}").glob("g4*_run*.json")):
        x = json.loads(a.read_text()); y = json.loads((D / f"t{t}/g{x['g']}_{x['control']}.json").read_text())
        run, ma = int(a.stem.split("_run")[1]), min_avail(x)
        if run == 1 and ma is not None and ma > 5:
            R0[t, x["control"]][x["g"] - 400] = x
        rr.append({"threads": t, "g": x["g"], "control": x["control"], "run": run, "min_avail_gb_first": ma, "min_avail_gb_final": min_avail(y),
                   **{f"{k}_{n}": z["cpu_s"] if k == "cpu" else z["total"][k] for n, z in (("first", x), ("final", y)) for k in ("cpu", "user", "sys", "wall")}})
out["reruns"] = rr
col0 = lambda t, c, k: np.array([x["cpu_s"] if k == "cpu" else x["total"][k] for x in R0[t, c]])
out["check_first_runs_kept"] = {f"{ref}_over_X": {c: {f"{k}16": ratio(col0(16, ref, k), col0(16, c, k)) for k in ("cpu", "wall")} for c in CTL if c != ref} for ref in ("S0", "S0_gate")}
out["sys_share_max_final"] = {f"t{t}": max([x["total"]["sys"] / x["cpu_s"], f"g{x['g']} {c}"] for c in CTL for x in R[t, c]) for t in (1, 16)}
out["still_flagged"] = [f"t{t} g{x['g']} {c}" for t in (1, 16) for c in CTL for x in R[t, c] if x["total"]["sys"] / x["cpu_s"] > 0.10]
(D / "b2_summary.json").write_text(json.dumps(out, indent=1))
f = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
L = ["# B2: CPU-seconds of the frozen chain (post-freeze exploratory)", "", "Windows g400-409, full-LRT, mean per window; i9-13980HX, idle host.  Single thread: bound to the P cores.  All hit arrays identical to production.", "",
     "| control | CPU s, 1 thread | wall s, 1 thread | emit / CA + rest (CPU s) | CPU s, 16 threads | wall s, 16 threads | published wall s |", "| :-- | --: | --: | --: | --: | --: | --: |"]
for c, o in out["controls"].items():
    s = o["t1"]["cpu_stage_mean"]
    L.append(f"| {c} | {o['t1']['cpu_mean']:.1f} | {o['t1']['wall_mean']:.1f} | {s['emit']:.1f} / {s['chain+finish'] + s['prep']:.1f} | {o['t16']['cpu_mean']:.1f} | {o['t16']['wall_mean']:.1f} | {o['wall16_published']:.1f} |")
for ref in ("S0", "S0_gate"):
    L += ["", f"{ref} / X", "", "| X | CPU s, 1 thread | user CPU s, 1 thread | CPU s, 16 threads | wall, 16 threads (this run) | wall, 16 threads (published) |", "| :-- | :-- | :-- | :-- | :-- | :-- |"]
    L += [f"| {c} | " + " | ".join(f(o[f"{ref}_over_X"][k]) for k in ("cpu1", "user1", "cpu16", "wall16", "wall16_published")) + " |" for c, o in out["controls"].items() if c != ref]
L += ["", "Host load during the runs (share of all 32 logical CPUs)", "", "| control | threads | samples | foreign CPU mean / max | samples with foreign python |", "| :-- | --: | --: | --: | --: |"]
L += [f"| {c} | {t} | {q['samples']} | {q['foreign_cpu_mean']:.1f} % / {q['foreign_cpu_max']:.1f} % | {q['samples_foreign_python']} |" for t in (1, 16) for c in CTL for q in (out["controls"][c][f"t{t}"]["load"],)]
g1 = lambda v: "not logged" if v is None else f"{v:.1f}"
L += ["", "Windows rerun by the rule 'system time > 10 % of the CPU time', fixed before the first rerun to find runs that Windows had to page.  With 16 threads the threading itself costs 6-11 % of system time, so the rule also caught windows with "
      "plenty of free memory; they were rerun all the same.", "", "| window | control | threads | run | first: CPU s (system) | final: CPU s (system) | lowest free memory, first / final (GB) |", "| :-- | :-- | --: | --: | --: | --: | --: |"]
L += [f"| g{q['g']} | {q['control']} | {q['threads']} | {q['run']} | {q['cpu_first']:.1f} ({q['sys_first']:.1f}) | {q['cpu_final']:.1f} ({q['sys_final']:.1f}) | {g1(q['min_avail_gb_first'])} / {g1(q['min_avail_gb_final'])} |" for q in rr]
L += ["", f"Final runs above 10 %: {', '.join(out['still_flagged']) or 'none'}", "", "Check: S0 / X with 16 threads if the first runs are kept wherever memory was not short", "", "| X | CPU s | wall |", "| :-- | :-- | :-- |"]
L += [f"| {c} | {f(q['cpu16'])} | {f(q['wall16'])} |" for c, q in out["check_first_runs_kept"]["S0_over_X"].items()]
(D / "b2_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
