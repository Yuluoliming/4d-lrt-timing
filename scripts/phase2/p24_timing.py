"""Phase 2 single-host timing benchmark (prereg production.timing_benchmark).

Windows host, 16 numba threads, test windows g = 400-409, one process per control run alone (scripts/phase2/
win_produce.sh, P23_OUT = data/phase2/timing); numba kernels come from the on-disk cache (warm after the production).
Stages per window: prep (space points, keep masks), emit (triplet kernel), chain (CA graph + walk), ambiguity, fit (with
outlier rejection) of the full-LRT run; total = prep + emit + chain + ambiguity + fit.  Multiples are ratios of sums
over the 10 windows, X / S0 and X / S0_gate, with the window bootstrap (seed [20261218, 0xB007], 1000 resamples).
Candidate counts (triplets, kept) of the same windows are listed next to the times; the 100-window counts of
p24_analysis.py are the primary ones.
Host load (added 2026-12-21 after QA): controls re-timed on the idle host (scripts/phase2/win_timing_rerun.sh) have
their old files in data/phase2/timing_superseded/<tag>/; for them the load log (host_load.py monitor) is summarised and
the new files are checked against the old ones (every array bit-identical, meta identical apart from times and memory).
Rejected or interrupted attempts (<tag>_attempt<n>/) are listed with their times and the core-placement guard
(p24_timing_guard.py: rule, limit and trend fixed before the accepted reruns).
For the other controls, windows that finished after FOREIGN_START (file mtime) ran next to a foreign CPU job.
Writes outputs/phase2/phase2_timing.json.  Usage: python -I scripts/phase2/p24_timing.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p24_timing_guard as guard  # noqa: E402
from p24_analysis import Boot  # noqa: E402

TIM = ROOT / "data/phase2/timing/test"
SUP = ROOT / "data/phase2/timing_superseded"
LOGS = ROOT / "outputs/phase2/logs"
OUT = ROOT / "outputs/phase2"
RUN = "full-LRT"
STAGES = ("prep", "emit", "chain", "ambiguity", "fit")
# Foreign CPU job seen during the original benchmark (2026-12-21 05:24-09:33): the user's stage2c job (4 worker
# processes on 32 logical CPUs); start time read from Win32_Process.CreationDate on 2026-12-21 11:00; it had ended before the
# first rerun started (11:31).
FOREIGN = {"what": "user's stage2c job (toys2c.py --workers 4), not ours", "start_local": "2026-12-21 08:35:21"}
FOREIGN_START = dt.datetime.strptime(FOREIGN["start_local"], "%Y-%m-%d %H:%M:%S").timestamp()
TIME_KEYS = ("t_prep", "t_emit", "peak_gb")
TAG = "rerun_20261221"


def total_s(m):
    r = m["runs"][RUN]
    return m["t_prep"] + m["t_emit"] + sum(r["time"][q] for q in ("chain", "ambiguity", "fit"))


def strip_times(m):
    m = {k: v for k, v in m.items() if k not in TIME_KEYS}
    m["runs"] = {k: {q: x for q, x in v.items() if q != "time"} for k, v in m["runs"].items()}
    return m


def rerun_check(c, old_files, wins):
    """New (re-timed) files against the superseded ones: arrays bit-identical, meta identical apart from times."""
    diffs, t_old, t_new = [], [], []
    for w in wins:
        fo, fn = old_files[w.name], w / f"{c}.npz"
        zo, zn = np.load(fo), np.load(fn)
        mo, mn = json.loads(str(zo["meta"])), json.loads(str(zn["meta"]))
        t_old.append(total_s(mo)); t_new.append(total_s(mn))
        if set(zo.files) != set(zn.files) or strip_times(mo) != strip_times(mn):
            diffs.append(f"{w.name}: keys or meta")
        for k in zo.files:
            if k != "meta" and k in zn.files and not np.array_equal(zo[k], zn[k], equal_nan=zo[k].dtype.kind == "f"):
                diffs.append(f"{w.name}: {k}")
    return {"identical_apart_from_times": not diffs, "differences": diffs,
            "old_total_s_per_window": [round(x, 3) for x in t_old], "new_total_s_per_window": [round(x, 3) for x in t_new],
            "old_mean_s": float(np.mean(t_old)), "new_mean_s": float(np.mean(t_new)),
            "new_over_old": float(np.sum(t_new) / np.sum(t_old))}


def attempts(c, old, wins):
    """Rejected or interrupted attempts of a control, in order: windows present, times, guard, arrays against the original."""
    out, n = [], 1
    while True:
        base = SUP / f"{TAG}_attempt{n}" / "test"
        ws = [w for w in wins if (base / w.name / f"{c}.npz").exists()]
        if not ws:
            return out
        z = {w.name: (np.load(old[w.name]), np.load(base / w.name / f"{c}.npz")) for w in ws}
        same = all(set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f")
                                                        for k in a.files if k != "meta") for a, b in z.values())
        t = {w: (total_s(json.loads(str(a["meta"]))), total_s(json.loads(str(b["meta"])))) for w, (a, b) in z.items()}
        ld = load_summary(TAG, f"{c}#{n}")
        out.append({"attempt": n, "dir": f"data/phase2/timing_superseded/{base.parent.name}", "n_windows": len(ws),
                    "outcome": "interrupted" if len(ws) < len(wins) else "rejected by the guard", "arrays_identical": same,
                    "total_s_per_window": {w: round(b, 3) for w, (a, b) in t.items()},
                    "over_original": float(sum(b for a, b in t.values()) / sum(a for a, b in t.values())),
                    "guard": guard.check(c, base), "load": ld if ld["samples_15s"] else load_summary(TAG, c)})
        n += 1


def load_summary(tag, c):
    """Load samples of one attempt.  In the 15 s sample in which our process exits, its CPU time can no longer be read and
    counts as foreign; that last sample (our share < 1 %; one busy thread is 3 %) is left out of mean and max and listed."""
    f = LOGS / f"p23_win_timing_{tag}_load.log"
    rows = [ln.split("\t") for ln in f.read_text().splitlines() if ln.startswith(c + "\t")] if f.exists() else []
    n_all, fr_all = len(rows), [float(r[4].split()[1]) for r in rows]
    last = rows[-1][1] if rows else None
    n_fp = sum(int(r[5].split()[1]) > 0 for r in rows)
    fp = sorted({r[6] for r in rows if len(r) > 6 and r[6]})
    ex = bool(rows) and float(rows[-1][3].split()[1]) < 1.0
    fr = fr_all[:-1] if ex else fr_all
    return {"log": str(f.relative_to(ROOT)).replace("\\", "/"), "samples_15s": n_all, "first": rows[0][1] if rows else None,
            "last": last, "exit_sample_left_out_pct": fr_all[-1] if ex else None, "samples_with_foreign_python": n_fp,
            "foreign_cpu_pct_mean": float(np.mean(fr)) if fr else None,
            "foreign_cpu_pct_max": float(max(fr)) if fr else None, "foreign_python_seen": fp}


def main():
    wins = [TIM / f"g{g:03d}" for g in range(400, 410)]
    ctls = sorted({f.name[:-4] for w in wins for f in w.glob("*.npz") if f.name != "truth.npz" and ".tmp" not in f.name})
    data = {}
    for c in ctls:
        if not all((w / f"{c}.npz").exists() for w in wins):
            continue
        rows = []
        for w in wins:
            m = json.loads(str(np.load(w / f"{c}.npz")["meta"]))
            r = m["runs"][RUN]
            rows.append({"prep": m["t_prep"], "emit": m["t_emit"], **{q: r["time"][q] for q in ("chain", "ambiguity", "fit")},
                         "n_triplets_any": m["n_triplets_any"], "n_triplets": r["n_triplets"], "links": r["graph"]["links"],
                         "n_kept": r["n_kept"], "host": m["host"], "threads": m["threads"], "peak_gb": m["peak_gb"]})
        data[c] = rows
    bt = Boot(len(wins))
    res = {"windows": [w.name for w in wins], "run": RUN, "controls": {}}
    for c, rows in data.items():
        a = {q: np.array([r[q] for r in rows], float) for q in STAGES + ("n_triplets_any", "n_triplets", "links", "n_kept")}
        a["chain+ambiguity"] = a["chain"] + a["ambiguity"]
        a["total"] = sum(a[q] for q in STAGES)
        o = {"host": sorted({r["host"] for r in rows}), "threads": sorted({r["threads"] for r in rows}),
             "peak_gb": max(r["peak_gb"] for r in rows),
             "s_per_window_mean": {q: float(a[q].mean()) for q in STAGES + ("chain+ambiguity", "total")},
             "counts_per_window_mean": {q: float(a[q].mean()) for q in ("n_triplets_any", "n_triplets", "links", "n_kept")}}
        for ref in ("S0", "S0_gate"):
            if ref not in data:
                continue
            b = {q: np.array([r[q] for r in data[ref]], float) for q in STAGES + ("n_triplets", "n_kept")}
            b["chain+ambiguity"] = b["chain"] + b["ambiguity"]
            b["total"] = sum(b[q] for q in STAGES)
            o[f"multiple_X_over_{ref}"] = {q: bt.ratio(a[q], b[q]) for q in ("emit", "chain+ambiguity", "fit", "total",
                                                                             "n_triplets", "n_kept")}
        old = {w.name: SUP / TAG / "test" / w.name / f"{c}.npz" for w in wins}
        if all(p.exists() for p in old.values()):
            att = attempts(c, old, wins)
            o["rerun"] = {"tag": TAG, "attempt": len(att) + 1, "load": load_summary(TAG, f"{c}#{len(att) + 1}"),
                          "guard": guard.check(c), "check": rerun_check(c, old, wins),
                          "original_windows_after_foreign_start": [w for w, p in old.items() if p.stat().st_mtime > FOREIGN_START],
                          "earlier_attempts": att}
            o["windows_after_foreign_start"] = []
        else:
            o["windows_after_foreign_start"] = [w.name for w in wins if (w / f"{c}.npz").stat().st_mtime > FOREIGN_START]
        res["controls"][c] = o
    res["foreign_job"] = FOREIGN
    res["guard"] = json.loads(guard.DST.read_text())
    res["n_controls_with_windows_after_foreign_start"] = sum(bool(o["windows_after_foreign_start"]) for o in res["controls"].values())
    (OUT / "phase2_timing.json").write_text(json.dumps(res, indent=1))
    print(f"{'control':18s} {'emit':>7s} {'CA+amb':>7s} {'fit':>6s} {'total':>7s}  x/S0 total   x/S0_gate total  load")
    for c, o in res["controls"].items():
        s = o["s_per_window_mean"]
        m0 = o.get("multiple_X_over_S0", {}).get("total", [np.nan])[0]
        mg = o.get("multiple_X_over_S0_gate", {}).get("total", [np.nan])[0]
        rr = o.get("rerun")
        fl = (f"rerun #{rr['attempt']} guard max {rr['guard']['max']:.2f} identical={rr['check']['identical_apart_from_times']} new/old={rr['check']['new_over_old']:.3f} "
              f"foreign max {rr['load']['foreign_cpu_pct_max']}%") if rr else f"after foreign start: {len(o['windows_after_foreign_start'])}"
        print(f"{c:18s} {s['emit']:7.1f} {s['chain+ambiguity']:7.1f} {s['fit']:6.2f} {s['total']:7.1f}  {m0:10.3f}   {mg:10.3f}  {fl}")


if __name__ == "__main__":
    main()
