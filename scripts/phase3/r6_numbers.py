"""POST-FREEZE, POST-HOC: numbers added to the paper after the final review (sensitivity to the selection grid, late particles
at fixed selections, scan of the scattering term, repeated CPU measurements).  Nothing is produced or refitted: the script reads
the production files (through the cache of r5lib), the exploratory outputs and the seed-level metrics, all of them read-only.

Output: outputs/phase3_r6/r6_numbers.{json,md}; check_paper.py uses the .md as one of its approved sources.
Usage: python -I scripts/phase3/r6_numbers.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2_exploratory"))
from r5lib import CACHE, EXP, ROOT, WP, Sample, load, np, pstr  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "outputs/phase3_r6"
LAB = {"S0": "no timing", "S0_true_along": "no timing, 2D strips", "S0_gate": "time gate", "G100_gate": "100 ps gate", "S0_hw2": "ideal window", "S2_50": "pixels 50 ps",
       "P50_gate": "50 ps pairs + gate", "S3b": "50 ps + 1 ns", "S3b_gate": "50 ps + 1 ns + gate", "S3a": "50 ps + 0.5 ns", "S4": "100 ps everywhere",
       "S5_center": "30 ps, 1D strips", "S5": "30 ps, 2D strips", "G100_gate_up3ns": "100 ps gate, edge +3.3 ns", "G100_gate_up5ns": "100 ps gate, edge +5.3 ns"}
LIM = (0.02, 0.03, 0.05, 0.10, 0.20)
J, L = {}, ["# Numbers added after the final review (post-hoc; nothing newly produced)", ""]
pp = lambda v, n=1: f"{100 * v[0]:+.{n}f} [{100 * v[1]:+.{n}f}, {100 * v[2]:+.{n}f}]"
pct = lambda v: f"{100 * v[0]:.1f} % [{100 * v[1]:.0f}, {100 * v[2]:.0f}]"


def share(S, g, s, z):
    """Share of the gain s - z that g - z already gives, with the bootstrap over windows."""
    a = S.pw(g) - S.pw(z); b = S.pw(s) - S.pw(z); r = (S.C @ a) / (S.C @ b)
    return [float(a.sum() / b.sum()), *map(float, np.percentile(r, [2.5, 97.5]))]


# ------------------------------------------------------------------------------------------------ 1 selection grid
S = Sample("test"); R = {c: load("test", c) for c in LAB if "_up" not in c}
F = {"grid": S.frontier, "fine": S.fine_frontier}
FP = {(k, c, l): f(R[c], l) for k, f in F.items() for c in R for l in LIM}
J["frontier"] = {f"{k}|{c}|{l}": [pstr(v[0]), v[1], v[2]] for (k, c, l), v in FP.items()}
L += ["## 1. Pre-registered grid (24 selections) and fine grid (4 hit numbers x 120 chi2/ndf cuts from 0.02 to 100 = 480 selections), test windows", "",
      "| scenario | " + " | ".join(f"{n}, <= {100 * l:g} %" for n in ("24", "480") for l in LIM) + " |", "| :-- |" + " --: |" * 10]
L += [f"| {LAB[c]} | " + " | ".join(f"{FP[k, c, l][1]:.3f} {pstr(FP[k, c, l][0])}" for k in F for l in LIM) + " |" for c in R]
sh = {}
for k in F:
    for l in LIM:
        g, s, z = (S.found(R[c], FP[k, c, l][0]) for c in ("S0_gate", "S3b", "S0"))
        sh[f"{k}|{l}"] = share(S, g, s, z)
for w in ("WP2", "all"):
    sh[w] = share(S, *(S.found(R[c], WP[w]) for c in ("S0_gate", "S3b", "S0")))
J["gate_share"] = sh
L += ["", "Share of the gain of '50 ps + 1 ns' over 'no timing' that 'time gate' gives", "", "| grid | " + " | ".join(f"<= {100 * l:g} %" for l in LIM) + " |", "| :-- |" + " --: |" * 5]
L += [f"| {n} | " + " | ".join(pct(sh[f"{k}|{l}"]) for l in LIM) + " |" for k, n in (("grid", "24 selections"), ("fine", "480 selections"))]
L += ["", f"WP2: {pct(sh['WP2'])}; all candidates: {pct(sh['all'])}", ""]
D = {}
for a, b in (("S3b", "S0_gate"), ("S4", "G100_gate")):
    for k in F:
        for l in LIM:
            D[f"{a} - {b}|{k}|{l}"] = S.diff(R[a], FP[k, a, l][0], R[b], FP[k, b, l][0])
    D[f"{a} - {b}|WP2"] = S.diff(R[a], WP["WP2"], R[b], WP["WP2"])
J["pairs_by_limit"] = D
L += ["| difference (pp) | grid | " + " | ".join(f"<= {100 * l:g} %" for l in LIM) + " | WP2 |", "| :-- | --: |" + " :-- |" * 6]
L += [f"| {LAB[a]} - {LAB[b]} | {n} | " + " | ".join(pp(D[f'{a} - {b}|{k}|{l}']) for l in LIM) + f" | {pp(D[f'{a} - {b}|WP2'])} |"
      for a, b in (("S3b", "S0_gate"), ("S4", "G100_gate")) for k, n in (("grid", 24), ("fine", 480))]
# every pair of the three difference tables at the 5 % limit
B1 = ["S0_gate", "G100_gate", "S2_50", "P50_gate", "S3b", "S3a", "S4", "S5_center"]
T = {"same geometry": [(c, "S0") for c in B1] + [("S5", "S0_true_along")],
     "use of time": [(c, "S0_gate") for c in ("S2_50", "P50_gate", "S3b", "S3a", "S4", "S5_center", "G100_gate")] + [("S4", "G100_gate"), ("S3b", "S3b_gate"), ("S3b", "P50_gate")],
     "across geometries": [("S0_true_along", "S0")] + [(c, "S0_true_along") for c in ("S0_gate", "S3b", "S4", "S5_center")] + [("S5", "S5_center")]}
L += ["", "All paired differences of the paper at the 5 % limit (pp): 24 selections, 480 selections, shift", "", "| table | difference | 24 | 480 | shift |", "| :-- | :-- | :-- | :-- | --: |"]
Q = []
for t, ps in T.items():
    for a, b in ps:
        u, v = (S.diff(R[a], FP[k, a, 0.05][0], R[b], FP[k, b, 0.05][0]) for k in ("grid", "fine"))
        Q.append({"table": t, "pair": f"{a} - {b}", "grid": u, "fine": v, "shift": 100 * (v[0] - u[0])})
        L.append(f"| {t} | {LAB[a]} - {LAB[b]} | {pp(u)} | {pp(v)} | {Q[-1]['shift']:+.1f} |")
x = np.array([abs(q["shift"]) for q in Q]); same_sign = all(np.sign(q["grid"][0]) == np.sign(q["fine"][0]) or min(abs(q["grid"][0]), abs(q["fine"][0])) < 0.01 for q in Q)
order = {k: sorted(R, key=lambda c: FP[k, c, 0.05][1]) for k in F}
J["shift"] = {"rows": Q, "max": float(x.max()), "median": float(np.median(x)), "same_sign_or_below_1pp": same_sign, "order": order}
L += ["", f"Shift: median {np.median(x):.1f} pp, largest {x.max():.1f} pp ({Q[int(x.argmax())]['pair']}); sign unchanged or below 1 pp in all pairs: {same_sign}",
      f"displaced fake rate of (8, 5) in 'time gate': {100 * S.fakes(R['S0_gate'], (8, 5.0))['dfake'][0]:.2f} %; in '50 ps + 1 ns': {100 * S.fakes(R['S3b'], (8, 5.0))['dfake'][0]:.2f} %", ""]

# ------------------------------------------------------------------------------------------------ 2 late particles
Z = Sample("slow"); W = EXP / "b4_gate_edge/windows"
U = {c: load("slow", c) for c in ("S0", "S0_gate", "G100_gate", "S4")}; U |= {c: load("slow", c, base=W) for c in ("G100_gate_up3ns", "G100_gate_up5ns")}
d = Z.T["delay_first_hit_ns"]; late, one = (d >= 1) & (d < 2), d >= 1
nw = lambda m: int(len(np.unique(Z.win[m & Z.full])))
FS = {(k, c): f(U[c]) for k, f in (("grid", Z.frontier), ("fine", Z.fine_frontier)) for c in ("S0", "S4")}
SEL = {"all candidates": (None, None), "WP1": (WP["WP1"],) * 2, "WP2": (WP["WP2"],) * 2, "own 5 % frontier point, 24 selections": (FS["grid", "S4"][0], FS["grid", "S0"][0]),
       "own 5 % frontier point, 480 selections": (FS["fine", "S4"][0], FS["fine", "S0"][0])}
SEL |= {f">= {h} hits, chi2/ndf {'any' if np.isinf(c) else f'< {c:g}'}": ((h, c),) * 2 for h in (5, 6, 7, 8) for c in (np.inf, 10.0, 2.0)}
L += ["## 2. Particles that arrive 1-2 ns late: '100 ps everywhere' - 'no timing'", "",
      f"{int((late & Z.full).sum())} particles in {nw(late)} windows; >= 1 ns: {int((one & Z.full).sum())} in {nw(one)}; all delays: {int(Z.full.sum())} in {nw(np.ones(len(d), bool))} of {Z.n} windows", "",
      "| selection | found, 100 ps everywhere | found, no timing | difference (pp) |", "| :-- | --: | --: | :-- |"]
J["late"] = {"n": int((late & Z.full).sum()), "windows": nw(late), "windows_with_particles": nw(np.ones(len(d), bool)), "rows": {}}
for n, (p, q) in SEL.items():
    v = Z.diff(U["S4"], p, U["S0"], q, late); a, b = (int((Z.found(U[c], x) & late).sum()) for c, x in (("S4", p), ("S0", q)))
    J["late"]["rows"][n] = {"found": [a, b], "diff": v, "points": [pstr(p), pstr(q)]}
    L.append(f"| {n}{'' if p == q else f': {pstr(p)} and {pstr(q)}'} | {a} | {b} | {pp(v)} |")
nl = Z.T["n_layers"]; lay = {n: [int((nl[m & Z.full] >= 8).sum()), int((m & Z.full).sum())] for n, m in (("1-2 ns", late), ("< 1 ns", d < 1))}
J["late"]["at_least_8_layers"] = lay
L += ["", "Hits on at least 8 layers (truth): " + "; ".join(f"{n} {a} of {b} ({100 * a / b:.0f} %)" for n, (a, b) in lay.items()), "",
      "Delays >= 1 ns, '100 ps everywhere' - gate (pp)", "", "| gate | all candidates | WP1 | WP2 | <= 5 %, 24 selections | <= 5 %, 480 selections |", "| :-- |" + " :-- |" * 5]
J["late"]["gates"] = {}
for c in ("G100_gate", "G100_gate_up3ns", "G100_gate_up5ns"):
    v = {w: Z.diff(U["S4"], WP[w], U[c], WP[w], one) for w in WP}
    for k, f in (("grid", Z.frontier), ("fine", Z.fine_frontier)):
        a, b = f(U["S4"])[0], f(U[c])[0]; v[k] = Z.diff(U["S4"], a, U[c], b, one); v[f"{k} points"] = [pstr(a), pstr(b)]
    J["late"]["gates"][c] = v
    L.append(f"| {LAB[c]} | " + " | ".join(pp(v[w]) for w in WP) + " | " + " | ".join(f"{pp(v[k])} at {' and '.join(v[k + ' points'])}" for k in ("grid", "fine")) + " |")

# ------------------------------------------------------------------------------------------------ 3 multiple scattering
cal = json.loads((EXP / "b1_refit_ms/calibration.json").read_text()); b1 = json.loads((EXP / "b1_refit_ms/b1_summary.json").read_text())
L += ["", "## 3. Scattering term", "", "Sets of true hits in the tuning windows (calibration record)", "", "| geometry | term (mm GeV) | sets (1-2, 2-5, > 5 GeV) | median chi2/ndf | share < 10 | share < 2 |", "| :-- | --: | :-- | :-- | --: | --: |"]
J["scattering"] = {"a_ms": cal["a_ms"], "a_ms_rule1": cal["a_ms_rule1"], "record": {}}
for c in ("S0", "S0_true_along"):
    for a in (0.0, 0.6, 0.8):
        q = cal["scan"][f"{c}|{a}"]; J["scattering"]["record"][f"{c}|{a}"] = q
        L.append(f"| {LAB[c]} | {a:g} | {q['n']} ({', '.join(map(str, q['n_bin'].values()))}) | {', '.join(f'{v:.2f}' for v in q['median_chi2ndf'].values())} | {100 * q['frac_chi2ndf_lt10']:.1f} % | {100 * q['frac_lt2']:.1f} % |")
r = {a: (lambda m: m["pt1-2"] / m["pt>5"])(cal["scan"][f"S0_true_along|{a}"]["median_chi2ndf"]) for a in (0.6, 0.8)}
L += ["", f"Rule 1 (median chi2 probability 0.5): {cal['a_ms_rule1']:g}.  Rule 2 (equal medians at 1-2 and > 5 GeV): ratio {r[0.6]:.4f} at 0.6 and {r[0.8]:.4f} at 0.8, interpolated to 1 at {0.6 + 0.2 * (r[0.6] - 1) / (r[0.6] - r[0.8]):.3f} mm GeV.", ""]
sc = {a: b1["pairs"][f"S0_true_along - S0|{a}"]["WP1"] for a in b1["scan"]}; J["scattering"]["WP1_diff"] = sc
L += ["WP1 difference 'no timing, 2D strips' - 'no timing' against the size of the term (pp): " + "; ".join(f"{a:g}: {pp(v)}" for a, v in sc.items()), ""]
wp1 = {c: b1["controls"][c]["0.0"]["WP1"]["dfake"][0] for c in ("S0", "S0_true_along")}; J["scattering"]["WP1_dfake"] = wp1
L += [f"Displaced fake rate at WP1: no timing {wp1['S0']:.3f}, no timing, 2D strips {wp1['S0_true_along']:.3f}", ""]
z = dict(np.load(CACHE / "b1_S0_true_along.npz")); q = R["S0_true_along"]; idx = S.index(q)
m = np.isfinite(q["pt"]) & (q["nh"] >= 7) & (q["pur"] >= 0.5) & (idx >= 0) & S.full[np.maximum(idx, 0)]; fail = m & ~(q["chi2"] < 10); wrong = q["nh"] != z["n_right"]
f = [int(fail.sum()), int((fail & wrong).sum()), int((fail & (z["n_wrong_ls"] > 0)).sum())]; J["scattering"]["failing"] = f
L += [f"Signal candidates of 'no timing, 2D strips' that fail chi2/ndf < 10: {f[0]}; with a wrong hit {f[1]} ({100 * f[1] / f[0]:.0f} %); with a wrong long-strip hit {f[2]} ({100 * f[2] / f[0]:.0f} %); "
      f"candidates with only correct hits that pass: {100 * float((q['chi2'][m & ~wrong] < 10).mean()):.1f} %", ""]

# ------------------------------------------------------------------------------------------------ 4 CPU time
C = ["S0", "S0_gate", "S2_50", "P50_gate", "S3b", "S4", "S5"]; DD = EXP / "b2_cpu_seconds"; rd = lambda p: json.loads(p.read_text())
fin = {(t, c, g): rd(DD / f"t{t}/g{g}_{c}.json") for t in (1, 16) for c in C for g in range(400, 410)}
first = dict(fin); rep = []
for p in sorted(DD.glob("squeezed/t*/g4*_run1.json")):
    y = rd(p); k = (y["threads"], y["control"], y["g"]); first[k] = y; rep.append(k)
tot = lambda A, t, c, f: sum(f(A[t, c, g]) for g in range(400, 410)); cpu, usr, sysr = (lambda y: y["cpu_s"]), (lambda y: y["total"]["user"]), (lambda y: y["total"]["sys"] / y["cpu_s"])
ratio = {n: [tot(A, 1, "S0", f) / tot(A, 1, c, f) for c in C[1:]] for n, A, f in (("published", fin, cpu), ("first runs put back", first, cpu), ("user time only", fin, usr))}
flag = [(k, 100 * sysr(y)) for k, y in fin.items() if sysr(y) > 0.10]
log = [re.match(r"(\S+?)#t(\d+)(#rerun)?\t(\S+ \S+)\ttotal [\d.]+\tours [\d.]+\tforeign ([\d.]+)\tforeign_python (\d+)", s) for s in (EXP / "logs/b2_load.log").read_text(errors="replace").splitlines()]
assert all(log); ld = {n: [(float(m[5]), int(m[6])) for m in log if bool(m[3]) == b] for n, b in (("first runs", False), ("repetitions", True))}
mem = [(m[1], float(m[2])) for m in re.finditer(r"^(\S+)\t[^\t]+\tavail ([\d.]+)", (EXP / "logs/b2_mem.log").read_text(), re.M)]
big = [first[k]["peak_gb"] for k in rep if k[1] == "S0"]; low = [100 * sysr(first[k]) for k in rep if k[1] != "S0"]
J["cpu"] = {"n_measurements": len(fin), "repeated": [list(k) for k in rep], "ratios": ratio, "still_above": [[*k, v] for k, v in flag], "peak_gb_first_no_timing": big,
            "sys_share_first_no_timing": [100 * sysr(first[k]) for k in rep if k[1] == "S0"], "sys_share_first_others": low,
            "free_gb_min_no_timing_16_threads": min(v for n, v in mem if n == "S0#t16"), "load": {n: [float(np.mean([a for a, _ in v])), sum(b > 0 for _, b in v), max([a for a, b in v if b] or [0])] for n, v in ld.items()}}
L += ["## 4. Repeated CPU measurements", "", f"{len(fin)} measurements (7 scenarios, 10 windows, 1 and 16 threads); repeated because system time > 10 % of CPU time: {len(rep)}, of which 'no timing' {len(big)}", "",
      "| 'no timing' / scenario, 1 thread | " + " | ".join(LAB[c] for c in C[1:]) + " |", "| :-- |" + " --: |" * 6]
L += [f"| {n} | " + " | ".join(f"{v:.2f}" for v in r) + " |" for n, r in ratio.items()]
L += ["", f"published / first runs put back: {100 * (ratio['published'][0] / ratio['first runs put back'][0] - 1):.1f} %",
      f"first runs of 'no timing': system time {min(J['cpu']['sys_share_first_no_timing']):.1f}-{max(J['cpu']['sys_share_first_no_timing']):.1f} %, peak memory {min(big):.1f}-{max(big):.1f} GB (rounded: {min(big):.0f}-{max(big):.0f}); the other {len(low)}: system time {min(low):.1f}-{max(low):.1f} %",
      f"lowest free memory in the 'no timing' series with 16 threads: {J['cpu']['free_gb_min_no_timing_16_threads']:.1f} GB (first memory sample after the single-thread runs of 'no timing')",
      f"still above 10 % after the repetition: {len(flag)}, all with 16 threads: {all(k[0] == 16 for k, _ in flag)}, {min(v for _, v in flag):.1f}-{max(v for _, v in flag):.1f} %"]
L += [f"CPU load of other programs, {n} ({len(ld[n])} samples): mean {v[0]:.1f} %; samples with a foreign Python program {v[1]} (at most {v[2]:.1f} %)" for n, v in J["cpu"]["load"].items()]

# ------------------------------------------------------------------------------------------------ 5 before the ambiguity resolution
P3 = EXP / "b3_pre_ambiguity/windows"; z3 = lambda c: np.array([dict(np.load(P3 / f"g{g:03d}_{c}.npz"))["pre_WP2"].sum() for g in range(20)], int)
J["before"] = {}; L += ["", "## 5. Gain at WP2 that exists before the ambiguity resolution, in particles (net, 292 particles in 20 windows)", ""]
for c in ("S3b", "S5"):
    v = z3(c) - z3("S0"); J["before"][c] = v.tolist(); o = np.sort(v)[::-1]
    L.append(f"- {LAB[c]}: {v.sum()} ({100 * v.sum() / 292:+.1f} pp); largest windows {', '.join(map(str, o[:4]))}; sum of the two largest {o[:2].sum()}, of the three largest {o[:3].sum()}; windows below zero: {(v < 0).sum()}")

# ------------------------------------------------------------------------------------------------ 6 seed level
M = json.loads((ROOT / "outputs/phase1/phase1_metrics.json").read_text()); hit = []


def walk(o, p=""):
    for k, v in (o.items() if isinstance(o, dict) else enumerate(o)):
        if isinstance(v, (dict, list)):
            walk(v, f"{p}/{k}")
        elif isinstance(v, float) and abs(v - 2.980459) < 1e-6:
            hit.append((f"{p}/{k}", v))


walk(M); J["kscan_upper_limit"] = hit; assert hit
tof = json.loads((ROOT / "outputs/phase1/addendum/figures_v2_data.json").read_text())["P1_4_tof"]["bins"][-1]; assert (tof["d0_lo"], tof["d0_hi"]) == (100, 300)
rej = {f"{k}, {w}": tof[k][f"pfail_pixpix_{w}"] for k in ("ip", "chord") for w in ("sym", "asym") if tof[k].get(f"pfail_pixpix_{w}")}
J["pixel_pairs"] = {"n": tof["n_pixpix"], "rejected": rej}
L += ["", "## 6. Seed level", "", f"upper limit of the primary factor at k = 4.5: {hit[0][1]:.6f} ({hit[0][0]}), rounded {hit[0][1]:.3f}", "",
      f"rejected true pixel pairs, |d0| 100-300 mm ({tof['n_pixpix']} pairs): " + "; ".join(f"{k} {json.dumps(v)}" for k, v in rej.items())]
import pyarrow.parquet as pq  # noqa: E402
ev = pq.read_table(ROOT / "data/phase1/pileup_only/tracker_hits/train-00000-of-01000.parquet", columns=["event_id"])["event_id"].to_numpy(); J["pileup_entries"] = [len(ev), int(ev.max())]
assert len(np.unique(ev)) == len(ev) and ev.max() < 10000
L += ["", f"first file of the pile-up sample: {len(ev)} entries, event numbers {ev.min()}-{ev.max()} (10000 collisions per file), share {len(ev) / 1e4:.4f}"]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "r6_numbers.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8"); (OUT / "r6_numbers.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
