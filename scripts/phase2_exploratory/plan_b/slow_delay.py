"""Audit the two hit orders and partition the arrival residual using scalar truth."""
import sys
from pathlib import Path

import numpy as np
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontiers import MATRIX, ROOT, GRIDS, bootstrap, candidate_file, candidates, ci, counts, n_truth, optimize, ratio, truth

C = 299.792458
RAW = ROOT / "data/phase2/slow_llp_hp_pu0_n100"
BR = "MCParticles/MCParticles."
PARENT = "_MCParticles_parents/_MCParticles_parents.index"
COMPONENTS = ("collision_time_ns", "mother_flight_ns", "mother_slow_excess_ns", "downstream_excess_ns", "geometry_ns")


def simulated_particles(block):
    fields = ["PDG", "time", "mass", "parents_begin", "parents_end"]
    fields += [f"{name}.{axis}" for name in ("vertex", "endpoint", "momentum") for axis in "xyz"]
    with uproot.open(RAW / f"block_{block}/edm4hep.root") as f:
        arrays = f["events"].arrays([BR + k for k in fields] + [PARENT], library="np")
    return {**{k: arrays[BR + k] for k in fields}, "parents": arrays[PARENT]}


def scalar_ancestry(i, pdg, begin, end, parents):
    todo, seen, selected = [i], set(), set()
    while todo:
        k = int(todo.pop())
        if k in seen:
            continue
        seen.add(k)
        if abs(pdg[k]) == 36:
            selected.add(k)
            continue
        todo.extend(parents[begin[k]:end[k]])
    return selected


def hit_records(g, tr, fields):
    j = g % 50
    folder = RAW / f"compact/block_{g // 50}"

    def data(group, names):
        path = folder / group
        first, last = np.load(path / "off.npy")[j:j + 2]
        assert np.load(path / "event_id.npy")[j] == j
        return [np.load(path / f"{n}.npy", mmap_mode="r")[first:last] for n in names]

    pid, x, y, z, time = data("hits", ("pid", "tx", "ty", "tz", "t"))
    # Preserve the production rounding for the frozen radii and residuals.
    radius = np.sqrt(x.astype(float)**2 + y**2 + z**2)
    xyz = np.column_stack((x, y, z)).astype(float)
    residual = time.astype(float) - radius / C
    ids, edm = data("particles", ("particle_id", "edm_index"))
    edm_keys = dict(zip(ids.tolist(), edm.tolist()))
    e = {k: v[j] for k, v in fields.items()}
    kin = {k: np.column_stack([e[f"{k}.{d}"] for d in "xyz"]).astype(float) for k in ("vertex", "endpoint", "momentum")}
    out = {"nearest": [], "earliest": [], "nearest_components": [], "earliest_components": []}
    for key, old in zip(tr["keys"], tr["delay_first_hit_ns"]):
        hits = np.flatnonzero((pid == key) & (time < 25))
        near, early = hits[radius[hits].argmin()], hits[time[hits].argmin()]
        assert abs(residual[near] - old) < 1e-10, (g, key)
        assert edm_keys[key] >= 0, (g, key)
        m = scalar_ancestry(edm_keys[key], e["PDG"], e["parents_begin"], e["parents_end"], e["parents"])
        for order, h in (("nearest", near), ("earliest", early)):
            out[order].append(float(residual[h]))
            if len(m) != 1:
                out[order + "_components"].append([np.nan] * len(COMPONENTS))
                continue
            mother, = m
            v0 = kin["vertex"][mother]
            vs = kin["endpoint"][mother]
            t0 = float(e["time"][mother])
            p = np.linalg.norm(kin["momentum"][mother])
            beta = p / np.hypot(p, float(e["mass"][mother]))
            ls = np.linalg.norm(vs - v0)
            lhit = np.linalg.norm(xyz[h] - vs)
            flight = ls / (C * beta)
            extra = flight - ls / C
            downstream = float(time[h]) - t0 - flight - lhit / C
            geometry = (ls + lhit - radius[h]) / C
            assert np.isclose(t0 + extra + downstream + geometry, residual[h], atol=1e-10)
            out[order + "_components"].append([t0, flight, extra, downstream, geometry])
    return {k: np.array(v).reshape(-1, len(COMPONENTS)) if k.endswith("_components") else np.asarray(v) for k, v in out.items()}


def slow(controls=MATRIX):
    tr = [truth("slow", g) for g in range(100)]
    bt = bootstrap(100)
    hit = []
    for block in (0, 1):
        fields = simulated_particles(block)
        hit.extend(hit_records(g, tr[g], fields) for g in range(block * 50, (block + 1) * 50))
    records = {k: np.concatenate([r[k] for r in hit]) for k in hit[0]}
    win = np.repeat(np.arange(100), n_truth(tr))
    found = {}
    for c in controls:
        rr = [candidates(candidate_file("slow", g, c)) for g in range(100)]
        arr = np.stack([counts(t, row, .5) for t, row in zip(tr, rr)])
        pts = {name: optimize(arr, n_truth(tr), grid, bt)[0]["point"] for name, grid in GRIDS.items()}
        pts.update(WP2=[7, 2], all=[0, "inf"])
        for wp, (nh_min, chi_max) in pts.items():
            per_window = []
            for t, (nh, chi, fit, pur, maj) in zip(tr, rr):
                keep = (pur >= .5) & (maj >= 0) & np.isfinite(fit[:, 0])
                if wp != "all":
                    keep &= (nh >= nh_min) & (chi < float(chi_max))
                per_window.append(np.isin(t["keys"], maj[keep]))
            found[wp, c] = np.concatenate(per_window)
    boundaries = [.25, .5, 1, 2]
    cross = np.zeros((5, 5), int)
    np.add.at(cross, (np.digitize(records["nearest"], boundaries), np.digitize(records["earliest"], boundaries)), 1)
    observations = {"bin_transition_nearest_to_earliest": cross.tolist(), "changed_bins": int(cross.sum() - np.trace(cross))}
    checks = [("S4", "S0"), ("S4", "G100_gate"), ("G100_gate_pairs", "G100_gate"), ("G100_gate_pairs", "S4")]
    for order in ("nearest", "earliest"):
        observations[order] = {}
        for label, lo, hi in (("1–2 ns", 1, 2), ("≥1 ns", 1, np.inf), ("≥2 ns", 2, np.inf)):
            residual = records[order]
            chosen = (residual >= lo) & (residual < hi)
            d = np.bincount(win[chosen], minlength=100)
            component = records[order + "_components"]
            with_mother = chosen & np.isfinite(component[:, 0])
            comp = component[with_mother]
            total = residual[with_mother].sum()
            row = dict(den=int(d.sum()), windows=int(np.count_nonzero(d)), max_window=int(d.max()),
                       components=dict(n=len(comp), mean=dict(zip(COMPONENTS, comp.mean(0).tolist())),
                           residual_mean_ns=float(np.mean(residual[with_mother])), signed_fraction=dict(zip(COMPONENTS, (comp.sum(0) / total).tolist()))))
            for wp in ("all", "WP2", "24", "480"):
                f = {c: np.bincount(win[chosen & found[wp, c]], minlength=100) for c in controls}
                row[wp] = {"found": {c: int(a.sum()) for c, a in f.items()},
                           "paired": {f"{a}-{b}": dict(pp=float(100 * (f[a] - f[b]).sum() / d.sum()),
                                       ci95_pp=ci(100 * ratio(bt @ (f[a] - f[b]), bt @ d)))
                                      for a, b in checks if a in f and b in f}}
            observations[order][label] = row
    return observations
