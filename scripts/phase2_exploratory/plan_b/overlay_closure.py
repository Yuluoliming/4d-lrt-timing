"""Post-freeze comparison of single-donor, separate-BX and own-only windows."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from production import COMBINED, OUT, P
from compact_graph import compact_candidates
from offset4d.constants import BX_NS, C_MM_PER_NS
from offset4d.controls import measure
from offset4d.timing import crn_draws
from offset4d.window import _concat

CONTROLS = ("S0", "S0_gate", "G100_gate", "S4", COMBINED)
BX_GROUPS = ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 40), (40, np.inf))
TIME_EDGES = [-50, -25, -15, -10, -5, -3, -2, -1, -.5, 0, .5, 1, 2, 3, 5, 10, 15, 25, 50]
FOLDER = OUT / "overlay_closure"
R = P.R


class Sample:
    def __init__(self):
        self.signal = R.SignalSample(P.D1 / "signal_hp_pu0_n500/compact", 10, 0x5160)
        self.pu = {s: P.Store(P.D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
        with np.load(P.D1 / "overlay_manifest.npz") as data:
            self.manifest = dict(data)
        m = self.manifest
        assert len(np.unique(np.c_[m["shard"], m["row"]], axis=0)) == m["off"][-1]
        # Also exclude event 0, the cyclic donor of test window 499.
        self.donors = np.random.default_rng([20261218, 0x4258]).permutation(np.arange(1, 400))[:350].reshape(50, 7)

    def single(self, g):
        return P.overlay_window(g, self.signal, self.pu, self.manifest, 500)

    def separate(self, g, own):
        parts = [(2, {}, True)]  # actual donor parts have positive source indices
        cols = list(self.signal.h[0].c)
        parts[0] = (2, {k: own[k][:0] for k in (*cols, "t_window")}, True)
        bx_sizes = []
        for donor, (lo, hi) in zip(self.donors[g - 400], BX_GROUPS):
            m = self.manifest
            start, stop = m["off"][donor:donor + 2]
            count = 0
            for idx in range(start - 1, stop):
                h = self.signal.row(donor) if idx == start - 1 else self.pu[int(m["shard"][idx])].row(int(m["row"][idx]))
                t = h["t"].astype(float)
                keep = (t >= BX_NS * lo) & (t < BX_NS * hi)
                if not keep.any():
                    continue
                selected = {k: v[keep] for k, v in h.items()}
                selected["t_window"] = np.mod(t[keep], BX_NS)
                count += int(keep.sum())
                parts.append((2 if idx == start - 1 else 3, selected, True))
            bx_sizes.append(count)
        tails = _concat(parts)
        tails["src"] += int(own["src"].max())
        w = {k: np.concatenate((own[k], tails[k])) for k in own}
        return w, bx_sizes


def random_pair_hist(w, pairs, g):
    """Random distinct-particle hits on calibrated directed layer edges, before gating."""
    rng = np.random.default_rng([20261218, 0x5041, g])
    xyz = np.column_stack([w[k] for k in ("x", "y", "z")]).astype(float)
    ids = R.hit_keys(w)
    layers = {int(layer): np.flatnonzero(w["lid"] == layer) for layer in np.unique(w["lid"])}
    residuals = []
    for b, c in pairs:
        if b not in layers or c not in layers:
            continue
        i, j = [rng.choice(layers[k], 512, replace=True) for k in (b, c)]
        distinct = (ids[i] != ids[j]) | (ids[i] < 0)
        i, j = i[distinct], j[distinct]
        residuals.append(w["t_window"][j] - w["t_window"][i] - np.linalg.norm(xyz[j] - xyz[i], axis=1) / C_MM_PER_NS)
    residual = np.concatenate(residuals)
    return np.bincount(np.digitize(residual, TIME_EDGES), minlength=len(TIME_EDGES) + 1).tolist()


def occupancy(w):
    mod, counts = np.unique(w["mod"], return_inverse=False, return_counts=True)
    order = np.argsort(w["mod"], kind="stable")
    first = np.r_[0, np.cumsum(counts)[:-1]]
    layers = w["lid"][order[first]]
    return {"modules": len(mod), "total_hits": int(counts.sum()), "hist": np.bincount(counts).tolist(),
            "hits_per_layer": np.bincount(w["lid"], minlength=48).tolist(),
            "modules_per_layer_ge30": np.bincount(layers[counts >= 30], minlength=48).tolist(),
            "q95_q99_max": [*np.percentile(counts, [95, 99]).tolist(), int(counts.max())]}


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def census(sample):
    """Reproduce the audit counts and check collision phases by simulation event ID."""
    root = P.D1 / "signal_hp_pu0_n500"
    vertex_time = []
    for block in (8, 9):
        p = "MCParticles/MCParticles."
        with uproot.open(root / f"block_{block}/edm4hep.root") as data:
            records = data["events"].arrays([p + "PDG", p + "time"], library="np")
        for pid, t in zip(records[p + "PDG"], records[p + "time"]):
            times = t[np.abs(pid) == 36]
            assert len(times) == 2 and np.isclose(times[0], times[1])
            vertex_time.append(float(times[0]))  # EDM4hep time is in ns
    assert len(vertex_time) == 100
    rows = []
    for g in range(400, 500):
        w = sample.single(g)
        t = w["t"]
        assert np.array_equal(w["oot"], t >= BX_NS)
        negative = t < 0
        gsig = negative & (w["owner"] == 0)
        vtx_t = vertex_time[g - 400]
        group = np.digitize(t, [0, 25, 50, 100, 1000])
        removals = {}
        for control in ("S0_gate", "G100_gate"):
            ctl = R.control(control)
            _, _, keep = measure(ctl, w["t_window"], w["det"], w["mod"], w["x"], w["y"], w["z"], crn_draws(len(t), g))
            removals[control] = np.bincount(group[~keep], minlength=6).tolist()
        rows.append(dict(g=g, hits=np.bincount(group, minlength=6).tolist(), removals=removals,
                         negative_own_signal=int(gsig.sum()), negative_own_pileup=int((negative & (w["owner"] == 1)).sum()),
                         signal_collision_time_ns=vtx_t, negative_signal_at_or_after_collision=int((t[gsig] >= vtx_t - 1e-6).sum())))
    save(FOLDER / "hit_census.json", rows)
    totals = np.sum([row["hits"] for row in rows], axis=0)
    assert totals.sum() == 24458373 and totals[0] == 101936
    print(f"hit census totals {totals}, negative signal {sum(row['negative_own_signal'] for row in rows)}", flush=True)


def one(sample, geo, mc, g, use_compact):
    wd = FOLDER / f"g{g:03d}"
    wd.mkdir(parents=True, exist_ok=True)
    marker = wd / "diagnostics.json"
    if marker.exists():
        prior = json.loads(marker.read_text())
        return prior["elapsed_s"] - prior["memory_wait_s"]
    start = time.perf_counter()
    single = sample.single(g)
    ownmask = ~single["oot"]
    own = {k: v[ownmask] for k, v in single.items()}
    multi, bx_sizes = sample.separate(g, own)
    baseline = crn_draws(len(single["t"]), g)
    own_draw = {k: v[ownmask] for k, v in baseline.items()}
    multi_draw = crn_draws(len(multi["t"]), g + 400000)
    for k in multi_draw:
        multi_draw[k][:ownmask.sum()] = own_draw[k]
    permutation = P.event_permutation(len(multi["t"]), (0x0E7 << 32) + g, P.DEFAULT_SEED)
    multi = {k: v[permutation] for k, v in multi.items()}
    multi_draw = {k: v[permutation] for k, v in multi_draw.items()}
    report = {"g": g, "donors": sample.donors[g - 400].tolist(), "donor_hits": bx_sizes}
    variants = (("single", single, baseline), ("own", own, own_draw), ("multi", multi, multi_draw))
    for mode, w, draw in variants:
        report[mode] = {"occupancy": occupancy(w), "pair_hist": random_pair_hist(w, mc.pairs, g)}
    save(wd / "source_diagnostics.json", report)
    waited = 0.0
    for controls in (CONTROLS[1:], CONTROLS[:1]):
        for mode, w, draw in variants[1:]:
            target = wd / mode
            target.mkdir(exist_ok=True)
            available = psutil.virtual_memory().available / 2**30
            compact_this_run = controls == ("S0",) and use_compact and (mode == "multi" or available < 38)
            if controls == ("S0",) and not (target / "S0.npz").exists():
                started = time.perf_counter()
                # Keep room for temporary arrays on the physical host.
                limit = {"multi": 27, "own": 22}[mode] if compact_this_run else {"multi": 49, "own": 38}[mode]
                while (available := psutil.virtual_memory().available / 2**30) < limit:
                    print(f"overlay g{g} {mode}: memory wait {available:.1f} / {limit} GiB", flush=True)
                    time.sleep(30)
                waited += time.perf_counter() - started
            # Maintain frozen random draws for the unchanged same-collision hits.
            def same_own_draw(n, key):
                assert n == len(w["t"]) and key == g
                return draw
            R.crn_draws = same_own_draw
            original = R.candidates
            if compact_this_run:
                R.candidates = compact_candidates
            try:
                P.run_controls(w, g, controls, [("full", "LRT")], target, geo, mc,
                               {"g": g, "overlay": mode, "compact_doublet_index": compact_this_run})
            finally:
                R.crn_draws = crn_draws
                R.candidates = original
    report["elapsed_s"] = time.perf_counter() - start
    report["memory_wait_s"] = waited
    save(marker, report)
    print(f"overlay g{g} complete, {report['elapsed_s']:.1f} seconds", flush=True)
    return report["elapsed_s"] - waited


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    sample = Sample()
    if sys.argv[1:] == ["census"]:
        census(sample)
        return
    P.check_freeze("test")
    geo = P.load_default(P.ROOT)
    mc = P.MapCal(P.ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
    if sys.argv[1:] == ["verify-compact"]:
        g = 400
        w = sample.single(g)
        disk = FOLDER / "verify_compact"
        disk.mkdir(exist_ok=True)
        R.candidates = compact_candidates
        P.run_controls(w, g, ["S0"], [("full", "LRT")], disk, geo, mc, {"g": g, "compact_doublet_index": True})
        key = "full-LRT"
        with np.load(disk / "S0.npz") as trial, np.load(P.D2 / f"production/test/g{g}/S0.npz") as reference:
            for k in ("hits", "nh", "fit", "chi2ndf", "pur", "maj"):
                assert np.array_equal(trial[f"{key}/{k}"], reference[f"{key}/{k}"], equal_nan=True), k
            a, b = [json.loads(str(z["meta"]))["runs"][key] for z in (trial, reference)]
            assert all(a[k] == b[k] for k in ("n_triplets", "graph", "n_candidates", "n_kept", "n_outlier_hits"))
        save(disk / "verification.json", dict(window=g, identical_to_frozen=True))
        print("Compact doublet indexing agrees with frozen g400 no-timing chain", flush=True)
        return
    assert sys.argv[1:] in ([], ["compact"])
    use_compact = sys.argv[1:] == ["compact"]
    assert not use_compact or read_verification(), "Verify compact doublet indexing against production before using it"
    pilot = [one(sample, geo, mc, g, use_compact) for g in (400, 401)]
    projected = float(np.mean(pilot) * 50)
    stop = 450 if projected < 1500 else 430
    save(FOLDER / "scope.json", dict(pilot_seconds=pilot, projected_50_seconds=projected,
                                     windows=list(range(400, stop)), compact_doublet_index=use_compact,
                                     bx_groups=[(int(a), None if not np.isfinite(b) else b) for a, b in BX_GROUPS],
                                     pair_edges_ns=TIME_EDGES))
    print(f"50-window projection {projected:.1f} seconds. Running {stop - 400} windows", flush=True)
    for g in range(402, stop):
        one(sample, geo, mc, g, use_compact)


def read_verification():
    path = FOLDER / "verify_compact/verification.json"
    return path.exists() and json.loads(path.read_text())["identical_to_frozen"]


if __name__ == "__main__":
    main()
