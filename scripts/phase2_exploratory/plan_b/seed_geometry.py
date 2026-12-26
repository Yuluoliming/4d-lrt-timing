"""Hold the nominal z acceptance at 200 mm with the frozen layer margins."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from production import OUT, P, ROOT
from offset4d.layers import INNER4_PAIRS
from offset4d.p1event import LAYOUT_A, MapCal, _X, run_group, scenario_arrays
from offset4d.scenarios_p1 import Layout


def main():
    P.check_freeze("test")
    base = P.D1
    sig = P.R.SignalSample(base / "signal_hp_pu0_n500/compact", 10, 0x5160)
    pu = {s: P.Store(base / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    with np.load(base / "overlay_manifest.npz") as data:
        manifest = dict(data)
    mc = MapCal(ROOT / "outputs/phase1/calibration/map_cal.npz")
    mc.CAL[:, 3] = mc.CAL[:, 5]
    inner = [mc.pairs.index(pair) for pair in INNER4_PAIRS]
    layout = Layout(["S0"])

    def aggregate(counts, bit):
        return [int(x) for x in (counts[inner, 4, bit].sum(), counts[:, 3, bit].sum(), counts[:, 2, bit].sum())]

    folder = OUT / "seed_geometry"
    folder.mkdir(parents=True, exist_ok=True)

    def window(g):
        path = folder / f"g{g:03d}.json"
        if path.exists():
            return json.loads(path.read_text())
        start = time.perf_counter()
        w = P.overlay_window(g, sig, pu, manifest, 500)
        x, y, z = (w[k].astype(float) for k in ("x", "y", "z"))
        X = _X(w["det"], x, y, z, False)
        T, SG, keep = scenario_arrays(layout, w, x, y, z, g)
        counts, _ = run_group(layout, X, T, SG, keep, w["lid"], mc, P.NCH)
        with np.load(base / f"events/sig_{g:03d}.npz") as saved:
            frozen = saved["countsA"]
        prompt, lrt = [aggregate(frozen, LAYOUT_A.bit("S0", "full", acc)) for acc in ("prompt", "LRT")]
        fixed = aggregate(counts, layout.bit("S0", "full", "LRT"))
        assert prompt == aggregate(counts, layout.bit("S0", "full", "prompt")), g
        assert all(a <= b <= c for a, b, c in zip(prompt, fixed, lrt)), g
        record = dict(g=g, prompt=prompt, transverse_only=fixed, lrt=lrt, seconds=time.perf_counter() - start)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(path)
        print(record, flush=True)
        return record

    pilot = [window(g) for g in (0, 5)]
    projected = pilot[1]["seconds"] * 500
    ids = list(range(500)) if projected < 300 else list(range(0, 500, 5))
    print(f"500-window projection {projected:.1f} s, running {len(ids)} windows", flush=True)
    payload = dict(pilot=pilot, projected_500_seconds=projected, windows=ids,
                   measures=["inner4_primary_support", "all_support", "all_triplets"])
    rows = [window(g) for g in ids]
    for name in ("prompt", "transverse_only", "lrt"):
        sums = np.sum([r[name] for r in rows], axis=0)
        payload[name] = {"counts": sums.tolist(), "over_prompt": (sums / np.sum([r["prompt"] for r in rows], axis=0)).tolist()}
    (folder / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
