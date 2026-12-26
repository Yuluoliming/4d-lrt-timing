"""Phase 1 addendum, cross-host evidence: recompute production windows on the other host, into a separate directory.

Same code path as scripts/phase1/p1_run.py (overlay_window / ttbar_window -> offset4d.p1event.process, same event keys,
same chunking rule NCH = 4 threads); only the output directory differs, so data/phase1/events is never touched.
Compare afterwards with scripts/phase1/p1_crosscheck.py.
Usage: python -I scripts/phase1/p1_rerun_xhost.py OUT_DIR name [name ...]     names like sig_010 or tt_070
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_run  # noqa: E402  (module level: thread count, map, data paths; main() is not run)

from offset4d.p1event import process  # noqa: E402
from offset4d.window import Store, overlay_window, ttbar_window  # noqa: E402


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:]
    D1 = p1_run.D1
    sig = p1_run.Signal()
    pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    man = dict(np.load(D1 / "overlay_manifest.npz"))
    tt = Store(D1 / "ttbar_pu200_n100/compact/hits", salt=0x77)
    for n in names:
        kind, i = n.split("_"); i = int(i)
        if (out / f"{n}.npz").exists():
            continue
        t0 = time.time()
        if kind == "sig":
            w = overlay_window(i, sig, pu, man, 500)
            parts, eid = sig.particles(i)
            res = process(w, p1_run.mc, i, p1_run.NCH, parts)
            meta = {"kind": "sig", "g": i, "event_id": eid, "block": i // 50, "K": int(man["K"][i]), "N": int(man["N"][i])}
        else:
            w = ttbar_window(i, tt)
            res = process(w, p1_run.mc, 100000 + i, p1_run.NCH)
            meta = {"kind": "tt", "j": i, "event_id": int(tt.event_id[i])}
        tmp = out / f"{n}.tmp.npz"
        np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in res.items()}, **meta)
        os.replace(tmp, out / f"{n}.npz")
        print(f"{n}: {time.time() - t0:.1f} s, threads {p1_run.NTH}", flush=True)


if __name__ == "__main__":
    main()
