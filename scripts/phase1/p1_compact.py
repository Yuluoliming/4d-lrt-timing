"""P1.1: convert the downloaded / generated tables to the compact memory-mapped stores of offset4d.window.

  pileup  : data/phase1/pileup_only/compact/shard_SS   (11 shards; used = hit on a pu0 track of its own collision)
  ttbar   : data/phase1/ttbar_pu200_n100/compact/hits + /particles (used = hit on a released pu200 prompt track)
  signal  : data/phase1/signal_hp_pu0_n500/compact/block_K/hits + /particles (blocks with a SHA256SUMS only)
Checks printed: track hit_ids point at hits of the track's majority particle (alignment of the used flags), hits per
row, late fraction, first-pass used fraction.
Usage: python -I scripts/phase1/p1_compact.py [pileup] [ttbar] [signal]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
from offset4d.signal import convert_block  # noqa: E402
from offset4d.window import write_store  # noqa: E402

D1 = ROOT / "data/phase1"
HCOLS = ["event_id", "x", "y", "z", "true_x", "true_y", "true_z", "time", "particle_id", "detector", "volume_id",
         "layer_id", "surface_id"]
PCOLS = ["particle_id", "pdg_id", "charge", "vx", "vy", "vz", "px", "py", "pz", "vertex_primary", "parent_id", "primary"]
STATS = {}


def released_rows(hits_file, tracks_file):
    """Rows of a released tracker_hits shard with `used` from the tracks shard (joined on event_id)."""
    H = pq.read_table(hits_file, columns=HCOLS)
    T = pq.read_table(tracks_file, columns=["event_id", "hit_ids", "majority_particle_id"])
    tr = {int(e): i for i, e in enumerate(T.column("event_id").to_numpy())}
    rows, n_on, n_maj = [], 0, 0
    for i in range(H.num_rows):
        r = {c: H.column(c)[i].values.to_numpy(zero_copy_only=False) for c in HCOLS[1:]}
        r["particle_id"] = r["particle_id"].astype(np.int64)
        used = np.zeros(len(r["x"]), bool)
        j = tr.get(int(H.column("event_id")[i].as_py()))
        if j is not None:
            hid = T.column("hit_ids")[j].values
            maj = T.column("majority_particle_id")[j].values.to_numpy().astype(np.int64)
            off = hid.offsets.to_numpy(); off = off - off[0]
            flat = hid.flatten().to_numpy(zero_copy_only=False).astype(np.int64)
            used[flat] = True
            n_on += len(flat)
            n_maj += int(np.sum(r["particle_id"][flat] == np.repeat(maj, np.diff(off))))
        r["used"] = used
        rows.append(r)
    return rows, H.column("event_id").to_numpy(), n_maj / max(n_on, 1)


def particle_rows(file):
    P = pq.read_table(file, columns=["event_id"] + PCOLS)
    return [{c: P.column(c)[i].values.to_numpy(zero_copy_only=False) for c in PCOLS} for i in range(P.num_rows)], \
        P.column("event_id").to_numpy()


def write_particles(dst, rows, eids, cols):
    dst = Path(dst); dst.mkdir(parents=True, exist_ok=True)
    n = np.array([len(r[cols[0]]) for r in rows], np.int64)
    np.save(dst / "off.npy", np.concatenate([[0], np.cumsum(n)]))
    np.save(dst / "event_id.npy", np.asarray(eids, np.int64))
    for c in cols:
        v = np.concatenate([np.asarray(r[c]) for r in rows])
        np.save(dst / f"{c}.npy", v.astype(np.float64) if v.dtype.kind == "f" else v)


def summary(name, rows):
    n = np.array([len(r["x"]) for r in rows]); t = np.concatenate([r["time"] for r in rows])
    u = np.concatenate([r["used"] for r in rows])
    s = {"rows": len(rows), "hits": int(n.sum()), "hits_per_row_mean": float(n.mean()), "late_frac": float(np.mean(t >= 25)),
         "used_frac": float(u.mean())}
    print(f"   {name}: {s}", flush=True)
    return s


def do_pileup():
    for s in range(11):
        dst = D1 / f"pileup_only/compact/shard_{s:02d}"
        if (dst / "pid.npy").exists():
            continue
        t0 = time.time()
        f = f"train-{s:05d}-of-01000.parquet"
        rows, eids, maj = released_rows(D1 / "pileup_only/tracker_hits" / f, D1 / "pileup_only/tracks" / f)
        write_store(dst, rows, eids)
        STATS[f"pileup_shard_{s:02d}"] = dict(summary(f"pileup shard {s}", rows), track_hits_on_majority=maj,
                                              seconds=time.time() - t0)


def do_ttbar():
    dst = D1 / "ttbar_pu200_n100/compact"
    f = "train-00000-of-01000.parquet"
    rows, eids, maj = released_rows(D1 / "ttbar_pu200_n100/tracker_hits" / f, D1 / "ttbar_pu200_n100/tracks" / f)
    write_store(dst / "hits", rows, eids)
    prow, peids = particle_rows(D1 / "ttbar_pu200_n100/particles" / f)
    assert np.array_equal(peids, eids), "ttbar particles / hits event order differs"
    write_particles(dst / "particles", prow, peids, PCOLS)
    STATS["ttbar"] = dict(summary("ttbar_pu200", rows), track_hits_on_majority=maj)


def do_signal():
    for k in range(10):
        bd = D1 / f"signal_hp_pu0_n500/block_{k}"
        dst = D1 / f"signal_hp_pu0_n500/compact/block_{k}"
        if not (bd / "SHA256SUMS").exists() or (dst / "particles" / "from36.npy").exists():
            continue
        evs = convert_block(bd)
        rows = [h for _, h, _ in evs]
        for h in rows:
            h["true_x"], h["true_y"], h["true_z"] = h["true_x"], h["true_y"], h["true_z"]
        write_store(dst / "hits", rows, [e for e, _, _ in evs])
        pc = PCOLS[:9] + ["parent_id", "primary", "edm_index", "gen_status", "from36"]
        write_particles(dst / "particles", [p for _, _, p in evs], [e for e, _, _ in evs], pc)
        np.save(dst / "n36.npy", np.array([p["n36"] for _, _, p in evs]))
        STATS[f"signal_block_{k}"] = summary(f"signal block {k}", rows)


if __name__ == "__main__":
    what = sys.argv[1:] or ["pileup", "ttbar", "signal"]
    t0 = time.time()
    for w in what:
        {"pileup": do_pileup, "ttbar": do_ttbar, "signal": do_signal}[w]()
    out = ROOT / "outputs/phase1/compact_stats.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(STATS)
    out.write_text(json.dumps(old, indent=1))
    print(f"done in {time.time() - t0:.0f} s", flush=True)
