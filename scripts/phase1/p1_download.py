"""P1.1: download the ColliderML Release-1 shards Phase 1 needs, to E:\\Q4D-LRT\\data\\phase1 only, with sha256 checks.

pileup_only_pu0 : tracker_hits + tracks, shards 0..10 (7,323 rows each = 80,553 rows).  500 signal events need
                  Poisson(200) x 0.7323 rows each = 73,230 expected (sd ~270) without replacement: 10 shards would run
                  out in about half of the draws, 11 leave a 7,323-row (27 sd) margin.
ttbar_pu200     : tracker_hits, particles, tracks, shard 0 (the first 100 events).
Each file: streamed to <name>.part, sha256 compared with the LFS oid from the Hub tree API, then renamed.
Resumable: a file whose size and sha256 already match is skipped.
Usage: python -I scripts/phase1/p1_download.py
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402

env.assert_c_headroom(40.0)
API = "https://huggingface.co/api/datasets/CERN/ColliderML-Release-1/tree/main/data/"
RES = "https://huggingface.co/datasets/CERN/ColliderML-Release-1/resolve/main/data/"
N_PU = 11
JOBS = [(f"pileup_only_pu0_{k}", s, ROOT / "data/phase1/pileup_only" / k) for k in ("tracker_hits", "tracks") for s in range(N_PU)]
JOBS += [(f"ttbar_pu200_{k}", 0, ROOT / "data/phase1/ttbar_pu200_n100" / k) for k in ("tracker_hits", "particles", "tracks")]


def tree(cfg):
    for attempt in range(8):
        try:
            r = requests.get(API + cfg, timeout=60)
            r.raise_for_status()
            return {Path(f["path"]).name: f for f in r.json() if f["type"] == "file"}
        except Exception as e:  # transient reset from the Hub: back off and retry
            print(f"   tree {cfg}: retry after {e!r}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"tree listing failed: {cfg}")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(job, meta):
    cfg, shard, dst = job
    name = f"train-{shard:05d}-of-01000.parquet"
    m = meta[cfg][name]
    size, oid = int(m["size"]), m["lfs"]["oid"]
    dst.mkdir(parents=True, exist_ok=True)
    out = dst / name
    if out.exists() and out.stat().st_size == size and sha(out) == oid:
        return {"file": str(out.relative_to(ROOT)), "bytes": size, "sha256": oid, "status": "present"}
    part = out.with_suffix(".part")
    t0 = time.time()
    for attempt in range(6):
        try:
            have = part.stat().st_size if part.exists() else 0
            hdr = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(RES + f"{cfg}/{name}", headers=hdr, stream=True, timeout=120) as r:
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(part, mode) as f:
                    for b in r.iter_content(8 << 20):
                        f.write(b)
            if part.stat().st_size == size:
                break
        except Exception as e:  # network hiccup: resume
            print(f"   retry {cfg}/{name} after {e!r}", flush=True)
            time.sleep(5 * (attempt + 1))
    got = sha(part)
    if got != oid:
        part.unlink()
        raise RuntimeError(f"sha256 mismatch {cfg}/{name}")
    part.rename(out)
    dt = time.time() - t0
    print(f"   {cfg}/{name}: {size/1e6:.0f} MB in {dt:.0f} s ({size/1e6/max(dt,1e-3):.0f} MB/s), sha256 ok", flush=True)
    return {"file": str(out.relative_to(ROOT)), "bytes": size, "sha256": oid, "status": "downloaded", "seconds": dt}


if __name__ == "__main__":
    t0 = time.time()
    meta = {c: tree(c) for c in sorted({j[0] for j in JOBS})}
    need = sum(int(meta[c][f"train-{s:05d}-of-01000.parquet"]["size"]) for c, s, _ in JOBS)
    print(f"{len(JOBS)} files, {need/1e9:.2f} GB; C: {env.disk_snapshot()['drives']}", flush=True)
    with ThreadPoolExecutor(4) as ex:
        rec = list(ex.map(lambda j: fetch(j, meta), JOBS))
    man = {"source": RES, "files": rec, "total_bytes": sum(r["bytes"] for r in rec), "seconds": time.time() - t0,
           "disk_after": env.disk_snapshot()}
    (ROOT / "data/phase1/download_manifest.json").write_text(json.dumps(man, indent=1))
    cfree = man["disk_after"]["drives"].get("C:\\", {}).get("free_gb")
    print(f"done: {man['total_bytes']/1e9:.2f} GB in {man['seconds']/60:.1f} min; C: free {cfree} GB", flush=True)
