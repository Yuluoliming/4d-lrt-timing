"""Full sha256 provenance list of the Phase 2 production.

Lists (sha256, size, path) of: the frozen prereg and its .sha256; every frozen code file and input (checked against
configs/prereg_phase2_v1.json, a mismatch stops the script); the slow-LLP compact stores; every production and timing
file (data/phase2/production, timing, timing_superseded, timing_diag); the Phase 2 scripts; the analysis outputs present when it runs.
Writes outputs/phase2/phase2_provenance_SHA256SUMS.txt (sha256sum format) and prints the counts per group.
Usage: python -I scripts/phase2/p24_provenance.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "configs/prereg_phase2_v1.json"
OUT = ROOT / "outputs/phase2/phase2_provenance_SHA256SUMS.txt"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return str(Path(p).relative_to(ROOT)).replace("\\", "/")


def main():
    d = json.loads(PRE.read_text(encoding="utf-8"))
    want = Path(str(PRE) + ".sha256").read_text().split()[0]
    assert sha(PRE) == want, "prereg sha256"
    for sect in ("frozen_code_sha256", "frozen_input_sha256"):
        for f, h in d[sect].items():
            assert sha(ROOT / f) == h, f"{sect}: {f}"
    groups = {
        "prereg": [PRE, Path(str(PRE) + ".sha256")],
        "frozen_code": [ROOT / f for f in d["frozen_code_sha256"]],
        "frozen_inputs": [ROOT / f for f in d["frozen_input_sha256"]],
        "slow_llp_compact": sorted(p for p in (ROOT / "data/phase2/slow_llp_hp_pu0_n100/compact").rglob("*") if p.is_file()),
        "production": sorted(p for p in (ROOT / "data/phase2/production").rglob("*.npz") if ".tmp" not in p.name),
        "timing": sorted(p for p in (ROOT / "data/phase2/timing").rglob("*.npz") if ".tmp" not in p.name),
        "timing_superseded": sorted(p for p in (ROOT / "data/phase2/timing_superseded").rglob("*.npz") if ".tmp" not in p.name),
        "timing_diag": sorted(p for p in (ROOT / "data/phase2/timing_diag").rglob("*.npz") if ".tmp" not in p.name),
        "scripts": sorted(list((ROOT / "scripts/phase2").glob("*.py")) + list((ROOT / "scripts/phase2").glob("*.sh"))),
        "production_logs": sorted([*(ROOT / "outputs/phase2/logs").glob("p23_*.log"),
                                   *[q for q in [ROOT / "data/phase2/production_mac/SHA256SUMS_mac.txt"] if q.exists()]]),
        "analysis": sorted(p for p in [ROOT / "outputs/phase2/phase2_metrics_body.json", ROOT / "outputs/phase2/phase2_timing.json",
                                       *(ROOT / "outputs/phase2/crosscheck").glob("*.json"),
                                       ROOT / "outputs/phase2/slow_llp/slow_llp_qc.json"] if p.exists()),
    }
    lines, counts = [], {}
    for g, files in groups.items():
        counts[g] = len(files)
        lines += [f"{sha(p)}  {rel(p)}\n" for p in files]
    OUT.write_text(f"# Phase 2 provenance, prereg {want}; groups: " + json.dumps(counts) + "\n" + "".join(lines))
    print(counts, "->", rel(OUT), sha(OUT)[:16])


if __name__ == "__main__":
    main()
