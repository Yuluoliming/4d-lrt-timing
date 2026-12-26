"""Closing check of the round-5 follow-up.  Usage: python -I scripts/phase2_exploratory/r5_closing_check.py [--write]
Checks the frozen prereg, 16 code files, 6 inputs, the 53 registered Phase 1 files and the 4,607 Phase 2 provenance entries.
--write also writes SHA256SUMS.txt of outputs/phase2_exploratory (with the scripts) and outputs/phase2_r5_polish (LF, sha256sum -c
from the project root)."""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(__file__).resolve().parents[2]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def compare(name, want):
    want = want if isinstance(want, list) else list(want.items())
    with ThreadPoolExecutor(8) as ex:
        bad = [k for k, ok in zip((k for k, _ in want), ex.map(lambda kv: (R / kv[0]).is_file() and sha(R / kv[0]) == kv[1], want)) if not ok]
    print(f"{name}: {len(want) - len(bad)}/{len(want)} unchanged", bad[:5] if bad else "")
    return not bad


ok = compare("frozen files (prereg v1, v3.1, phase1 and phase2 metrics, provenance list)", {
    "configs/prereg_phase2_v1.json": "6d885bb2ecbe34d8dc729a2b87a3ec7150fa79c28f679cad6f3bd7b53fb81bc1",
    "outputs/phase2/phase2_metrics.json": "1c727ef5db1f6fd67147ce7a23dbf412539abbef593d0be8991b9bd099a2b7b0",
    "outputs/phase2/phase2_provenance_SHA256SUMS.txt": "181e8a696c864d1944dd07ceb6b1c4fdd7963e22c5d954569625cb470dac98d3"})
for f, h in (("configs/prereg_v3_1.json", "76b2e828"), ("outputs/phase1/phase1_metrics.json", "8542e34b")):
    good = sha(R / f).startswith(h); ok &= good; print(f"{f}: {'unchanged' if good else 'CHANGED'}")
P = json.loads((R / "configs/prereg_phase2_v1.json").read_text(encoding="utf-8"))
ok &= compare("frozen code", P["frozen_code_sha256"]); ok &= compare("frozen inputs", P["frozen_input_sha256"])
S = json.loads((R / "outputs/phase1/phase1_metrics.json").read_text(encoding="utf-8"))["sha256"]
want = {}
for g, d in S.items():
    for k, h in d.items():
        c = [x for x in (k, f"outputs/phase1/{k}", f"outputs/phase1/figures/{k}") if (R / x).is_file()]
        want[c[0] if c else k] = h
ok &= compare("Phase 1 registered files (results, code, figures)", want)
ok &= compare("Phase 2 provenance", [(ln[66:].strip().lstrip("*"), ln[:64]) for ln in (R / "outputs/phase2/phase2_provenance_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln and ln[0] != "#"])
if "--write" in sys.argv:
    for out, dirs in (("outputs/phase2_exploratory", ("outputs/phase2_exploratory", "scripts/phase2_exploratory")), ("outputs/phase2_r5_polish", ("outputs/phase2_r5_polish",))):
        fs = sorted(p for d in dirs for p in (R / d).rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt" and "__pycache__" not in p.parts)
        with ThreadPoolExecutor(8) as ex:
            t = "".join(f"{h}  {p.relative_to(R).as_posix()}\n" for h, p in zip(ex.map(sha, fs), fs))
        (R / out / "SHA256SUMS.txt").write_text(t, encoding="utf-8", newline="\n"); print(f"{out}/SHA256SUMS.txt: {len(fs)} files")
print("ALL UNCHANGED" if ok else "SOMETHING CHANGED")
sys.exit(0 if ok else 1)
