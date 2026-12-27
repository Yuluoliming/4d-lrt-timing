"""Assemble outputs/phase2/phase2_metrics.json and its .sha256 (Phase 2 Step 4, last step).

Checks the frozen prereg (status, .sha256) and every frozen code / input hash, then collects: the metrics body
(p24_analysis.py), the timing benchmark (p24_timing.py), the cross-host and merge checks (p24_crosshost.py,
p24_merge_mac.py), the provenance list (p24_provenance.py, by sha256), the slow-LLP QC, the tables and figures (by
sha256), and the software versions.  NaN becomes null (strict JSON).  Refuses to overwrite a finished file.
Usage: python -I scripts/phase2/p24_finalize.py
"""
import datetime as dt
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase2"
PRE = ROOT / "configs/prereg_phase2_v1.json"
DST = OUT / "phase2_metrics.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return str(Path(p).relative_to(ROOT)).replace("\\", "/")


def clean(x):
    if isinstance(x, float):
        return None if (math.isnan(x) or math.isinf(x)) else x
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def main():
    if DST.exists():
        sys.exit("phase2_metrics.json exists: remove it deliberately before re-assembling")
    pre = json.loads(PRE.read_text(encoding="utf-8"))
    pre_sha = Path(str(PRE) + ".sha256").read_text().split()[0]
    assert pre["status"].startswith("FROZEN") and sha(PRE) == pre_sha
    for sect in ("frozen_code_sha256", "frozen_input_sha256"):
        for f, h in pre[sect].items():
            assert sha(ROOT / f) == h, f"{sect}: {f}"
    body = json.loads((OUT / "phase2_metrics_body.json").read_text())
    timing = json.loads((OUT / "phase2_timing.json").read_text())
    xh = json.loads((OUT / "crosscheck/crosshost.json").read_text())
    mg = json.loads((OUT / "crosscheck/merge_check.json").read_text())
    prov = OUT / "phase2_provenance_SHA256SUMS.txt"
    figs = sorted(p for p in (OUT / "figures").glob("P2_*") if p.suffix in (".pdf", ".png"))
    import numpy, numba, matplotlib, mplhep  # noqa: E401
    m = {
        "schema": "offset4d phase2 metrics v1",
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "prereg": {"file": rel(PRE), "sha256": pre_sha, "status": pre["status"][:40]},
        "frozen_code_sha256_verified": pre["frozen_code_sha256"],
        "frozen_input_sha256_verified": pre["frozen_input_sha256"],
        "chainer_settings": pre["chainer"]["settings"],
        "working_points": {k: {q: v for q, v in pre["chainer"]["working_points"][k].items() if q in ("min_hits", "chi2ndf_max", "rule")}
                           for k in ("WP1", "WP2")},
        "bootstrap": {"seed": [20261218, 0xB007], "resamples": 1000, "interval": "95% percentile, window level, ratio of sums"},
        "results": body,
        "timing_benchmark": timing,
        "cross_host": {"registered": xh["registered"], "registered_agree": xh["registered_agree"], "extended": xh["extended"],
                       "summary": xh["summary"], "all_agree": xh["all_agree"], "n_pairs": xh["n_pairs"],
                       "n_cross_host_pairs": xh["n_cross_host_pairs"], "file": rel(OUT / "crosscheck/crosshost.json"),
                       "sha256": sha(OUT / "crosscheck/crosshost.json")},
        "mac_merge": {k: (v if not isinstance(v, list) else len(v)) for k, v in mg.items()} |
                     {"file": rel(OUT / "crosscheck/merge_check.json"), "sha256": sha(OUT / "crosscheck/merge_check.json")},
        "provenance": {"file": rel(prov), "sha256": sha(prov), "n_files": sum(1 for ln in prov.read_text().splitlines() if not ln.startswith("#"))},
        "slow_llp_qc": {"file": "outputs/phase2/slow_llp/slow_llp_qc.json", "sha256": sha(OUT / "slow_llp/slow_llp_qc.json")},
        "tables": {"file": rel(OUT / "phase2_tables.md"), "sha256": sha(OUT / "phase2_tables.md")},
        "figures": {rel(p): sha(p) for p in figs},
        "software": {"python": platform.python_version(), "numpy": numpy.__version__, "numba": numba.__version__,
                     "matplotlib": matplotlib.__version__, "mplhep": mplhep.__version__, "assembled_on": platform.platform()},
    }
    DST.write_text(json.dumps(clean(m), indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    h = sha(DST)
    Path(str(DST) + ".sha256").write_text(f"{h}  phase2_metrics.json\n")
    print("wrote", rel(DST), h)


if __name__ == "__main__":
    main()
