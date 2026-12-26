"""Assemble outputs/phase1/phase1_addendum.json and phase1_addendum.sha256 from the addendum parts.
Usage: python -I scripts/phase1/p1_addendum_finalize.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
O1 = ROOT / "outputs/phase1"
AD = O1 / "addendum"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    return Path(p).relative_to(ROOT).as_posix()


def jl(p):
    return json.loads(Path(p).read_text())


def xhost_summary(path):
    if not Path(path).exists():
        return None
    d = jl(path)
    out = {}
    for w, v in d["windows"].items():
        files = v["files"]
        diff = {k: (f.get("max_rel_diff") if "max_rel_diff" in f else f.get("n_diff")) for k, f in files.items() if not f["identical"]}
        out[w] = {"all_identical": not diff, "non_identical": diff,
                  "counts_identical": all(files[k]["identical"] for k in files if k.startswith("counts") or k.startswith("seed_"))}
    return out


N = jl(AD / "addendum_numbers.json")
F = jl(AD / "figures_v2_data.json")
R = {
    "name": "OFFSET-4D Phase 1 addendum (round-4 audit, list A)",
    "date": "2026-12-19",
    "frozen_inputs_unchanged": {rel(p): sha(p) for p in (ROOT / "configs/prereg_v3_1.json", O1 / "phase1_report.md", O1 / "phase1_metrics.json")},
    "numbers": N,
    "figures_v2_inputs": {k: F[k] for k in ("P1_1_gates", "P1_3_controls", "P1_4_tof") if k in F},
    "controls_windows": F.get("controls_windows"),
    "gate_i_hepmc_all": jl(AD / "gate_i_hepmc_all.json"),
    "windows_env": jl(AD / "windows_env.json"),
    "sha256_events_600": {"file": rel(O1 / "SHA256SUMS_events_600.txt"), "sha256": sha(O1 / "SHA256SUMS_events_600.txt")},
    "crosscheck": {"windows_recomputes_mac": xhost_summary(O1 / "crosscheck/xhost_win_vs_production.json"),
                   "mac_recomputes_windows": xhost_summary(O1 / "crosscheck/xhost_mac_vs_production.json")},
    "figures_v2": {p.name: sha(p) for p in sorted((O1 / "figures/v2").glob("*.p*"))},
    "scripts": {rel(p): sha(p) for p in sorted((ROOT / "scripts/phase1").glob("p1_*.py"))
                if p.stem in ("p1_addendum", "p1_controls", "p1_rerun_xhost", "p1_gate_i_hepmc_all", "p1_figures_v2_data",
                              "p1_figures_v2", "p1_addendum_finalize", "p1_crosscheck")} | {"src/offset4d/controls.py": sha(ROOT / "src/offset4d/controls.py")},
}
macsha = O1 / "crosscheck/SHA256SUMS_mac_all600.txt"
if macsha.exists():
    win = dict(l.split()[::-1] for l in (O1 / "SHA256SUMS_events_600.txt").read_text().splitlines() if l.strip())
    mac = dict(l.split()[::-1] for l in macsha.read_text().splitlines() if l.strip())
    norm = lambda d: {Path(k.lstrip("*")).name: v for k, v in d.items()}  # noqa: E731
    win, mac = norm(win), norm(mac)
    R["sha256_events_600"]["mac_copy_compare"] = {"n_windows": len(win), "n_mac": len(mac), "n_common": len(set(win) & set(mac)),
                                                  "n_equal": sum(win[k] == mac.get(k) for k in win)}
out = O1 / "phase1_addendum.json"
out.write_text(json.dumps(R, indent=1))
md = O1 / "phase1_addendum.md"
(O1 / "phase1_addendum.sha256").write_text(f"{sha(md)}  {rel(md)}\n{sha(out)}  {rel(out)}\n")
print("wrote", out, "and phase1_addendum.sha256")
print(json.dumps(R["crosscheck"], indent=1)[:1500])
print(R["sha256_events_600"])
