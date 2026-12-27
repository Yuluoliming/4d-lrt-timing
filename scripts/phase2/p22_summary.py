"""Summary of a p22_tune.py tag: per control and chainer variant, pooled over the tag's windows:
  all-candidate efficiency (purity >= 0.5) and fake rate; WP1 (>= 7 hits, chi2/ndf < 10) efficiency / fake / displaced
  fake; best frontier efficiency at total fake <= 5 % / 10 % and at displaced fake (reco |d0| > 3 mm) <= 5 % / 10 %;
  particles found by S3b and not by S0 (and the reverse) on the same windows; kept candidates and chain time per window.
Output: outputs/phase2/tuning/<tag>_summary.{md,json}
Usage: python -I scripts/phase2/p22_summary.py TAG [signal|ttbar] [VARIANT,VARIANT...] [OUTNAME]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "outputs/phase2/tuning"


def pooled_frontier(rows_by_win, key="p50"):
    """rows_by_win: list over windows of frontier lists.  Returns {(min_hits, chi2): [eff, fake, dfake, n, nd]}"""
    acc = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for rows, den in rows_by_win:
        for r in rows:
            e, fk, dp, n, dfk, nd = r[key]
            a = acc[(r["min_hits"], r["chi2"])]
            a[0] += (e or 0) * den; a[1] += den; a[2] += fk * n; a[3] += n; a[4] += dfk * nd; a[5] += nd
    return {k: [a[0] / max(a[1], 1), a[2] / max(a[3], 1), a[4] / max(a[5], 1), a[3], a[5]] for k, a in acc.items()}


def main():
    tag = sys.argv[1]; sample = sys.argv[2] if len(sys.argv) > 2 else "signal"
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    name = sys.argv[4] if len(sys.argv) > 4 else f"{tag}_{sample}" if sample != "signal" else tag
    pre = "signal_g" if sample == "signal" else "ttbar_j"
    files = sorted((T / tag).glob(f"{pre}*_*.json"))
    files = [f for f in files if not f.stem.endswith("_acts")]
    data = defaultdict(dict)          # (ctl, run, variant) -> {win: summary}
    for f in files:
        d = json.loads(f.read_text())
        w = f.stem.split("_")[1]
        for run, R in d["runs"].items():
            for vn, v in R.items():
                if isinstance(v, dict) and "all_pur50" in v and (only is None or vn in only):
                    data[(d["control"], run, vn)][w] = v
    wins = sorted(set.intersection(*[set(v) for v in data.values()])) if data else []
    out = {"tag": tag, "sample": sample, "windows": wins, "rows": []}
    lines = [f"# Tuning summary `{tag}` ({sample}, {len(wins)} windows: {wins[0]}..{wins[-1]})" if wins else "# empty", "",
             "| control | run | variant | eff all | fake all | WP1 eff | WP1 fake | WP1 dfake | best eff @fake<=5% | @fake<=10% "
             "| best eff @dfake<=5% | @dfake<=10% | kept/win | chain s/win |",
             "| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
    found = {}
    for (c, run, vn), per in sorted(data.items()):
        per = {w: per[w] for w in wins}
        den = sum(v["all_pur50"]["den"] for v in per.values())
        f_all = sum(v["all_pur50"]["found"] for v in per.values())
        n_all = sum(v["all_pur50"]["n"] for v in per.values())
        fk_all = sum(v["all_pur50"]["fake"] * v["all_pur50"]["n"] for v in per.values())
        fr = pooled_frontier([(v["frontier"], v["all_pur50"]["den"]) for v in per.values()])
        wp1 = fr[(7, 10.0)]

        def best(idx, lim):
            ok = [(k, v) for k, v in fr.items() if v[idx] <= lim and v[3] > 0]
            if not ok:
                return None
            k, v = max(ok, key=lambda kv: kv[1][0])
            return [round(v[0], 4), k[0], k[1], round(v[idx], 4)]
        b = {"fake5": best(1, 0.05), "fake10": best(1, 0.10), "dfake5": best(2, 0.05), "dfake10": best(2, 0.10)}
        kept = sum(v["n_kept"] for v in per.values()) / len(per)
        tch = sum(v["time"]["chain"] for v in per.values()) / len(per)
        found[(c, run, vn)] = {(w, k) for w, v in per.items() for k in v["all_pur50"]["found_keys"]}
        row = {"control": c, "run": run, "variant": vn, "den": den, "eff_all": f_all / max(den, 1),
               "fake_all": fk_all / max(n_all, 1), "WP1": wp1, "best": b, "kept_per_window": kept, "chain_s": tch}
        out["rows"].append(row)
        fmt = lambda x: "-" if x is None else f"{x[0]:.3f} ({x[1]},{x[2]:g})"  # noqa: E731
        lines.append(f"| {c} | {run} | {vn} | {row['eff_all']:.3f} | {row['fake_all']:.3f} | {wp1[0]:.3f} | {wp1[1]:.3f} | "
                     f"{wp1[2]:.3f} | {fmt(b['fake5'])} | {fmt(b['fake10'])} | {fmt(b['dfake5'])} | {fmt(b['dfake10'])} | "
                     f"{kept:.0f} | {tch:.1f} |")
    lines += ["", "Particles found (all candidates, purity >= 0.5) by S3b and not by S0 / by S0 and not by S3b, same variant:", ""]
    for (c, run, vn) in sorted(data):
        if c == "S0" and ("S3b", run, vn) in found:
            a = found[("S0", run, vn)]; b_ = found[("S3b", run, vn)]
            lines.append(f"- {run} {vn}: S3b-not-S0 {len(b_ - a)}, S0-not-S3b {len(a - b_)}")
            out.setdefault("nesting", {})[f"{run}|{vn}"] = [len(b_ - a), len(a - b_)]
    (T / f"{name}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (T / f"{name}_summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
