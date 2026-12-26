"""POST-FREEZE EXPLORATORY (list B1), step 3: efficiencies, fake rates and paired differences of the multiple-scattering
refit against the frozen fit (frontier = main criterion; WP1 and WP2 for reference), and why signal candidates fail
chi2/ndf < 10.  Output: outputs/phase2_exploratory/b1_refit_ms/{b1_summary.json,b1_summary.md}
Usage: python -I scripts/phase2_exploratory/b1_summary.py
"""
import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from r5lib import EXP, CACHE, WP, Sample, load, np, pstr

CTL = ("S0", "S0_true_along", "S5_center", "S5")
PAIRS = (("S0_true_along", "S0"), ("S5", "S5_center"), ("S5_center", "S0"), ("S5", "S0_true_along"))


def main():
    cal = json.loads((EXP / "b1_refit_ms/calibration.json").read_text())
    S = Sample("test")
    base = {c: load("test", c) for c in CTL}
    for c in CTL:
        S.index(base[c])
    ref = {c: dict(np.load(CACHE / f"b1_{c}.npz")) for c in CTL}
    scan = sorted(float(k.split("|")[1]) for k in ref["S0"] if k.startswith("chi2|") and "oracle" not in k)
    R = {}
    for a in scan:
        for c in CTL:
            R[(c, a)] = {**base[c], "chi2": ref[c][f"chi2|{a}"], "d0": ref[c][f"d0|{a}"], "pt": ref[c][f"pt|{a}"]}
    for c in CTL:      # the frozen-fit rows use the stored arrays themselves
        assert np.nanmax(np.abs(R[(c, 0.0)]["chi2"] - base[c]["chi2"]) / np.maximum(base[c]["chi2"], 1e-6)) < 1e-5
        R[(c, 0.0)] = base[c]
    out = {"a_ms_calibrated": cal["a_ms"], "scan": scan, "controls": {}, "pairs": {}, "why_fail": {}}
    f3 = lambda v: "none" if v is None else f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    pp = lambda v: "-" if v is None else f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
    L = ["# B1: refit with a multiple-scattering term (post-freeze exploratory)", "",
         "Test windows g = 400-499, full-LRT, purity >= 0.5, full denominator (1,408 particles).  Hits of the stored candidates are refitted; the chain is not rerun, and the frozen outlier step (at most one hit) stays as produced.",
         f"a_ms = {cal['a_ms']} mm GeV is the tuning-window calibration (rule 2 of b1_calibrate_ms.py); 0 is the frozen fit (reproduced to 1.2e-7 relative).",
         "Frontier = best efficiency at displaced fake rate <= 5 %, on the prereg grid (24 points; 'none': no point qualifies, because the scattering term lowers every chi2 and the smallest cut of the grid, 2, no longer controls the fakes) and on a fine post-hoc grid (min hits 5-8 x 120 chi2/ndf cuts, 0.02-100), the fair comparison between fits.", "",
         "| control | a_ms | prereg-grid point | prereg-grid frontier | fine-grid point | fine-grid frontier | WP1 eff | WP1 disp. fake | WP2 eff | WP2 disp. fake |", "| :-- | --: | :-- | :-- | :-- | :-- | :-- | --: | :-- | --: |"]
    for c in CTL:
        out["controls"][c] = {}
        for a in scan:
            r = R[(c, a)]; q = S.frontier(r); u = S.fine_frontier(r)
            F = lambda q: None if q is None else {"point": pstr(q[0]), "eff": S.eff(r, q[0]), "dfake": q[2]}
            o = {"frontier": F(q), "fine_frontier": F(u),
                 **{w: {"eff": S.eff(r, WP[w]), "dfake": S.fakes(r, WP[w])["dfake"]} for w in ("WP1", "WP2")},
                 "limits": {str(l): (lambda q: [q[1], pstr(q[0]), q[2]] if q else None)(S.frontier(r, l)) for l in (0.02, 0.03, 0.05, 0.2)}}
            out["controls"][c][str(a)] = o
            L.append(f"| {c} | {a:g} | {pstr(q[0]) if q else '-'} | {f3(o['frontier'] and o['frontier']['eff'])} | {pstr(u[0])} | {f3(o['fine_frontier']['eff'])} | {f3(o['WP1']['eff'])} | {o['WP1']['dfake'][0]:.3f} | {f3(o['WP2']['eff'])} | {o['WP2']['dfake'][0]:.3f} |")
    L += ["", "| paired difference (pp) | a_ms | prereg-grid frontier | fine-grid frontier | WP1 | WP2 |", "| :-- | --: | :-- | :-- | :-- | :-- |"]
    for x, y in PAIRS:
        for a in scan:
            rx, ry = R[(x, a)], R[(y, a)]
            fx, fy = S.frontier(rx), S.frontier(ry)
            o = {"frontier": S.diff(rx, fx[0], ry, fy[0]) if fx and fy else None, "fine_frontier": S.diff(rx, S.fine_frontier(rx)[0], ry, S.fine_frontier(ry)[0]), "WP1": S.diff(rx, WP["WP1"], ry, WP["WP1"]), "WP2": S.diff(rx, WP["WP2"], ry, WP["WP2"])}
            out["pairs"][f"{x} - {y}|{a}"] = o
            L.append(f"| {x} - {y} | {a:g} | {pp(o['frontier'])} | {pp(o['fine_frontier'])} | {pp(o['WP1'])} | {pp(o['WP2'])} |")
    L += ["", "Signal candidates only (majority particle in the denominator, purity >= 0.5, >= 7 hits): share with chi2/ndf < 10", "",
          "| control | n | frozen fit | refit, calibrated a_ms | all hits correct: n, frozen | >= 1 wrong hit: n, frozen | same, refit | failing with a wrong hit | wrong hits removed (truth), >= 5 left |",
          "| :-- | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for c in CTL:
        r = base[c]; m = np.isfinite(r["pt"]) & (r["nh"] >= 7) & (r["pur"] >= 0.5)
        m &= (S.index(r) >= 0) & S.full[np.maximum(S.index(r), 0)]
        pure = r["nh"] == ref[c]["n_right"]
        ms = ref[c][f"chi2|{cal['a_ms']}"] < 10; fz = r["chi2"] < 10; orc = ref[c]["chi2|oracle"]
        o = {"n": int(m.sum()), "frozen": float(fz[m].mean()), "refit": {str(a): float((ref[c][f"chi2|{a}"][m] < 10).mean()) for a in scan},
             "n_all_correct": int((m & pure).sum()), "all_correct_frozen": float(fz[m & pure].mean()), "n_wrong": int((m & ~pure).sum()),
             "wrong_frozen": float(fz[m & ~pure].mean()), "wrong_refit": float(ms[m & ~pure].mean()),
             "failing_with_wrong_hit": float((~pure)[m & ~fz].mean()), "failing_with_wrong_long_strip_hit": float((ref[c]["n_wrong_ls"] > 0)[m & ~fz].mean()),
             "n_oracle": int((m & np.isfinite(orc)).sum()), "oracle": float((orc[m & np.isfinite(orc)] < 10).mean())}
        out["why_fail"][c] = o
        L.append(f"| {c} | {o['n']} | {o['frozen']:.3f} | {ms[m].mean():.3f} | {o['n_all_correct']}, {o['all_correct_frozen']:.3f} | {o['n_wrong']}, {o['wrong_frozen']:.3f} | {o['wrong_refit']:.3f} | {100 * o['failing_with_wrong_hit']:.0f} % ({100 * o['failing_with_wrong_long_strip_hit']:.0f} % a wrong long-strip hit) | {o['oracle']:.3f} (n {o['n_oracle']}) |")
    (EXP / "b1_refit_ms/b1_summary.json").write_text(json.dumps(out, indent=1, default=float))
    (EXP / "b1_refit_ms/b1_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
