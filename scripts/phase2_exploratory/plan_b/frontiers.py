"""Shared post-hoc selection, held-out evaluation and paired bootstrap."""
import json
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "reviews/content_audit_20261226"))
from audit import GRIDS, MET, PICKS, WP, check, counts, diagnostics

OUT = ROOT / "outputs/phase2_exploratory/plan_b"
BASE = ROOT / "data/phase2/production"
COMBINED = "G100_gate_pairs"
MATRIX = ("S0", "G100_gate", "S4", COMBINED)
ROBUST = ("S0", "S0_gate", "S3b", "S3b_gate", "P50_gate", "G100_gate", "S4", COMBINED)
LOCAL = (*ROBUST, "S5_center")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(num) / den


def rate(num, den):
    return float(num / den) if den else None


def ci(values):
    vals = np.asarray(values)[np.isfinite(values)]
    return np.percentile(vals, [2.5, 97.5]).tolist() if len(vals) else None


def bootstrap(n, block=1):
    assert n % block == 0
    generator = np.random.default_rng([20261218, 0xB007])
    indices = generator.integers(0, n // block, (1000, n // block))
    return np.repeat(np.array([np.bincount(x, minlength=n // block) for x in indices], float), block, axis=1)


def truth(sample, g, pipe="full"):
    with np.load(check(BASE / sample / f"g{g:03d}/truth.npz")) as data:
        mask = data["n_layers" if pipe == "full" else "n_layers_unused"] >= 5
        return {k: data[k][mask] for k in ("keys", "abs_d0", "delay_first_hit_ns")}


def candidate_file(sample, g, ctl, overlay="single"):
    name = f"{ctl}.npz"
    if overlay != "single":
        return OUT / f"overlay_closure/g{g:03d}" / overlay / name
    if ctl == COMBINED:
        return OUT / f"production/{sample}/g{g:03d}" / name
    return check(BASE / sample / f"g{g:03d}" / name)


def candidates(path, pipe="full"):
    with np.load(path) as npz:
        return [npz[f"{pipe}-LRT/{k}"] for k in ("nh", "chi2ndf", "fit", "pur", "maj")]


def n_truth(tr, local=False):
    if local:
        return np.asarray([np.sum((t["abs_d0"] >= 30) & (t["abs_d0"] < 300)) for t in tr])
    return np.asarray([len(t["keys"]) for t in tr])


def choice(f, b, n):
    ok = (n > 0) & (20 * b <= n)
    best = np.where(ok, f, -1).argmax(axis=-1)
    return np.where(ok.any(axis=-1), best, -1)


def point(index):
    h, cut = PICKS[index]
    return [h, cut if np.isfinite(cut) else "inf"]


def evaluate(f, b, n, den):
    a, k, d, N = (int(x.sum()) for x in (f, b, n, den))
    return dict(found=a, den=N, eff=rate(a, N), fake=k, candidates=d, fake_rate=rate(k, d),
                fake_mean=float(np.mean(b)), fake_p95=float(np.quantile(b, .95, method="higher")),
                fake_per_window=b.astype(int).tolist())


def swap_folds(f, b, n, den, ids, first):
    folds, values = [], []
    for mask in (first, ~first):
        k = int(choice(f[mask].sum(0), b[mask].sum(0), n[mask].sum(0)))
        if k < 0:
            folds.append(None)
            continue
        fold = evaluate(f[~mask, k], b[~mask, k], n[~mask, k], den[~mask])
        folds.append(dict(point=point(ids[k]), **fold))
        values.append((f[~mask, k], b[~mask, k], n[~mask, k], den[~mask]))
    pooled = evaluate(*(np.concatenate(x) for x in zip(*values))) if len(values) == 2 else None
    return dict(folds=folds, pooled=pooled)


def optimize(arr, den, ids, bt, holdout=False):
    f, b, n = arr[:, :, ids].transpose(1, 0, 2).astype(float)
    j = int(choice(f.sum(0), b.sum(0), n.sum(0)))
    if j < 0:
        return None, None
    fb, bb, nb = (bt @ x for x in (f, b, n))
    reselected = choice(fb, bb, nb)
    valid = reselected >= 0
    found = np.where(valid, fb[np.arange(len(bt)), reselected], np.nan)
    stats = evaluate(f[:, j], b[:, j], n[:, j], den)
    stats.update(point=point(ids[j]), fake_ci95=ci(ratio(bb[:, j], nb[:, j])),
                 pr_boot_fake_gt_5=float(np.mean(20 * bb[:, j] > nb[:, j])), reselect_valid=int(valid.sum()),
                 reselected_eff_ci95=ci(ratio(found, bt @ den)))
    if holdout:
        ind = np.arange(len(den))
        stats["heldout"] = {lab: swap_folds(f, b, n, den, ids, m) for lab, m in (
            ("parity", ind % 2 == 0), ("contiguous", ind < len(den) / 2))}
    return stats, (f[:, j], found)


def fixed(arr, den, bt):
    f, b, n = arr[:, :, WP].T
    return dict(point=point(WP), **evaluate(f, b, n, den)), (f, bt @ f)


def paired(first, second, den, bt):
    a, ab = first
    b, bb = second
    net = a - b
    conditional = ratio(bt @ net, bt @ den)
    alternative = ratio(ab - bb, bt @ den)
    return dict(net=int(net.sum()), den=int(den.sum()), diff=float(net.sum() / den.sum()),
                fixed_ci95=ci(conditional), reselected_ci95=ci(alternative),
                paired_reselect_valid=int(np.isfinite(alternative).sum()))


def main_track_fits(controls):
    gs = range(400, 500)
    tr = [truth("test", g) for g in gs]
    den, ld = n_truth(tr), n_truth(tr, local=True)
    bt = bootstrap(len(gs))
    census = read(OUT / "overlay_closure/hit_census.json")
    assert [x["g"] for x in census] == list(gs)
    occupied = np.array([sum(row["hits"]) for row in census])
    high_occupancy = np.argsort(-occupied, kind="stable")[:5]
    result, boot = {"global": {}, "local": {}, "at_global": {}, "paired": {}, "gate_gain_ratio": {}}, {}
    for c in controls:
        rows = [candidates(candidate_file("test", g, c)) for g in gs]
        local = np.stack([counts(t, row, .5, local=True) for t, row in zip(tr, rows)])
        result["local"][c], result["global"][c] = {}, {}
        for grid, ids in GRIDS.items():
            s, bb = optimize(local, ld, ids, bt)
            result["local"][c][grid], boot["local", .5, grid, c] = s, bb
        result["local"][c]["WP2"], boot["local", .5, "WP2", c] = fixed(local, ld, bt)
        for thr in (.5, .75):
            arr = np.stack([counts(t, row, thr) for t, row in zip(tr, rows)])
            label = f"{thr:.2f}"
            data = result["global"][c][label] = {}
            for grid, ids in GRIDS.items():
                s, bb = optimize(arr, den, ids, bt, holdout=True)
                data[grid], boot["global", thr, grid, c] = s, bb
            data["WP2"], boot["global", thr, "WP2", c] = fixed(arr, den, bt)
            if c != COMBINED:
                orig = MET["test"]["controls"][c]["full-LRT"]["frontier"]
                points = [p[f"pur{int(thr * 100)}"]["full"] for p in orig]
                assert data["24"]["found"] == max(p["found"] for p in points if p["displaced_fake"][0] <= .05), (c, thr)
        cov = result["at_global"][c] = {}
        for name in ("24", "480", "WP2"):
            h, cut = result["global"][c]["0.50"][name]["point"]
            d = [diagnostics(t, row, (h, float(cut))) for t, row in zip(tr, rows)]
            reg, high = [np.stack([x[zone] for x in d]) for zone in ("d30", "d100")]
            a = evaluate(reg[:, 1], reg[:, 5], reg[:, 4], reg[:, 0])
            cov[name] = dict(**a, found_joint=int(reg[:, 3].sum()), high_found=int(high[:, 1].sum()),
                             high_found_joint=int(high[:, 3].sum()), high_den=int(high[:, 0].sum()),
                             high_occupancy_fakes_per_window=float(reg[high_occupancy, 5].mean()))
        del rows
        print("main diagnostics", c, flush=True)
    comparisons = [("S4", "G100_gate"), ("S4", "S0"), ("S3b", "S0_gate"), ("S0_gate", "S0"),
                   ("S3b_gate", "S0_gate"), ("S3b_gate", "S3b"), ("S3b_gate", "P50_gate"),
                   (COMBINED, "G100_gate"), (COMBINED, "S4"), (COMBINED, "S0")]
    for domain, thr, grid, c in boot:
        group = result["paired"].setdefault(f"{domain}/{thr:.2f}/{grid}", {})
        for x, y in comparisons:
            if c != x or y not in controls:
                continue
            a, b = [boot[domain, thr, grid, k] for k in (x, y)]
            if a is not None and b is not None:
                group[f"{x}-{y}"] = paired(a, b, ld if domain == "local" else den, bt)
        if domain == "global" and c == "S3b":
            z, g, p = [boot[domain, thr, grid, k] for k in ("S0", "S0_gate", "S3b")]
            u, v = g[0] - z[0], p[0] - z[0]
            result["gate_gain_ratio"][f"{thr:.2f}/{grid}"] = dict(ratio=float(u.sum() / v.sum()),
                fixed_ci95=ci(ratio(bt @ u, bt @ v)), reselected_ci95=ci(ratio(g[1] - z[1], p[1] - z[1])))
    return result


def residual_and_robustness(controls):
    gs = range(400, 500)
    tr = [truth("test", g, "residual") for g in gs]
    den = n_truth(tr)
    bt = bootstrap(len(gs))
    residual, robust = {}, {}
    for c in controls:
        rows = [counts(t, candidates(candidate_file("test", g, c), "residual"), .5) for t, g in zip(tr, gs)]
        arr = np.stack(rows)
        residual[c] = {"24": optimize(arr, den, GRIDS["24"], bt)[0], "WP2": fixed(arr, den, bt)[0]}
    frozen = MET["test"]["controls"]
    for name, variants in {
        "hybrid_fivefold": ("S3b", "S3b_t5x", "S3b_t5x_flag"),
        "ideal_30ps_offset": ("S5", "S5_jit50", "S5_jit50_recal"),
        "ideal_30ps_tail": ("S5", "S5_tail500", "S5_tail500_flag"),
    }.items():
        robust[name] = {}
        for c in variants:
            o = frozen[c]["full-LRT"]
            eligible = [p for p in o["frontier"] if p["pur50"]["full"]["displaced_fake"][0] <= .05]
            best = max(eligible, key=lambda p: p["pur50"]["full"]["found"])
            robust[name][c] = {"WP2": o["points"]["WP2"]["pur50"]["full"], "24": best["pur50"]["full"],
                               "point_24": [best["min_hits"], best["chi2ndf_max"]]}
        ref = robust[name][variants[0]]["WP2"]
        robust[name]["treated_minus_nominal_WP2"] = (robust[name][variants[-1]]["WP2"]["found"] - ref["found"]) / ref["den"]
    return residual, robust
