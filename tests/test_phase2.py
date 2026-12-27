"""Phase 2 unit tests (new file; tests/test_phase1.py stays frozen).

  P2.0  endcap long-strip space points: geometry, exact intersection, end-to-end seedability (> 90%)
  P2.1  closed-form helix fit vs a scipy geometric least-squares fit; triplet emitter == pair_kernel counts;
        nesting (subset) of S5 in S0_true_along on the same triplets
  P2.3  production: frozen prereg / code / input hashes, triplet-count nesting on every production window,
        cross-host agreement (g = 400, 401 S3b and S5 on both hosts) and the sha256 provenance list,
        phase2_metrics.json sha256 and the hashes it records
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offset4d import env  # noqa: E402,F401
from offset4d.constants import KPT  # noqa: E402
from offset4d.fit import circle_fit, helix_fit  # noqa: E402
from offset4d.truth import helix_params, helix_point  # noqa: E402

GEO = ROOT / "outputs/phase2/calibration/ec_ls_geometry.npz"


# ------------------------------------------------------------------------------------------------ P2.0
@pytest.mark.skipif(not GEO.exists(), reason="run scripts/phase2/p20_ec_geometry.py first")
def test_ec_geometry_is_double_sided_stereo():
    z = np.load(GEO)
    assert len(z["mod"]) == 2304
    assert bool(np.all(z["mutual"]))
    u = np.stack([z["ux"], z["uy"]], 1)
    idx = {int(m): i for i, m in enumerate(z["mod"])}
    j = np.array([idx[int(p)] for p in z["partner"]])
    stereo = np.abs(np.arcsin(u[:, 0] * u[j, 1] - u[:, 1] * u[j, 0]))
    assert abs(np.median(stereo) - 0.040) < 0.001
    assert np.allclose(np.abs(z["z"] - z["z"][j]), 5.0, atol=0.2)


def test_space_point_is_exact_intersection():
    from offset4d.spacepoints import build

    class G:     # two sensors of one module, strips at +-20 mrad from the x axis, half length 77.7 mm
        mod = np.array([1, 2]); z = np.array([1300.0, 1305.0]); partner = np.array([2, 1]); half = np.array([77.7, 77.7])
        u = np.array([[np.cos(0.02), np.sin(0.02)], [np.cos(-0.02), np.sin(-0.02)]])

        def index(self, mods):
            mods = np.asarray(mods)
            return np.where(mods == 1, 0, np.where(mods == 2, 1, -1))

    g = G()
    P = np.array([830.0, 12.0])
    l1, l2 = 31.0, -55.0
    c1 = P - l1 * g.u[0]; c2 = P - l2 * g.u[1]
    w = {"x": np.array([c1[0], c2[0]]), "y": np.array([c1[1], c2[1]]), "z": np.array([1300.0, 1305.0]),
         "tx": np.array([P[0], P[0]]), "ty": np.array([P[1], P[1]]), "tz": np.array([1300.0, 1305.0]),
         "t": np.array([4.4, 4.42]), "t_window": np.array([4.4, 4.42]), "det": np.array([8, 8]), "lid": np.array([30, 30]),
         "mod": np.array([1, 2]), "used": np.array([False, False]), "pid": np.array([7, 7]), "owner": np.array([0, 0])}
    w2, info = build(w, g)
    assert info["n_sp"] == 1
    assert np.allclose([w2["x"][0], w2["y"][0]], P, atol=1e-9)
    assert w2["z"][0] == 1302.5 and w2["pid"][0] == 7 and w2["t"][0] == 4.4
    w["owner"] = np.array([0, 1])                     # same pid, different sub-event: no truth id
    assert build(w, g)[0]["pid"][0] == -1


@pytest.mark.skipif(not (ROOT / "outputs/phase2/calibration/map_cal_sp.npz").exists(), reason="space-point map missing")
def test_endcap_long_strip_triplets_seedable():
    """'端盖长条三元组可成种（效率 > 90%）': true triplets on the 35 endcap long-strip edge pairs of the Phase 1 map,
    found by the S0 kernel with space points and the space-point map (LRT acceptance), on 3 ttbar windows."""
    sys.path.insert(0, str(ROOT / "scripts/phase2"))
    import importlib
    m = importlib.import_module("p20_ec_seedable")
    from offset4d.window import Store, ttbar_window
    D = ROOT / "data/phase1/ttbar_pu200_n100/compact"
    tt = Store(D / "hits", salt=0x77)
    P = {k: np.load(D / "particles" / f"{k}.npy") for k in ("particle_id", "charge", "vx", "vy", "vz", "px", "py", "pz")}
    off = np.load(D / "particles/off.npy")
    n35 = found = 0
    for j in (0, 1, 2):
        s, e = off[j], off[j + 1]
        hx = helix_params(*(P[c][s:e] for c in ("vx", "vy", "vz", "px", "py", "pz", "charge")))
        good = (np.abs(P["charge"][s:e]) > 0.5) & (hx["pt"] > 1.0) & (hx["abs_d0"] < 300)
        r = m.one(ttbar_window(j, tt), P["particle_id"][s:e][good].astype(np.int64))
        n35 += r["n35"]; found += r["sp_LRT"]
    assert n35 > 1000
    assert found / n35 > 0.90


# ------------------------------------------------------------------------------------------------ P2.1 fit
def _track(pt, d0, phi0, z0, cot, q, radii, rng, sig_rphi, sig_z):
    qopt = q / pt
    R = pt / KPT
    psi = np.linspace(0.0, 1.0, 4000) * min(np.pi, 1.6 * max(radii) / R)
    x, y, z = helix_point(d0, z0, phi0, cot, qopt, psi)
    r = np.hypot(x, y)
    pts = []
    for rr in radii:
        i = np.argmax(r >= rr)
        if r[i] < rr:
            break
        pts.append((x[i], y[i], z[i]))
    P = np.array(pts)
    phi = np.arctan2(P[:, 1], P[:, 0]); rr = np.hypot(P[:, 0], P[:, 1])
    dphi = rng.normal(0, sig_rphi, len(P)) / rr
    X = np.stack([rr * np.cos(phi + dphi), rr * np.sin(phi + dphi), P[:, 2] + rng.normal(0, sig_z, len(P))], 1)
    return X


def _scipy_fit(x, y, z, wxy, wz, q):
    from scipy.optimize import least_squares
    xc0, yc0, R0, _ = circle_fit(x, y, wxy)
    f = lambda p: np.sqrt(wxy) * (np.hypot(x - p[0], y - p[1]) - p[2])  # noqa: E731
    p = least_squares(f, [xc0 * 1.01 + 1, yc0 * 0.99 - 1, R0 * 1.02], xtol=1e-14, ftol=1e-14, gtol=1e-14).x
    return p


@pytest.mark.parametrize("pt,d0", [(1.0, 0.0), (1.0, 50.0), (3.0, -120.0), (10.0, 5.0), (2.0, 250.0), (0.8, -20.0)])
def test_closed_form_fit_matches_scipy(pt, d0):
    rng = np.random.default_rng(20261219 + int(pt * 10) + int(abs(d0)))
    radii = [33, 71, 115, 172, 260, 360, 500, 600, 700, 820, 1020]
    sig = 0.05
    for q in (1.0, -1.0):
        X = _track(pt, d0, 0.7, 10.0, 0.4, q, [r for r in radii if r > abs(d0) + 5], rng, sig, 0.1)
        x, y, z = X[:, 0], X[:, 1], X[:, 2]
        w = np.full(len(x), 1.0 / sig ** 2)
        out = helix_fit(x, y, z, w, np.full(len(x), 1.0 / 0.1 ** 2))
        xc, yc, R = out[8], out[9], out[10]
        p = _scipy_fit(x, y, z, w, w, q)
        # the two minimisers agree far inside the fit uncertainty
        assert abs(R - p[2]) / p[2] < 2e-3
        assert np.hypot(xc - p[0], yc - p[1]) / p[2] < 2e-3
        # and recover the truth
        assert abs(out[0] - pt) / pt < 0.03
        assert abs(out[1] - d0) < 1.0
        assert out[5] == q
        assert abs(out[4] - 0.4) < 0.01 and abs(out[3] - 10.0) < 1.0


def test_fit_on_truth_helix_params_conventions():
    """helix_fit's d0 / phi0 / z0 follow offset4d.truth.helix_params on a noiseless displaced track."""
    vx, vy, vz, px, py, pz = 40.0, -25.0, 12.0, 1.1, 0.9, 0.6
    for q in (1.0, -1.0):
        hp = helix_params(vx, vy, vz, px, py, pz, q)
        radii = [60, 100, 160, 240, 330, 450, 600]
        X = _track(float(hp["pt"]), float(hp["d0"]), float(hp["phi0"]), float(hp["z0"]), float(hp["cot_theta"]), q,
                   radii, np.random.default_rng(1), 1e-6, 1e-6)
        out = helix_fit(X[:, 0], X[:, 1], X[:, 2], np.ones(len(X)), np.ones(len(X)))
        assert abs(out[0] - hp["pt"]) < 1e-4 and abs(out[1] - hp["d0"]) < 1e-3
        assert abs(np.angle(np.exp(1j * (out[2] - hp["phi0"])))) < 1e-5
        assert abs(out[3] - hp["z0"]) < 1e-3 and abs(out[4] - hp["cot_theta"]) < 1e-6 and out[5] == q


# ------------------------------------------------------------------------------------------------ P2.1 emitter
@pytest.mark.skipif(not (ROOT / "outputs/phase2/calibration/map_cal_sp.npz").exists(), reason="space-point map missing")
def test_emitter_equals_pair_kernel_and_nesting():
    """emit (chain.py) writes exactly the triplets pair_kernel counts, per pair and bit; S5's triplets are a subset of
    S0_true_along's (same positions, timing only removes) -- subset, not strict subset."""
    from offset4d.chain import emit
    from offset4d.p1event import MapCal, run_group
    from offset4d.scenarios_p1 import Layout
    from offset4d.spacepoints import build, load_default
    from offset4d.window import Store, ttbar_window
    sys.path.insert(0, str(ROOT / "scripts/phase2"))
    import importlib
    pc = importlib.import_module("p20_sp_counts")
    mc = MapCal(ROOT / "outputs/phase2/calibration/map_cal_sp.npz")
    tt = Store(ROOT / "data/phase1/ttbar_pu200_n100/compact/hits", salt=0x77)
    w = ttbar_window(3, tt)
    # keep a quarter of the window in phi to bound the test time
    ph = np.arctan2(w["y"], w["x"])
    w = {k: v[(ph > 0) & (ph < 1.2)] for k, v in w.items()}
    w2, _ = build(w, load_default(ROOT))
    from offset4d.constants import LONG_STRIP
    det = w2["det"].astype(np.int64); lid = w2["lid"].astype(np.int64)
    res = {}
    for name, true_pos in (("S0", False), ("S3b", False), ("S0_true_along", True), ("S5", True)):
        base = "S0" if name == "S0_true_along" else name
        lay = Layout([base])
        x, y, z = (w2[c].astype(np.float64) for c in ("x", "y", "z"))
        if true_pos:
            lg = np.isin(det, LONG_STRIP)
            x, y, z = (np.where(lg, w2[t], v).astype(np.float64) for t, v in (("tx", x), ("ty", y), ("tz", z)))
        X = pc.X_of(w2, det, x, y, z, true_pos)
        T, SG, K = pc.per_hit(lay, w, *(w[c].astype(np.float64) for c in ("x", "y", "z")), 100003)
        from offset4d.spacepoints import combine_times
        T2, SG2, K2 = combine_times(T, SG, K, w2)
        KEEP = lay.keep_words([K2[:, 0]], ~w2["used"].astype(bool))
        a, m_, c_, ip, bits, per_pair = emit(lay, X, np.ascontiguousarray(T2), np.ascontiguousarray(SG2), KEEP, lid, mc, 16)
        counts, _ = run_group(lay, X, np.ascontiguousarray(T2), np.ascontiguousarray(SG2), KEEP, lid, mc, 16)
        for bb in range(4):
            assert np.array_equal(per_pair[:, bb], counts[:, 2, bb]), (name, bb)
        res[name] = {(int(p), int(i), int(j), int(k)) for p, i, j, k, b in zip(ip, a, m_, c_, bits) if b & 2}
    assert res["S5"] <= res["S0_true_along"]
    assert res["S3b"] <= res["S0"]
    assert len(res["S5"]) < len(res["S0_true_along"])


def test_fit_all_ms_reduces_to_fit_all():
    """The two-pass multiple-scattering fit equals the plain fit for a_ms = 0 and stays finite for a_ms > 0."""
    from offset4d.fit import fit_all, fit_all_ms
    rng = np.random.default_rng(7)
    radii = np.array([33, 71, 115, 172, 260, 360, 500, 600, 700])
    X = []; starts = [0]
    for c in range(20):
        R = rng.uniform(1500, 20000); ph = rng.uniform(-np.pi, np.pi)
        cx, cy = (R + rng.uniform(-50, 50)) * np.cos(ph), (R + rng.uniform(-50, 50)) * np.sin(ph)
        a0 = np.arctan2(-cy, -cx)
        for r in radii:
            ang = a0 + r / R
            X.append([cx + R * np.cos(ang), cy + R * np.sin(ang), 0.1 * r, 0, 0, 0, 0, 0])
        starts.append(len(X))
    X = np.ascontiguousarray(np.array(X, float)); hits = np.arange(len(X)); start = np.array(starts)
    s = np.full(len(X), 0.05)
    f0 = fit_all(hits, start, X, s, s)
    assert np.allclose(fit_all_ms(hits, start, X, s, s, 0.0), f0, equal_nan=True)
    f1 = fit_all_ms(hits, start, X, s, s, 0.2)
    assert np.all(np.isfinite(f1[:, 0])) and np.allclose(f1[:, 0], f0[:, 0], rtol=1e-3)


# ------------------------------------------------------------------------------------------------ P2.2 chain v2, outliers
def test_fit_all_clean_rejects_wrong_outer_hit():
    """'pT > 5 GeV 大 chi2' fix: a 5.3 GeV track with one wrong outer hit (2 mm off in r-phi) fits to a wrong pT with a
    large chi2/ndf; the outlier rejection drops exactly that hit and recovers pT; clean tracks are untouched."""
    from offset4d.fit import fit_all, fit_all_clean
    rng = np.random.default_rng(11)
    radii = [33, 71, 115, 172, 260, 360, 500, 600]
    sig = np.array([0.01, 0.01, 0.01, 0.01, 0.05, 0.05, 0.05, 0.05])
    X = []; starts = [0]
    for c in range(2):
        P = _track(5.3, 0.5, 0.3, 0.0, 0.2, 1.0, radii, rng, 0.0, 0.0)
        if c == 0:                                  # wrong outermost hit
            ph = np.arctan2(P[-1, 1], P[-1, 0]) + 2.0 / radii[-1]
            P[-1, :2] = radii[-1] * np.cos(ph), radii[-1] * np.sin(ph)
        X += [[*p, 0, 0, 0, 0, 0] for p in P]; starts.append(len(X))
    X = np.ascontiguousarray(np.array(X, float)); hits = np.arange(len(X)); start = np.array(starts)
    s_r = np.tile(sig, 2); s_z = np.full(len(X), 0.1)
    f0 = fit_all(hits, start, X, s_r, s_z)
    f1, keep = fit_all_clean(hits, start, X, s_r, s_z, 10.0, 2, 5)
    ndf = 2 * 8 - 5
    assert (f0[0, 6] + f0[0, 7]) / ndf > 20 and abs(f0[0, 0] - 5.3) / 5.3 > 0.05
    assert abs(f1[0, 0] - 5.3) / 5.3 < 0.01
    assert keep.tolist() == [True] * 7 + [False] + [True] * 8
    assert np.allclose(f1[1], f0[1])


def test_chain_v2_follows_smooth_tracks_through_junk():
    """chain v2 (curvature + cot(theta) consistent predecessor following): on 30 tracks with all junk triplets that
    share their hits added, every track comes out as one candidate with exactly its own hits after ambiguity
    resolution."""
    from offset4d.chain import build_graph, candidates_v2, resolve
    rng = np.random.default_rng(5)
    radii = [33, 71, 115, 172, 260, 360, 500, 600, 700]
    X = []; tr = []
    for t in range(30):
        pt = rng.uniform(1.0, 10.0); q = rng.choice([-1.0, 1.0])
        P = _track(pt, rng.uniform(-30, 30), rng.uniform(-3, 3), rng.uniform(-50, 50), rng.uniform(-1, 1), q, radii, rng,
                   0.01, 0.02)
        tr.append(list(range(len(X), len(X) + len(P)))); X += [[*p, 0, 0, 0, 0, 0] for p in P]
    X = np.ascontiguousarray(np.array(X, float))
    trip = set()
    for h in tr:                                     # true triplets: consecutive layers
        for i in range(len(h) - 2):
            trip.add((h[i], h[i + 1], h[i + 2]))
    for _ in range(3000):                            # junk: random hits of three consecutive layers of different tracks
        L = rng.integers(0, len(radii) - 2); t = rng.integers(0, 30, 3)
        if len(set(t.tolist())) > 1 and all(L + 2 < len(tr[k]) for k in t):
            trip.add((tr[t[0]][L], tr[t[1]][L + 1], tr[t[2]][L + 2]))
    a, m, c = (np.array(v, np.int64) for v in zip(*sorted(trip)))
    sr = np.full(len(X), 0.01); sz = np.full(len(X), 0.02)
    G = build_graph(a, m, c, 30)
    hits, start, msc = candidates_v2(G, a, m, c, X, sr, sz, 5, 0.1, 2.0, 25.0)
    nh = np.diff(start)
    keep = resolve(hits, start, -nh * 1e3 + np.minimum(msc, 999.0), len(X), 1)
    got = sorted(tuple(hits[start[i]:start[i + 1]].tolist()) for i in np.where(keep)[0])
    want = sorted(tuple(h) for h in tr)
    assert got == want


# ------------------------------------------------------------------------------------------------ P2.3 production
PRE2 = ROOT / "configs/prereg_phase2_v1.json"
PROD = ROOT / "data/phase2/production"
OUT2 = ROOT / "outputs/phase2"


def _sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def test_prereg_frozen_code_and_inputs_unchanged():
    d = json.loads(PRE2.read_text(encoding="utf-8"))
    assert d["status"].startswith("FROZEN")
    assert _sha(PRE2) == Path(str(PRE2) + ".sha256").read_text().split()[0]
    for sect in ("frozen_code_sha256", "frozen_input_sha256"):
        for f, h in d[sect].items():
            assert _sha(ROOT / f) == h, f
    from offset4d import p2run as R
    assert all(R.CHAIN[k] == v for k, v in d["chainer"]["settings"].items())
    wp = d["chainer"]["working_points"]
    assert (wp["WP1"]["min_hits"], wp["WP1"]["chi2ndf_max"]) == (7, 10.0)
    assert wp["WP2"]["tuning_values"]["displaced_fake"] <= 0.05


# triplet sets that must nest on every production window (timing or a narrower window only removes triplets; the
# subset relation itself is tested on one window in test_emitter_equals_pair_kernel_and_nesting, here the counts)
NEST = [("S3b", "S3b_k4.0"), ("S3b_k4.0", "S3b_k5.0"), ("S4", "S4_k4.0"), ("S4_k4.0", "S4_k5.0"), ("S5", "S5_k4.0"),
        ("S5_k4.0", "S5_k5.0"), ("S3b_gate", "S3b"), ("P50_gate", "S0_gate"), ("S0_gate", "S0"), ("S5", "S0_true_along"),
        ("S3b", "S0"), ("S4", "S0"), ("S2_50", "S0"), ("S5_t5x", "S5_t5x_flag"), ("S3b_t5x", "S3b_t5x_flag")]


@pytest.mark.skipif(not (PROD / "test").exists(), reason="production not run")
def test_production_triplet_nesting():
    n_checked = 0
    for wd in sorted((PROD / "test").glob("g*")):
        cnt = {}
        for f in wd.glob("*.npz"):
            if f.name != "truth.npz" and ".tmp" not in f.name:
                cnt[f.name[:-4]] = json.loads(str(np.load(f)["meta"]))["n_triplets_any"]
        for a, b in NEST:
            if a in cnt and b in cnt:
                assert cnt[a] <= cnt[b], (wd.name, a, b, cnt[a], cnt[b])
                n_checked += 1
    if n_checked == 0:
        pytest.skip("no window with two nested controls yet")


@pytest.mark.skipif(not (OUT2 / "crosscheck/crosshost.json").exists(), reason="cross-host check not run")
def test_cross_host_agreement_and_provenance():
    x = json.loads((OUT2 / "crosscheck/crosshost.json").read_text())
    # registered check (prereg production.cross_host), strict rule
    assert x["registered_agree"]
    # extended check (every control, 10 windows): integer arrays and counts identical, no analysis cut decision changes;
    # stored float32 fit values may differ in the last bits (reported, not hidden)
    e = x["extended"]
    assert e["int_and_counts_agree_all"] and e["cut_flips"] == 0 and e["cut_flips_unknown"] == 0, e
    for w in ("g400", "g401"):
        for c in ("S3b", "S5"):
            v = x["pairs"][f"{w}/{c}.npz"]
            assert v["agree"] and len(set(v["hosts"])) == 2, (w, c, v)
    mg = json.loads((OUT2 / "crosscheck/merge_check.json").read_text())
    assert not mg["problems"] and mg["truth_compared"] > 0
    prov = OUT2 / "phase2_provenance_SHA256SUMS.txt"
    lines = [ln.split("  ", 1) for ln in prov.read_text().splitlines() if not ln.startswith("#")]
    listed = {f for _, f in lines}
    prod = {str(p.relative_to(ROOT)).replace("\\", "/") for p in PROD.rglob("*.npz") if ".tmp" not in p.name}
    assert prod <= listed
    rng = np.random.default_rng(0)
    for i in rng.choice(len(lines), size=min(40, len(lines)), replace=False):
        h, f = lines[i]
        assert _sha(ROOT / f) == h, f


@pytest.mark.skipif(not (OUT2 / "phase2_metrics.json").exists(), reason="metrics not assembled")
def test_phase2_metrics_sha_and_hashes():
    m = OUT2 / "phase2_metrics.json"
    assert _sha(m) == Path(str(m) + ".sha256").read_text().split()[0]
    d = json.loads(m.read_text(encoding="utf-8"))
    for f, h in d["figures"].items():
        assert _sha(ROOT / f) == h, f
    assert _sha(ROOT / d["provenance"]["file"]) == d["provenance"]["sha256"]
    assert _sha(ROOT / d["tables"]["file"]) == d["tables"]["sha256"]
