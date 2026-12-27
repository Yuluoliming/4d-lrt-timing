"""Phase 0 tests of the offset4d library and of the frozen Phase 0 gates.

Unit tests use synthetic inputs or the local round-1 ttbar_pu200 archive (25 events).  Gate tests read the
Phase 0 result files and fail if a pre-registered gate fails; they are skipped only while the file does not exist.
Run:  E:\\Q4D-LRT\\.venv\\Scripts\\python.exe -m pytest -q E:\\Q4D-LRT\\tests
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offset4d import env  # noqa: E402
from offset4d.constants import (BARREL_LAYERS, C_MM_PER_NS, F_NONEMPTY, L_OVER_SQRT12_LONG_BARREL,  # noqa: E402
                                L_OVER_SQRT12_LONG_ENDCAP, SIGMA_ALONG)
from offset4d.helixfit import fit_helix  # noqa: E402
from offset4d.io import EventTable, adjacent_same_rate, event_permutation, fold_time, load_hits, readout_window  # noqa: E402
from offset4d.overlay import PileupPool, closure  # noqa: E402
from offset4d.strips import along_dir, pair_residual, pair_sigma, pair_test, sigma_along, sigma_d  # noqa: E402
from offset4d.timing import SCENARIOS, measured_time, s6_variants  # noqa: E402
from offset4d.triplets import _dbl_ok, _pair_ok, _triplet_ok, count_triple, layer_array  # noqa: E402
from offset4d.truth import KAPPA, helix_params, helix_point  # noqa: E402

D = ROOT / "reviews/round1_fable/data/ttbar_pu200"
OUT = ROOT / "outputs/phase0"
needs_data = pytest.mark.skipif(not (D / "hits_s0_n25.parquet").exists(), reason="round-1 data archive not present")


@pytest.fixture(scope="module")
def hits():
    return EventTable(str(D / "hits_s0_n25.parquet"),
                      columns=["x", "y", "z", "true_x", "true_y", "true_z", "time", "particle_id", "detector", "layer_id"])


@pytest.fixture(scope="module")
def parts():
    return EventTable(str(D / "particles_s0_n25.parquet"),
                      columns=["particle_id", "pdg_id", "charge", "vx", "vy", "vz", "px", "py", "pz", "perigee_d0", "mass"])


# ============================================================ environment
def test_caches_are_on_e_drive():
    import os
    cache_root = (ROOT / ".cache").resolve()
    assert cache_root.drive.upper() == "E:"
    for k in ("PIP_CACHE_DIR", "HF_HOME", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "TMP", "COLLIDERML_CACHE"):
        assert Path(os.environ[k]).resolve().is_relative_to(cache_root), (k, os.environ[k])
    snap = env.disk_snapshot()
    assert snap["drives"]["C:\\"]["free_gb"] > 40


# ============================================================ row shuffling
@needs_data
def test_shuffle_removes_row_order_leak(hits):
    for row in range(3):
        raw = hits.load(row, shuffle=False)
        shf = load_hits(hits, row)
        assert adjacent_same_rate(raw["particle_id"]) > 0.01          # the stored order leaks (6.3% in round 1)
        assert adjacent_same_rate(shf["particle_id"]) < 0.0005        # frozen threshold 0.05%
        # all columns permuted together: (particle_id, time, x) triples are unchanged as a set
        a = np.lexsort((raw["x"], raw["time"], raw["particle_id"]))
        b = np.lexsort((shf["x"], shf["time"], shf["particle_id"]))
        for c in ("particle_id", "time", "x", "detector"):
            np.testing.assert_array_equal(raw[c][a], shf[c][b])


def test_permutation_is_seeded_per_event():
    p1, p2 = event_permutation(1000, 7), event_permutation(1000, 7)
    np.testing.assert_array_equal(p1, p2)
    assert not np.array_equal(p1, event_permutation(1000, 8))
    assert not np.array_equal(p1, event_permutation(1000, 7, seed=1))
    assert sorted(p1) == list(range(1000))


# ============================================================ 25 ns window and out-of-time folding
def test_fold_time_synthetic():
    np.testing.assert_allclose(fold_time([0.0, 24.9, 25.0, 30.5, 77.0]), [0.0, 24.9, 0.0, 5.5, 2.0])


def test_readout_window_synthetic():
    own = {"time": np.array([-0.2, 3.0, 24.99, 25.0, 60.0]), "detector": np.array([1, 1, 4, 4, 7])}
    donor = {"time": np.array([1.0, 26.0, 51.5, 80.0]), "detector": np.array([1, 4, 4, 7])}
    w = readout_window(own, donor)
    assert w["oot"].sum() == 3 and (~w["oot"]).sum() == 3                # own late hits leave, donor late hits enter
    np.testing.assert_allclose(np.sort(w["t_window"][w["oot"]]), [1.0, 1.5, 5.0])
    assert np.all(w["t_window"][w["oot"]] < 25.0) and np.all(w["t_window"][w["oot"]] >= 0.0)
    np.testing.assert_array_equal(np.sort(w["detector"][w["oot"]]), [4, 4, 7])
    iso = readout_window(own, None)
    assert len(iso["t_window"]) == 3 and not iso["oot"].any()


@needs_data
def test_oot_fraction_matches_round1(hits):
    late = []
    for row in range(5):
        t = hits.load(row, shuffle=False)["time"]
        late.append(np.mean(t >= 25.0))
    assert 0.10 < np.mean(late) < 0.155                                   # 12.7% in the proposal (section II.1)
    w = readout_window(load_hits(hits, 0), load_hits(hits, 1))
    assert 0.10 < w["oot"].mean() < 0.155


# ============================================================ pile-up overlay: 0.73, without replacement
def test_pool_draws_without_replacement():
    pool = PileupPool(np.arange(7323), seed=3)
    drawn = []
    for _ in range(30):
        n, keys = pool.draw_event(mu=200.0)
        drawn.append(keys)
    drawn = np.concatenate(drawn)
    assert len(np.unique(drawn)) == len(drawn)
    assert pool.remaining == 7323 - len(drawn)
    with pytest.raises(RuntimeError):
        pool.take(pool.remaining + 1)
    with pytest.raises(ValueError):
        PileupPool(np.array([1, 2, 2]), seed=0)


def test_pool_binomial_normalisation():
    pool = PileupPool(np.arange(10), seed=11)
    k = np.array([pool.n_nonempty(10_000) for _ in range(200)])
    assert abs(k.mean() / 10_000 - F_NONEMPTY) < 4 * np.sqrt(F_NONEMPTY * (1 - F_NONEMPTY) / 10_000 / 200)


def test_closure_arithmetic():
    np.testing.assert_allclose(closure([10.0, 4.0], [7323.0, 2929.2 * 1.02], 1000), [0.0, 0.02], atol=1e-12)


def test_overlay_closure_gate():
    f = OUT / "w14/overlay_closure.json"
    if not f.exists():
        pytest.skip("run scripts/phase0/w14_overlay_closure.py first")
    r = json.loads(f.read_text())
    nb = len(BARREL_LAYERS)
    clo = np.array(r["closure_analytic"][:nb])
    assert r["realised_rows_unique"] and r["realised_rows_used"] > 0
    assert np.all(np.abs(clo) <= 0.02), dict(zip(r["categories"][:nb], clo))


# ============================================================ analytic d0 truth
def test_helix_d0_synthetic():
    # from the origin: d0 = 0, z0 = vz
    h = helix_params([0.0], [0.0], [12.0], [3.0], [4.0], [1.0], [1.0])
    assert abs(h["d0"][0]) < 1e-9 and abs(h["z0"][0] - 12.0) < 1e-9
    # very stiff track produced at (0, 50) moving along +x: |d0| = 50 mm, and its helix passes through the vertex
    h = helix_params([0.0], [50.0], [0.0], [5000.0], [0.0], [0.0], [-1.0])
    assert abs(h["abs_d0"][0] - 50.0) < 0.01
    # neutral particles have no d0
    assert np.isnan(helix_params([1.0], [1.0], [0.0], [1.0], [1.0], [0.0], [0.0])["d0"][0])
    # helix_point at psi = 0 is the perigee, |P| = |d0|
    x, y, z = helix_point(np.array([25.0]), np.array([3.0]), np.array([0.4]), np.array([0.5]), np.array([0.5]), 0.0)
    assert abs(np.hypot(x, y)[0] - 25.0) < 1e-9 and abs(z[0] - 3.0) < 1e-12


@needs_data
def test_helix_d0_matches_perigee_where_filled(parts):
    """Analytic d0 (uniform B, true vertex and momentum) against ColliderML perigee_d0 where the latter is filled.
    Singly charged particles produced inside the tracker (|vz| < 1 m): agreement at the micron level.  Outside that
    (forward secondaries at |vz| of metres, |q| = 2 nuclei) perigee_d0 differs by mm - another reason not to bin on it."""
    dif, sgn, nul, far = [], [], [], []
    for row in range(5):
        p = parts.load(row, shuffle=False)
        q = p["charge"]
        h = helix_params(p["vx"], p["vy"], p["vz"], p["px"], p["py"], p["pz"], q)
        sel = (np.abs(q) > 0.5) & (h["pt"] > 1.0) & (h["r_prod"] < 300)
        pd0 = p["perigee_d0"].astype(np.float64)
        nul.append(np.mean(~np.isfinite(pd0[sel])))
        f = sel & np.isfinite(pd0) & (np.abs(pd0) > 0.05)
        inner = f & (np.abs(np.abs(q) - 1) < 0.01) & (np.abs(p["vz"]) < 1000)
        dif.append(np.abs(np.abs(pd0[inner]) - h["abs_d0"][inner]))
        sgn.append(np.sign(pd0[inner]) == np.sign(h["d0"][inner]))
        far.append(np.abs(np.abs(pd0[f & ~inner]) - h["abs_d0"][f & ~inner]))
    dif, sgn, far = np.concatenate(dif), np.concatenate(sgn), np.concatenate(far)
    assert len(dif) > 300
    assert np.median(dif) < 1e-3 and np.percentile(dif, 99) < 0.05, (np.median(dif), np.percentile(dif, 99))
    assert sgn.mean() > 0.995, f"sign agreement {sgn.mean():.4f}"
    assert np.mean(nul) > 0.10                                            # perigee_d0 is NULL too often to bin on


# ============================================================ 1D long strips: sigma_d and the chord time-of-flight test
def test_sigma_along_values():
    assert SIGMA_ALONG[7] == L_OVER_SQRT12_LONG_BARREL == 31.3
    assert SIGMA_ALONG[6] == SIGMA_ALONG[8] == L_OVER_SQRT12_LONG_ENDCAP == 45.0
    assert np.all(SIGMA_ALONG[:6] < 0.5)                                 # pixels and short strips are 2D
    np.testing.assert_array_equal(sigma_along([7, 1], true_along=True), [0.0, 0.0])


def test_sigma_d_direction_cosine():
    u_bar = along_dir([7], [800.0], [0.0])
    u_bar = (u_bar[0][0], u_bar[1][0], u_bar[2][0])
    # chord along z on a barrel long strip: full L/sqrt(12); chord across (along r): zero
    assert abs(sigma_d(800.0, 0.0, 0.0, 800.0, 0.0, 100.0, u_bar, 31.3) - 31.3) < 1e-9
    assert abs(sigma_d(800.0, 0.0, 0.0, 1000.0, 0.0, 0.0, u_bar, 31.3)) < 1e-9
    # 45 degrees: cos = 1/sqrt2
    assert abs(sigma_d(800.0, 0.0, 0.0, 900.0, 0.0, 100.0, u_bar, 31.3) - 31.3 / np.sqrt(2)) < 1e-9
    u_ec = along_dir([8], [600.0], [0.0])
    u_ec = (u_ec[0][0], u_ec[1][0], u_ec[2][0])
    assert abs(sigma_d(600.0, 0.0, 2000.0, 700.0, 0.0, 2000.0, u_ec, 45.0) - 45.0) < 1e-9   # radial chord, endcap
    assert abs(sigma_d(600.0, 0.0, 2000.0, 600.0, 0.0, 2300.0, u_ec, 45.0)) < 1e-9         # chord along z, endcap


def test_pair_test_windows():
    d = np.array([1000.0])
    slow = d / C_MM_PER_NS / 0.85 - d / C_MM_PER_NS                       # beta = 0.85 particle, perfect times
    sig = pair_sigma([0.03], [0.03], [0.0], [0.0])
    assert not pair_test(slow, sig, d=d, beta_min=None)[0]               # symmetric beta = 1 window loses it
    assert pair_test(slow, sig, d=d, beta_min=0.8)[0]                    # asymmetric window keeps it
    assert not pair_test(-slow, sig, d=d, beta_min=0.8)[0]               # early arrival is not covered


@needs_data
def test_long_strip_tof_pulls_need_sigma_d(hits, parts):
    """True consecutive hit pairs of fast pions on barrel long strips (stored position = strip centre), ideal hit times
    and the pion's own beta: the geometric pull of the chord time-of-flight.  The exact uniform-strip moments give
    unit pulls on same-layer and cross-layer pairs; the first-order |n.u| L/sqrt(12) form under-covers cross-layer
    pairs (n_hat from the strip centres); no sigma_d at all fails outright.  Then S5_center (30 ps, strip centres):
    true pairs lost by the 3 sigma asymmetric window."""
    from offset4d.constants import SIGMA_RPHI
    from offset4d.strips import chord_moments
    rng = np.random.default_rng(1)
    acc = {}
    for row in range(5):
        h = hits.load(row, shuffle=False)
        p = parts.load(row, shuffle=False)
        so = np.argsort(p["particle_id"])
        ip = so[np.searchsorted(p["particle_id"][so], h["particle_id"])]
        mom = np.sqrt(p["px"] ** 2 + p["py"] ** 2 + p["pz"] ** 2)[ip]
        beta = mom / np.sqrt(mom ** 2 + p["mass"][ip] ** 2)
        fast = (mom > 2.0) & (np.abs(p["pdg_id"][ip]) == 211) & (h["time"] < 25)
        o = np.lexsort((h["time"], h["particle_id"]))
        a, b = o[:-1], o[1:]
        det = h["detector"].astype(np.int64)
        ok = (h["particle_id"][a] == h["particle_id"][b]) & fast[a] & (det[a] == 7) & (det[b] == 7)
        i, j = a[ok], b[ok]
        X = [h[c].astype(np.float64) for c in ("x", "y", "z")]
        U = along_dir(det, X[0], X[1])
        ui, uj = tuple(u[i] for u in U), tuple(u[j] for u in U)
        si, sj = sigma_along(det[i]), sigma_along(det[j])
        dm, sdx = chord_moments(X[0][i], X[1][i], X[2][i], X[0][j], X[1][j], X[2][j], ui, si, uj, sj)
        dme = np.sqrt(sum((X[k][j] - X[k][i]) ** 2 for k in range(3)))
        sd1 = np.hypot(sigma_d(X[0][i], X[1][i], X[2][i], X[0][j], X[1][j], X[2][j], ui, si),
                       sigma_d(X[0][i], X[1][i], X[2][i], X[0][j], X[1][j], X[2][j], uj, sj))
        # r-phi resolution projected on the chord (only matters with ideal times)
        rp = []
        for k in (i, j):
            r = np.hypot(X[0][k], X[1][k])
            rp.append(((X[0][j] - X[0][i]) * -X[1][k] / r + (X[1][j] - X[1][i]) * X[0][k] / r) / dme * SIGMA_RPHI[det[k]])
        srp = np.hypot(*rp)
        dt = h["time"][j] - h["time"][i]
        cross = h["layer_id"][i] != h["layer_id"][j]
        tsm = dt + rng.normal(0, 0.030, len(i)) - rng.normal(0, 0.030, len(i))
        for name, dd, ss in (("exact", dm, sdx), ("first", dme, sd1), ("none", dme, 0 * sd1)):
            pull = (dt - dd / (beta[i] * C_MM_PER_NS)) * C_MM_PER_NS / np.maximum(np.hypot(ss, srp), 1e-6)
            sig = np.sqrt(2 * 0.030 ** 2 + (ss / C_MM_PER_NS) ** 2)
            lost = ~pair_test(tsm - dd / C_MM_PER_NS, sig, d=dd, beta_min=0.8)
            for cl, m in (("same", ~cross), ("cross", cross)):
                acc.setdefault((name, cl, "pull"), []).append(pull[m])
                acc.setdefault((name, cl, "lost"), []).append(lost[m])
    A = {k: np.concatenate(v) for k, v in acc.items()}
    out3 = lambda k: np.mean(np.abs(A[k]) > 3)
    rms = lambda k: np.sqrt(np.mean(np.clip(A[k], -20, 20) ** 2))
    assert len(A[("exact", "cross", "pull")]) > 150 and len(A[("exact", "same", "pull")]) > 300
    for cl in ("same", "cross"):
        assert 0.7 < rms(("exact", cl, "pull")) < 1.4, (cl, rms(("exact", cl, "pull")))
        assert out3(("exact", cl, "pull")) < 0.02
        assert A[("exact", cl, "lost")].mean() < 0.005
        assert out3(("none", cl, "pull")) > 0.5
    assert out3(("first", "cross", "pull")) > 5 * out3(("exact", "cross", "pull")) + 0.03   # first order under-covers
    assert A[("none", "cross", "lost")].mean() > 0.05                     # no sigma_d: S5_center loses true pairs


def test_measured_time_classes():
    det = np.array([1, 4, 7, 1])
    t, sig, keep = measured_time(SCENARIOS["S3b"], np.zeros(4), det, rng=np.random.default_rng(0))
    np.testing.assert_allclose(sig, [0.05, 1.0, 1.0, 0.05])
    t0, s0, _ = measured_time(SCENARIOS["S0"], np.zeros(4), det)
    assert np.all(np.isnan(t0)) and np.all(np.isnan(s0))
    assert SCENARIOS["S5"].true_along and not SCENARIOS["S5_center"].true_along
    v = s6_variants()
    assert {"S6_S3b_sym", "S6_S5_win2", "S6_S3b_dead5", "S6_S5_tail500"} <= set(v)
    assert v["S6_S3b_sym"].beta_min is None and SCENARIOS["S3b"].beta_min == 0.8


# ============================================================ 1D-aware helix fit
BARREL_R = [(1, 34.0), (1, 70.0), (1, 116.0), (1, 172.0), (4, 260.0), (4, 360.0), (4, 500.0), (4, 660.0),
            (7, 820.0), (7, 1020.0)]
STRIP_LEN = {7: 31.3 * np.sqrt(12.0)}


def _make_track(rng):
    d0 = rng.uniform(-80, 80); z0 = rng.uniform(-100, 100); phi0 = rng.uniform(-np.pi, np.pi)
    cot = rng.uniform(-0.6, 0.6); pt = rng.uniform(3, 20); q = rng.choice([-1.0, 1.0])
    psi = np.linspace(0, 1.5, 6000)
    x, y, z = helix_point(d0, z0, phi0, cot, q / pt, psi)
    r = np.hypot(x, y)
    H = []
    for det, rl in BARREL_R:
        k = np.where((r[:-1] < rl) & (r[1:] >= rl))[0]
        if len(k) == 0:
            continue
        k = k[0]
        f = (rl - r[k]) / (r[k + 1] - r[k])
        xi, yi, zi = (v[k] + f * (v[k + 1] - v[k]) for v in (x, y, z))
        ph = np.arctan2(yi, xi) + rng.normal(0, [0.1038, 0.2692, 1.0418][[1, 4, 7].index(det)] / rl)
        if det == 7:
            L = STRIP_LEN[7]
            zm = (np.floor(zi / L) + 0.5) * L                             # stored = strip centre (1D)
        else:
            zm = zi + rng.normal(0, SIGMA_ALONG[det])
        H.append((rl * np.cos(ph), rl * np.sin(ph), zm, det))
    H = np.array(H)
    return np.array([d0, z0, phi0, cot, q / pt]), H


def test_helix_fit_treats_long_strips_as_1d():
    rng = np.random.default_rng(20261218)
    pulls, pulls_naive, chi_ok, chi_naive = [], [], [], []
    for _ in range(60):
        truth, H = _make_track(rng)
        if len(H) < 9:
            continue
        good = fit_helix(H[:, 0], H[:, 1], H[:, 2], H[:, 3].astype(int))
        bad = fit_helix(H[:, 0], H[:, 1], H[:, 2], H[:, 3].astype(int), naive=True)
        if not (good.success and bad.success):
            continue
        e = np.sqrt(np.diag(good.cov)); en = np.sqrt(np.diag(bad.cov))
        pulls.append((good.params - truth) / e)
        pulls_naive.append((bad.params - truth) / en)
        chi_ok.append(good.chi2 / good.ndf)
        chi_naive.append(bad.chi2 / bad.ndf)
    pulls, pulls_naive = np.array(pulls), np.array(pulls_naive)
    assert len(pulls) >= 40
    rms = np.sqrt(np.mean(np.clip(pulls, -10, 10) ** 2, axis=0))
    rms_n = np.sqrt(np.mean(np.clip(pulls_naive, -50, 50) ** 2, axis=0))
    assert np.all(rms[[0, 1, 3, 4]] < 1.6), rms                         # d0, z0, cot(theta), q/pT pulls ~ unit width
    assert np.median(chi_ok) < 2.0
    assert np.median(chi_naive) > 20 * np.median(chi_ok)                 # strip centre as a 2D point: chi2 explodes
    assert rms_n[3] > 3 * rms[3]                                          # and cot(theta) errors are overconfident


# ============================================================ compiled triplet enumeration
def _brute(A, B, C, cal, dmax, zmax, use_time, slack):
    ptc, tolz, md, mz = cal
    from offset4d.constants import KPT
    kmax = KPT / ptc
    tri = 0; sup = set()
    for m in range(len(B)):
        inn = [a for a in range(len(A)) if abs((A[a, 3] - B[m, 3] + np.pi) % (2 * np.pi) - np.pi) < 0.6
               and abs(A[a, 2] - B[m, 2]) < 500 and _dbl_ok.py_func(*A[a, :3], *B[m, :3], dmax + md, zmax + mz, kmax)
               and (not use_time or _pair_ok.py_func(A[a, 4], B[m, 4], A[a, 5], B[m, 5], *A[a, :3], *B[m, :3], *A[a, 6:10], *B[m, 6:10], 3.0, slack))]
        ou = [c for c in range(len(C)) if abs((C[c, 3] - B[m, 3] + np.pi) % (2 * np.pi) - np.pi) < 0.6
              and abs(C[c, 2] - B[m, 2]) < 500 and _dbl_ok.py_func(*B[m, :3], *C[c, :3], dmax + md, zmax + mz, kmax)
              and (not use_time or _pair_ok.py_func(B[m, 4], C[c, 4], B[m, 5], C[c, 5], *B[m, :3], *C[c, :3], *B[m, 6:10], *C[c, 6:10], 3.0, slack))]
        for a in inn:
            for c in ou:
                if _triplet_ok.py_func(*A[a, :3], *B[m, :3], *C[c, :3], ptc, tolz, dmax + md, zmax + mz):
                    tri += 1; sup.add((m, c))
    return tri, len(sup)


@pytest.mark.parametrize("use_time", [False, True])
def test_compiled_triplets_match_brute_force(use_time):
    rng = np.random.default_rng(5)

    def layer(r, n, det):
        phi = rng.uniform(-np.pi, np.pi, n); z = rng.uniform(-400, 400, n)
        x, y = r * np.cos(phi), r * np.sin(phi)
        t = np.hypot(r, z) / C_MM_PER_NS + rng.normal(0, 0.3, n)
        ux, uy, uz = along_dir(np.full(n, det), x, y)
        return layer_array(x, y, z, t, np.full(n, 0.05), ux, uy, uz, sigma_along(np.full(n, det)))
    A, B, C = layer(260.0, 150, 4), layer(360.0, 150, 4), layer(500.0, 150, 4)
    cal = (1.0, 2.0, 1.0, 5.0)
    o = count_triple(A, B, C, cal, 300.0, 500.0, use_time=use_time, beta_min=0.8)
    tri, sup = _brute(A, B, C, cal, 300.0, 500.0, use_time, 0.25)
    assert o[:, 5].sum() == tri and o[:, 6].sum() == sup
    assert tri > 0


# ============================================================ frozen pre-registration and Phase 0 results
def test_prereg_frozen_and_hash_matches():
    f = ROOT / "configs/prereg_v3_1.json"
    h = ROOT / "configs/prereg_v3_1.json.sha256"
    if not f.exists():
        pytest.skip("pre-registration not frozen yet")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == h.read_text().split()[0]
    p = json.loads(f.read_text(encoding="utf-8"))
    for k in ("scenarios", "stop2", "stop3", "binning", "sampling", "data_hygiene", "s0_scope"):
        assert k in p, k
    assert set(p["scenarios"]) >= {"S0", "S1", "S2_30", "S2_50", "S3a", "S3b", "S4", "S5", "S6"}


def test_stop2_gates_on_fixed_sample():
    f = OUT / "w12/w12_fixed_n50_gates.json"
    if not f.exists():
        pytest.skip("W1.2 step 4 not run yet")
    g = json.loads(f.read_text())
    assert g["gate_i"]["pass"] and g["gate_ii"]["pass"] and g["gate_iii"]["pass"], g["summary"]
