"""Phase 1 unit tests (OFFSET-4D): full-detector multi-scenario kernel, seeds, overlay manifest, windows, STOP #3.

Run: python -I -m pytest tests/test_phase1.py -q   (from E:\\Q4D-LRT; the data tests need data/phase1)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offset4d import env  # noqa: E402,F401
from offset4d.io import adjacent_same_rate  # noqa: E402
from offset4d.layers import (INNER4_PAIRS, INNER4_TRIPLES, LAYER_NAMES, LID, NAME_TO_LID, N_LAYERS,  # noqa: E402
                             build_map, consecutive_triples, first_hits_by_layer, region_of_pair)
from offset4d.overlay import PileupPool  # noqa: E402
from offset4d.scenarios_p1 import GROUP_A, GROUP_B, Layout, PIPELINES, unpack  # noqa: E402
from offset4d.stop3 import bootstrap_ratio, operating_point, verdict  # noqa: E402
from offset4d.timing import crn_draws, measured_time_crn, module_uniform  # noqa: E402
from offset4d.triplets import (N_SEC, _dbl_ok, _pair_ok, _triplet_ok, count_triple, layer_array,  # noqa: E402
                               pair_kernel, sector_layout, seed_masks)

D1 = ROOT / "data/phase1"
MAPCAL = ROOT / "outputs/phase1/calibration/map_cal.npz"
need_data = pytest.mark.skipif(not (D1 / "ttbar_pu200_n100/compact/hits/off.npy").exists() or not MAPCAL.exists(),
                               reason="Phase 1 data / calibration not present")


# ------------------------------------------------------------------------------------------------ layers and map
def test_layer_table_covers_released_codes():
    assert N_LAYERS == 48 and len(set(LAYER_NAMES)) == 48
    assert LID[1, 2] == NAME_TO_LID["P1"] and LID[7, 4] == NAME_TO_LID["L2"]
    assert LID[0, 16] == NAME_TO_LID["PN1"] and LID[2, 2] == NAME_TO_LID["PP1"]      # disks nearest the IP
    assert LID[6, 2] == NAME_TO_LID["LN6"] and LID[8, 12] == NAME_TO_LID["LP6"]
    assert region_of_pair(NAME_TO_LID["S1"], NAME_TO_LID["S2"]) == "barrel"
    assert region_of_pair(NAME_TO_LID["S2"], NAME_TO_LID["SP1"]) == "transition"
    assert region_of_pair(NAME_TO_LID["SP1"], NAME_TO_LID["SP2"]) == "endcap"
    assert [tuple(LAYER_NAMES[x] for x in t) for t in INNER4_TRIPLES] == [("P3", "P4", "S1"), ("P4", "S1", "S2"),
                                                                       ("S1", "S2", "S3"), ("S2", "S3", "S4")]


def test_truth_sequences_and_map():
    # particle 7: layers 0,1,2,3 in time; particle 9: 5,6,5(second hit, later),7 -> first hit per layer only
    pid = np.array([7, 7, 7, 7, 9, 9, 9, 9, 9])
    lid = np.array([2, 0, 1, 3, 5, 6, 5, 7, 4])
    t = np.array([3., 1., 2., 4., 1., 2., 3., 4., 9.])
    ps, ls, hs, ts = first_hits_by_layer(pid, lid, t, np.ones(9, bool))
    assert ls.tolist() == [0, 1, 2, 3, 5, 6, 7, 4]
    tr = consecutive_triples(ps, ls, hs)
    assert tr[:, :3].tolist() == [[0, 1, 2], [1, 2, 3], [5, 6, 7], [6, 7, 4]]
    from collections import Counter
    m = build_map(Counter({(0, 1, 2): 50, (9, 1, 2): 150, (1, 2, 3): 5}), min_count=20)
    assert m["primary"][(1, 2)] == 9 and m["pairs"][(1, 2)] == [9, 0] and (1, 2, 3) not in m["counts"]
    assert abs(m["coverage"] - 200 / 205) < 1e-12


# ------------------------------------------------------------------------------------------------ kernel
def _random_event(seed, n_per_layer=400, layers=("P3", "P4", "S1")):
    """Synthetic hits on three cylinders / disks with straight-ish tracks plus noise (fast, deterministic)."""
    rng = np.random.default_rng(seed)
    radii = {"P3": 115.0, "P4": 170.0, "S1": 260.0, "S2": 360.0, "L1": 820.0}
    rows = []
    for nm in layers:
        r = radii[nm]
        phi = rng.uniform(-0.8, 0.8, n_per_layer)
        z = rng.uniform(-400, 400, n_per_layer)
        rows.append((NAME_TO_LID[nm], r * np.cos(phi), r * np.sin(phi), z))
    # 60 true-ish tracks through all layers
    for _ in range(60):
        phi0 = rng.uniform(-0.6, 0.6); cot = rng.uniform(-1, 1); z0 = rng.normal(0, 30)
        for i, nm in enumerate(layers):
            r = radii[nm]; ph = phi0 + 0.0004 * r * rng.choice([-1, 1]) * 0
            rows[i] = (rows[i][0], np.append(rows[i][1], r * np.cos(ph)), np.append(rows[i][2], r * np.sin(ph)),
                       np.append(rows[i][3], z0 + cot * r))
    lid = np.concatenate([np.full(len(x), l) for l, x, _, _ in rows])
    x = np.concatenate([x for _, x, _, _ in rows]); y = np.concatenate([y for _, _, y, _ in rows])
    z = np.concatenate([z for _, _, _, z in rows])
    det = np.where(np.isin(lid, [NAME_TO_LID[v] for v in ("S1", "S2")]), 4, np.where(lid == NAME_TO_LID["L1"], 7, 1))
    t = np.sqrt(x * x + y * y + z * z) / 299.792458 + rng.normal(0, 0.3, len(x))
    return det, lid, x, y, z, t, rng.integers(0, 50, len(x))


def _setup(det, lid, x, y, z, t, mod, names, used=None):
    from offset4d.p1event import _X
    lay = Layout(names)
    w = {"det": det, "t_window": t, "mod": mod, "used": np.zeros(len(x), bool) if used is None else used}
    from offset4d.p1event import scenario_arrays
    X = _X(det, x, y, z, False)
    T, SG, KEEP = scenario_arrays(lay, w, x, y, z, 5)
    return lay, X, T, SG, KEEP


CAL0 = np.array([0.9, 2.0, 300 + 5.0, 500 + 10.0, 3 + 5.0, 200 + 10.0, 0.299792458 * 3 / 1000 / 0.9, 1.0, 0.6, 500.0])


def test_kernel_equals_phase0_kernel_per_bit():
    """Every (scenario, pipeline, acceptance) bit of pair_kernel equals a Phase 0 kernel run (count_triple)."""
    det, lid, x, y, z, t, mod = _random_event(1)
    used = np.random.default_rng(3).random(len(x)) < 0.1
    names = ["S0", "S3b", "S4", "S5_center", "S6_S3b_dead5", "S6_S3b_win2", "S6_S3b_sym", "S3b_k4.5"]
    lay, X, T, SG, KEEP = _setup(det, lid, x, y, z, t, mod, names, used)
    A, B, C = (NAME_TO_LID[v] for v in ("P3", "P4", "S1"))
    inn, mids, out = (np.where(lid == v)[0] for v in (A, B, C))
    io, ist = sector_layout(X[inn, 3]); oo, ost = sector_layout(X[out, 3])
    res = pair_kernel(X, T, SG, KEEP, lay.SCM, lay.k, lay.slack, mids, inn, np.zeros(len(inn), np.int64), io, ist,
                      out, oo, ost, N_SEC, 0.6, 500.0, CAL0[None, :], 4).sum(0)
    for i, (s, p) in enumerate(lay.sp):
        sc = lay.sc[s]
        kp = unpack(KEEP, 2 * lay.NSP)[:, 2 * i + 1]

        def arr(idx):
            idx = idx[kp[idx]]
            return layer_array(X[idx, 0], X[idx, 1], X[idx, 2], T[idx, s], SG[idx, s], X[idx, 4], X[idx, 5], X[idx, 6], X[idx, 7])
        for acc, (dmax, zmax) in ((0, (3.0, 200.0)), (1, (300.0, 500.0))):
            o = count_triple(arr(inn), arr(mids), arr(out), (CAL0[0], CAL0[1], 5.0, 10.0), dmax, zmax, use_time=sc.timed,
                             ksig=sc.pair_k, beta_min=sc.beta_min)
            assert [o[:, 2].sum(), o[:, 3].sum(), o[:, 5].sum(), o[:, 6].sum()] == \
                   [res[0, 2 * i + acc], res[1, 2 * i + acc], res[2, 2 * i + acc], res[3, 2 * i + acc]], (names[s], PIPELINES[p], acc)


def _brute_support(X, T, SG, inn, inn_k, mids, out, cal, k_sig, slack, dphi_out, dz_out, timed):
    """Python reference: supported (any A / primary A) outer edges with the Phase 0 test functions."""
    wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi  # noqa: E731
    sup_any, sup_pri, ntrip = set(), set(), 0
    for m in mids:
        for a, k in zip(inn, inn_k):
            c_ = cal[k]
            if abs(wrap(X[a, 3] - X[m, 3])) >= c_[8] or abs(X[a, 2] - X[m, 2]) >= c_[9]:
                continue
            if not _dbl_ok.py_func(*X[a, :3], *X[m, :3], c_[2], c_[3], c_[6]):
                continue
            if timed and not _pair_ok.py_func(T[a], T[m], SG[a], SG[m], *X[a, :3], *X[m, :3], *X[a, 4:8], *X[m, 4:8], k_sig, slack):
                continue
            for c in out:
                if abs(wrap(X[c, 3] - X[m, 3])) >= dphi_out or abs(X[c, 2] - X[m, 2]) >= dz_out:
                    continue
                if not _dbl_ok.py_func(*X[m, :3], *X[c, :3], c_[2], c_[3], c_[6]):
                    continue
                if timed and not _pair_ok.py_func(T[m], T[c], SG[m], SG[c], *X[m, :3], *X[c, :3], *X[m, 4:8], *X[c, 4:8], k_sig, slack):
                    continue
                if _triplet_ok.py_func(*X[a, :3], *X[m, :3], *X[c, :3], c_[0], c_[1], c_[2], c_[3]):
                    ntrip += 1; sup_any.add((m, c))
                    if c_[7] > 0.5:
                        sup_pri.add((m, c))
    return ntrip, len(sup_any), len(sup_pri)


@pytest.mark.parametrize("scen", ["S0", "S3b"])
def test_union_of_inner_layers_matches_brute_force(scen):
    """Edge pair with two inner layers (primary + secondary, different tolerances / windows) against brute force."""
    det, lid, x, y, z, t, mod = _random_event(2, n_per_layer=120, layers=("P3", "P4", "S1", "S2"))
    lay, X, T, SG, KEEP = _setup(det, lid, x, y, z, t, mod, [scen])
    A1, A2, B, C = (NAME_TO_LID[v] for v in ("P4", "P3", "S1", "S2"))
    cal = np.vstack([CAL0, CAL0])
    cal[1, [1, 2, 3, 6, 7, 8, 9]] = [3.0, 300 + 9.0, 500 + 20.0, 0.299792458 * 3 / 1000 / 0.7, 0.0, 0.5, 450.0]
    inn = np.concatenate([np.where(lid == A1)[0], np.where(lid == A2)[0]])
    inn_k = np.concatenate([np.zeros((lid == A1).sum(), np.int64), np.ones((lid == A2).sum(), np.int64)])
    mids, out = np.where(lid == B)[0], np.where(lid == C)[0]
    io, ist = sector_layout(X[inn, 3]); oo, ost = sector_layout(X[out, 3])
    res = pair_kernel(X, T, SG, KEEP, lay.SCM, lay.k, lay.slack, mids, inn, inn_k, io, ist, out, oo, ost, N_SEC,
                      0.7, 480.0, cal, 3).sum(0)
    ref = _brute_support(X, T[:, 0], SG[:, 0], inn, inn_k, mids, out, cal, 3.0, 0.25, 0.7, 480.0, lay.sc[0].timed)
    b = lay.bit(scen, "full", "LRT")
    assert (res[2, b], res[3, b], res[4, b]) == ref


def test_seed_masks_match_reference_tests():
    det, lid, x, y, z, t, mod = _random_event(4, n_per_layer=50)
    lay, X, T, SG, KEEP = _setup(det, lid, x, y, z, t, mod, ["S0", "S3b", "S4"])
    A, B, C = (np.where(lid == NAME_TO_LID[v])[0] for v in ("P3", "P4", "S1"))
    rng = np.random.default_rng(9)
    SA, SB, SC = rng.choice(A, 300), rng.choice(B, 300), rng.choice(C, 300)
    SA[:60], SB[:60], SC[:60] = A[-60:], B[-60:], C[-60:]          # the true tracks
    mk = unpack(seed_masks(X, T, SG, KEEP, lay.SCM, lay.k, lay.slack, SA, SB, SC, np.zeros(300, np.int64),
                           CAL0[None, :], np.array([0.6]), np.array([500.0])), 2 * lay.NSP)
    for s, nm in enumerate(lay.names):
        for i in range(300):
            ok = _brute_support(X, T[:, s], SG[:, s], np.array([SA[i]]), np.array([0]), np.array([SB[i]]), np.array([SC[i]]),
                                CAL0[None, :], lay.k[s], lay.slack[s], 0.6, 500.0, lay.sc[s].timed)[0] == 1
            assert mk[i, lay.bit(nm, "full", "LRT")] == ok
    assert mk[:60, lay.bit("S0", "full", "LRT")].mean() > 0.9


@need_data
def test_kernel_on_endcap_and_transition_triples_equals_phase0_kernel():
    """Real ttbar_pu200 hits (wedge), calibrated endcap / transition / long-strip-endcap triples: every bit equal."""
    from offset4d.p1event import MapCal, _X, scenario_arrays
    from offset4d.window import Store, ttbar_window
    w = ttbar_window(5, Store(D1 / "ttbar_pu200_n100/compact/hits", salt=0x77))
    m = np.abs(np.arctan2(w["y"], w["x"]) - 2.0) < 0.35
    w = {k: v[m] for k, v in w.items()}
    det = w["det"].astype(np.int64); lid = w["lid"].astype(np.int64)
    x, y, z = (w[c].astype(np.float64) for c in "xyz")
    lay = Layout(["S0", "S3b", "S5_center", "S6_S3b_dead5"])
    X = _X(det, x, y, z, False); T, SG, KEEP = scenario_arrays(lay, w, x, y, z, 11)
    mc = MapCal(MAPCAL)
    for names in (("PP1", "PP2", "PP3"), ("SN1", "SN2", "SN3"), ("S2", "SP1", "SP2"), ("SP1", "SP2", "LP3"),
                  ("S3", "S4", "LN1"), ("P1", "P2", "PN1")):
        tr = tuple(NAME_TO_LID[n] for n in names)
        if tr not in mc.tidx:
            continue
        cal = mc.CAL[mc.tidx[tr]].copy(); cal[8], cal[9] = 0.6, 500.0
        inn, mids, out = (np.where(lid == v)[0] for v in tr)
        io, ist = sector_layout(X[inn, 3]); oo, ost = sector_layout(X[out, 3])
        res = pair_kernel(X, T, SG, KEEP, lay.SCM, lay.k, lay.slack, mids, inn, np.zeros(len(inn), np.int64), io, ist,
                          out, oo, ost, N_SEC, 0.6, 500.0, cal[None, :], 4).sum(0)
        for i, (s, p) in enumerate(lay.sp):
            sc = lay.sc[s]
            kp = unpack(KEEP, 2 * lay.NSP)[:, 2 * i + 1]

            def arr(idx):
                idx = idx[kp[idx]]
                return layer_array(X[idx, 0], X[idx, 1], X[idx, 2], T[idx, s], SG[idx, s], X[idx, 4], X[idx, 5], X[idx, 6], X[idx, 7])
            for acc, (dmax, zmax) in ((0, (3.0, 200.0)), (1, (300.0, 500.0))):
                o = count_triple(arr(inn), arr(mids), arr(out), (cal[0], cal[1], cal[2] - 300.0, cal[3] - 500.0), dmax, zmax,
                                 use_time=sc.timed, ksig=sc.pair_k, beta_min=sc.beta_min)
                assert [o[:, 2].sum(), o[:, 3].sum(), o[:, 5].sum(), o[:, 6].sum()] == \
                       [res[0, 2 * i + acc], res[1, 2 * i + acc], res[2, 2 * i + acc], res[3, 2 * i + acc]], (names, sc.name, acc)


def test_long_endcap_strips_use_radial_along_direction():
    from offset4d.strips import along_dir, sigma_along
    ux, uy, uz = along_dir(np.array([8, 7]), np.array([600.0, 820.0]), np.array([800.0, 0.0]))
    assert np.allclose([ux[0], uy[0], uz[0]], [0.6, 0.8, 0.0]) and np.allclose([ux[1], uy[1], uz[1]], [0, 0, 1])
    assert np.allclose(sigma_along(np.array([6, 7, 8])), [45.0, 31.3, 45.0])


# ------------------------------------------------------------------------------------------------ time model
def test_common_random_numbers_and_static_modules():
    from offset4d.scenarios_p1 import scenario
    n = 5000
    d = crn_draws(n, 42)
    t0 = np.full(n, 3.0); det = np.ones(n, np.int64); mod = np.arange(n) // 10
    x = np.full(n, 100.0)
    a, _, _ = measured_time_crn(scenario("S2_30"), t0, det, mod, x, x * 0, x * 0, d)
    b, _, _ = measured_time_crn(scenario("S2_50"), t0, det, mod, x, x * 0, x * 0, d)
    assert np.allclose((a - 3.0) / 0.03, (b - 3.0) / 0.05)                     # same normals
    k1 = measured_time_crn(scenario("S6_S3b_dead5"), t0, det, mod, x, x * 0, x * 0, d)[2]
    k2 = measured_time_crn(scenario("S6_S3b_dead5"), t0, det, mod, x, x * 0, x * 0, crn_draws(n, 43))[2]
    assert np.array_equal(k1, k2) and 0.03 < 1 - k1.mean() < 0.07             # static dead modules, ~5%
    assert all(len(np.unique(k1[mod == m])) == 1 for m in range(0, 500, 37))   # whole modules
    u = module_uniform(np.arange(200000), 7)
    assert abs(u.mean() - 0.5) < 0.005 and u.min() >= 0 and u.max() < 1


def test_layout_bits():
    L = Layout(GROUP_A)
    assert L.NS == 25 and L.W == 2 and L.bit("S0", "full", "prompt") == 0 and L.bit("S0", "full", "LRT") == 1
    assert L.bit("S0", "residual", "LRT") == 3
    seen = np.zeros(2 * L.NSP, int)
    for s in range(L.NS):
        seen += unpack(L.SCM[s:s + 1], 2 * L.NSP)[0]
    assert (seen == 1).all()
    assert Layout(GROUP_B).W == 1 and len(GROUP_B) == 11


# ------------------------------------------------------------------------------------------------ overlay
def test_pool_without_replacement_and_exhaustion():
    keys = np.stack([np.repeat(np.arange(3), 100), np.tile(np.arange(100), 3)], 1)
    pool = PileupPool(keys, 5)
    got = np.concatenate([pool.draw_event(20.0)[1] for _ in range(10)])
    assert len(np.unique(got, axis=0)) == len(got)
    with pytest.raises(RuntimeError):
        for _ in range(100):
            pool.draw_event(20.0)


@pytest.mark.skipif(not (D1 / "overlay_manifest.npz").exists(), reason="manifest not built")
def test_overlay_manifest_500_events_zero_duplicates():
    z = np.load(D1 / "overlay_manifest.npz")
    keys = np.stack([z["shard"], z["row"]], 1)
    assert len(z["N"]) == 500 and len(z["off"]) == 501 and z["off"][-1] == len(keys)
    assert len(np.unique(keys, axis=0)) == len(keys)                                       # 0 duplicate keys
    assert abs(z["K"].sum() / z["N"].sum() - 0.7323) < 0.005
    assert abs(z["N"].mean() - 200) < 3 * math.sqrt(200 / 500) + 0.5
    meta = json.loads((ROOT / "outputs/phase1/overlay_manifest.json").read_text())
    assert meta["duplicate_keys"] == 0 and meta["rows_left"] > 0


@pytest.mark.skipif(not (D1 / "signal_hp_pu0_n500/compact/block_0/hits/off.npy").exists(), reason="signal not compacted")
def test_overlay_window_shuffled_folded_and_late_fraction():
    from offset4d.window import Store, overlay_window
    sig = Store(D1 / "signal_hp_pu0_n500/compact/block_0/hits", salt=0x5160)
    pu = {s: Store(D1 / f"pileup_only/compact/shard_{s:02d}", salt=s) for s in range(11)}
    man = dict(np.load(D1 / "overlay_manifest.npz"))
    w = overlay_window(3, sig, pu, man, 500)
    assert (w["t_window"][w["oot"]] < 25).all() and (w["t_window"][~w["oot"]] < 25).all()   # late hits folded
    assert 0.10 < w["oot"].mean() < 0.15                                                   # nominal ~12.8%
    assert set(np.unique(w["owner"])) == {0, 1, 2, 3}
    # owner 0 = the in-time hits of signal event 3, nothing else
    s3 = sig.row(3)
    assert np.array_equal(np.sort(w["pid"][w["owner"] == 0]), np.sort(s3["pid"][s3["t"] < 25]))
    # red line: the window the kernel reads has an adjacent same-particle rate < 0.05% (particle = source row + id)
    key = w["src"].astype(np.int64) * (1 << 40) + w["pid"]
    assert adjacent_same_rate(key) < 0.0005
    # each stored row is also read shuffled: its rate matches a random permutation (sum n(n-1) / N(N-1)), unlike the
    # stored order (a small pu0 event cannot reach 0.05% even when perfectly shuffled)
    for h, raw in ((s3, np.asarray(sig.c["pid"][sig.off[3]:sig.off[4]])), (pu[0].row(17), np.asarray(pu[0].c["pid"][pu[0].off[17]:pu[0].off[18]]))):
        _, n = np.unique(h["pid"], return_counts=True)
        expect = float(np.sum(n * (n - 1.0)) / (len(h["pid"]) * (len(h["pid"]) - 1.0)))
        assert adjacent_same_rate(h["pid"]) < 2.0 * expect + 1e-3 < adjacent_same_rate(raw)
    # ... and the final window is shuffled: the signal hits are spread uniformly over it
    from scipy.stats import kstest
    pos = np.flatnonzero(w["owner"] == 0) / len(w["owner"])
    assert kstest(pos, "uniform").pvalue > 1e-3


# ------------------------------------------------------------------------------------------------ STOP #3 logic
def test_stop3_operating_point_and_verdict():
    assert operating_point([3.0, 3.5, 4.0, 4.5], [0.91, 0.94, 0.951, 0.99]) == 4.0
    assert operating_point([3.0, 3.5], [0.96, 0.99]) == 3.0
    assert operating_point([3.0, 3.5], [0.5, 0.6]) is None
    assert verdict(3.2, 4.1) == "PROCEED" and verdict(2.1, 2.9) == "SHORT_NOTE" and verdict(2.5, 3.4) == "SCALE_TO_1000"
    assert verdict(3.0, 3.5) == "PROCEED"


def test_bootstrap_ratio_event_level():
    rng = np.random.default_rng(0)
    den = rng.poisson(1000, 500).astype(float); num = 4.0 * den + rng.normal(0, 50, 500)
    b = bootstrap_ratio(num, den)
    assert abs(b["value"] - 4.0) < 0.05 and b["ci95"][0] < b["value"] < b["ci95"][1]
    assert b["ci95"][1] - b["ci95"][0] < 0.05
    b2 = bootstrap_ratio(num, den)
    assert b2["ci95"] == b["ci95"]                                                         # seeded


# ------------------------------------------------------------------------------------------------ result files
RES = ROOT / "outputs/phase1"


@pytest.mark.skipif(not (RES / "closure/closure100.json").exists(), reason="closure not run")
def test_closure100_every_layer_and_precision():
    c = json.loads((RES / "closure/closure100.json").read_text())
    assert c["ttbar_events"] == 100 and c["manifest"]["duplicate_keys"] == 0
    assert c["barrel"]["gate_abs_le_0p02"] and c["all_layers"]["abs_le_0p02"]
    assert c["barrel"]["halfwidth68_mean"] <= 0.012                      # Phase 0: 2.4% with 25 events
    assert abs(c["oot"]["per_window_mean"] - c["oot"]["released_ttbar_late_frac"]) < 0.005


@pytest.mark.skipif(not (RES / "qc/signal_qc.json").exists(), reason="signal QC not run")
def test_signal_qc_file():
    q = json.loads((RES / "qc/signal_qc.json").read_text())
    assert q["provenance"]["all_ok"] and all(q["provenance"]["block0_vs_phase0"].values())
    assert q["gate_ii"]["n_s_in_edm4hep"] == 1000 and q["gate_ii"]["pass"]
    gi = q["gate_i"]
    # every b-hadron above the 1 um tolerance carries the same offset in the generator (HepMC) record
    assert gi["n_exceptions"] == 0 or gi["exceptions_present_in_generator_record"]
    assert gi["n_exact_zero"] + gi["n_exceptions"] == gi["n_b_with_s_ancestor"]


@pytest.mark.skipif(not (RES / "analysis/analysis.json").exists(), reason="analysis not run")
def test_stop3_result_consistent_with_its_rule():
    a = json.loads((RES / "analysis/analysis.json").read_text())
    s = a["stop3"]
    ret = s["populations"][s["primary_population"]]["retention"]
    assert s["k_star"] == operating_point([r["k"] for r in ret], [r["value"] for r in ret])
    assert [r["k"] for r in s["k_table"]][:5] == [3.0, 3.5, 4.0, 4.5, 5.0]          # ruling 2 sensitivity table
    if s["k_star"] is not None:
        row = next(r for r in s["k_table"] if r["k"] == s["k_star"])
        assert s["verdict"] == verdict(*row["ci95"]) == row["verdict_if_operating_point"]
        assert row["ci95"][0] <= row["S0_over_S3b_inner4"] <= row["ci95"][1]


@pytest.mark.skipif(not (RES / "production_hosts.json").exists(), reason="production not merged")
def test_production_complete_and_cross_host_provenance():
    """All 600 windows present; the 351 computed on the Mac mini (arm64) are the files it hashed, and the x86_64 vs
    arm64 check on sig_000/sig_001 left only last-ulp float differences too small to move anything across a bin edge."""
    import hashlib
    ev = ROOT / "data/phase1/events"
    names = sorted(f.stem for f in ev.glob("*.npz"))
    assert names == sorted([f"sig_{i:03d}" for i in range(500)] + [f"tt_{j:03d}" for j in range(100)])
    p = json.loads((RES / "production_hosts.json").read_text())
    mac = p["mac_window_sha256"]
    assert len(mac) == 351 and p["hosts"]["windows_x86_64"]["n"] + p["hosts"]["macmini_m4_arm64"]["n"] == 600
    for n, h in mac.items():
        assert hashlib.sha256((ev / f"{n}.npz").read_bytes()).hexdigest() == h, n
    cc = p["cross_host_check"]
    assert cc["integer_and_tof_arrays_identical"]
    assert max(cc["float_arrays_with_ulp_differences_max_abs"].values()) < 1e-10
    m = p["bin_edge_margin_mac_windows"]
    assert m["ok"] and min(m["min_distance_to_edge"].values()) > 1e3 * m["margin_mm_or_gev"]
