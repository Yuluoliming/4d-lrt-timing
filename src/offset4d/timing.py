"""Layered timing-technology scenarios S0-S6 and the per-hit time model.

ColliderML Release 1 stores Geant4 truth times; detector resolution is modelled here: Gaussian core per hit class,
optional non-Gaussian tails, per-module clock offsets, dead modules and a hardware arrival window (S6).
A class with resolution None has no time measurement: pair tests involving such a hit are not applied.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import C_MM_PER_NS
from .strips import hit_class


@dataclass(frozen=True)
class Scenario:
    name: str
    sigma_ns: tuple            # (pixel, short strip, long strip); None = no timing on that class
    true_along: bool = False   # long strips at their true along-strip position (S5 '2D-pixelated limit')
    tail_frac: float = 0.0     # S6: fraction of hits with a wide component
    tail_sigma_ns: float = 0.0
    clock_jitter_ns: float = 0.0   # S6: Gaussian offset common to all hits of a module (surface_id)
    dead_frac: float = 0.0         # S6: fraction of modules switched off
    arrival_window_ns: tuple | None = None  # S6: (lo, hi) on t - |x|/c; hits outside are lost
    beta_min: float | None = 0.8   # pair window -k sigma <= Delta <= k sigma + (1/beta_min - 1) d/c  (round 2 regime P);
                                   # None = symmetric beta = 1 window (ACTS acts#6101 style), the S6 "sym" variant
    pair_k: float = 3.0            # k of the pair test
    note: str = ""

    @property
    def timed(self) -> bool:
        return any(s is not None for s in self.sigma_ns)


SCENARIOS = {
    "S0": Scenario("S0", (None, None, None), note="3D baseline: 25 ns + OOT, no hit time (Run 4 HL-LHC silicon)"),
    "S1": Scenario("S1", (None, None, None), note="outer timing layer only (MTD/HGTD-like 30 ps): no inner pattern-"
                                                   "recognition effect by construction; analytic reference row, not computed"),
    "S2_30": Scenario("S2_30", (0.030, None, None), note="4D pixel only, 30 ps"),
    "S2_50": Scenario("S2_50", (0.050, None, None), note="4D pixel only, 50 ps"),
    "S3a": Scenario("S3a", (0.050, 0.5, 1.0), note="hybrid: pixel 50 ps, short strips 0.5 ns, long strips 1 ns"),
    "S3b": Scenario("S3b", (0.050, 1.0, 1.0), note="hybrid: pixel 50 ps, strips 1 ns (STOP #3 numerator)"),
    "S3a_p30": Scenario("S3a_p30", (0.030, 0.5, 1.0), note="S3a with 30 ps pixels"),
    "S3b_p30": Scenario("S3b_p30", (0.030, 1.0, 1.0), note="S3b with 30 ps pixels"),
    "S4": Scenario("S4", (0.100, 0.100, 0.100), note="uniform 100 ps silicon"),
    "S5": Scenario("S5", (0.030, 0.030, 0.030), true_along=True, note="30 ps everywhere, true along-strip position"),
    "S5_center": Scenario("S5_center", (0.030, 0.030, 0.030), note="S5 with strip centres: isolates the 1D floor"),
}


def s6_variants() -> dict:
    """Robustness stress tests on S3b and S5 (pre-registered grid)."""
    out = {}
    for base in ("S3b", "S5"):
        b = SCENARIOS[base]
        for ts in (0.2, 0.5):
            out[f"S6_{base}_tail{int(ts*1000)}"] = Scenario(f"S6_{base}_tail{int(ts*1000)}", b.sigma_ns, b.true_along,
                                                            tail_frac=0.05, tail_sigma_ns=ts)
        for j in (0.020, 0.050):
            out[f"S6_{base}_jit{int(j*1000)}"] = Scenario(f"S6_{base}_jit{int(j*1000)}", b.sigma_ns, b.true_along,
                                                          clock_jitter_ns=j)
        for d in (0.01, 0.05):
            out[f"S6_{base}_dead{int(d*100)}"] = Scenario(f"S6_{base}_dead{int(d*100)}", b.sigma_ns, b.true_along, dead_frac=d)
        for w in (1.0, 2.0, 5.0):
            out[f"S6_{base}_win{int(w)}"] = Scenario(f"S6_{base}_win{int(w)}", b.sigma_ns, b.true_along,
                                                     arrival_window_ns=(-1.0, w))
        out[f"S6_{base}_sym"] = Scenario(f"S6_{base}_sym", b.sigma_ns, b.true_along, beta_min=None)
    return out


def hit_sigma(sc: Scenario, det) -> np.ndarray:
    """Per-hit time resolution [ns]; NaN where the class has no timing."""
    cls = hit_class(det)
    s = np.array([np.nan if v is None else v for v in sc.sigma_ns], dtype=np.float64)
    return s[cls]


def measured_time(sc: Scenario, t_true, det, surface=None, x=None, y=None, z=None, rng=None):
    """Smeared hit time, per-hit sigma and a keep-mask (dead modules, arrival window).

    t_true : time in the readout window [ns] (after out-of-time folding)
    """
    rng = np.random.default_rng(0) if rng is None else rng
    t_true = np.asarray(t_true, dtype=np.float64)
    sig = hit_sigma(sc, det)
    n = len(t_true)
    core = rng.normal(0.0, 1.0, n) * np.nan_to_num(sig)
    if sc.tail_frac > 0:
        tail = rng.random(n) < sc.tail_frac
        core = np.where(tail, rng.normal(0.0, sc.tail_sigma_ns, n), core)
    t = t_true + core
    keep = np.ones(n, bool)
    if (sc.clock_jitter_ns > 0 or sc.dead_frac > 0) and surface is not None:
        su, inv = np.unique(np.asarray(surface), return_inverse=True)
        if sc.clock_jitter_ns > 0:
            t = t + rng.normal(0.0, sc.clock_jitter_ns, len(su))[inv]
        if sc.dead_frac > 0:
            keep &= ~(rng.random(len(su)) < sc.dead_frac)[inv]
    if sc.arrival_window_ns is not None and x is not None:
        tof = np.sqrt(np.asarray(x) ** 2 + np.asarray(y) ** 2 + np.asarray(z) ** 2) / C_MM_PER_NS
        res = t_true - tof
        lo, hi = sc.arrival_window_ns
        keep &= (res >= lo) & (res <= hi)
    t = np.where(np.isnan(sig), np.nan, t)
    return t, sig, keep


# ------------------------------------------------------------------------------------------------ Phase 1 time model
# Common random numbers: every scenario of one event uses the same per-hit standard normals (core and tail) and tail
# selector, so S2_30 vs S2_50, S3b vs its k-scan and S3b vs its S6 variants differ only by the scenario parameters.
# Module effects are static (calibration offsets / hardware failures, the same in every event): a module's clock offset
# and dead flag come from a hash of its key (volume, layer, surface) -- in Phase 0 surface_id alone was used, which is
# not unique across layers.
_M64 = (1 << 64) - 1


def _splitmix64(x: np.ndarray) -> np.ndarray:
    z = (np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def module_uniform(module_key, salt: int) -> np.ndarray:
    """Static uniform [0, 1) per module key and salt."""
    with np.errstate(over="ignore"):
        h = _splitmix64(np.asarray(module_key, dtype=np.int64).astype(np.uint64) ^ np.uint64(salt & _M64))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def module_normal(module_key, salt: int) -> np.ndarray:
    u1 = np.maximum(module_uniform(module_key, salt), 1e-300)
    u2 = module_uniform(module_key, salt ^ 0x5bd1e995)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def crn_draws(n: int, event_key: int, seed: int = 20261218) -> dict:
    """Per-hit random numbers shared by all scenarios of one event."""
    rng = np.random.default_rng([int(seed), int(event_key), 0xBE7C])
    return {"core": rng.normal(0.0, 1.0, n), "tail_u": rng.random(n), "tail": rng.normal(0.0, 1.0, n)}


def measured_time_crn(sc: Scenario, t_true, det, module_key, x, y, z, draws: dict):
    """measured_time with common random numbers and static module effects.  Returns (t, sigma, keep)."""
    t_true = np.asarray(t_true, dtype=np.float64)
    sig = hit_sigma(sc, det)
    core = draws["core"] * np.nan_to_num(sig)
    if sc.tail_frac > 0:
        core = np.where(draws["tail_u"] < sc.tail_frac, draws["tail"] * sc.tail_sigma_ns, core)
    t = t_true + core
    keep = np.ones(len(t_true), bool)
    if sc.clock_jitter_ns > 0:
        t = t + sc.clock_jitter_ns * module_normal(module_key, 0x10C4)
    if sc.dead_frac > 0:
        keep &= module_uniform(module_key, 0xDEAD) >= sc.dead_frac
    if sc.arrival_window_ns is not None:
        tof = np.sqrt(np.asarray(x, np.float64) ** 2 + np.asarray(y, np.float64) ** 2 + np.asarray(z, np.float64) ** 2) / C_MM_PER_NS
        res = t_true - tof
        lo, hi = sc.arrival_window_ns
        keep &= (res >= lo) & (res <= hi)
    t = np.where(np.isnan(sig), np.nan, t)
    return t, sig, keep
