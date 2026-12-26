"""Control scenarios asked for by the round-4 audit (reviews/round4_fable/review.md, sections 1.4 and 3), used by the
Phase 1 addendum and by the Phase 2 scenario matrix.  New module: no Phase 1 file is changed.

A control is a Phase 1 time model (offset4d.timing.Scenario: per-class resolution, tails, module offsets, dead modules,
hardware arrival window, beta_min, k) plus what the reconstruction does with the measured times:

  pair       sigma triple (pixel, short strip, long strip) the pointing-free pair test uses; "meas" = the measurement
             sigma (Phase 1 behaviour); None = no pair test at all (every sigma NaN: _pair_ok passes)
  gate       (lo, hi) [ns]: per-hit time gate, keep a timed hit only if t_meas - |x|/c is in
             [lo - n_gate sigma_meas, hi + n_gate sigma_meas]; hits without a time measurement are kept
  recal_ns   known per-module offset width added in quadrature to the test sigma ("sigma recalibrated")
  tail_flag  hits drawn from the tail component carry their own (tail) sigma into the test (per-hit quality flag)
  tail_rel   tail width relative to the core: tail sigma = tail_rel * core sigma of the hit's class

The measured times use the Phase 1 common random numbers (offset4d.timing.crn_draws) and static module hashes, so a
control equal to a Phase 1 scenario reproduces its kernel counts bit for bit (checked in the addendum run).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .constants import C_MM_PER_NS
from .scenarios_p1 import PIPELINES
from .strips import hit_class
from .timing import SCENARIOS, Scenario, module_normal, module_uniform, s6_variants

_S6 = s6_variants()
S3B_SIGMA = SCENARIOS["S3b"].sigma_ns


def base_scenario(name: str) -> Scenario:
    if name in SCENARIOS:
        return SCENARIOS[name]
    return _S6[name]


@dataclass(frozen=True)
class Control:
    name: str
    model: Scenario                 # time model (measurement)
    pair: object = "meas"           # "meas" | None | sigma triple
    gate: tuple | None = None
    n_gate: float = 3.0
    recal_ns: float = 0.0
    tail_flag: bool = False
    tail_rel: float = 0.0
    note: str = ""

    @property
    def k(self) -> float:
        return self.model.pair_k

    @property
    def slack(self) -> float:
        return 0.0 if self.model.beta_min is None else 1.0 / self.model.beta_min - 1.0


def _sig3(triple, det):
    s = np.array([np.nan if v is None else v for v in triple], np.float64)
    return s[hit_class(det)]


def measure(ctl: Control, t_true, det, module_key, x, y, z, draws):
    """(t_meas, test sigma, keep) of every hit under a control.  Same arithmetic as timing.measured_time_crn for the
    measurement; the reconstruction side (pair sigma, gate, recalibration, tail flag) is applied on top."""
    sc = ctl.model
    t_true = np.asarray(t_true, np.float64)
    sig_m = _sig3(sc.sigma_ns, det)
    core = draws["core"] * np.nan_to_num(sig_m)
    is_tail = np.zeros(len(t_true), bool)
    tail_sig = np.zeros(len(t_true))
    if ctl.tail_rel > 0:
        is_tail = draws["tail_u"] < sc.tail_frac
        tail_sig = ctl.tail_rel * np.nan_to_num(sig_m)
        core = np.where(is_tail, draws["tail"] * tail_sig, core)
    elif sc.tail_frac > 0:
        is_tail = draws["tail_u"] < sc.tail_frac
        tail_sig = np.full(len(t_true), sc.tail_sigma_ns)
        core = np.where(is_tail, draws["tail"] * sc.tail_sigma_ns, core)
    t = t_true + core
    keep = np.ones(len(t_true), bool)
    if sc.clock_jitter_ns > 0:
        t = t + sc.clock_jitter_ns * module_normal(module_key, 0x10C4)
    if sc.dead_frac > 0:
        keep &= module_uniform(module_key, 0xDEAD) >= sc.dead_frac
    tof = np.sqrt(np.asarray(x, np.float64) ** 2 + np.asarray(y, np.float64) ** 2 + np.asarray(z, np.float64) ** 2) / C_MM_PER_NS
    if sc.arrival_window_ns is not None:
        lo, hi = sc.arrival_window_ns
        res = t_true - tof
        keep &= (res >= lo) & (res <= hi)
    t = np.where(np.isnan(sig_m), np.nan, t)
    if ctl.gate is not None:
        lo, hi = ctl.gate
        r = t - tof
        timed = ~np.isnan(sig_m)
        w = ctl.n_gate * np.nan_to_num(sig_m)
        keep &= ~timed | ((r >= lo - w) & (r <= hi + w))
    # sigma of the pair test
    if ctl.pair is None:
        sg = np.full(len(t_true), np.nan)
    elif isinstance(ctl.pair, str):
        sg = sig_m.copy()
    else:
        sg = _sig3(ctl.pair, det)
    if ctl.tail_flag:
        sg = np.where(is_tail & ~np.isnan(sg), tail_sig, sg)
    if ctl.recal_ns > 0:
        sg = np.sqrt(sg * sg + ctl.recal_ns ** 2)          # NaN stays NaN
    return t, sg, keep


class ControlLayout:
    """Bit layout of offset4d.scenarios_p1.Layout for a list of controls: bit 2 sp + a, sp = (control, pipeline)."""

    def __init__(self, controls):
        self.controls = list(controls)
        self.names = [c.name for c in self.controls]
        self.NS = len(self.controls)
        self.sp = [(s, p) for s in range(self.NS) for p in range(len(PIPELINES))]
        self.NSP = len(self.sp)
        self.W = (2 * self.NSP + 63) // 64
        self.SCM = np.zeros((self.NS, self.W), np.uint64)
        for i, (s, p) in enumerate(self.sp):
            for a in (0, 1):
                b = 2 * i + a
                self.SCM[s, b // 64] |= np.uint64(1) << np.uint64(b % 64)
        self.k = np.array([c.k for c in self.controls], np.float64)
        self.slack = np.array([c.slack for c in self.controls], np.float64)

    def bit(self, name: str, pipeline: str, acc: str) -> int:
        s = self.names.index(name)
        return 2 * self.sp.index((s, PIPELINES.index(pipeline))) + (1 if acc == "LRT" else 0)

    def keep_words(self, keep_by_scen, residual_keep):
        n = len(residual_keep)
        K = np.zeros((n, self.W), np.uint64)
        for i, (s, p) in enumerate(self.sp):
            m = keep_by_scen[s] & (residual_keep if PIPELINES[p] == "residual" else True)
            for a in (0, 1):
                b = 2 * i + a
                K[m, b // 64] |= np.uint64(1) << np.uint64(b % 64)
        return K


def C(name, model, **kw) -> Control:
    m = base_scenario(model) if isinstance(model, str) else model
    return Control(name, m, **kw)


GATE = (-1.0, 2.0)
S0_DEAD = {d: replace(SCENARIOS["S0"], name=f"S0_dead{int(d * 100)}", dead_frac=d) for d in (0.01, 0.05)}
S0_HW2 = replace(SCENARIOS["S0"], name="S0_hw2", arrival_window_ns=GATE)
S3B_T5X = replace(SCENARIOS["S3b"], name="S3b_t5x", tail_frac=0.05)
S5_T5X = replace(SCENARIOS["S5"], name="S5_t5x", tail_frac=0.05)
S0_TA = replace(SCENARIOS["S0"], name="S0_true_along", true_along=True)

# group A: measured positions (X_A)
CONTROLS_A = [
    C("S0", "S0"), C("S2_50", "S2_50"), C("S3b", "S3b"), C("S5_center", "S5_center"),     # Phase 1 references
    C("S0_gate", "S3b", pair=None, gate=GATE, note="per-hit gate [-1-3s, +2+3s] ns at S3b resolution, no pair test"),
    C("P50_gate", "S3b", pair=(0.050, None, None), gate=GATE, note="pixel 50 ps pair test + per-hit gate"),
    C("S3b_gate", "S3b", gate=GATE, note="S3b pair test + per-hit gate"),
    C("S0_hw2", S0_HW2, note="ideal hardware window [-1, +2] ns on the true time, no time measurement"),
    C("S0_dead1", S0_DEAD[0.01]), C("S0_dead5", S0_DEAD[0.05]),
    C("S3b_t5x", S3B_T5X, tail_rel=5.0, note="5% of hits at 5x the core width, sigma not flagged"),
    C("S3b_t5x_flag", S3B_T5X, tail_rel=5.0, tail_flag=True, note="same, tail hits carry their own sigma"),
]
# group B: long strips at the true along-strip position (X_B)
CONTROLS_B = [
    C("S5", "S5"), C("S5_jit50", "S6_S5_jit50"), C("S5_tail500", "S6_S5_tail500"),          # Phase 1 references
    C("S5_jit50_recal", "S6_S5_jit50", recal_ns=0.050, note="known 50 ps module offsets: test sigma sqrt(30^2+50^2) = 58.3 ps"),
    C("S5_tail500_flag", "S6_S5_tail500", tail_flag=True, note="tail hits carry their own 500 ps sigma"),
    C("S5_t5x", S5_T5X, tail_rel=5.0), C("S5_t5x_flag", S5_T5X, tail_rel=5.0, tail_flag=True),
    C("S0_true_along", S0_TA, note="no timing, long strips at the true along-strip position (S5's geometry)"),
]
LAYOUT_CA = ControlLayout(CONTROLS_A)
LAYOUT_CB = ControlLayout(CONTROLS_B)
# controls whose counts must equal a Phase 1 production scenario bit for bit: control -> (group, Phase 1 name)
REFERENCE = {"S0": ("A", "S0"), "S2_50": ("A", "S2_50"), "S3b": ("A", "S3b"), "S5_center": ("A", "S5_center"),
             "S5": ("B", "S5"), "S5_jit50": ("B", "S6_S5_jit50"), "S5_tail500": ("B", "S6_S5_tail500")}
