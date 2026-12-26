"""Phase 1 scenario set and the bit layout of the multi-scenario kernel (offset4d.triplets.pair_kernel).

Group A (measured hit positions): S0, S2_30, S2_50, S3a, S3b, S3a_p30, S3b_p30, S4, S5_center, the STOP #3 k-scan of
S3b (k = 3.5 ... 6.0; k = 3.0 is S3b itself) and the ten S6 variants of S3b.
Group B (long strips at their true along-strip position, sigma_along = 0): S5 and the ten S6 variants of S5.
Each scenario runs in two pipelines: "full" (all hits of the window) and "residual" (hits on first-pass prompt tracks
removed).  Bit 2 sp + a: sp = scenario-pipeline index (scenario-major), a = 0 prompt, 1 LRT acceptance.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .timing import SCENARIOS, s6_variants

K_SCAN = (3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
PIPELINES = ("full", "residual")
_S6 = s6_variants()
CORE_A = ["S0", "S2_30", "S2_50", "S3a", "S3b", "S3a_p30", "S3b_p30", "S4", "S5_center"]
KSCAN_NAMES = [f"S3b_k{k:.1f}" for k in K_SCAN]
GROUP_A = CORE_A + KSCAN_NAMES + [n for n in _S6 if n.startswith("S6_S3b")]
GROUP_B = ["S5"] + [n for n in _S6 if n.startswith("S6_S5")]


def scenario(name: str):
    if name in SCENARIOS:
        return SCENARIOS[name]
    if name in _S6:
        return _S6[name]
    if name.startswith("S3b_k"):
        return replace(SCENARIOS["S3b"], name=name, pair_k=float(name[5:]), note="STOP #3 k-scan of S3b")
    raise KeyError(name)


class Layout:
    def __init__(self, names):
        self.names = list(names)
        self.sc = [scenario(n) for n in self.names]
        self.NS = len(self.names)
        self.sp = [(s, p) for s in range(self.NS) for p in range(len(PIPELINES))]
        self.NSP = len(self.sp)
        self.W = (2 * self.NSP + 63) // 64
        self.SCM = np.zeros((self.NS, self.W), np.uint64)
        for i, (s, p) in enumerate(self.sp):
            for a in (0, 1):
                b = 2 * i + a
                self.SCM[s, b // 64] |= np.uint64(1) << np.uint64(b % 64)
        self.k = np.array([sc.pair_k for sc in self.sc], np.float64)
        self.slack = np.array([0.0 if sc.beta_min is None else 1.0 / sc.beta_min - 1.0 for sc in self.sc], np.float64)

    def bit(self, name: str, pipeline: str, acc: str) -> int:
        s = self.names.index(name)
        return 2 * self.sp.index((s, PIPELINES.index(pipeline))) + (1 if acc == "LRT" else 0)

    def keep_words(self, keep_by_scen: list, residual_keep: np.ndarray) -> np.ndarray:
        """(n, W) uint64: both bits of sp set where the hit exists in that scenario-pipeline."""
        n = len(residual_keep)
        K = np.zeros((n, self.W), np.uint64)
        for i, (s, p) in enumerate(self.sp):
            m = keep_by_scen[s] & (residual_keep if PIPELINES[p] == "residual" else True)
            for a in (0, 1):
                b = 2 * i + a
                K[m, b // 64] |= np.uint64(1) << np.uint64(b % 64)
        return K


def unpack(words: np.ndarray, n_bits: int) -> np.ndarray:
    """(n, W) uint64 masks -> (n, n_bits) bool."""
    w = np.atleast_2d(words)
    by = w.view(np.uint8).reshape(len(w), -1)
    return np.unpackbits(by, axis=1, bitorder="little")[:, :n_bits].astype(bool)
