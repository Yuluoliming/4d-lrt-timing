"""STOP #3 (configs/prereg_v3_1.json::stop3): operating point, event-level bootstrap and verdict.

quantity        : triplet-supported edges summed over the four inner strip-inclusive edges P4->S1, S1->S2, S2->S3,
                  S3->S4 (primary inner layer = the Phase 0 consecutive triples), LRT acceptance
operating point : S3b pair-test k raised from 3.0 in steps of 0.5 until >= 95% of the true displaced H -> ss seeds
                  (|d0_truth| in [30, 300] mm, pT > 1 GeV) found by S0 survive
statistic       : S0 / S3b(k*) over the event sample, 1000-resample event-level bootstrap, percentile 95% CI
verdict         : CI upper < 3 -> SHORT_NOTE;  CI straddles 3 -> SCALE_TO_1000;  CI lower >= 3 -> PROCEED
"""
from __future__ import annotations

import numpy as np

K_GRID = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
RETENTION_MIN = 0.95
THRESHOLD = 3.0
N_BOOT = 1000
BOOT_SEED = 20261218


def operating_point(ks, retention, rmin: float = RETENTION_MIN):
    """First k (ascending) whose retention reaches rmin; None if no k on the grid does."""
    for k, r in sorted(zip(ks, retention)):
        if r >= rmin:
            return k
    return None


def bootstrap_ratio(num_ev, den_ev, n_boot: int = N_BOOT, seed: int = BOOT_SEED, extra=None):
    """Ratio of sums over events and its percentile bootstrap (same resampled events for numerator and denominator).

    extra: optional list of (num_ev, den_ev) pairs evaluated on the same resamples (returns their arrays too)."""
    num_ev = np.asarray(num_ev, np.float64); den_ev = np.asarray(den_ev, np.float64)
    n = len(num_ev)
    rng = np.random.default_rng([seed, 0xB007])
    idx = rng.integers(0, n, size=(n_boot, n))
    rb = num_ev[idx].sum(1) / np.maximum(den_ev[idx].sum(1), 1e-300)
    out = {"value": float(num_ev.sum() / max(den_ev.sum(), 1e-300)), "ci95": [float(np.percentile(rb, 2.5)),
                                                                             float(np.percentile(rb, 97.5))],
           "boot_sd": float(rb.std(ddof=1))}
    if extra is not None:
        out["extra"] = [np.asarray(a, np.float64)[idx].sum(1) / np.maximum(np.asarray(b, np.float64)[idx].sum(1), 1e-300)
                        for a, b in extra]
    return out


def verdict(ci_lo: float, ci_hi: float, threshold: float = THRESHOLD) -> str:
    if ci_hi < threshold:
        return "SHORT_NOTE"
    if ci_lo >= threshold:
        return "PROCEED"
    return "SCALE_TO_1000"
