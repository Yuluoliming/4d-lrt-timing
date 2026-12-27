"""Full-detector layer table (barrel + endcaps) and the layer-triple map built from truth.

Layers are the (detector, layer_id) units of the released tracker_hits table: 4 pixel / 4 short-strip / 2 long-strip
barrel layers and 7 + 6 + 6 disks per endcap side (48 layers; geometry in outputs/phase1/calibration/layer_geometry.json).
Names: barrel P1-P4, S1-S4, L1-L2 (as in Phase 0); endcap disks P/S/L + N (z < 0) or P (z > 0) + index counted from
the interaction point outwards in |z|, e.g. PN1 = the pixel disk nearest to the IP on the z < 0 side.

The map of layer triples (A, B, C) is not chosen by hand: it is the set of consecutive layer triples that true
particles actually cross (first hit per layer, layers ordered by the time of that hit), counted on a calibration
sample that is never the signal sample.  A triple enters the map with at least MAP_MIN_COUNT true triplets; the
fraction of true consecutive triples left out is reported as the map's coverage loss.  An edge is a hit pair on a
layer pair (B, C); it is supported if any inner layer A of a mapped (A, B, C) completes a triplet.  The "primary" A
of (B, C) is its most frequent inner layer; primary-only support reproduces the Phase 0 consecutive-triple definition
(P3-P4-S1 ... S4-L1-L2), on which STOP #3 is defined.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .constants import BARREL_LAYERS

# (detector, layer_id) per endcap disk, ordered from the IP outwards in |z| (released ODD numbering:
# z < 0 disks count down towards the IP, z > 0 disks count up away from it)
_EC = {
    "PN": (0, [16, 14, 12, 10, 8, 6, 4]), "PP": (2, [2, 4, 6, 8, 10, 12, 14]),
    "SN": (3, [12, 10, 8, 6, 4, 2]), "SP": (5, [2, 4, 6, 8, 10, 12]),
    "LN": (6, [12, 10, 8, 6, 4, 2]), "LP": (8, [2, 4, 6, 8, 10, 12]),
}
LAYER_NAMES: list[str] = list(BARREL_LAYERS)
LAYER_KEYS: list[tuple[int, int]] = list(BARREL_LAYERS.values())
for _p, (_d, _ls) in _EC.items():
    for _i, _l in enumerate(_ls):
        LAYER_NAMES.append(f"{_p}{_i + 1}")
        LAYER_KEYS.append((_d, _l))
N_LAYERS = len(LAYER_NAMES)                       # 48
LID = np.full((9, 32), -1, dtype=np.int64)        # (detector, layer_id) -> dense layer index
for _k, (_d, _l) in enumerate(LAYER_KEYS):
    LID[_d, _l] = _k
LAYER_DET = np.array([d for d, _ in LAYER_KEYS], dtype=np.int64)
LAYER_IS_BARREL = np.isin(LAYER_DET, (1, 4, 7))
NAME_TO_LID = {n: k for k, n in enumerate(LAYER_NAMES)}

MAP_MIN_COUNT = 100     # true triplets a layer triple needs to enter the map (>= 1 entry beyond the 99th percentile)
MAP_MIN_KERNEL_EFF = 0.5  # S0 kernel efficiency on its own calibration triplets below this: not seedable in 3D
MAP_PT_MIN = 1.0        # GeV
MAP_D0_MAX = 300.0      # mm, truth |d0|


def layer_index(det, layer_id) -> np.ndarray:
    """Dense layer index (0..47) of each hit; -1 for an unknown (detector, layer_id)."""
    return LID[np.asarray(det, dtype=np.int64), np.asarray(layer_id, dtype=np.int64)]


def first_hits_by_layer(pid, lid, t, sel):
    """For the selected hits: per particle, its first hit (smallest t) on each layer.

    Returns (particle, layer, hit index, time) arrays sorted by particle then time (= layer sequence per particle)."""
    idx = np.where(sel & (lid >= 0))[0]
    o = idx[np.lexsort((t[idx], lid[idx], pid[idx]))]
    key_p, key_l = pid[o], lid[o]
    first = np.ones(len(o), bool)
    first[1:] = (key_p[1:] != key_p[:-1]) | (key_l[1:] != key_l[:-1])
    o = o[first]
    o = o[np.lexsort((t[o], pid[o]))]
    return pid[o], lid[o], o, t[o]


def consecutive_triples(p_seq, l_seq, h_seq):
    """Consecutive layer triples along each particle's time-ordered first-hit sequence.

    Returns int array (n, 7): layers (A, B, C), hits (a, b, c), position k of A in the sequence."""
    if len(p_seq) < 3:
        return np.zeros((0, 7), np.int64)
    same = (p_seq[:-2] == p_seq[1:-1]) & (p_seq[1:-1] == p_seq[2:])
    k = np.where(same)[0]
    return np.stack([l_seq[k], l_seq[k + 1], l_seq[k + 2], h_seq[k], h_seq[k + 1], h_seq[k + 2], k], 1).astype(np.int64)


def build_map(triple_counts: Counter, min_count: int = MAP_MIN_COUNT):
    """Layer-triple map from true-triplet counts.

    Returns dict: triples [(A,B,C)], counts, pairs {(B,C): [A...] most frequent first}, primary {(B,C): A},
    coverage (fraction of true consecutive triples whose layer triple is in the map)."""
    tot = sum(triple_counts.values())
    keep = sorted([t for t, n in triple_counts.items() if n >= min_count], key=lambda t: -triple_counts[t])
    pairs: dict = {}
    for a, b, c in keep:
        pairs.setdefault((b, c), []).append(a)
    for bc in pairs:
        pairs[bc].sort(key=lambda a: -triple_counts[(a, *bc)])
    return {"triples": keep, "counts": {t: int(triple_counts[t]) for t in keep},
            "pairs": pairs, "primary": {bc: v[0] for bc, v in pairs.items()},
            "coverage": (sum(triple_counts[t] for t in keep) / tot) if tot else float("nan"), "n_true": int(tot)}


def region_of_pair(b: int, c: int) -> str:
    """barrel / endcap / transition by the detector codes of the edge's two layers (prereg binning.regions)."""
    nb = int(LAYER_IS_BARREL[b]) + int(LAYER_IS_BARREL[c])
    return "barrel" if nb == 2 else ("endcap" if nb == 0 else "transition")


INNER4_PAIRS = [(NAME_TO_LID[b], NAME_TO_LID[c]) for b, c in (("P4", "S1"), ("S1", "S2"), ("S2", "S3"), ("S3", "S4"))]
OUTER_LONG_PAIRS = [(NAME_TO_LID[b], NAME_TO_LID[c]) for b, c in (("S4", "L1"), ("L1", "L2"))]
INNER4_TRIPLES = [tuple(NAME_TO_LID[n] for n in t) for t in (("P3", "P4", "S1"), ("P4", "S1", "S2"),
                                                              ("S1", "S2", "S3"), ("S2", "S3", "S4"))]
