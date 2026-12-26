"""Detector and physics constants of the OpenDataDetector as stored in ColliderML Release 1.

Every number here is either a definition or was measured on the released samples; the source is given.
"""
from __future__ import annotations

import numpy as np

C_MM_PER_NS = 299.792458          # speed of light [mm/ns]
B_TESLA = 3.0                     # solenoid field: helix |d0| matches `perigee_d0` exactly at 3.0 T and not at
                                  # 2.0/2.6/3.8 T (reviews/round1_fable/logs/a14_d0_definition.log)
KPT = 0.299792458 * B_TESLA / 1000.0   # pT [GeV] = KPT * R [mm]
BX_NS = 25.0                      # bunch spacing = readout window [ns]
F_NONEMPTY = 0.7323               # pileup_only_pu0 shard 0: 7323 rows for event_id 3..9998 of 10,000 generated
                                  # collisions; collisions without any tracker hit have no row (ColliderML#25,
                                  # reviews/round2_fable/logs/r2c_overlay.log)

# `detector` codes of the tracker_hits table (reviews/round1_fable/logs/a3_disp.log)
PIX_EC_N, PIX_BARREL, PIX_EC_P = 0, 1, 2
SS_EC_N, SS_BARREL, SS_EC_P = 3, 4, 5
LS_EC_N, LS_BARREL, LS_EC_P = 6, 7, 8
PIXEL = (0, 1, 2)
SHORT_STRIP = (3, 4, 5)
LONG_STRIP = (6, 7, 8)
BARREL = (1, 4, 7)
ENDCAP = (0, 2, 3, 5, 6, 8)

# hit class: 0 pixel, 1 short strip, 2 long strip
DET_CLASS = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int8)
DET_IS_BARREL = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=bool)

# Barrel layers by (detector, layer_id): pixel L1-L4, short strips S1-S4, long strips L1-L2 (named LS1, LS2)
BARREL_LAYERS = {
    "P1": (1, 2), "P2": (1, 4), "P3": (1, 6), "P4": (1, 8),
    "S1": (4, 2), "S2": (4, 4), "S3": (4, 6), "S4": (4, 8),
    "L1": (7, 2), "L2": (7, 4),
}
# Consecutive barrel triples used for the requirement curves (round 2 table 1); the counted edge is mid -> outer.
BARREL_TRIPLES = [("P3", "P4", "S1"), ("P4", "S1", "S2"), ("S1", "S2", "S3"), ("S2", "S3", "S4"),
                  ("S3", "S4", "L1"), ("S4", "L1", "L2")]
INNER_TRIPLES = BARREL_TRIPLES[:4]   # edges P4->S1, S1->S2, S2->S3, S3->S4 (STOP #3 region)

# Single-hit position resolution in the global frame, rms of (measured - true) on 25 ttbar_pu200 events
# (reviews/round1_fable/logs/a3_disp.log).  Index = detector code.  "along" is z in the barrel and r in the endcaps.
SIGMA_RPHI = np.array([0.0901, 0.1038, 0.0792, 0.3361, 0.2692, 0.3072, 2.0688, 1.0418, 2.0557])
SIGMA_ALONG = np.array([0.127, 0.171, 0.117, 0.411, 0.337, 0.418, 45.0, 31.3, 45.0])
# Long strips are 1D measurements: the stored position is the strip centre, uniform within the strip length L,
# so sigma_along = L / sqrt(12): 31.3 mm along z (barrel, L ~ 108 mm) and 45.0 mm along r (endcaps, L ~ 156 mm).
L_OVER_SQRT12_LONG_BARREL = 31.3
L_OVER_SQRT12_LONG_ENDCAP = 45.0
