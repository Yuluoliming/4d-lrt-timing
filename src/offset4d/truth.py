"""Analytic truth-helix parameters in the uniform 3 T field.

`perigee_d0` of the particles table is NULL for 23% of charged pT > 1 GeV particles (and for 53.6% of those produced
at 116-300 mm), so it must never be used for binning (reviews/round1_fable/logs/a14_d0_definition.log).  Where it is
filled it agrees with the helix below to 0.0000 mm (median) for production radii < 300 mm.

Conventions (ACTS perigee about the z axis):
  R      = pT / (0.3 B)                         transverse radius of curvature [mm]
  C      = V + s R (py, -px) / pT               centre of the transverse circle, s = sign(q), V = production vertex
  d0     = s (R - |C|)                          signed; d0 = (p_hat x P)_z with P the point of closest approach
  phi0   = direction of p at P
  z0     = z at P, reached along the helix (shortest turning angle from V)
"""
from __future__ import annotations

import numpy as np

from .constants import B_TESLA

KAPPA = 0.299792458e-3  # GeV / (T mm)


def helix_params(vx, vy, vz, px, py, pz, q, b_tesla: float = B_TESLA) -> dict:
    vx, vy, vz, px, py, pz, q = (np.asarray(a, dtype=np.float64) for a in (vx, vy, vz, px, py, pz, q))
    pt = np.hypot(px, py)
    p = np.sqrt(pt * pt + pz * pz)
    ptz = np.maximum(pt, 1e-12)
    s = np.sign(q)
    charged = np.abs(q) > 0.5
    R = pt / (KAPPA * b_tesla)
    cx = vx + s * R * py / ptz
    cy = vy - s * R * px / ptz
    cn = np.hypot(cx, cy)
    d0 = np.where(charged, s * (R - cn), np.nan)
    # perigee point and the momentum direction there
    ux, uy = -cx / np.maximum(cn, 1e-12), -cy / np.maximum(cn, 1e-12)   # (P - C)/R
    phi0 = np.arctan2(-s * ux, s * uy)                                  # p_hat = s (u_y, -u_x)
    da = np.arctan2(-cy, -cx) - np.arctan2(vy - cy, vx - cx)
    da = (da + np.pi) % (2.0 * np.pi) - np.pi
    z0 = np.where(charged, vz - s * (pz / ptz) * R * da, np.nan)
    eta = np.arcsinh(pz / ptz)
    return {"pt": pt, "p": p, "eta": eta, "R": R, "cx": cx, "cy": cy, "d0": d0, "abs_d0": np.abs(d0),
            "z0": z0, "phi0": np.where(charged, phi0, np.arctan2(py, px)), "cot_theta": pz / ptz,
            "r_prod": np.hypot(vx, vy)}


def abs_d0(vx, vy, px, py, q, b_tesla: float = B_TESLA) -> np.ndarray:
    """|d0| of the truth helix (the binning variable of every OFFSET-4D result)."""
    z = np.zeros_like(np.asarray(vx, dtype=np.float64))
    return helix_params(vx, vy, z, px, py, z, q, b_tesla)["abs_d0"]


def helix_point(d0, z0, phi0, cot_theta, qopt, psi, b_tesla: float = B_TESLA):
    """Point on the helix after turning angle psi >= 0 from the perigee (vectorised).

    qopt = q / pT [1/GeV].  Returns x, y, z [mm].
    """
    s = np.sign(qopt)
    R = 1.0 / (np.abs(qopt) * KAPPA * b_tesla)
    px0, py0 = -d0 * np.sin(phi0), d0 * np.cos(phi0)
    cx, cy = px0 + s * R * np.sin(phi0), py0 - s * R * np.cos(phi0)
    a0 = np.arctan2(py0 - cy, px0 - cx)
    a = a0 - s * psi
    return cx + R * np.cos(a), cy + R * np.sin(a), z0 + R * psi * cot_theta
