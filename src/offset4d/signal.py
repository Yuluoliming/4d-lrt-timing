"""Locally generated higgs_portal pu0 blocks -> hits in the released ColliderML layout, with H -> ss truth labels.

The local pipeline (colliderml v0.3.3 tables) writes measurements with `time` = 0 and `detector` = 255 for strips;
the released tables carry the Geant4 time [ns] and detector codes 0-8 (Release-1 production joins measurements with
SimHits).  Here each measurement takes, from its first contributing SimHit (`simhit_ids`): the true position, the
Geant4 time (`true_time` is in ACTS units, mm/c -> ns) and the particle; the detector code comes from volume_id with
the released mapping (16,17,18 pixel; 23,24,25 short strips; 28,29,30 long strips; negative endcap, barrel, positive
endcap).  Validated on Block 0 against released higgs_portal_pu0 shard 0: 5,252 vs 5,330 hits per event with the same
per-detector profile, late (t >= 25 ns) fraction 12.74% vs 12.73% (outputs/phase1/logs/p1_compact_signal.log).

Truth: the local particle table lists every edm4hep MCParticle except the generator-only partons; rows are matched to
the edm4hep record on (PDG, momentum) (100% matched), whose parent links give the PDG 36 ancestry.  An H -> ss
daughter is a generator final-state particle (generatorStatus 1) with a PDG 36 ancestor (the scalar decays to b b-bar).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import uproot

from .constants import C_MM_PER_NS

V2D = np.full(256, -1, dtype=np.int64)
V2D[[16, 17, 18, 23, 24, 25, 28, 29, 30]] = np.arange(9)


def _flat(col, i):
    """Values of row i of a list<...> column (respects the slice; ListScalar.values would not for nested lists)."""
    return col[i].values


def _nested_first(col, i):
    """First element of each inner list of row i of a list<list<int>> column, and the flat values + offsets."""
    v = col[i].values
    off = v.offsets.to_numpy()
    flat = v.flatten().to_numpy(zero_copy_only=False).astype(np.int64)
    off = off - off[0]
    return flat[off[:-1]], flat, off


def _ancestry_36(pdg, pb, pe, pidx):
    """True for every edm4hep MCParticle with a PDG 36 ancestor (any depth)."""
    n = len(pdg)
    npar = (pe - pb).astype(np.int64)
    child = np.repeat(np.arange(n), npar)
    parent = np.asarray(pidx, dtype=np.int64)
    if len(parent) != len(child):
        parent = np.concatenate([pidx[pb[k]:pe[k]] for k in range(n)]).astype(np.int64)
    anc = np.zeros(n, bool)
    src = np.abs(pdg) == 36
    for _ in range(200):
        flag = src | anc
        hit = np.zeros(n, bool)
        np.logical_or.at(hit, child, flag[parent])
        new = anc | hit
        if np.array_equal(new, anc):
            break
        anc = new
    return anc


def edm4hep_truth(path):
    """Per event index: dict of keys (pdg, px, py, pz as float32) -> (generatorStatus, from_36, charge), plus counts."""
    t = uproot.open(str(path))["events"]
    br = ["PDG", "generatorStatus", "momentum.x", "momentum.y", "momentum.z", "charge", "parents_begin", "parents_end"]
    A = t.arrays([f"MCParticles/MCParticles.{b}" for b in br] + ["_MCParticles_parents/_MCParticles_parents.index"],
                 library="np")
    g = lambda b, e: A[f"MCParticles/MCParticles.{b}"][e]  # noqa: E731
    out = []
    for e in range(t.num_entries):
        pdg = g("PDG", e).astype(np.int64)
        anc = _ancestry_36(pdg, g("parents_begin", e), g("parents_end", e),
                           A["_MCParticles_parents/_MCParticles_parents.index"][e])
        key = np.stack([pdg.astype(np.float64)] + [g(c, e).astype(np.float32).astype(np.float64)
                                                   for c in ("momentum.x", "momentum.y", "momentum.z")], 1)
        out.append({"key": key, "gs": g("generatorStatus", e).astype(np.int64), "from36": anc,
                    "n36": int(np.sum(np.abs(pdg) == 36))})
    return out


def _match(pkey, ekey):
    """Row of ekey for each row of pkey (exact match on the 4 numbers), -1 if none."""
    d = {tuple(r): k for k, r in enumerate(ekey)}
    return np.array([d.get(tuple(r), -1) for r in pkey], dtype=np.int64)


def convert_block(block_dir):
    """All events of one block: list of (event_id, hits dict, particles dict), sorted by event_id."""
    block_dir = Path(block_dir)
    one = lambda sub: next((block_dir / sub).glob("*.parquet"))  # noqa: E731
    H = pq.read_table(one("tracker_hits"), columns=["event_id", "x", "y", "z", "volume_id", "layer_id", "surface_id",
                                                     "simhit_ids", "particle_ids"])
    S = pq.read_table(one("tracker_simhits"), columns=["event_id", "true_x", "true_y", "true_z", "true_time",
                                                       "particle_id"])
    P = pq.read_table(one("particles"))
    T = pq.read_table(one("tracks"), columns=["event_id", "hit_ids"])
    truth = edm4hep_truth(block_dir / "edm4hep.root")
    ev_h = H.column("event_id").to_numpy(); ev_s = S.column("event_id").to_numpy()
    ev_p = P.column("event_id").to_numpy(); ev_t = T.column("event_id").to_numpy()
    out = []
    for ev in np.sort(ev_h):
        i = int(np.where(ev_h == ev)[0][0]); js = int(np.where(ev_s == ev)[0][0]); jp = int(np.where(ev_p == ev)[0][0])
        first, _, _ = _nested_first(H.column("simhit_ids"), i)
        pfirst, _, _ = _nested_first(H.column("particle_ids"), i)
        f = lambda T_, c, r: _flat(T_.column(c), r).to_numpy(zero_copy_only=False)  # noqa: E731
        spid = f(S, "particle_id", js).astype(np.int64)
        if not np.array_equal(spid[first], pfirst):
            raise RuntimeError(f"{block_dir.name} event {ev}: simhit / particle link mismatch")
        vol = f(H, "volume_id", i).astype(np.int64)
        h = {"x": f(H, "x", i), "y": f(H, "y", i), "z": f(H, "z", i),
             "true_x": f(S, "true_x", js)[first], "true_y": f(S, "true_y", js)[first], "true_z": f(S, "true_z", js)[first],
             "time": f(S, "true_time", js)[first].astype(np.float64) / C_MM_PER_NS,
             "particle_id": pfirst, "detector": V2D[vol], "volume_id": vol,
             "layer_id": f(H, "layer_id", i).astype(np.int64), "surface_id": f(H, "surface_id", i).astype(np.int64)}
        used = np.zeros(len(vol), bool)
        jt = np.where(ev_t == ev)[0]
        if len(jt):
            hid = T.column("hit_ids")[int(jt[0])].values.flatten().to_numpy(zero_copy_only=False).astype(np.int64)
            used[hid] = True
        h["used"] = used
        p = {c: f(P, c, jp) for c in ("particle_id", "pdg_id", "charge", "vx", "vy", "vz", "px", "py", "pz", "parent_id",
                                      "primary")}
        tr = truth[int(ev)]
        pkey = np.stack([p["pdg_id"].astype(np.float64)] + [p[c].astype(np.float32).astype(np.float64)
                                                            for c in ("px", "py", "pz")], 1)
        m = _match(pkey, tr["key"])
        p["edm_index"] = m
        p["gen_status"] = np.where(m >= 0, tr["gs"][np.maximum(m, 0)], -1)
        p["from36"] = np.where(m >= 0, tr["from36"][np.maximum(m, 0)], False)
        p["n36"] = tr["n36"]
        out.append((int(ev), h, p))
    return out
