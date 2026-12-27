"""W1.2 steps 2-3 (and the STOP #2 gates after the fix): where do the b-hadrons of higgs_portal start?

Reads one local ColliderML run directory (runs/0 of `colliderml simulate`) and checks three stages of the chain:
  A  events_signal.hepmc3 / merged_events.hepmc3 (Pythia8 output, before / after the beam-spot merge):
     PDG 36 production and decay vertices, decay length L = |x_decay - x_prod|; b-hadron production points against
     the decay vertex of their PDG 36 ancestor.
  B  edm4hep.root (DDG4 / Geant4 output): the same b-hadrons; their MCParticle vertex against the primary vertex
     and against the endpoint of their PDG 36 ancestor.
  C  particles + tracker_simhits parquet (ColliderML tables): production radius of b-hadrons, and the first barrel
     layer hit by hard-scatter primary charged particles (pT > 1 GeV, |eta| < 1), as in round 2
     (reviews/round2_fable/scripts/r2g_higgs_portal.py, part 2; layer rank P1..P4, SS1, other).
Writes <out>.json with every number and prints a log.

Usage: python -I w12_ddg4_check.py <run dir with runs/0> <out prefix>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pyhepmc
import uproot


def is_bhadron(pdg):
    a = np.abs(np.asarray(pdg, dtype=np.int64))
    return (((a // 100) % 10 == 5) | ((a // 1000) % 10 == 5)) & (a > 100) & (a < 1000000)


def q(v, ps=(0, 10, 25, 50, 75, 90, 100)):
    v = np.asarray(v, dtype=np.float64)
    return {f"p{p}": float(np.percentile(v, p)) for p in ps} if len(v) else {}


# ------------------------------------------------------------------------------------------------ A: HepMC3
def hepmc_part(path):
    res = {"file": Path(path).name, "events": 0, "s": [], "b": []}
    with pyhepmc.open(str(path)) as f:
        for evt in f:
            res["events"] += 1
            lu = evt.length_unit.name if hasattr(evt.length_unit, "name") else str(evt.length_unit)
            # primary vertex = production vertex of the hardest-process particles = end vertex of the beam particles
            beams = [p for p in evt.particles if p.status == 4]
            pv = beams[0].end_vertex.position if beams and beams[0].end_vertex else None
            pvx = np.array([pv.x, pv.y, pv.z, pv.t]) if pv is not None else np.zeros(4)
            s_dec = {}
            for p in evt.particles:
                if abs(p.pid) != 36:
                    continue
                pr = p.production_vertex.position if p.production_vertex else None
                en = p.end_vertex.position if p.end_vertex else None
                if pr is None or en is None:
                    continue
                a = np.array([pr.x, pr.y, pr.z, pr.t]); b = np.array([en.x, en.y, en.z, en.t])
                mom = p.momentum; pmag = np.sqrt(mom.px ** 2 + mom.py ** 2 + mom.pz ** 2)
                m = p.generated_mass if p.generated_mass > 0 else np.sqrt(max(mom.e ** 2 - pmag ** 2, 0))
                L = float(np.linalg.norm(b[:3] - a[:3]))
                res["s"].append({"evt": evt.event_number, "status": p.status, "n_children": len(p.children),
                                 "child_pdg": sorted(abs(c.pid) for c in p.children),
                                 "prod_minus_pv_mm": float(np.linalg.norm(a[:3] - pvx[:3])),
                                 "L": L, "Lxy": float(np.hypot(*(b[:2] - a[:2]))),
                                 "ctau_mm": L / (pmag / m) if pmag > 0 else np.nan, "unit": lu})
                s_dec[p.id] = b
            for p in evt.particles:
                if not is_bhadron(p.pid) or p.production_vertex is None:
                    continue
                # ancestor PDG 36 (walk up the record)
                stack, seen, anc = list(p.parents), set(), None
                while stack and anc is None:
                    u = stack.pop()
                    if u.id in seen:
                        continue
                    seen.add(u.id)
                    if abs(u.pid) == 36:
                        anc = u
                    else:
                        stack.extend(u.parents)
                pr = p.production_vertex.position
                x = np.array([pr.x, pr.y, pr.z, pr.t])
                weak = not any(is_bhadron(c.pid) for c in p.children)
                rec = {"evt": evt.event_number, "pdg": p.pid, "status": p.status, "weak": bool(weak),
                       "r_from_pv": float(np.linalg.norm(x[:3] - pvx[:3])), "rxy_from_pv": float(np.hypot(*(x[:2] - pvx[:2]))),
                       "has_s_ancestor": anc is not None}
                if anc is not None and anc.id in s_dec:
                    rec["resid_to_s_decay_mm"] = float(np.linalg.norm(x[:3] - s_dec[anc.id][:3]))
                res["b"].append(rec)
    s = res["s"]; b = [x for x in res["b"] if x["weak"]]
    summ = {"file": res["file"], "events": res["events"], "n_s": len(s),
            "s_status_counts": {str(k): int(v) for k, v in zip(*np.unique([x["status"] for x in s], return_counts=True))} if s else {},
            "s_decay_channels": {str(k): int(v) for k, v in zip(*np.unique([str(x["child_pdg"]) for x in s], return_counts=True))} if s else {},
            "s_prod_minus_pv_mm_max": max((x["prod_minus_pv_mm"] for x in s), default=np.nan),
            "s_L_mean_mm": float(np.mean([x["L"] for x in s])) if s else np.nan,
            "s_L_q": q([x["L"] for x in s]), "s_Lxy_q": q([x["Lxy"] for x in s]),
            "s_Lxy_gt100_frac": float(np.mean([x["Lxy"] > 100 for x in s])) if s else np.nan,
            "s_ctau_mean_mm": float(np.nanmean([x["ctau_mm"] for x in s])) if s else np.nan,
            "n_b_weak": len(b), "b_weak_with_s_ancestor": int(sum(x["has_s_ancestor"] for x in b)),
            "b_weak_r_from_pv_q": q([x["r_from_pv"] for x in b]),
            "b_weak_frac_r_gt_1mm": float(np.mean([x["r_from_pv"] > 1.0 for x in b])) if b else np.nan,
            "b_weak_resid_to_s_decay_q": q([x["resid_to_s_decay_mm"] for x in b if "resid_to_s_decay_mm" in x])}
    return summ, res


# ------------------------------------------------------------------------------------------------ B: EDM4hep
def edm4hep_part(path):
    f = uproot.open(str(path))
    t = f["events"]
    br = ["PDG", "generatorStatus", "simulatorStatus", "time", "vertex.x", "vertex.y", "vertex.z", "endpoint.x",
          "endpoint.y", "endpoint.z", "momentum.x", "momentum.y", "momentum.z", "mass", "parents_begin", "parents_end"]
    A = t.arrays([f"MCParticles/MCParticles.{b}" for b in br] + ["_MCParticles_parents/_MCParticles_parents.index"], library="np")
    g = lambda b: A[f"MCParticles/MCParticles.{b}"]
    par = A["_MCParticles_parents/_MCParticles_parents.index"]
    out = {"file": Path(path).name, "events": int(len(g("PDG"))), "b": [], "s": [], "pv": []}
    for e in range(len(g("PDG"))):
        pdg = g("PDG")[e].astype(np.int64); gs = g("generatorStatus")[e]
        vx, vy, vz = g("vertex.x")[e], g("vertex.y")[e], g("vertex.z")[e]
        ex, ey, ez = g("endpoint.x")[e], g("endpoint.y")[e], g("endpoint.z")[e]
        tt = g("time")[e]; pb, pe = g("parents_begin")[e], g("parents_end")[e]; pi = par[e]
        parents = lambda k: pi[pb[k]:pe[k]]
        # primary vertex: production point of the generator particles without parents that carry status 4 (beams)
        beams = np.where(gs == 4)[0]
        hard = np.where((gs == 1) | (gs == 2))[0]
        # PV = most common production point of generator-level (status 1/2) particles whose parents are beams or
        # documentation entries: use the median of the earliest-time generator particles
        t_gen = tt[hard] if len(hard) else tt
        k0 = hard[np.argmin(t_gen)] if len(hard) else 0
        pv = np.array([vx[k0], vy[k0], vz[k0], tt[k0]])
        out["pv"].append(pv.tolist())
        s_idx = np.where(np.abs(pdg) == 36)[0]
        for k in s_idx:
            out["s"].append({"evt": e, "genStatus": int(gs[k]), "vertex_minus_pv": float(np.linalg.norm([vx[k] - pv[0], vy[k] - pv[1], vz[k] - pv[2]])),
                             "L": float(np.linalg.norm([ex[k] - vx[k], ey[k] - vy[k], ez[k] - vz[k]])),
                             "Lxy": float(np.hypot(ex[k] - vx[k], ey[k] - vy[k]))})
        isb = is_bhadron(pdg) & (gs == 2)
        for k in np.where(isb)[0]:
            # walk to the PDG 36 ancestor
            stack, seen, anc = list(parents(k)), set(), None
            while stack and anc is None:
                u = int(stack.pop())
                if u in seen:
                    continue
                seen.add(u)
                if abs(pdg[u]) == 36:
                    anc = u
                else:
                    stack.extend(parents(u).tolist())
            weak = True
            rec = {"evt": e, "pdg": int(pdg[k]), "simStatus": int(g("simulatorStatus")[e][k]),
                   "r_from_pv": float(np.linalg.norm([vx[k] - pv[0], vy[k] - pv[1], vz[k] - pv[2]])),
                   "rxy_from_pv": float(np.hypot(vx[k] - pv[0], vy[k] - pv[1])), "dt_from_pv": float(tt[k] - pv[3]),
                   "has_s_ancestor": anc is not None}
            if anc is not None:
                rec["resid_to_s_endpoint"] = float(np.linalg.norm([vx[k] - ex[anc], vy[k] - ey[anc], vz[k] - ez[anc]]))
                rec["s_L"] = float(np.linalg.norm([ex[anc] - vx[anc], ey[anc] - vy[anc], ez[anc] - vz[anc]]))
            out["b"].append(rec)
    b = out["b"]; s = out["s"]
    summ = {"file": out["file"], "events": out["events"], "n_s": len(s), "n_b_genstatus2": len(b),
            "b_with_s_ancestor": int(sum(x["has_s_ancestor"] for x in b)),
            "b_r_from_pv_q": q([x["r_from_pv"] for x in b]), "b_r_from_pv_max": max((x["r_from_pv"] for x in b), default=np.nan),
            "b_dt_from_pv_absmax_ns": max((abs(x["dt_from_pv"]) for x in b), default=np.nan),
            "b_frac_r_gt_1mm": float(np.mean([x["r_from_pv"] > 1.0 for x in b])) if b else np.nan,
            "b_resid_to_s_endpoint_q": q([x["resid_to_s_endpoint"] for x in b if "resid_to_s_endpoint" in x]),
            "b_resid_to_s_endpoint_median": float(np.median([x["resid_to_s_endpoint"] for x in b if "resid_to_s_endpoint" in x])) if b else np.nan,
            "b_resid_to_s_endpoint_max": max((x["resid_to_s_endpoint"] for x in b if "resid_to_s_endpoint" in x), default=np.nan),
            "s_in_edm4hep_L_q": q([x["L"] for x in s]), "s_L_mean": float(np.mean([x["L"] for x in s])) if s else np.nan,
            "s_Lxy_q": q([x["Lxy"] for x in s]), "s_Lxy_gt100_frac": float(np.mean([x["Lxy"] > 100 for x in s])) if s else np.nan,
            "b_from_pv_L_mean": float(np.mean([x["r_from_pv"] for x in b])) if b else np.nan}
    return summ, out


# ------------------------------------------------------------------------------------------------ C: parquet
VOL2DET = np.full(256, 9, np.int64)
for _v, _d in {16: 0, 17: 1, 18: 2, 23: 3, 24: 4, 25: 5, 28: 6, 29: 7, 30: 8}.items():
    VOL2DET[_v] = _d
def parquet_part(run0):
    P = pq.read_table(next((run0 / "particles").glob("*.parquet")))
    S = pq.read_table(next((run0 / "tracker_simhits").glob("*.parquet")), columns=["event_id", "particle_id", "detector", "volume_id", "layer_id"])
    col = lambda T, n, i: T.column(n)[i].values.to_numpy(zero_copy_only=False)
    evs = S.column("event_id").to_pylist(); evp = P.column("event_id").to_pylist()
    n = 0; first = np.zeros(6); bR = []; n_ev = 0
    for ih, ev in enumerate(evs):
        if ev not in evp:
            continue
        i = evp.index(ev); n_ev += 1
        pid = col(P, "particle_id", i); q_ = col(P, "charge", i); prim = col(P, "primary", i); pdg = col(P, "pdg_id", i).astype(np.int64)
        px, py, pz = (col(P, k, i).astype(np.float64) for k in ("px", "py", "pz"))
        vx, vy, vz, t = (col(P, k, i).astype(np.float64) for k in ("vx", "vy", "vz", "time"))
        vp = col(P, "vertex_primary", i).astype(np.int64)
        pt = np.hypot(px, py); eta = np.arcsinh(pz / np.maximum(pt, 1e-9))
        hp = col(S, "particle_id", ih); vol = col(S, "volume_id", ih); lay = col(S, "layer_id", ih)
        det = VOL2DET[vol]                     # pipeline-v0.3.3 tables: pixel detector 6/7/8, strips 255
        so = np.argsort(pid); k = np.searchsorted(pid[so], hp); k[k >= len(pid)] = 0; ip = so[k]; ok = pid[ip] == hp
        rank = np.full(len(hp), 5); pb = det == 1; rank[pb] = (lay[pb] // 2 - 1); rank[(det == 4) & (lay == 2)] = 4
        rmin = np.full(len(pid), 9); np.minimum.at(rmin, ip[ok], rank[ok])
        hs = int(np.argmax(np.bincount(vp, weights=pt * pt)))
        sel = prim & (vp == hs) & (np.abs(q_) > 0.5) & (pt > 1.0) & (np.abs(eta) < 1.0) & (rmin < 9)
        n += int(sel.sum()); first += np.bincount(np.minimum(rmin[sel], 5), minlength=6)
        isb = is_bhadron(pdg) & (vp == hs)
        if isb.any():
            k0 = np.argmin(np.where(prim & (vp == hs), t, 1e9))
            bR += np.sqrt((vx[isb] - vx[k0]) ** 2 + (vy[isb] - vy[k0]) ** 2 + (vz[isb] - vz[k0]) ** 2).tolist()
    fr = (first / max(n, 1)).tolist()
    return {"events": n_ev, "n_hs_primary_charged": n,
            "first_hit_frac": dict(zip(["P1", "P2", "P3", "P4", "SS1", "other"], fr)),
            "first_hit_counts": dict(zip(["P1", "P2", "P3", "P4", "SS1", "other"], first.astype(int).tolist())),
            "n_b_hadrons_parquet": len(bR), "b_parquet_dist_from_pv_max": float(np.max(bR)) if bR else np.nan,
            "b_parquet_dist_from_pv_q": q(bR)}


# ------------------------------------------------------------------------------------------------ D: EDM4hep first hit
BARREL_COLLS = ("PixelBarrelReadout", "ShortStripBarrelReadout", "LongStripBarrelReadout")
ALL_COLLS = BARREL_COLLS + ("PixelEndcapReadout", "ShortStripEndcapReadout", "LongStripEndcapReadout")
LAYERS = ["P1", "P2", "P3", "P4", "SS1", "other"]


def first_hit_edm4hep(path):
    """First barrel layer of generator final-state (generatorStatus 1) charged particles, pT > 1 GeV, |eta| < 1,
    with at least one tracker SimHit.  In a pile-up-0 event every generator particle is from the hard scatter.

    This is the Release-1 meaning of `primary` (particles of the generator record, b-hadron decay products
    included); the local pipeline-v0.3.3 tables flag only Geant4 root particles as `primary`, so the parquet cannot
    reproduce round 2's selection.  Layer from the SimHit radius: P1 < 50, P2 < 90, P3 < 140, P4 < 220 mm (pixel
    barrel); SS1 = short-strip barrel hits below 310 mm; anything else 'other'."""
    t = uproot.open(str(path))["events"]
    mc = t.arrays([f"MCParticles/MCParticles.{b}" for b in ("PDG", "generatorStatus", "charge", "momentum.x", "momentum.y",
                                                           "momentum.z", "vertex.x", "vertex.y", "vertex.z")], library="np")
    g = lambda b: mc[f"MCParticles/MCParticles.{b}"]
    hits = {c: t.arrays([f"{c}/{c}.position.x", f"{c}/{c}.position.y", f"_{c}_particle/_{c}_particle.index"], library="np")
            for c in ALL_COLLS}
    first = np.zeros(6, np.int64); n = 0; rprod = []; per_event = []
    for e in range(len(g("PDG"))):
        npart = len(g("PDG")[e])
        rmin = np.full(npart, 9)
        hashit = np.zeros(npart, bool)
        for c in ALL_COLLS:
            x = hits[c][f"{c}/{c}.position.x"][e]; y = hits[c][f"{c}/{c}.position.y"][e]
            ip = hits[c][f"_{c}_particle/_{c}_particle.index"][e].astype(np.int64)
            ok = (ip >= 0) & (ip < npart)
            hashit[ip[ok]] = True
            r = np.hypot(x, y)
            if c == "PixelBarrelReadout":
                rank = np.digitize(r, [50.0, 90.0, 140.0, 220.0])
            elif c == "ShortStripBarrelReadout":
                rank = np.where(r < 310.0, 4, 5)
            else:
                rank = np.full(len(r), 5)
            np.minimum.at(rmin, ip[ok], rank[ok])
        px, py, pz = g("momentum.x")[e], g("momentum.y")[e], g("momentum.z")[e]
        pt = np.hypot(px, py); eta = np.arcsinh(pz / np.maximum(pt, 1e-9))
        sel = (g("generatorStatus")[e] == 1) & (np.abs(g("charge")[e]) > 0.5) & (pt > 1.0) & (np.abs(eta) < 1.0) & hashit
        n += int(sel.sum()); c6 = np.bincount(np.minimum(rmin[sel], 5), minlength=6); first += c6
        per_event.append(c6.tolist())
        rprod += np.hypot(g("vertex.x")[e][sel], g("vertex.y")[e][sel]).tolist()
    return {"definition": "generatorStatus==1, |q|>0, pT>1 GeV, |eta|<1, >=1 tracker SimHit; first barrel layer by SimHit radius",
            "n": n, "first_hit_frac": dict(zip(LAYERS, (first / max(n, 1)).tolist())),
            "first_hit_counts": dict(zip(LAYERS, first.tolist())), "per_event_counts": per_event,
            "r_prod_q": q(rprod)}


def main():
    run = Path(sys.argv[1]); out = Path(sys.argv[2])
    run0 = run / "runs" / "0"
    R = {"run_dir": str(run)}
    for nm in ("events_signal.hepmc3", "merged_events.hepmc3"):
        if (run0 / nm).exists():
            s, _ = hepmc_part(run0 / nm)
            R["A_" + nm] = s
    if (run0 / "edm4hep.root").exists():
        s, full = edm4hep_part(run0 / "edm4hep.root")
        R["B_edm4hep"] = s
        R["B_edm4hep_b_records"] = full["b"]
        R["D_edm4hep_first_hit"] = first_hit_edm4hep(run0 / "edm4hep.root")
    R["C_parquet"] = parquet_part(run0)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(R, indent=1, default=float))
    for k, v in R.items():
        if k.endswith("_records"):
            continue
        print("===", k)
        print(json.dumps(v, indent=1, default=float) if isinstance(v, dict) else v)


if __name__ == "__main__":
    main()
