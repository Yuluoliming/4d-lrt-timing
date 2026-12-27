"""W1.2 step 3 supplement: parent -> daughter vertex consistency inside one edm4hep.root.

For every b-hadron (genStatus 2) and every daughter of PDG 36: compare the particle's own production vertex with the
endpoint of its direct parent.  In a consistent record they are equal.  Prints a table and writes JSON.
Usage: python w12_parent_child.py <edm4hep.root> <out.json>
"""
import json, sys
import numpy as np, uproot

src, out = sys.argv[1], sys.argv[2]
t = uproot.open(src)["events"]
br = ["PDG", "generatorStatus", "vertex.x", "vertex.y", "vertex.z", "endpoint.x", "endpoint.y", "endpoint.z",
      "parents_begin", "parents_end", "time"]
A = t.arrays([f"MCParticles/MCParticles.{b}" for b in br] + ["_MCParticles_parents/_MCParticles_parents.index"], library="np")
g = lambda b: A[f"MCParticles/MCParticles.{b}"]
par = A["_MCParticles_parents/_MCParticles_parents.index"]
def is_b(pdg):
    a = abs(int(pdg)); return (a // 100) % 10 == 5 or (a // 1000) % 10 == 5
rows = []
for e in range(len(par)):
    pdg, gs = g("PDG")[e], g("generatorStatus")[e]
    V = np.stack([g("vertex.x")[e], g("vertex.y")[e], g("vertex.z")[e]], 1)
    E = np.stack([g("endpoint.x")[e], g("endpoint.y")[e], g("endpoint.z")[e]], 1)
    pb, pe, pi = g("parents_begin")[e], g("parents_end")[e], par[e]
    for k in range(len(pdg)):
        ps = pi[pb[k]:pe[k]]
        if len(ps) != 1:
            continue
        m = int(ps[0])
        if not ((gs[k] == 2 and is_b(pdg[k]) and (is_b(pdg[m]) or abs(pdg[m]) in (5, 36, 91, 92)))):
            continue
        rows.append({"evt": e, "pdg": int(pdg[k]), "parent_pdg": int(pdg[m]),
                     "r_vertex": float(np.linalg.norm(V[k])), "r_parent_endpoint": float(np.linalg.norm(E[m])),
                     "vertex_minus_parent_endpoint": float(np.linalg.norm(V[k] - E[m]))})
weak = {511, 521, 531, 541, 5122, 5132, 5232, 5332}
def summ(sel):
    d = np.array([r["vertex_minus_parent_endpoint"] for r in sel]); rv = np.array([r["r_vertex"] for r in sel])
    return {"n": len(sel), "n_vertex_at_origin_lt_1um": int((rv < 1e-3).sum()),
            "n_consistent_lt_1um": int((d < 1e-3).sum()),
            "mismatch_median_mm": float(np.median(d)) if len(d) else None, "mismatch_max_mm": float(d.max()) if len(d) else None}
res = {"file": src,
       "weak_b_from_bstar": summ([r for r in rows if abs(r["pdg"]) in weak and abs(r["parent_pdg"]) in (513, 523, 533, 543)]),
       "weak_b_from_string": summ([r for r in rows if abs(r["pdg"]) in weak and abs(r["parent_pdg"]) in (91, 92)]),
       "weak_b_from_other": summ([r for r in rows if abs(r["pdg"]) in weak and abs(r["parent_pdg"]) not in (513, 523, 533, 543, 91, 92)]),
       "bstar": summ([r for r in rows if abs(r["pdg"]) in (513, 523, 533, 543)]),
       "note": "parent endpoint of a Pythia string (91/92) is its decay point in the generator record",
       "rows": rows}
json.dump(res, open(out, "w"), indent=1)
for k in ("weak_b_from_bstar", "weak_b_from_string", "weak_b_from_other", "bstar"):
    print(k, res[k])
print("\nexamples (weak B whose parent B* decays away from the PV):")
for r in [r for r in rows if abs(r["pdg"]) in weak and abs(r["parent_pdg"]) in (513, 523, 533)][:8]:
    print(f"  evt {r['evt']}: {r['parent_pdg']:>6} endpoint r={r['r_parent_endpoint']:8.2f} mm -> {r['pdg']:>6} vertex r={r['r_vertex']:.4f} mm")
