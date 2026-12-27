"""Phase 1 addendum, gate (i) at generator level for every event (round-4 audit 2.1: p1_signal_qc.py read the HepMC
record only for the one event with exceptions).

For each of the 500 signal events (data/phase1/signal_hp_pu0_n500/block_k/events_signal.hepmc3): every b-hadron
(status 2) with a PDG 36 ancestor, |its production vertex - end vertex of the PDG 36|, with the parser of
scripts/phase1/p1_signal_qc.py (hepmc_b_residuals) applied to one pass over the whole file.  Also reports, per event,
the HepMC id of the status-72 partons that share the offset (Pythia MiniStringFragmentation::ministring2one copies the
recoil partons with status 72 and boosts them with Particle::rotbst, which also moves their production vertex).
Output: outputs/phase1/addendum/gate_i_hepmc_all.json
Usage: python -I scripts/phase1/p1_gate_i_hepmc_all.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SIG = ROOT / "data/phase1/signal_hp_pu0_n500"
OUT = ROOT / "outputs/phase1/addendum"
OUT.mkdir(parents=True, exist_ok=True)
TOL = 1e-3   # mm, frozen gate (i) tolerance


def is_b(pdg):   # = scripts/phase0/w12_ddg4_check.py is_bhadron
    a = abs(int(pdg))
    return (((a // 100) % 10 == 5) or ((a // 1000) % 10 == 5)) and 100 < a < 1000000


def events(path):
    V, P, vin = {}, {}, {}
    with open(path) as f:
        for line in f:
            if line.startswith("E "):
                if P:
                    yield V, P, vin
                V, P, vin = {}, {}, {}
                continue
            sp = line.split()
            if line.startswith("V "):
                pos = [float(x) for x in line.split("@")[1].split()][:3] if "@" in line else [0.0, 0.0, 0.0]
                m = re.search(r"\[([^\]]*)\]", line)
                ins = [int(q) for q in m.group(1).split(",")] if m else []
                V[int(sp[1])] = (np.array(pos), ins)
                for q in ins:
                    vin[q] = int(sp[1])
            elif line.startswith("P "):
                P[int(sp[1])] = (int(sp[2]), int(sp[3]), int(sp[-1]))
    if P:
        yield V, P, vin


def residuals(V, P, vin):
    def parents(q):
        pv = P[q][0]
        return V[pv][1] if pv < 0 else [pv]

    def prod_pos(q):
        pv = P[q][0]
        if pv < 0:
            return V[pv][0]
        return V[vin[pv]][0] if pv in vin else np.zeros(3)

    out, n72 = [], 0
    for q, (pv, pdg, st) in P.items():
        if st == 72:
            n72 += 1
        if st != 2 or not is_b(pdg):
            continue
        stack, seen, anc = list(parents(q)), set(), None
        while stack:
            u = stack.pop()
            if u in seen or u not in P:
                continue
            seen.add(u)
            if abs(P[u][1]) == 36:
                anc = u
                break
            stack.extend(parents(u))
        if anc is None or anc not in vin:
            continue
        out.append((q, pdg, float(np.linalg.norm(prod_pos(q) - V[vin[anc]][0]))))
    return out, n72


res, per_event, exc = [], [], []
for k in range(10):
    for e, (V, P, vin) in enumerate(events(SIG / f"block_{k}/events_signal.hepmc3")):
        r, n72 = residuals(V, P, vin)
        g = 50 * k + e
        per_event.append({"block": k, "event_index": e, "n_b": len(r), "n_status72": n72,
                          "max_resid_mm": max((x[2] for x in r), default=0.0)})
        res += [x[2] for x in r]
        exc += [{"block": k, "event_index": e, "hepmc_id": x[0], "pdg": x[1], "resid_mm": x[2]} for x in r if x[2] >= TOL]
    print(f"block {k}: events {sum(1 for p in per_event if p['block'] == k)}", flush=True)
res = np.array(res)
out = {"n_events": len(per_event), "n_b_with_s_ancestor": int(len(res)), "n_exact_zero": int((res == 0).sum()),
       "n_ge_tolerance": int((res >= TOL).sum()), "max_mm": float(res.max()), "tolerance_mm": TOL,
       "exceptions": exc, "events_with_status72": int(sum(p["n_status72"] > 0 for p in per_event)),
       "per_event_max_nonzero": [p for p in per_event if p["max_resid_mm"] > 0]}
(OUT / "gate_i_hepmc_all.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "per_event_max_nonzero"}, indent=1))
