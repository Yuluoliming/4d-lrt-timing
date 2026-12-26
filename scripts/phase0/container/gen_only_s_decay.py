"""Generator-only reference for STOP #2 (ii): decay length of PDG 36 in the higgs_portal configuration.

Same Pythia8 settings and the same ACTS Pythia8Generator + HepMC3Writer path as scripts/simulation/pythia_gen.py of
ColliderML-Production pipeline-v0.3.3 (configs_development/docker_test/higgs_portal/pythia_config.yaml:
36:m0 = 55, 36:tau0 = 100 mm), no beam spot, no Geant4.  Runs inside the sw:pr-8 image.
The HepMC3 file is read back with pyhepmc and deleted; only a JSON summary is kept.
Usage: python gen_only_s_decay.py <n_events> <seed> <out.json>
"""
import json, math, os, sys
from pathlib import Path
import numpy as np
import acts, acts.examples
from acts.examples import Sequencer
from acts.examples.hepmc3 import HepMC3Writer
from acts.examples.pythia8 import Pythia8Generator
import pyhepmc

N = int(sys.argv[1]); SEED = int(sys.argv[2]); OUT = Path(sys.argv[3])
SET = ["Print:quiet = off", "Higgs:useBSM = on", "35:m0 = 125.0", "35:mWidth = 0.00407", "35:doForceWidth = on",
       "35:onMode = off", "35:onIfMatch = 36 36", "36:oneChannel = 1 1.0 101 5 -5", "36:m0 = 55.0", "36:mMin = 54.5",
       "36:mMax = 55.5", "36:mWidth = 1.97327e-15", "36:tau0 = 100.0", "36:mayDecay = on",
       "ParticleDecays:limitTau0 = off", "ParticleDecays:tau0Max = 100000.0", "HiggsBSM:gg2H2=on"]
hep = OUT.with_suffix(".hepmc3")
s = Sequencer(numThreads=8, events=N)
s.config.logLevel = acts.logging.WARNING
gen = acts.examples.EventGenerator.Generator(
    multiplicity=acts.examples.FixedMultiplicityGenerator(n=1),
    vertex=acts.examples.GaussianVertexGenerator(mean=acts.Vector4(0, 0, 0, 0), stddev=acts.Vector4(0, 0, 0, 0)),
    particles=Pythia8Generator(level=acts.logging.WARNING, settings=SET))
s.addReader(acts.examples.EventGenerator(level=acts.logging.WARNING, generators=[gen],
                                         randomNumbers=acts.examples.RandomNumbers(seed=SEED), outputEvent="pythia8-event"))
s.addWriter(HepMC3Writer(acts.logging.WARNING, inputEvent="pythia8-event", outputPath=hep))
s.run()
L, Lxy, bg, ctau, st = [], [], [], [], []
nev = 0
with pyhepmc.open(str(hep)) as f:
    for evt in f:
        nev += 1
        for p in evt.particles:
            if abs(p.pid) != 36 or p.production_vertex is None or p.end_vertex is None:
                continue
            a, b = p.production_vertex.position, p.end_vertex.position
            l = math.sqrt((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2)
            m = p.momentum; pa = math.sqrt(m.px ** 2 + m.py ** 2 + m.pz ** 2); mass = p.generated_mass
            L.append(l); Lxy.append(math.hypot(b.x - a.x, b.y - a.y)); bg.append(pa / mass); ctau.append(l / (pa / mass)); st.append(p.status)
os.remove(hep)
q = lambda v: {f"p{k}": float(np.percentile(v, k)) for k in (5, 10, 25, 50, 75, 90, 95, 99)}
L, Lxy, bg, ctau = map(np.array, (L, Lxy, bg, ctau))
E = [0, 10, 30, 50, 76, 100, 150, 200, 300, 500, 1000, 3000, 1e9]
res = {"events": nev, "n_s": int(len(L)), "status_counts": {str(k): int(v) for k, v in zip(*np.unique(st, return_counts=True))},
       "settings": SET, "seed": SEED, "beams_eCM": "ACTS Pythia8Generator default",
       "L_mean": float(L.mean()), "L_mean_err": float(L.std(ddof=1) / math.sqrt(len(L))), "L_q": q(L),
       "Lxy_mean": float(Lxy.mean()), "Lxy_mean_err": float(Lxy.std(ddof=1) / math.sqrt(len(Lxy))), "Lxy_q": q(Lxy),
       "Lxy_gt100_frac": float((Lxy > 100).mean()), "frac_Lxy_30_300": float(((Lxy > 30) & (Lxy < 300)).mean()),
       "frac_Lxy_lt_260": float((Lxy < 260).mean()),
       "betagamma_mean": float(bg.mean()), "betagamma_q": q(bg), "ctau_mean": float(ctau.mean()),
       "ctau_mean_err": float(ctau.std(ddof=1) / math.sqrt(len(ctau))),
       "hist_edges_mm": E, "L_hist": np.histogram(L, E)[0].tolist(), "Lxy_hist": np.histogram(Lxy, E)[0].tolist()}
np.savez_compressed(OUT.with_suffix(".npz"), L=L, Lxy=Lxy, betagamma=bg)   # raw sample for KS tests
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "settings"}, indent=1))
