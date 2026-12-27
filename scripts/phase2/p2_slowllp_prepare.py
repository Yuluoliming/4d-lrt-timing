"""Phase 2 Step 2: the slow-LLP control sample -> compact stores, overlay manifest and QC.

Sample: data/phase2/slow_llp_hp_pu0_n100/block_0..1 (scripts/phase2/wsl/p2_slowllp_generate.sh: higgs_portal
H -> ss -> bbbb, m_s = 60 GeV, c tau = 500 mm, pu0, seeds 20361218 + 1000 k, DDG4-fixed image).
1. compact stores as the Phase 1 signal (offset4d.signal.convert_block, scripts/phase1/p1_compact.py helpers):
   data/phase2/slow_llp_hp_pu0_n100/compact/block_K/{hits, particles}
2. overlay manifest of 100 mu = 200 windows with the frozen rule (scripts/phase1/p1_manifest.py: N ~ Poisson(200),
   K ~ Binomial(N, 0.7323) pileup_only rows without replacement), independent seed 20361218, from a pool that excludes
   every pileup row of the Phase 2 test windows (main manifest events 400..499 and event 0, the out-of-time
   neighbour of window 499): data/phase2/slow_llp_overlay_manifest.npz
3. QC: s decay radius and speed, b hadrons starting at the s decay vertex (the DDG4 fix), arrival delay
   t - |x|/c of the daughters' hits against the per-hit gate [-1, +2] ns, compared with the main signal (block 0).
Output: outputs/phase2/slow_llp/slow_llp_qc.json
Usage: python -I scripts/phase2/p2_slowllp_prepare.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/phase1"))
from offset4d import env  # noqa: E402,F401
from offset4d.constants import C_MM_PER_NS, F_NONEMPTY  # noqa: E402
from offset4d.overlay import PileupPool  # noqa: E402
from offset4d.signal import convert_block  # noqa: E402
from offset4d.window import write_store  # noqa: E402
from p1_compact import PCOLS, summary, write_particles  # noqa: E402

D2 = ROOT / "data/phase2/slow_llp_hp_pu0_n100"
OUT = ROOT / "outputs/phase2/slow_llp"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20361218
QC = {}

# ---- 1. compact stores
for k in range(2):
    bd = D2 / f"block_{k}"; dst = D2 / f"compact/block_{k}"
    assert (bd / "SHA256SUMS").exists()
    if (dst / "particles" / "from36.npy").exists():
        continue
    evs = convert_block(bd)
    rows = [h for _, h, _ in evs]
    write_store(dst / "hits", rows, [e for e, _, _ in evs])
    pc = PCOLS[:9] + ["parent_id", "primary", "edm_index", "gen_status", "from36"]
    write_particles(dst / "particles", [p for _, _, p in evs], [e for e, _, _ in evs], pc)
    np.save(dst / "n36.npy", np.array([p["n36"] for _, _, p in evs]))
    QC[f"compact_block_{k}"] = summary(f"slow-LLP block {k}", rows)

# ---- 2. overlay manifest
main = dict(np.load(ROOT / "data/phase1/overlay_manifest.npz"))
excl_ev = list(range(400, 500)) + [0]
excl = set()
for e in excl_ev:
    a, b = main["off"][e], main["off"][e + 1]
    excl.update(zip(main["shard"][a:b].tolist(), main["row"][a:b].tolist()))
keys = []
for s in range(11):
    n = len(np.load(ROOT / f"data/phase1/pileup_only/compact/shard_{s:02d}/event_id.npy"))
    keys.append(np.stack([np.full(n, s), np.arange(n)], 1))
keys = np.concatenate(keys)
pool_keys = np.array([kk for kk in keys.tolist() if tuple(kk) not in excl], np.int64)
pool = PileupPool(pool_keys, SEED)
N, K, rows = [], [], []
for g in range(100):
    n, kk = pool.draw_event(200.0)
    N.append(n); K.append(len(kk)); rows.append(kk)
rows_all = np.concatenate(rows)
assert len(rows_all) == len(np.unique(rows_all, axis=0))
assert not any(tuple(r) in excl for r in rows_all.tolist())
mf = ROOT / "data/phase2/slow_llp_overlay_manifest.npz"
np.savez(mf, off=np.concatenate([[0], np.cumsum(K)]), shard=rows_all[:, 0], row=rows_all[:, 1], N=np.array(N), K=np.array(K))
QC["manifest"] = {"file": str(mf.relative_to(ROOT)), "sha256": hashlib.sha256(mf.read_bytes()).hexdigest(),
                  "pool_rows": int(len(pool_keys)), "excluded_rows_test_windows": len(excl), "rows_used": int(len(rows_all)),
                  "N_mean": float(np.mean(N)), "K_over_N": float(np.sum(K) / np.sum(N)), "f_nonempty": F_NONEMPTY,
                  "overlap_with_test_windows": 0}

# ---- 3. QC: s decays, b hadrons at the s vertex, arrival delays of the daughters' hits
from offset4d.p2run import SignalSample  # noqa: E402
from offset4d.p1event import daughters  # noqa: E402


def hepmc_s(path):
    """Per event: list of (beta, decay vertex [mm]) of the PDG 36 particles of the HepMC record."""
    out, V, S, vin = [], {}, [], {}

    def flush():
        if V or S:
            out.append([(bt, V[vin[q]] if q in vin else None) for q, bt in S])
    with open(path) as f:
        for line in f:
            if line.startswith("E "):
                flush(); V, S, vin = {}, [], {}
                continue
            sp = line.split()
            if line.startswith("V "):
                pos = np.array([float(x) for x in line.split("@")[1].split()][:3]) if "@" in line else np.zeros(3)
                V[int(sp[1])] = pos
                m = re.search(r"\[([^\]]*)\]", line)
                for q in ([int(t) for t in m.group(1).split(",")] if m else []):
                    vin[q] = int(sp[1])
            elif line.startswith("P ") and abs(int(sp[3])) == 36:
                px, py, pz, e = (float(t) for t in sp[4:8])
                S.append((int(sp[1]), float(np.sqrt(px * px + py * py + pz * pz) / e)))
    flush()
    return out


def qc(sample, blocks_dir, n_ev):
    rs, betas, rdec, dly, nd, bres = [], [], [], [], 0, []
    hs = []
    for k in range(n_ev // 50):
        hs += hepmc_s(Path(blocks_dir) / f"block_{k}/events_signal.hepmc3")
    for g in range(n_ev):
        p, _ = sample.particles(g)
        h = sample.row(g)
        sv = [v for _, v in hs[g] if v is not None]
        betas += [bt for bt, _ in hs[g]]; rdec += [float(np.hypot(v[0], v[1])) for v in sv]
        apdg = np.abs(p["pdg_id"]).astype(np.int64)
        bh = p["from36"].astype(bool) & (((apdg // 100) % 10 == 5) | ((apdg // 1000) % 10 == 5)) & (apdg > 100) & (apdg < 1000000)
        _, first = np.unique(np.round(np.c_[p["vx"][bh], p["vy"][bh], p["vz"][bh]], 4), axis=0, return_index=True)
        bres += np.hypot(p["vx"][bh][first], p["vy"][bh][first]).tolist()     # distinct b-hadron production vertices
        sel, kin = daughters(p)
        rs += kin["r_prod"][sel].tolist()
        ok = sel & (kin["pt"] > 1.0) & (kin["r_prod"] <= 260.0)
        on = np.isin(h["pid"].astype(np.int64), kin["pid"][ok])
        r3 = np.sqrt(h["tx"].astype(np.float64) ** 2 + h["ty"] ** 2 + h["tz"] ** 2)
        dly += (h["t"][on].astype(np.float64) - r3[on] / C_MM_PER_NS).tolist(); nd += int(ok.sum())
    dly = np.array(dly); bres = np.array(bres)
    return {"events": n_ev, "s_per_event": float(len(betas) / n_ev), "s_beta_p16_50_84": np.percentile(betas, [16, 50, 84]).round(3).tolist(),
            "s_decay_r_mm_p16_50_84": np.percentile(rdec, [16, 50, 84]).round(1).tolist(),
            "s_decay_frac_r_lt_260mm": float(np.mean(np.array(rdec) < 260)),
            "daughter_r_prod_mm_p16_50_84": np.percentile(rs, [16, 50, 84]).round(1).tolist(),
            "daughters_pt_gt1_rprod_le260": nd,
            "hit_delay_ns_p16_50_84_95": np.percentile(dly, [16, 50, 84, 95]).round(3).tolist(),
            "hit_frac_delay_gt_2ns": float(np.mean(dly > 2.0)), "hit_frac_delay_gt_2p15ns": float(np.mean(dly > 2.15)),
            "hit_frac_delay_gt_5ns": float(np.mean(dly > 5.0)),
            "geant4_b_hadron_vertices": int(len(bres)),
            "geant4_b_hadron_vertex_r_mm_p16_50_84": np.percentile(bres, [16, 50, 84]).round(1).tolist(),
            "note_b_vertices": "Geant4-truth b-hadron production radii (distinct vertices) must follow the HepMC s decay radii "
                               "(DDG4 fix); compare with s_decay_r_mm_p16_50_84"}


slow = SignalSample(D2 / "compact", 2, 0x5260)
main_s = SignalSample(ROOT / "data/phase1/signal_hp_pu0_n500/compact", 10, 0x5160)
QC["slow_llp"] = qc(slow, D2, 100)
QC["main_signal_block0"] = qc(main_s, ROOT / "data/phase1/signal_hp_pu0_n500", 50)
(OUT / "slow_llp_qc.json").write_text(json.dumps(QC, indent=1))
print(json.dumps(QC, indent=1))
