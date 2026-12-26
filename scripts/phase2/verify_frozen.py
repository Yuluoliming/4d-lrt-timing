import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
pre = root / "configs/prereg_phase2_v1.json"
want = (root / "configs/prereg_phase2_v1.json.sha256").read_text().split()[0]
d = json.loads(pre.read_text(encoding="utf-8"))
bad = [] if sha(pre) == want else ["prereg"]
for sect in ("frozen_code_sha256", "frozen_input_sha256"):
    for f, h in d[sect].items():
        if sha(root / f) != h:
            bad.append(f)
n = 0
for line in (root / "data/phase2/slow_llp_hp_pu0_n100/compact_SHA256SUMS.txt").read_text().splitlines():
    h, f = line.split("  ", 1); n += 1
    if sha(root / f) != h:
        bad.append(f)
print("prereg", sha(pre)[:12], "code", len(d["frozen_code_sha256"]), "inputs", len(d["frozen_input_sha256"]), "slow files", n, "BAD", bad)
