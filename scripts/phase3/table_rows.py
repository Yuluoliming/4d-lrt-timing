"""LaTeX rows of the paper tables, generated from the approved number sources (nothing typed by hand).

rows() returns {key: LaTeX rows}.  The manuscript was assembled once from a template with the placeholders %%ROWS:key%%;
check_paper.py compares the rows in paper/main.tex with the sources again, with its own parser.
Usage: python -I scripts/phase3/table_rows.py [key]      (prints the rows)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRT = ROOT / "outputs/phase2_r5_polish/paper_ready_tables.md"
ADD = ROOT / "outputs/phase1/phase1_addendum.md"
MET = ROOT / "outputs/phase2/phase2_metrics.json"

LAB = {"S0": "no timing", "S0_true_along": "no timing, 2D strips", "S0_gate": "time gate", "G100_gate": "100 ps gate",
       "S0_hw2": "ideal window", "S2_50": "pixels 50 ps", "P50_gate": "50 ps pairs + gate", "S3b": "50 ps + 1 ns",
       "S3b_gate": "50 ps + 1 ns + gate", "S3a": "50 ps + 0.5 ns", "S4": "100 ps everywhere", "S5_center": "30 ps, 1D strips",
       "S5": "30 ps, 2D strips", "G100_gate_up3ns": "100 ps gate, edge $+3.3$ ns", "G100_gate_up5ns": "100 ps gate, edge $+5.3$ ns"}
scn = lambda c: rf"\scn{{{LAB[c]}}}"


def md_tables(path):
    """{section heading: [table, ...]}, a table = list of rows of stripped cells (header first, separator dropped)."""
    out, head, cur = {}, "", None
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            head = ln.lstrip("# ").strip(); cur = None
        elif ln.startswith("|"):
            cells = [c.strip().replace("**", "").replace("`", "").replace("\x00", "|") for c in ln.replace("\\|", "\x00").strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            if cur is None:
                cur = []; out.setdefault(head, []).append(cur)
            cur.append(cells)
        else:
            cur = None
    return out


def num(s):
    """Math-mode signs, thousands separators, arrows, exponents."""
    s = s.replace("−", "-").replace("→", r"$\to$").replace("无点满足", "none")
    s = re.sub(r"(\d)e-0?(\d+)", r"\1\\times 10^{-\2}", s)
    s = re.sub(r"(\d+(?:\.\d+)?\\times 10\^\{-\d+\})", r"$\1$", s)
    s = re.sub(r"(?<![\w{^])([+-]\d+(?:\.\d+)?)", r"$\1$", s)
    return re.sub(r"(?<=\d),(?=\d{3})", r"\\,", s)


STACK = ("main", "limits", "samegeo", "vsgate", "crossgeo", "regions", "slowdiff")     # value above its interval


def stack(s):
    """value [lo, hi] (extra) -> \\vi{value (extra)}{lo, hi}"""
    return re.sub(r"(\$?[+-]?\d+(?:\.\d+)?\$?) \[([^\]]*)\]( \(\d+, \d+\))?", lambda m: rf"\vi{{{m[1]}{m[3] or ''}}}{{{m[2]}}}", s)


def line(*cells):
    return " & ".join(cells) + r" \\"


def pair(name):
    a, b = [x.strip() for x in name.split(" - ")]
    return rf"{scn(a)} $-$ {scn(b)}"


def rows():
    T, A, R = md_tables(PRT), md_tables(ADD), {}
    sec = lambda t, k, i=0: next(v for h, v in t.items() if h.startswith(k))[i][1:]
    R["main"] = "\n".join(line(scn(r[0]), num(r[3]), num(r[4]), num(r[5]), num(r[6]), num(r[7]), num(r[8]), num(r[9])) for r in sec(T, "1. "))
    R["limits"] = "\n".join(line(scn(r[0]), *map(num, r[1:])) for r in sec(T, "2. "))
    same = sec(T, "3.1")
    R["samegeo"] = "\n".join((r"\midrule" + "\n" if r[0].endswith("S0_true_along") else "") + line(scn(r[0].split(" - ")[0]), *map(num, r[1:])) for r in same)
    vs = sec(T, "3.2"); up = [r for r in vs if r[0].endswith("- S0_gate")]; lo = [r for r in vs if not r[0].endswith("- S0_gate")]
    R["vsgate"] = "\n".join([line(pair(r[0]), *map(num, r[1:])) for r in up] + [r"\midrule"] + [line(pair(r[0]), *map(num, r[1:])) for r in lo])
    R["crossgeo"] = "\n".join(line(pair(r[0]), *map(num, r[1:])) for r in sec(T, "3.3"))
    reg = ["no endcap hit", "endcap long-strip hits", "endcap hits, not in long strips", "any endcap hit", r"$|\eta| < 1$"]
    R["regions"] = "\n".join(line(n, *map(num, r[1:])) for n, r in zip(reg, sec(T, "4. ")))
    # slow particles: two lines per scenario
    L = []
    for r in sec(T, "5.1"):
        a, b = [scn(r[0])], [""]
        for cell, n in zip(r[1:], (763, 83, 110, 27)):
            m = re.fullmatch(r"(\d+): (\S+) (\[.*?\]) \((.*?)\)", cell)
            if m:
                a.append(f"{m[2]} {m[3]}"); b.append(f"{m[1]}/{n} ({m[4]})")
            else:
                z = re.fullmatch(r"0: 0\.000（上限 (\S+)）", cell); a.append("0.000"); b.append(f"0/{n} ($<$ {z[1]})")
        L += [line(*a), line(*b) + "[2pt]"]
    R["slow"] = "\n".join(L)
    R["slowdiff"] = "\n".join(line(pair(r[0]), *map(num, r[1:])) for r in sec(T, "5.3"))
    order = ["S0", "G100_gate", "G100_gate_up3ns", "G100_gate_up5ns", "S0_gate", "P50_gate", "S3b", "S4", "S5_center", "S5"]
    G = {r[0]: r for r in sec(T, "5.4")}
    order = ["S0", "G100_gate", "G100_gate_up3ns", "G100_gate_up5ns"] + [c for c in G if c not in order[:4]]
    R["gateedge"] = "\n".join(line(scn(c), *map(num, G[c][1:])) for c in order)
    tt = sec(T, "6. ")
    fake = re.search(r"加选择后的总假径迹率：(.*?)。", PRT.read_text(encoding="utf-8"))[1]
    fk = dict(x.strip().rsplit(" ", 1) for x in fake.split("，"))
    R["ttbar"] = "\n".join([line(n, *map(num, r[1:])) for n, r in zip(("(i) wide", "(ii) standard", "(iii) strict"), tt)]
                           + [r"\midrule", line("Total fake rate", "", *(num(fk[c]) for c in ("ACTS CKF", "S0", "S0_gate", "P50_gate", "S3b", "S4", "S5")))])
    C = sec(T, "7. ")
    R["cpu"] = "\n".join(line(scn(r[0]), *map(num, r[1:5])) for r in C)
    R["cpuratio"] = "\n".join(line(scn(r[0]), *map(num, r[5:10])) for r in C)
    b1 = [sec(T, "8. ", i) for i in range(2)]
    R["refit"] = "\n".join(line(scn(r[0]), *map(num, r[1:])) for r in b1[0])
    R["refitdiff"] = "\n".join(line(pair(r[0]), *map(num, r[1:])) for r in b1[1])
    b3 = [sec(T, "9. ", i) for i in range(2)]
    R["preamb"] = "\n".join(line(scn(r[0]), *map(num, r[1:])) for r in b3[0])
    R["preambgain"] = "\n".join(line(scn(r[0]), {"all": "all candidates", "WP2": "WP2"}[r[1]], *map(num, r[2:])) for r in b3[1] if r[1] != "frontier")
    # seed level (addendum)
    R["kscan"] = "\n".join(line(*r) for r in sec(A, "A1. "))
    name = {"S0": "S0", "S0_gate：": "S0_gate", "S0_hw2：": "S0_hw2", "P50_gate：": "P50_gate", "S3b：": "S3b", "S3b_gate：": "S3b_gate"}
    L = []
    for r in sec(A, "时间门基线"):
        c = next(v for k, v in name.items() if r[0] == k or (k != "S0" and r[0].startswith(k)))
        L.append(line(scn(c), r[1], r[2], r[3].replace("%", r"\%"), re.sub(r"（.*?）", "", r[4]).replace("%", "")))
    R["gate"] = "\n".join(L)
    what = [("S5", "nominal, 30 ps"), ("S5", "50 ps module offsets, not calibrated"), ("S5", "50 ps module offsets, recalibrated"),
            ("S5", "5\\% tail of 500 ps, not flagged"), ("S5", "5\\% tail of 500 ps, flagged"), ("S5", "5\\% tail of 150 ps, not flagged"),
            ("S5", "5\\% tail of 150 ps, flagged"), ("S3b", "nominal"), ("S3b", "5\\% tail of five times $\\sigma_t$, not flagged"),
            ("S3b", "5\\% tail of five times $\\sigma_t$, flagged")]
    R["robust"] = "\n".join((r"\midrule" + "\n" if i == 7 else "") + line(scn(b), t, r[1], r[2].replace("%", "")) for i, ((b, t), r) in enumerate(zip(what, sec(A, "σ 重标定"))))
    # counts and peak memory: frozen metrics file
    M = json.loads(MET.read_text(encoding="utf-8")); L = []
    for c in ("S0", "S0_gate", "G100_gate", "S0_hw2", "S2_50", "P50_gate", "S3b", "S3b_gate", "S3a", "S4", "S5_center", "S0_true_along", "S5"):
        n = M["results"]["test"]["controls"][c]["full-LRT"]["counts_per_window_mean"]
        L.append((r"\midrule" + "\n" if c == "S0_true_along" else "") + line(scn(c), f"{n['n_triplets'] / 1e6:.1f}", num(f"{n['n_candidates'] / 1e3:,.0f}"),
                 num(f"{n['n_kept']:,.0f}"), f"{M['timing_benchmark']['controls'][c]['peak_gb']:.1f}"))
    R["counts"] = "\n".join(L)
    import hashlib
    P = [("Protocol of the seed-level study", "configs/prereg_v3_1.json"), ("Protocol of the track-level study", "configs/prereg_phase2_v1.json"),
         ("Results of the seed-level study", "outputs/phase1/phase1_metrics.json"), ("Results of the track-level study", "outputs/phase2/phase2_metrics.json"),
         ("Checksum list of the track-level production", "outputs/phase2/phase2_provenance_SHA256SUMS.txt")]
    R["prov"] = "\n".join(line(n, r"\texttt{" + hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16] + "}") for n, f in P)
    return {k: stack(v) if k in STACK else v for k, v in R.items()}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    R = rows()
    for k in sys.argv[1:] or R:
        print(f"%% {k}\n{R[k]}\n")
