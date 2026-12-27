"""Self-check of the manuscript in paper/ (reads only; writes nothing).

  1 internal names   none in main.tex, references.bib, the figure PDFs and the compiled PDF (comments and metadata included)
  2 references       every \\ref, \\cite and \\includegraphics resolves, no duplicate label or key; LaTeX log clean, no overfull line
  3 tables           every data row of every results table equals the approved source table, number by number; fake rates printed with
                     more digits than the source table are compared with the full-precision metrics files (rule of the paper:
                     powers of ten below 0.001)
  4 prose numbers    every number in text and captions occurs in an approved source, or in REGISTER with its origin
  5 abstract         at most 250 words
  6 figures          nine redrawn files: print size, included 1:1, lettering >= 7.5 pt, every plotted number equal to the archived code,
                     no text on text, data or lines; the archived figures are unchanged
  7 fonts            no Type 3 font in the nine figures and the compiled PDF, all fonts embedded, no damaged font file
  8 new numbers      the two numerical supplements reproduce from their local source data
  --full             also the 59 tests (three parts in parallel) and the checksums of all frozen files

Usage: python -I scripts/phase3/check_paper.py [--full]       exit code 0 = all passed
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
os.environ["Q4D_ROOT"] = str(ROOT)
tmp = ROOT / ".cache/tmp"
tmp.mkdir(parents=True, exist_ok=True)
for variable in ("TEMP", "TMP", "TMPDIR"):
    os.environ[variable] = str(tmp)
PAPER = ROOT / "paper"
POL = ROOT / "outputs/phase2_r5_polish"
EXP = ROOT / "outputs/phase2_exploratory"
PLAN = EXP / "plan_b"
LOG = ROOT / ".cache/latex/main.log"
sys.stdout.reconfigure(encoding="utf-8")
TEX = (PAPER / "main.tex").read_text(encoding="utf-8")
BIB = (PAPER / "references.bib").read_text(encoding="utf-8")
FAIL = []


def report(name, bad, info=""):
    print(f"[{'FAIL' if bad else 'ok'}] {name}{': ' + info if info else ''}")
    for b in list(bad)[:25]:
        print("       ", b)
    if bad:
        FAIL.append(name)


# ------------------------------------------------------------------------------------------------ 1 internal names
NAMES = [r"OFFSET[-_ ]?4D", r"Q4D", r"DEVIANT", r"\bFable\b", r"\bOpus\b", r"\bAstra\b", r"Claude", r"Anthropic", r"GPT",
         r"\bPlan\s+B\b", r"\b(?-i:E)[1-4]\b", r"\bG100_gate_pairs\b", r"STOP\s*\\?#", r"\bPhase\s*[0-9]", r"phase[0-9]",
         r"prereg_", r"\bB[1-4]\b", r"stage2c", r"\bS0\b", r"\bS5\b", r"\b[SPG][0-9]+[ab]?_[A-Za-z]", r"\bS[23][ab]\b", r"\bround[- ]?[0-9]", r"Ahrix",
         r"[A-Z]:[\\/]", r"mac ?mini", r"[\u4e00-\u9fff]"]


def pdf_text(p):
    out = subprocess.run(["pdftotext", "-enc", "UTF-8", "-layout", str(p), "-"], capture_output=True).stdout.decode("utf-8", "replace")
    return out + subprocess.run(["pdfinfo", str(p)], capture_output=True).stdout.decode("utf-8", "replace")


def check_names():
    src = {"main.tex": re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", "", TEX), "references.bib": BIB}
    for p in sorted((PAPER / "figures").glob("*.pdf")) + [p for p in [PAPER / "main.pdf"] if p.exists()]:
        src[p.name] = re.sub(r"(?m)^ *\d{1,3}(?= +\S)", "", pdf_text(p))       # without the line numbers in the margin
    bad = []
    for n, t in src.items():
        for pat in NAMES:
            for m in re.finditer(pat, t, 0 if pat.startswith((r"\bB", r"\bS", r"[A-Z]", r"\b[SPG]")) else re.I):
                bad.append(f"{n}: '{m[0]}' in '{t[max(0, m.start() - 30):m.end() + 30]!r}'")
    report("no internal names", bad, f"{len(src)} files")


# ------------------------------------------------------------------------------------------------ 2 references
def check_refs():
    code = re.sub(r"(?<!\\)%.*", "", TEX)
    labels = re.findall(r"\\label\{([^}]*)\}", code); refs = set(re.findall(r"\\(?:eq)?ref\{([^}]*)\}", code))
    cites = {k.strip() for c in re.findall(r"\\cite\{([^}]*)\}", code) for k in c.split(",")}
    keys = re.findall(r"^@\w+\{([^,]+),", BIB, re.M); figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", code)
    bad = [f"duplicate label {x}" for x in set(labels) if labels.count(x) > 1] + [f"duplicate key {x}" for x in set(keys) if keys.count(x) > 1]
    bad += [f"undefined \\ref {x}" for x in refs - set(labels)] + [f"undefined \\cite {x}" for x in cites - set(keys)]
    bad += [f"missing figure {x}" for x in figs if not (PAPER / "figures" / x).is_file()]
    bad += [f"float never referenced: {x}" for x in labels if x.startswith(("fig:", "tab:")) and x not in refs] + [f"entry never cited: {x}" for x in set(keys) - cites]
    bad += [f"figure file never used: {p.name}" for p in (PAPER / "figures").glob("*.pdf") if p.name not in figs]
    report("references", bad, f"{len(refs)} refs, {len(cites)} citations, {len(figs)} figures")
    todo = re.findall(r"@\w+\{([^,]+),(?:(?!^@).)*?\[VERIFY\]", BIB, re.M | re.S)
    print(f"       bibliography entries marked [VERIFY]: {len(todo)} {todo or ''}")
    if LOG.exists():
        lg = LOG.read_text(encoding="utf-8", errors="replace")
        report("LaTeX log", [x for x in lg.splitlines() if re.match(r"!|LaTeX Error|Overfull|LaTeX Warning|Package \S+ Warning", x) or "undefined" in x or "multiply defined" in x],
               f"{len(re.findall('Overfull', lg))} overfull boxes; {re.findall(r'Output written on .*?[(](.*?),', lg, re.S)}")


# ------------------------------------------------------------------------------------------------ 3 tables
LAB = {"no timing": "S0", "no timing, truth reference": "S0_true_along", "time gate": "S0_gate", "100 ps gate": "G100_gate", "ideal window": "S0_hw2",
       "pixels 50 ps": "S2_50", "50 ps pairs + gate": "P50_gate", "50 ps + 1 ns": "S3b", "50 ps + 1 ns + gate": "S3b_gate", "50 ps + 0.5 ns": "S3a",
       "100 ps everywhere": "S4", "30 ps, 1D strips": "S5_center", "30 ps, truth reference": "S5", "100 ps gate + pairs": "G100_gate_pairs", "100 ps gate, edge +3.3 ns": "G100_gate_up3ns",
       "100 ps gate, edge +5.3 ns": "G100_gate_up5ns", "no time, truth ref.": "S0_true_along", "30 ps, truth ref.": "S5"}


def numbers(s):
    """All numbers of a cell as strings, in order, with their sign; exponents joined."""
    s = s.replace("−", "-").replace("$", "").replace("\\,", "").replace("{,}", "")
    s = re.sub(r"\s*\\times\s*10\^\{?-(\d+)\}?", lambda m: f"e-{int(m[1])}", s); s = re.sub(r"e-0*(\d+)", r"e-\1", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    return re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?:e-\d+)?", s)


def md(path, head, idx=0):
    """Data rows of table number idx below the heading that starts with head."""
    t, on, tabs, cur = path.read_text(encoding="utf-8"), False, [], None
    for ln in t.splitlines():
        if ln.startswith("#"):
            on = ln.lstrip("# ").startswith(head) if not (on and tabs) else False; cur = None
        elif on and ln.startswith("|"):
            if cur is None:
                cur = []; tabs.append(cur)
            cur.append([c.strip(" *`") for c in re.split(r"(?<!\\)\|", ln.strip()[1:-1])])
        else:
            cur = None
    return tabs[idx][2:]


def tex_rows(label, block=None):
    t = TEX[TEX.index(f"\\label{{{label}}}"):]; t = t[:t.index("\\end{table}")]
    tabs = re.findall(r"\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule", t, re.S)
    body = tabs[block or 0].replace("\\midrule", "")
    body = re.sub(r"\\vi\{(.*?)( \(\d+, \d+\))?\}\{(.*?)\}", lambda m: f"{m[1]} [{m[3]}]{m[2] or ''}", body)
    out = []
    for r in re.split(r"\\\\(?:\[\dpt\])?", body):
        if r.strip():
            out.append([c.strip() for c in r.split("&")])
    return out


def key(cell):
    k = [LAB.get(x.replace("$", "").strip(), x) for x in re.findall(r"\\scn\{([^}]*)\}", cell)]
    return " - ".join(k)


PRT = POL / "paper_ready_tables.md"
ROUNDED = []


def full_rates():
    """(table, row) -> full-precision fake rates that the row may print with more digits than the approved table."""
    J = lambda p: json.loads(p.read_text(encoding="utf-8"))["controls"]
    T, S, B = J(POL / "r5_numbers_test.json"), J(POL / "r5_numbers_slow.json"), J(EXP / "b1_refit_ms/b1_summary.json")
    q = {("tab:main", c): [v["points"]["WP2"][k][0] for k in ("fake", "dfake")] for c, v in T.items()}
    q |= {("tab:gateedge", c): [v["points"][w]["dfake"][0] for w in ("WP1", "WP2")] for c, v in S.items()}
    return q | {("tab:refit", c): [v[a]["WP2"]["dfake"][0] for a in ("0.0", "0.628")] for c, v in B.items()}


def sharper(label, row, x, y):
    """x (paper) and y (approved table) are roundings of the same full-precision number, x with two significant digits."""
    if label == "tab:kscan":                                       # erratum: 2.9804588 is 2.980, the approved table prints 2.981
        v = json.loads((ROOT / "outputs/phase1/phase1_metrics.json").read_text())["stop3"]["k_table"][3]["ci95"][1]
        good = (x, y) == (f"{v:.3f}", "2.981")
    else:
        good = any(f"{v:.1e}" == f"{float(x):.1e}" and len(x.split("e")[0].replace(".", "").strip("0")) <= 2 and abs(float(y) - v) <= 0.5001 * 10 ** -len(y.split(".")[1])
                   for v in FULL.get((label, row), []) if "." in y and "e" not in y)
    if good:
        ROUNDED.append(f"{label} {row} {y} -> {x}")
    return good


FULL = full_rates()
ADD = ROOT / "outputs/phase1/phase1_addendum.md"


def compare(label, src, block=None, tkey=lambda r: key(r[0]), skey=lambda r: r[0], tcols=slice(1, None), scols=slice(1, None), order=False):
    T, bad, n = tex_rows(label, block), [], 0
    S = list(src) if order else {skey(r): r for r in src}
    if len(T) != len(S):
        bad.append(f"{label}: {len(T)} rows, source has {len(S)}")
    for i, r in enumerate(T):
        s = S[i] if order else S.get(tkey(r))
        if s is None:
            bad.append(f"{label}: no source row for '{r[0]}'"); continue
        a, b = [x for c in r[tcols] for x in numbers(c)], [x for c in s[scols] for x in numbers(c)]
        n += len(a)
        diff = [(x, y) for x, y in zip(a, b) if x != y and not sharper(label, key(r[0]), x, y)]
        if diff or len(a) != len(b):
            bad.append(f"{label} '{r[0]}': {diff[:4]} lengths {len(a)}/{len(b)}")
    return bad, n


def check_tables():
    P = lambda h, i=0: md(PRT, h, i)
    base = lambda r: r[0].split(" - ")[0]
    jobs = [("tab:main", P("1. "), dict(scols=slice(3, 10))), ("tab:limits", P("2. "), {}), ("tab:samegeo", P("3.1"), dict(skey=base)),
            ("tab:vsgate", P("3.2"), {}), ("tab:crossgeo", P("3.3"), {}), ("tab:regions", P("4. "), dict(order=True)),
            ("tab:slowdiff", P("5.3"), {}), ("tab:gateedge", P("5.4"), {}), ("tab:refit", P("8. "), dict(block=0)), ("tab:refit", P("8. ", 1), dict(block=1)),
            ("tab:preamb", P("9. "), dict(block=0)),
            ("tab:preamb", [r for r in P("9. ", 1) if r[1] != "frontier"], dict(block=1, tkey=lambda r: key(r[0]) + r[1][:3], skey=lambda r: r[0] + r[1][:3], tcols=slice(2, None), scols=slice(2, None))),
            ("tab:cpu", P("7. "), dict(block=1, scols=slice(5, 10))),
            ("tab:kscan", md(ADD, "A1. "), dict(order=True, tcols=slice(0, None), scols=slice(0, None)))]
    bad, n = [], 0
    for lab, src, kw in jobs:
        b, k = compare(lab, src, **kw); bad += b; n += k
    cpu = {r[0]: r[1:5] for r in P("7. ")}
    timing = json.loads((PLAN / "plan_b_numbers.json").read_text(encoding="utf-8"))["timing"]
    for ctl in ("G100_gate", "G100_gate_pairs"):
        q = timing[ctl]
        cpu[ctl] = [f"{x:.1f}" for x in (q["t1"]["cpu_mean"], q["t1"]["cpu_stage_mean"]["emit"],
                                       q["t16"]["cpu_mean"], q["t16"]["wall_mean"])]
    cpu_rows = tex_rows("tab:cpu")
    if set(cpu) != {key(r[0]) for r in cpu_rows} or len(cpu_rows) != len(cpu):
        bad.append("tab:cpu row identifiers differ from the approved sources")
    for r in cpu_rows:
        a = [x for c in r[1:] for x in numbers(c)]
        b = [x for c in cpu.get(key(r[0]), []) for x in numbers(c)]
        n += len(a)
        if a != b:
            bad.append(f"tab:cpu {r[0]}: {a} / {b}")
    sys.path.insert(0, str(ROOT / "scripts/phase2_exploratory/plan_b"))
    from paper_tables import tables
    for label, source in tables().items():
        if TEX.count(source) != 1:
            bad.append(f"tab:{label}: differs from the reproducible revision table")
        n += sum(len(numbers(c)) for r in tex_rows("tab:" + label) for c in r[1:])
    # prompt efficiencies: three rows + the line of fake rates
    tt = tex_rows("tab:ttbar"); src = P("6. ")
    for r, s in zip(tt[:3], src):
        a, b = [x for c in r[1:] for x in numbers(c)], [x for c in s[1:] for x in numbers(c)]; n += len(a)
        if a != b:
            bad.append(f"tab:ttbar {r[0]}: {a} / {b}")
    ln = next(x for x in PRT.read_text(encoding="utf-8").splitlines() if "加选择后的总假径迹率" in x)
    a, b = [x for c in tt[3][1:] for x in numbers(c)], [numbers(x.rsplit(" ", 1)[1].rstrip("。"))[0] for x in ln.split("：", 1)[1].split("，")]; n += len(a)
    if a != b:
        bad.append(f"tab:ttbar fake rates: {a} / {b}")
    # slow particles: two lines per scenario, source 'n: eff [lo, hi] (lo, hi)'
    T, S = tex_rows("tab:slow"), {r[0]: r for r in P("5.1")}
    for u, v in zip(T[::2], T[1::2]):
        for c, (x, y, s) in enumerate(zip(u[1:], v[1:], S[key(u[0])][1:])):
            f, z = numbers(y.replace("/", " ")), numbers(s)
            got = [f[0]] + numbers(x) + f[2:]; n += len(got) + 1
            if got != z or f[1] != ("763", "83", "110", "27")[c]:
                bad.append(f"tab:slow {u[0]} column {c + 1}: {got} / {z}")
    # seed-level controls: sources carry extra remarks in the cells
    G = [r for r in md(ADD, "时间门基线")]; T = tex_rows("tab:gate")
    g = {re.split(r"[：`]", r[0].strip("`"))[0]: r for r in G}
    for r in T:
        s = g[key(r[0])]; a, b = [x for c in r[1:] for x in numbers(c)], [x for c in s[1:] for x in numbers(re.sub(r"（.*?）", "", c))]; n += len(a)
        if a != b:
            bad.append(f"tab:gate {r[0]}: {a} / {b}")
    for r, s in zip(tex_rows("tab:robust"), md(ADD, "σ 重标定")):
        a, b = [x for c in r[2:4] for x in numbers(c)], [x for c in s[1:3] for x in numbers(c)]; n += len(a)
        if a != b:
            bad.append(f"tab:robust {r[1]}: {a} / {b}")
    # counts and memory: frozen metrics file
    M = json.loads((ROOT / "outputs/phase2/phase2_metrics.json").read_text(encoding="utf-8"))
    for r in tex_rows("tab:counts"):
        c = key(r[0]); q = M["results"]["test"]["controls"][c]["full-LRT"]["counts_per_window_mean"]
        b = [f"{q['n_triplets'] / 1e6:.1f}", f"{q['n_candidates'] / 1e3:.0f}", f"{q['n_kept']:.0f}", f"{M['timing_benchmark']['controls'][c]['peak_gb']:.1f}"]
        a = [x for z in r[1:] for x in numbers(z)]; n += len(a)
        if a != b:
            bad.append(f"tab:counts {r[0]}: {a} / {b}")
    files = ["configs/prereg_v3_1.json", "configs/prereg_phase2_v1.json", "outputs/phase1/phase1_metrics.json", "outputs/phase2/phase2_metrics.json", "outputs/phase2/phase2_provenance_SHA256SUMS.txt"]
    for r, f in zip(tex_rows("tab:prov"), files):
        n += 1
        if re.search(r"\\texttt\{(\w+)\}", r[1])[1] != hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16]:
            bad.append(f"tab:prov {r[0]}")
    # rule of the paper: no fake rate below 0.001 with less than two significant digits
    bad += [f"{t}: '{m[0]}' must be a power of ten" for t in ("tab:main", "tab:refit", "tab:gateedge") for row in tex_rows(t) for c in row for m in re.finditer(r"(?<![\d.])0\.000\d*", c)
            if not (t == "tab:gateedge" and m[0] == "0.000")]
    report("tables equal their sources", bad, f"{n} numbers compared, {len(ROUNDED)} of them with full precision")
    print("        full precision:", "; ".join(ROUNDED))


# ------------------------------------------------------------------------------------------------ 4 prose numbers
SOURCES = [PRT, PLAN / "plan_b_numbers.md", POL / "phase1_phase2_bridge_and_errata.md", ADD, POL / "figures_final/captions.md", EXP / "b1_refit_ms/b1_summary.md", EXP / "b2_cpu_seconds/b2_summary.md",
           EXP / "b3_pre_ambiguity/b3_summary.md", EXP / "b4_gate_edge/b4_summary.md", ROOT / "outputs/phase3_r6/r6_numbers.md", ROOT / "outputs/phase0/upstream/issue_concise_final.md",
           ROOT / "outputs/phase2/acts_pr/issue_ready_to_post.md"]
P1 = "configs/prereg_v3_1.json"; P2 = "configs/prereg_phase2_v1.json"; K = "src/offset4d/constants.py"; M2 = "outputs/phase2/phase2_metrics.json"
REGISTER = {  # numbers of the prose that are not in the ten approved texts: number -> origin
    "79.7": "figure P1_1 / addendum A8", "19.7": "figure P1_1 / addendum A8", "92": "revision summary: Separate-BX closure (92.0)", "0.7323": P1, "0.104": K, "0.090": K, "0.171": K, "0.127": K, "0.269": K, "0.336": K,
    "0.337": K, "0.411": K, "1.042": K, "2.069": K, "31.3": K, "45.0": K, "0.079": K, "0.307": K, "2.056": K, "0.117": K, "0.418": K, "0.8": P1, "18.5": P2, "0.73": P2, "159": P2, "248135": "phase1_metrics production.signal_hits_per_window",
    "2.2": "derived: largest shift of the split-half check in table 2", "54.0": M2, "15.2": M2, "4.9": M2, "287": M2 + " (286.8 M)", 
    "14.5": "derived: 286.8 / 19.8 (table of counts)", "40": P2 + " (stereo angle, mrad)", "4607": M2 + " provenance.n_files", "240": M2 + " cross_host.n_cross_host_pairs", "253": M2, "59": "test suite",
    "16": P2, "14": "ColliderML", "200": P1, "13980": "host", "30": "270 - 240 pairs", "4.31": "addendum A5 (4.3098 um)", "4.0363": "addendum A5 (4.03629)", "48": "closure100.json",
    "4.7": "derived: largest ACTS - no timing in table 6", "2.6": "derived: smallest ACTS - no timing in table 6", "300": P1, "500": P1, "260": P1, "100": P1, "0.0": P1, "25": P1,
    "12": "phase2_metrics timing_benchmark (rerun scenarios); L / sqrt(12)", "11": "same; b2_summary", "27": M2, "270": M2, "120": "b1_summary", "1000": P2, "483": P2, "99.61": P2 + " (0.9961)",
    "0.5": P2 + " (96.5 -> 96.0 %)", "249": "addendum A7", "351": "addendum A7", "42.1": "0.421", "2030": "", "2026": "date", "17": "date / pairs", "95": "interval level", "24": P2, "873": P2,
    "32": "reviews/light_recheck_20261226/results.txt (128 - 96 net local 30-100 mm matches)", "344": "reviews/light_recheck_20261226/results.txt (30-100 mm denominator)",
    "128": "reviews/light_recheck_20261226/results.txt (100 ps pairs 30-100 mm)", "96": "reviews/light_recheck_20261226/results.txt (100 ps gate 30-100 mm)",
    "244584": "reviews/light_recheck_20261226/results.txt (100-window mean hits)", "12.76": "reviews/light_recheck_20261226/results.txt (500-window OOT donor share)",
    "97.56": "reviews/light_recheck_20261226/results.txt (500-window 30 ps truth reference seed eff)",
    "6.72": "reviews/light_recheck_20261226/results.txt (local 24-pt parity split gain)", "10.59": "reviews/light_recheck_20261226/results.txt (local 24-pt block split gain)",
    "4.20": "reviews/light_recheck_20261226/results.txt (local 24-pt parity pooled fake)", "5.73": "reviews/light_recheck_20261226/results.txt (local 24-pt parity max fold fake)",
    "3.67": "reviews/light_recheck_20261226/results.txt (local 24-pt block pooled fake)"}


def prose():
    t = re.sub(r"(?<!\\)%.*", "", TEX); t = t[t.index("\\newcommand{\\papertitle}"):]
    t = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", " ", t, flags=re.S)
    t = re.sub(r"\\(?:label|ref|eqref|cite|includegraphics|vspace|setlength|graphicspath|bibliographystyle|bibliography|begin|end|emailAdd|fontsize|texttt|url)(?:\[[^\]]*\])?\{[^}]*\}(?:\{-?[\d.]+pt\})?", " ", t)
    t = re.sub(r"\\(?:affiliation|author)\[[^\]]*\]", " ", t); t = re.sub(r"\\\\\[[^\]]*\]", " ", t)
    t = re.sub(r"\bP4|\bS[1-4]\b|\bP[1-4]\b|\bL[12]\b|WP[12]|\b[12]D\b|4b|d_0|z_0|x86-64|arm64|Pythia~8\.313|i9-13980HX|10\^\{?-?\d+\}?|3\^2|30\^2|50\^2|\bRun~4", " ", t)
    return t.replace("\\,", "").replace("~", " ")


def check_prose():
    ok = set()
    for p in SOURCES:
        s = p.read_text(encoding="utf-8").replace("−", "-"); s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
        ok |= {x.lstrip("+-") for x in re.findall(r"[+-]?\d+(?:\.\d+)?", s)}
    t, bad, n, reg, small = prose(), [], 0, set(), 0
    for m in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?", t):
        x = m[0]; pct = bool(re.match(r"\s*\\%", t[m.end():]) or re.match(r"--[\d.]+\\%", t[m.end():]))
        if "." not in x and int(x) <= 10:
            small += 1; continue
        n += 1
        alt = {x, str(Decimal(x) / 100)} if pct else {x}
        if alt & ok:
            continue
        if x in REGISTER:
            reg.add(x); continue
        bad.append(f"{x}: ...{re.sub(chr(10), ' ', t[max(0, m.start() - 50):m.end() + 25])}...")
    report("prose numbers", bad, f"{n} checked, {small} integers up to 10 not checked; from REGISTER: {len(reg)}")
    print("        from REGISTER:", "; ".join(f"{x} ({REGISTER[x]})" for x in sorted(reg, key=float)))


# ------------------------------------------------------------------------------------------------ 5, 6
def check_abstract():
    a = TEX[TEX.index("\\newcommand{\\paperabstract}{%") + 31:TEX.index("\\newcommand{\\paperkeywords}")].rstrip()[:-1]
    n = len(re.sub(r"\$[^$]*\$", "X", a).replace("~", " ").split())
    report("abstract length", [f"{n} words"] if n > 250 else [], f"{n} words")
    body = re.sub(r"[^A-Za-z' -]", " ", re.sub(r"\\[A-Za-z]+", " ", prose()))
    print(f"        words in text and captions, tables and references excluded: about {len([w for w in body.split() if len(w) > 1]):,}")


def check_figures():
    import pymupdf
    bad, low, ns = [], [], []
    names = sorted(p.stem for p in (POL / "figures_final").glob("*.pdf")); log = LOG.read_text(encoding="utf-8", errors="replace").replace("\n", "")
    if sorted(p.stem for p in (PAPER / "figures").glob("*.pdf")) != names or len(names) != 9:
        bad.append("file list differs from the nine archived figures")
    for n in names:
        page = pymupdf.open(PAPER / "figures" / f"{n}.pdf")[0]; w, h = page.rect.width / 72, page.rect.height / 72
        if w > (9.0 if n == "P2_2_frontiers" else 6.1) + 1e-6:
            bad.append(f"{n}: {w:.2f} in wide")
        if TEX.count(rf"\includegraphics{{{n}.pdf}}") != 1:
            bad.append(f"{n}: not included at natural size")
        m = re.search(rf"{n}\.pdf\s+used on input line \d+\.\s*\(pdftex\.def\)\s*Requested size: ([\d.]+)pt x ([\d.]+)pt", log)
        if not m or abs(float(m[1]) - w * 72.27) > 0.05 or abs(float(m[2]) - h * 72.27) > 0.05:
            bad.append(f"{n}: size on the page {m and m.groups()} pt, drawn {w * 72.27:.1f} x {h * 72.27:.1f} pt")
        for x in (x for b in page.get_text("dict")["blocks"] for q in b.get("lines", []) for x in q["spans"] if x["text"].strip()):
            size = x["size"]; ns.append(size)
            if size < 7.45:                                  # only indices and exponents may be smaller
                low.append(size)
                if len(x["text"].strip()) > 4:
                    bad.append(f"{n}: {size:.1f} pt '{x['text']}'")
    r = subprocess.run([sys.executable, "-I", "scripts/phase3/paper_figures.py", "--verify"], cwd=ROOT, capture_output=True); out = r.stdout.decode("utf-8", "replace").splitlines()
    k = [int(x.split(": ")[1].split()[0]) for x in out if "identical: " in x]
    if r.returncode or len(k) != 9:
        bad += out + r.stderr.decode("utf-8", "replace").splitlines()[-3:]
    for ln in (POL / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        d, f = ln.split(maxsplit=1)
        if hashlib.sha256((ROOT / f.lstrip("*")).read_bytes()).hexdigest() != d:
            bad.append(f"archive changed: {f}")
    report("figures", bad, f"9 at natural size, text >= {min(x for x in ns if x >= 7.45):.1f} pt, indices >= {min(low):.1f} pt, {sum(k)} plotted numbers equal to the archived code, archive unchanged")


def check_fonts():
    bad, n = [], 0
    for p in sorted((PAPER / "figures").glob("*.pdf")) + [PAPER / "main.pdf", ROOT / ".cache/latex/main.pdf"]:
        q = subprocess.run(["pdffonts", str(p)], capture_output=True); rows = q.stdout.decode("utf-8", "replace").splitlines()[2:]; n += len(rows)
        bad += [f"{p.name}: {x}" for x in q.stderr.decode("utf-8", "replace").splitlines()] + [f"{p.name}: {x}" for x in rows if "Type 3" in x or x.split()[-5] != "yes"]
        if not rows:
            bad.append(f"{p.name}: no fonts listed")
    if (PAPER / "main.pdf").read_bytes() != (ROOT / ".cache/latex/main.pdf").read_bytes():
        bad.append("paper/main.pdf is not the last compiled file")
    report("fonts", bad, f"0 Type 3 among {n} entries, all embedded" if not bad else "")


def check_new_numbers():
    f = [ROOT / f"outputs/phase3_r6/r6_numbers.{x}" for x in ("md", "json")]; old = [p.read_bytes() for p in f]
    q = subprocess.run([sys.executable, "-I", "scripts/phase3/r6_numbers.py"], cwd=ROOT, capture_output=True)
    report("new numbers are reproducible", ([q.stderr.decode("utf-8", "replace")[-300:]] if q.returncode else []) + [p.name for p, o in zip(f, old) if p.read_bytes() != o])
    with tempfile.TemporaryDirectory(dir=PLAN) as folder:
        q = subprocess.run([sys.executable, "-B", "-I", "scripts/phase2_exploratory/plan_b/plan_b_numbers.py",
                            "--output-dir", folder], cwd=ROOT, capture_output=True)
        bad = [q.stderr.decode("utf-8", "replace")[-800:]] if q.returncode else [
            name for name in ("plan_b_numbers.md", "plan_b_numbers.json")
            if (PLAN / name).read_bytes() != (Path(folder) / name).read_bytes()]
        report("revision numbers are reproducible", bad)


def full():
    py = sys.executable
    jobs = {f"tests {n}": [py, "-B", "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"tests/test_{n}.py"] for n in ("phase0", "phase1", "phase2")}
    jobs["frozen files"] = [py, "-I", "scripts/phase2_exploratory/r5_closing_check.py"]
    run = {k: subprocess.Popen(c, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for k, c in jobs.items()}
    for k, p in run.items():
        out = p.communicate()[0].decode("utf-8", "replace").strip().splitlines()
        report(k, out[-15:] if p.returncode else [], " | ".join(out[-1:] if k.startswith("tests") else out))
    protocols = [ROOT / P1, ROOT / P2]
    report("protocol checksum sidecars", [
        p.name for p in protocols if hashlib.sha256(p.read_bytes()).hexdigest() !=
        Path(str(p) + ".sha256").read_text(encoding="utf-8").split()[0]], "2 files checked")


check_names(); check_refs(); check_tables(); check_prose(); check_abstract(); check_figures(); check_fonts(); check_new_numbers()
if "--full" in sys.argv:
    full()
print("ALL PASSED" if not FAIL else f"FAILED: {FAIL}")
sys.exit(bool(FAIL))
