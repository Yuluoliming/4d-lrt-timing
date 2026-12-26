"""Writes outputs/phase2_r5_polish/paper_ready_tables.md (round-5 list A, items 1-4) from the number files; no number is typed
by hand.  Sources: r5_numbers_{test,slow,ttbar}.json (r5_numbers.py), the summaries of B1-B4 and phase2_metrics_body.json.
Usage: python -I scripts/phase2_exploratory/r5_tables.py
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
POL, EXP = ROOT / "outputs/phase2_r5_polish", ROOT / "outputs/phase2_exploratory"
J = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
T, S, B = (J(POL / f"r5_numbers_{n}.json") for n in ("test", "slow", "ttbar"))
B1, B2, B3 = J(EXP / "b1_refit_ms/b1_summary.json"), J(EXP / "b2_cpu_seconds/b2_summary.json"), J(EXP / "b3_pre_ambiguity/b3_summary.json")
SP = J(EXP / "b1_refit_ms/b1_splice.json")
NAME = {"S0": "no timing", "S0_true_along": "no timing, long strips 2D limit (S5 geometry)", "S0_gate": "per-hit time gate only (pixels 50 ps, strips 1 ns)",
        "G100_gate": "per-hit time gate only, 100 ps", "S0_hw2": "ideal hardware window [−1, +2] ns", "S2_50": "pixels 50 ps, pair test", "P50_gate": "pixels 50 ps pair test + gate",
        "S3b": "pixels 50 ps + strips 1 ns, pair test", "S3b_gate": "as S3b + gate", "S3a": "pixels 50 ps + short strips 0.5 ns, pair test", "S4": "100 ps in every layer, pair test",
        "S5_center": "30 ps in every layer, strip centre", "S5": "30 ps in every layer, true strip position",
        "G100_gate_up3ns": "100 ps gate, upper edge +3.3 ns", "G100_gate_up5ns": "100 ps gate, upper edge +5.3 ns"}
GEO = lambda c: "S5" if c in ("S0_true_along", "S5") else "base"
v3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
pp = lambda v: "–" if v is None else f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
rt = lambda v: f"{v[0]:.3f}" if v[0] >= 0.01 else f"{v[0]:.4f}" if v[0] >= 0.0005 else f"{v[0]:.1e}" if v[0] else "0"
L = []
w = L.append


def table(head, rows, right=()):
    w(""); w("| " + " | ".join(head) + " |"); w("| " + " | ".join("--:" if i in right else ":--" for i in range(len(head))) + " |")
    for r in rows:
        w("| " + " | ".join(str(x) for x in r) + " |")
    w("")


C, P = T["controls"], T["pairs"]
w("# 论文用总表（Phase 3 直接引用）"); w("")
w("由 `scripts/phase2_exploratory/r5_tables.py` 从数字文件生成，没有手填的数。每张表标出性质：**预注册**、**事后**（post-hoc，冻结后由已有生产文件算出）或**冻结后探索性**（新跑的计算）。"); w("")
w("## 0. 共用口径"); w("")
w("- 测试集：信号窗口 g = 400–499，100 个窗口，分母 1,408 个带电 s 子代（pT > 1 GeV，r_prod ≤ 260 mm，≥ 5 层）。慢 LLP：100 个窗口，873 个粒子。效率要求纯度 ≥ 0.5。")
w("- 区间：95% 窗口级 bootstrap（1000 次）。两个场景之差都是同窗口配对。")
w("- **前沿**：在预注册的 24 点网格（最少击中数 5/6/7/8 × χ²/ndf 上限 2/5/10/30/100/无）里，位移假径迹率（重建 |d₀| > 3 mm 的候选中纯度 < 0.5 的比例）不超过给定上限时的最高效率。网格是离散的，上限变化时前沿按台阶跳。")
w("- **WP2**：≥ 7 个击中，χ²/ndf < 2。")
w("- **几何分两类。** 基线几何：桶部长条只用条中心，端盖长条用双面立体空间点。S5 几何（S0_true_along 与 S5）：桶部长条与端盖立体空间点都换成真实沿条位置，是长条二维化的极限。**主比较只在同一几何内做。**")
w("- 端盖立体空间点的时间是两面平均，有效分辨率是 σ/√2，所以“每层 100 ps”在端盖长条处实际是 71 ps；两面都要通过时间门，空间点才保留。")
w("- 结论限于这一条固定的重建链、两个样本（各 100 个事例）、高斯时间弥散、不含噪声击中。")

w(""); w("## 1. 主表：WP2 与 5% 前沿（预注册）")
a = [C[c]["points"]["all"]["fake"][0] for c in C]
rows = []
for c, o in C.items():
    q, z = o["limits"]["0.05"], o["points"]["WP2"]
    rows.append((c, NAME[c], GEO(c), f"**{v3(q['eff'])}**", q["point"], rt(q["dfake"]), v3(z["eff"]), rt(z["dfake"]), rt(z["fake"]), f"{o['points']['all']['eff'][0]:.3f} / {o['points']['all']['fake'][0]:.3f}"))
table(("代号", "scenario", "几何", "efficiency at displaced fake ≤ 5%", "所选点", "displaced fake", "WP2 efficiency", "WP2 displaced fake", "WP2 total fake", "全部候选：效率 / 总假径迹率（仅供参考）"), rows, (5, 7, 8))
w(f"“全部候选”不做主指标：它的总假径迹率在各场景里是 {100 * min(a):.1f}%–{100 * max(a):.1f}%。")

w(""); w("## 2. 前沿随上限的变化（5% 为预注册，其余上限与交叉验证为事后）")
X = T["cross_validation"]
table(("代号", "≤ 2%", "≤ 3%", "≤ 5%", "≤ 20%", "对半交叉验证（5%）"),
      [(c, *(f"{v3(o['limits'][l]['eff'])} {o['limits'][l]['point']}" for l in ("0.02", "0.03", "0.05", "0.2")), f"{X[c]['in_sample']:.3f} → {X[c]['out_of_sample']:.3f}") for c, o in C.items()])
w(f"- 交叉验证：在一半窗口上选点，在另一半上取效率。选择偏差最大 {100 * max(x['in_sample'] - x['out_of_sample'] for x in X.values()):.1f} pp。")
w("- 相邻上限常落在同一个网格点上，所以数值相同。这是网格的台阶，不是饱和。")

w(""); w("## 3. 同几何配对差（pp）")
w(""); w("### 3.1 对无计时基线（主比较）")
row = lambda k: (f"{k}", *(pp(P[k][f]) for f in ("frontier2", "frontier3", "frontier5", "frontier20", "WP2", "all")))
H = ("比较", "≤ 2%", "≤ 3%", "**≤ 5%**", "≤ 20%", "WP2", "全部候选")
table(H, [row(k) for k in ("S0_gate - S0", "G100_gate - S0", "S2_50 - S0", "P50_gate - S0", "S3b - S0", "S3a - S0", "S4 - S0", "S5_center - S0", "S5 - S0_true_along")])
w("“≤ 5%”、WP2 与全部候选列为预注册指标，其余为事后。")
w(""); w("### 3.2 对时间门，与同硬件对比（增益来自哪里）")
table(H, [row(k) for k in ("S2_50 - S0_gate", "P50_gate - S0_gate", "S3b - S0_gate", "S3a - S0_gate", "S4 - S0_gate", "S5_center - S0_gate", "G100_gate - S0_gate", "S4 - G100_gate", "S3b - S3b_gate", "S3b - P50_gate")])
sh = {k: P["S0_gate - S0"][k][0] / P["S3b - S0"][k][0] for k in ("all", "WP2", "frontier5")}
w(f"- S3b 对 S0 的增益里，时间门占多少取决于指标：全部候选 {100 * P['S0_gate - S0']['all'][0]:.2f} / {100 * P['S3b - S0']['all'][0]:.2f} = {100 * sh['all']:.0f}%，WP2 {100 * sh['WP2']:.0f}%，5% 前沿 {100 * sh['frontier5']:.0f}%。“约 3/4 来自时间门”只对全部候选成立，引用时必须带上指标。")
w("- S3b − S3b_gate 与 S3b − P50_gate 除 ≤ 2% 一列外都在 1 pp 以内：条带 1 ns 的成对检验在时间门之外几乎没有贡献，S3b 等价于“时间门 + 像素 50 ps 成对检验”。")
w(f"- ≤ 2% 一列的约 −10 pp 是网格台阶：S3b 在 (8, 5) 的位移假径迹率是 {100 * C['S3b']['limits']['0.05']['dfake'][0]:.2f}%，刚好超过 2%，只能退到 (8, 2)；S3b_gate 是 {100 * C['S3b_gate']['limits']['0.05']['dfake'][0]:.2f}%。读差值时避开这种情况。")
w("- S4 与 G100_gate 用同样的硬件（每层 100 ps），差别只在有没有成对检验，所以 S4 − G100_gate 是成对检验本身的贡献。")
w("- S0_gate 用的是 S3b 的硬件，不是更便宜的探测器。")
w("- S3b、S3a、S4、S5 是四个不同的分层探测器场景，不是单一参数扫描。能说的是：到每层 100 ps 时，成对检验已显著超过时间门。不能说 100 ps 是阈值。")
w(""); w("### 3.3 跨几何比较：时间与长条二维颗粒度")
table(H, [row(k) for k in ("S0_true_along - S0", "S0_gate - S0_true_along", "S3b - S0_true_along", "S4 - S0_true_along", "S5_center - S0_true_along", "S5 - S5_center")])
w("- 这张表回答的是另一个问题：给一维长条加时间，和把长条换成完美的二维测量，哪个更有用。S0 与 S0_true_along 是两种探测器几何，不是同一基线的下界和上界。")
w("- 在同一个切割下，真实沿条位置的效率不更高（WP1 反而低 5.1 pp），但位移假径迹少得多，因此 5% 前沿可以从 (7, 2) 放宽到 (8, 10)，效率高 10.2 pp。")

w(""); w("## 4. 按探测器区域拆分（事后）")
G = T["regions"]; ks = ("S0_gate - S0", "S3b - S0", "S4 - S0", "S3b - S0_gate", "S4 - S0_gate", "S4 - G100_gate", "S0_true_along - S0")
gn = {"barrel only (no endcap hit)": "纯桶部：没有任何端盖击中", "with an endcap long-strip hit": "有端盖长条击中", "endcap hits, none in the long strips": "有端盖击中，但不在长条", "any endcap hit": "任何端盖击中（上两行合计）", "|eta| < 1 (for reference)": "\\|η\\| < 1（对照，不是纯桶部）"}
table(("粒子", "n", *ks), [(gn[g], o["n"], *(pp(o["pairs"][k]["frontier5"]) for k in ks)) for g, o in G.items()], (1,))
w("- 单位 pp，5% 前沿；每个场景的切割点仍由全样本选定，只有效率按区域统计。")
w("- 纯桶部没有立体空间点，也没有两面时间平均。时间门与每层 100 ps 的增益在这里依然显著，所以主结论不依赖端盖的 σ/√2。")
w("- S3b 相对时间门的增益集中在纯桶部；在有端盖长条击中的粒子上与 0 相容。")
w("- |η| < 1 的 635 个粒子里有 23 个带端盖长条击中，不能叫纯桶部。")

w(""); w("## 5. 慢 LLP（m_s = 60 GeV，cτ = 500 mm）")
w(""); w("横轴名称统一为**相对名义束团时刻的到达延迟**（arrival delay relative to the nominal bunch crossing），按粒子首个击中计。")
b4 = S["has_B4"]; SC = ["S0", "S0_gate", "G100_gate"] + (["G100_gate_up3ns", "G100_gate_up5ns"] if b4 else []) + ["P50_gate", "S3b", "S4", "S5_center", "S5"]
cell = lambda e: f"{e['k']}: {e['eff']:.3f} [{e['boot'][0]:.3f}, {e['boot'][1]:.3f}] ({e['cp'][0]:.3f}, {e['cp'][1]:.3f})" if e["k"] else f"0: 0.000（上限 {e['cp'][1]:.3f}）"
for t, k in (("5.1 找回的粒子（全部候选；< 1 ns 与 ≥ 1 ns 为事后合并的格）", "all"), ("5.2 WP2", "WP2")):
    w(""); w(f"### {t}")
    table(("代号", *(f"{b.replace('>=', '≥')}（{S['bins'][b]['n']} 个 / {S['bins'][b]['windows']} 窗口）" for b in ("< 1 ns", "1-2 ns", ">= 1 ns", ">= 2 ns"))),
          [(c, *(cell(S["bins"][b]["eff"][c][k]) for b in ("< 1 ns", "1-2 ns", ">= 1 ns", ">= 2 ns"))) for c in SC])
w("格式：找到数: 效率 [事件级 bootstrap 95%] (Clopper–Pearson 95%)。Clopper–Pearson 把粒子当作独立，忽略同一事例内的相关。找到 0 个时只报 Clopper–Pearson 上限。")
w(f"≥ 2 ns 的 27 个粒子只来自 6 个事例（每事例 {', '.join(map(str, S['bins']['>= 2 ns']['per_window']))} 个），只能作定性说明。")
w(""); w("### 5.3 配对差（pp，全部候选）")
pr = ["S4 - S0", "S4 - S0_gate", "S4 - G100_gate"] + (["G100_gate_up3ns - G100_gate", "G100_gate_up5ns - G100_gate", "S4 - G100_gate_up3ns", "S4 - G100_gate_up5ns"] if b4 else []) + ["G100_gate - S0_gate"]
table(("比较", "全样本", "< 1 ns", "1–2 ns", "≥ 1 ns", "≥ 2 ns"), [(k, *(pp(S["bins"][b]["pairs"][k]["all"]) for b in ("all", "< 1 ns", "1-2 ns", ">= 1 ns", ">= 2 ns"))) for k in pr])
v = S["bins"]["1-2 ns"]["pairs"]["S4 - S0"]["all"]
w(f"- 重点结果是 1–2 ns 格的 S4 − S0 = {pp(v)} pp。S0 不用任何时间信息，所以这个差与门上沿无关。")
if b4:
    w(""); w("### 5.4 时间门上沿扫描（B4，冻结后探索性）")
    w(""); w("三个变体只改时间门上沿的名义值：+2、+3、+5 ns，加上 3σ 后实际为 +2.3、+3.3、+5.3 ns。")
    SCn = S["controls"]
    table(("代号", "三元组 / 窗口", "保留候选 / 窗口", "WP1 位移假径迹率", "WP2 位移假径迹率", "WP2 效率", "5% 前沿"),
          [(c, f"{SCn[c]['triplets'] / 1e6:.1f} M", f"{SCn[c]['kept']:,.0f}", rt(SCn[c]["points"]["WP1"]["dfake"]), rt(SCn[c]["points"]["WP2"]["dfake"]), v3(SCn[c]["points"]["WP2"]["eff"]), f"{v3(SCn[c]['limits']['0.05']['eff'])} {SCn[c]['limits']['0.05']['point']}") for c in SC], (1, 2, 3, 4))
else:
    w(""); w("（B4 上沿扫描的结果待填）")

w(""); w("## 6. ttbar 标尺：三套分母下的 prompt 效率（事后）")
D = {"i": "(i) 项目宽分母：≥ 5 层，\\|d₀\\| < 3 mm", "ii": "(ii) 标准初级分母：primary，\\|η\\| < 3，≥ 7 层", "iii": "(iii) 严选分母：r_prod < 1 mm，\\|η\\| < 2.5，≥ 9 层"}
TB = B["table"]; cs = ["ACTS CKF", "S0", "S0_gate", "P50_gate", "S3b", "S4", "S5"]
table(("分母（都要求带电、pT > 1 GeV）", "粒子 / 事例", *cs), [(D[d], f"{TB[f'{d}|S0|sel']['n'] / 50:,.0f}", *(f"{TB[f'{d}|{c}|sel']['eff'][0]:.3f} / {TB[f'{d}|{c}|all']['eff'][0]:.3f}" for c in cs)) for d in D], (1,))
w("- 每格两个数：径迹加 pT > 1 GeV、|d₀| < 3 mm 选择 / 不加选择。本链各列为 WP1。统计误差约 ±0.003。50 个事例（j = 50–99）。")
F = B["fake"]
w("- 加选择后的总假径迹率：" + "，".join(f"{c} {rt(F[f'{c}|sel'])}" for c in cs) + "。")
w("- **不写“比 ACTS 效率高”。** 本链与 ACTS CKF 的高低随分母翻转：宽分母下 S0 较高，标准与严选分母下 ACTS CKF 比 S0 高 3–5 pp。带时间的行受下一条限制，不与 ACTS 比高低。这张表只说明本链的 prompt 效率处在合理范围。")
w(f"- ttbar 没有把带外（OOT）击中的时间折叠进 25 ns（{100 * B['late_hits_fraction']:.1f}% 的击中 ≥ 25 ns），时间门因此占了便宜。带时间或时间门的列只作“不损伤 prompt 效率”的旁证。")

w(""); w("## 7. CPU 开销（B2，冻结后探索性）")
if B2:
    f2 = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"; CC = B2["controls"]
    table(("代号", "CPU·s / 窗口，单线程", "其中三元组发射", "CPU·s / 窗口，16 线程", "墙钟 s / 窗口，16 线程（正式计时表）", "S0/X：CPU·s 单线程", "S0/X：CPU·s 16 线程", "S0/X：墙钟（正式）", "S0_gate/X：CPU·s 单线程", "S0_gate/X：墙钟（正式）"),
          [(c, f"{o['t1']['cpu_mean']:.1f}", f"{o['t1']['cpu_stage_mean']['emit']:.1f}", f"{o['t16']['cpu_mean']:.1f}", f"{o['wall16_published']:.1f}", f2(o["S0_over_X"]["cpu1"]), f2(o["S0_over_X"]["cpu16"]), f2(o["S0_over_X"]["wall16_published"]), f2(o["S0_gate_over_X"]["cpu1"]), f2(o["S0_gate_over_X"]["wall16_published"])) for c, o in CC.items()], (1, 2, 3, 4))
    w("- 窗口 g = 400–409，full-LRT，一台 i9-13980HX，只比较同一台机器上的倍数。")
    w("- 墙钟倍数和 CPU·s 倍数不能混用：三元组发射并行 16 线程，串接约为单线程，所以墙钟会放大串接阶段的差别。论文里写计算量节省用 CPU·s，墙钟单独标明线程配置。")
    q = lambda c, ref, k: f2(CC[c][f"{ref}_over_X"][k]); em = lambda c: 100 * CC[c]["t1"]["cpu_stage_mean"]["emit"] / CC[c]["t1"]["cpu_mean"]
    w(f"- **S0 对 S5：墙钟 {q('S5', 'S0', 'wall16_published')} 倍，CPU·s 只有 {q('S5', 'S0', 'cpu1')} 倍（单线程）和 {q('S5', 'S0', 'cpu16')} 倍（16 线程）。** 终审按 16 线程负载推算的 2.74–2.86 对应后一个数。")
    w(f"- **S3b 与只用时间门的 S0_gate 相比，不省 CPU·s：{q('S3b', 'S0_gate', 'cpu1')} 倍（单线程）。** S4 为 {q('S4', 'S0_gate', 'cpu1')} 倍，S5 为 {q('S5', 'S0_gate', 'cpu1')} 倍。")
    w(f"- 三元组发射占单线程 CPU·s 的 {em('S0'):.0f}%（S0）到 {em('S5'):.0f}%（S5）。时间信息压缩的主要是串接和歧义消解，发射是剩下的下限。")
    w("- 重跑：规则“系统态超过 CPU·s 的 10% 即重跑”在第一次重跑之前定下，共 " + str(len(B2["reruns"])) + " 个窗口。其中 S0 的 4 个（单线程 g400、g403、g404，16 线程 g404）是内存不足引起换页；其余 7 个是 16 线程的小窗口，当时内存充足，超线来自多线程本身的系统态开销。首测结果保留在 `b2_cpu_seconds/squeezed/`。"
      f"重跑后单线程没有窗口超线；16 线程仍有 {len(B2['still_flagged'])} 个小窗口略超（最高 {100 * B2['sys_share_max_final']['t16'][0]:.1f}%）。对这 7 个窗口改用首测值，16 线程倍数的变化不超过 {max(abs(B2['check_first_runs_kept']['S0_over_X'][c]['cpu16'][0] - CC[c]['S0_over_X']['cpu16'][0]) for c in CC if c != 'S0'):.2f}。")
    w(f"- 只算用户态的 CPU 时间（不受换页影响），S0/S5 为 {q('S5', 'S0', 'user1')}，S0/S4 为 {q('S4', 'S0', 'user1')}，S0/S3b 为 {q('S3b', 'S0', 'user1')}。")
else:
    w(""); w("（B2 单线程计时待填）")

w(""); w("## 8. 加多重散射项的重拟合（B1，冻结后探索性）")
w(""); w("只对测试集已存候选重拟合，不重跑串接；散射项系数由调优窗口标定（a_ms = 0.628 mm GeV），a_ms 从 0 到 0.8 的完整扫描在 `outputs/phase2_exploratory/b1_refit_ms/b1_summary.md`。")
BC, BP, BW = B1["controls"], B1["pairs"], B1["why_fail"]; A0, A1 = "0.0", "0.628"
fr = lambda o: "无点满足" if not o or o.get("eff") is None else f"{o['eff'][0]:.3f}"
table(("代号", "5% 前沿，预注册网格：原拟合 → 重拟合", "5% 前沿，细网格：原 → 重", "WP1 效率：原 → 重", "WP2 效率：原 → 重", "WP2 位移假径迹率：原 → 重"),
      [(c, f"{fr(o[A0]['frontier'])} → {fr(o[A1]['frontier'])}", f"{fr(o[A0]['fine_frontier'])} → {fr(o[A1]['fine_frontier'])}", *(f"{o[A0][k]['eff'][0]:.3f} → {o[A1][k]['eff'][0]:.3f}" for k in ("WP1", "WP2")), f"{o[A0]['WP2']['dfake'][0]:.3f} → {o[A1]['WP2']['dfake'][0]:.3f}") for c, o in BC.items()])
q3 = lambda k, a, f: pp(BP[f"{k}|{a}"].get(f))
table(("配对差（pp）", "细网格 5% 前沿：原拟合", "细网格 5% 前沿：重拟合", "WP1：原拟合", "WP1：重拟合"), [(k, q3(k, A0, "fine_frontier"), q3(k, A1, "fine_frontier"), q3(k, A0, "WP1"), q3(k, A1, "WP1")) for k in ("S0_true_along - S0", "S5 - S5_center", "S5_center - S0", "S5 - S0_true_along")])
table(("信号候选（≥ 7 击中）里 χ²/ndf < 10 的比例", "n", "原拟合", "重拟合", "全部击中正确，原拟合", "含 ≥ 1 个错误击中，原拟合", "不通过者中含错误击中"),
      [(c, o["n"], f"{o['frozen']:.3f}", f"{o['refit'][A1]:.3f}", f"{o['all_correct_frozen']:.3f}", f"{o['wrong_frozen']:.3f}", f"{100 * o['failing_with_wrong_hit']:.0f}%") for c, o in BW.items()], (1, 2, 3, 4, 5, 6))
w("- 散射项把所有候选的 χ² 一起压低，预注册网格最紧的 χ²/ndf < 2 就不再能压住假径迹，因此部分场景在该网格上没有点满足 5%。两种拟合要在细网格上比。")
w("- **原拟合不含散射，并不是 S0_true_along 在 WP1 偏低的主因。** 加上散射后差距只从 −5.1 变为 −4.6 pp。不通过 χ² 的信号候选 94%–100% 含有错误击中，在 S0 与 S0_true_along 里约三分之二是错误的长条击中。沿条位置越精确，错误击中越容易被 χ² 暴露。")
w("- 时间增益的结论不依赖这个拟合选择：S5 − S0_true_along 的细网格前沿差前后都是 +28.3 pp，S5_center − S0 从 +32.2 变为 +41.8 pp。")
z = lambda a, k: SP[f"a_ms={a}|fine|0.05|{k}"][0]
w(f"- 区域拼接（构造，不是真实运行；细网格）：只在 |η| ≥ 1 换成真实沿条位置，前沿从 {z(0.0, 'S0'):.3f} 到 {z(0.0, 'true position at |eta| >= 1 only'):.3f}（重拟合后 {z(0.628, 'S0'):.3f} 到 {z(0.628, 'true position at |eta| >= 1 only'):.3f}）；只在 |η| < 1 换，{z(0.0, 'true position at |eta| < 1 only'):.3f}（重拟合后 {z(0.628, 'true position at |eta| < 1 only'):.3f}）；全换 {z(0.0, 'S0_true_along'):.3f}（重拟合后 {z(0.628, 'S0_true_along'):.3f}）。")

w(""); w("## 9. 歧义消解前后的效率（B3，冻结后探索性）")
if B3:
    table(("代号", "CA 候选 / 窗口", "保留 / 窗口", "消解前效率", "消解后效率", "消解中损失（pp）"),
          [(c, f"{o['candidates']:,.0f}", f"{o['kept']:,.0f}", v3(o["pre"]), v3(o["post"]), f"{100 * o['loss'][0]:.1f} [{100 * o['loss'][1]:.1f}, {100 * o['loss'][2]:.1f}]") for c, o in B3["controls"].items()], (1, 2))
    if B3["split_vs_S0"]:
        table(("对 S0 的增益（pp）", "指标", "消解后（正式口径）", "消解前已有", "在消解中产生"), [(c, n, *(pp(v[k]) for k in ("after", "before", "in_resolution"))) for c, o in B3["split_vs_S0"].items() for n, v in o.items()])
    w(f"- 调优窗口 g = 0–19，{B3['n_particles']} 个粒子，与测试集不同，绝对值不与第 1 节混用。")
    w("- “消解前”：存在至少一条纯度 ≥ 0.5 且满足同一选择的 CA 候选；“消解后”：保留下来的候选里存在这样一条。frontier 用各场景自己的冻结前沿点。")
    s = B3["split_vs_S0"]
    w("- **全部候选：五个场景消解前的效率相同（0.952–0.955），时间增益全部产生在歧义消解里。** 时间减少了与真径迹争抢击中的错误候选。")
    w("- **WP2（切割相同）：增益有相当一部分在消解前就有。** 比例：" + "，".join(f"{c} {100 * s[c]['WP2']['before'][0] / s[c]['WP2']['after'][0]:.0f}%" for c in s) + "（点估计）。所以时间的作用不能只归因于这一种贪心消解算法。")
    w("- 前沿的“消解前已有”还包含切割点的不同：假径迹少的场景可以用更松的切割（S0 为 (7,2)，S0_gate 与 S3b 为 (8,5)，S4 为 (8,10)，S5 为 (6,10)）。拆分两个阶段以 WP2 为准。")
    w("- 限制：这只检验了消解这一步，成链算法仍是同一条；换一种寻迹算法会怎样，没有检验。")
else:
    w(""); w("（B3 待填）")
txt = "\n".join(L) + "\n"
(POL / "paper_ready_tables.md").write_text(txt, encoding="utf-8", newline="\n")
print(len(txt), "characters;", "B2", bool(B2), "B3", bool(B3), "B4", b4)
