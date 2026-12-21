"""R97：文脈なしの査読への対応、記録の集計 B1〜B9（sni-slam の環境、ブランチ `exp/r97`、`exp/r95` から）。**回す前に commit する。新しい位置合わせは回さない。**
記録の候補を採点し直すのは B6 だけ（R79 と同じ採点）。B10（図）は `r97_figs.py`。

母集団：表 4（R71・R85・R87・R90 N8 と同じ 1,370 試行、`r85.files()`）。違うときは各表に書く。
誤差：`r41_rescore.per_trial(T, P, G, Ω, None)`。主の境界 e_R < 45°・e_Ω < 1.0 m、厳しい境界 10°・0.3 m（R90 N8 と同じ）。
G・Ω：Building A は `r49_score.truth("real", t)` の G1・Ω、CRASLAB は G_C と `refs/omega_<参照>.npy`（R85・R90 と同じ）。
時点（記録の候補）：g0 ＝ `diag.gen`（短い ICP の前の 16）、g ＝ `diag.short`（短い ICP の後の 16）、p ＝ `diag.selected_pre_icp`（絞り込みで選んだ 4、通常の ICP の前。
  記録にある系列だけ）、a ＝ `diag.after_icp`（通常の ICP の後の 4）、f ＝ `T_est`。3 段階は R87 の規則（f、s ＝ g、a）。
B4 の範囲：Building A は R76 §5・R79 と同じ（`r76.m3_range(E)`：参照の床の区画（R66 `cells_E2`・`cells_E3`、0.25 m）の和から 0.35 m 以内）、
  CRASLAB は参照の部屋の箱（R68 §2-1 を 0.35 m 広げたもの、R2d は R2）。Ω の点を G で置いて範囲の内側の点だけを使う。
使い方：python r97.py [b1 b2 b3 b4 b5 b6 b7 b8 b9]（引数なしで全部。最初に記録を読む）
出力：`~/rizu/r97_data/`、Vault `Reports/assets/r97/`
"""
import csv, json, math, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52", "Registration/scripts/r60", "Registration/scripts/r66",
          "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r71", "Registration/scripts/r72", "Registration/scripts/r76",
          "Registration/scripts/r79", "Registration/scripts/r85"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402
import r85                                                      # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r97_data"; OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r97"
BOUNDS = {"main": (45.0, 1.0), "strict": (10.0, 0.3)}
STAGES = ("gen", "short", "selected_pre_icp", "after_icp")
CL = ("success", "generation", "pruning", "selection")
RES = {}


def files_all():
    """表 4 の 1,370 試行（`r85.files()`）と、R68 と R69 が重なる 4 組（B7 だけで使う。src = r68_overlap）"""
    jobs = list(r85.files())
    for (S, n) in sorted(r85.OVER68):
        jobs.append(("CRASLAB", "r68_overlap", S, n, "%s/r68_data/results/%s_%s.json" % (H, S, n)))
    return jobs


def truth_of(data, w, x1, x2):
    from regbim import metrics
    if data == "M3":
        from r49_score import truth
        import r76 as R76
        Gs, om, _ = truth("real", x2); G = np.asarray(Gs["1"]); ins = R76.m3_range(x2.split("__")[1]); inside = lambda Y: ins(Y[:, :2])
    else:
        G = X.GC(); base = "r68" if w == "r68_overlap" else w; om = np.load("%s/%s_data/refs/omega_%s.npy" % (H, base, x1))
        box = X.box("R2" if x1 == "R2d" else x1); inside = lambda Y: X.inbox(Y, box)
    m = inside(metrics.apply_sim3(G, om))
    return G, om, om[m], int(m.sum())


def cls3(t):
    g, s, a, f = t
    return "success" if f else "generation" if not s else "pruning" if not a else "selection"


def job(a):
    from r41_rescore import per_trial
    data, w, x1, x2, path = a; rows = json.load(open(path))["rows"]
    G, om, om_in, n_in = truth_of(data, w, x1, x2); out = []
    for k in range(10):
        r = rows[str(k)]; P = np.asarray(r["P"]); d = r["diag"]
        row = {"data": data, "src": w, "a1": x1, "a2": x2, "k": k, "time_s": r.get("time_s"), "n_omega": int(len(om)), "n_omega_in": n_in,
               "has_pre": bool(d.get("selected_pre_icp"))}
        for on, o in (("all", om), ("in", om_in)):
            es = {st: [per_trial(np.asarray(T), P, G, o, None) for T in (d.get(st) or [])] for st in STAGES}
            ef = per_trial(np.asarray(r["T_est"]), P, G, o, None)
            for bn, (bR, bO) in BOUNDS.items():
                ok = lambda e: bool(e["v"] and e["eR"] < bR and e["eO"] < bO)   # noqa: E731
                fl = {st: (any(ok(e) for e in es[st]) if es[st] else None) for st in STAGES}
                fl["final"] = ok(ef)
                row["%s_%s" % (on, bn)] = fl
                row["%s_%s_class" % (on, bn)] = cls3((fl["gen"], fl["short"], fl["after_icp"], fl["final"]))
            row["%s_final" % on] = {"v": bool(ef["v"]), "eR": float(ef["eR"]), "eO": float(ef["eO"]), "q": float(ef["q"])}
        if row["has_pre"]:   # 絞り込みの 4 は短い ICP の 16 の部分集合か
            sh = np.asarray(d["short"]); row["pre_subset_maxdiff"] = float(max(np.abs(sh - np.asarray(T)).reshape(len(sh), -1).max(1).min() for T in d["selected_pre_icp"]))
        out.append(row)
    return out


def load_rows():
    p = OUT + "/trials.json"
    if os.path.exists(p):
        return json.load(open(p))["rows"]
    t0 = time.time()
    with Pool(10) as pool:
        rows = [r for part in pool.map(job, files_all(), chunksize=1) for r in part]
    json.dump({"rows": rows, "time_s": time.time() - t0}, open(p, "w"), default=float)
    return rows


def series_of(r):
    if r["data"] == "M3":
        return "Building A 先頭の窓と全フレーム" if r["src"] == "head" else "Building A 最後の窓"
    return {"r69": "CRASLAB 隣の部屋の系列（R69）", "r68": "CRASLAB 切り出しと追加（R68、重なりを除く）", "r68_overlap": "CRASLAB R68 と R69 の重なり（表 4 の外）"}[r["src"]]


def pop(rows):
    return [r for r in rows if r["src"] != "r68_overlap"]


def groups(rows):
    P = pop(rows)
    return [("Building A 先頭の窓と全フレーム", [r for r in P if r["data"] == "M3" and r["src"] == "head"]), ("Building A 最後の窓", [r for r in P if r["data"] == "M3" and r["src"] == "tail"]),
            ("Building A 計", [r for r in P if r["data"] == "M3"]), ("CRASLAB 隣の部屋の系列（R69）", [r for r in P if r["data"] == "CRASLAB" and r["src"] == "r69"]),
            ("CRASLAB 切り出しと追加（R68、重なりを除く）", [r for r in P if r["data"] == "CRASLAB" and r["src"] == "r68"]), ("CRASLAB 計", [r for r in P if r["data"] == "CRASLAB"])]


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def write_csv(name, rows):
    with open(OUTD + "/" + name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


# ---------------- B1 ----------------
def b1(rows):
    md = []; js = {}
    chk = {"population": len(pop(rows)), "pre_subset_maxdiff": max((r.get("pre_subset_maxdiff", 0.0) for r in rows if r["has_pre"]), default=None)}
    # R90 N8 との照合（主・厳しいの 3 段階）
    n8 = {(x["series"], x["bounds"]): x for x in json.load(open("/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r90/numbers.json"))["N8"]["table"]}
    EN = {"Building A 先頭の窓と全フレーム": "Building A beginning subsets and full recordings", "Building A 最後の窓": "Building A ending subsets", "Building A 計": "Building A total",
          "CRASLAB 隣の部屋の系列（R69）": "CRASLAB adjacent-room series (R69)", "CRASLAB 切り出しと追加（R68、重なりを除く）": "CRASLAB target crops excluding overlap (R68)", "CRASLAB 計": "CRASLAB total"}
    mism = 0
    for name, x in groups(rows):
        for bn in BOUNDS:
            c = Counter(r["all_%s_class" % bn] for r in x); ref = n8[(EN[name], bn)]
            mism += sum(c[k] != ref[k] for k in CL)
    chk["vs_r90_n8_mismatch_cells"] = mism
    for bn in BOUNDS:
        md += ["", "#### B1 時点の間の遷移（%s の境界、Ω は全点）" % ("主" if bn == "main" else "厳しい"), "",
               "各セルは 1→1 / 1→0（失う）/ 0→1（戻る）/ 0→0。1 ＝ その時点の候補に基準内が 1 つ以上ある。p の列は p の記録がある試行だけ（試行の数を括弧に）", ""]
        head = ["系列", "試行", "g0 → g（短い ICP）", "g → a（絞り込みと通常の ICP）", "g → p（絞り込み）", "p → a（通常の ICP）", "a → f（選択）"]; tab = []
        for name, x in groups(rows):
            def tr(a_, b_, xs):
                c = Counter((bool(r["all_%s" % bn][a_]), bool(r["all_%s" % bn][b_])) for r in xs)
                return "%d / %d / %d / %d" % (c[(True, True)], c[(True, False)], c[(False, True)], c[(False, False)])
            xp = [r for r in x if r["has_pre"]]
            tab.append([name, len(x), tr("gen", "short", x), tr("short", "after_icp", x), ("%s（%d）" % (tr("short", "selected_pre_icp", xp), len(xp))) if xp else "記録なし",
                        ("%s（%d）" % (tr("selected_pre_icp", "after_icp", xp), len(xp))) if xp else "記録なし", tr("after_icp", "final", x)])
        md += md_table(head, tab)
        md += ["", "#### B1 作成で失った試行（f = 0・g = 0）の内訳（%s の境界）" % ("主" if bn == "main" else "厳しい"), ""]
        tab = []
        for name, x in groups(rows):
            gl = [r for r in x if r["all_%s_class" % bn] == "generation"]
            n0 = sum(not r["all_%s" % bn]["gen"] for r in gl); n1 = sum(bool(r["all_%s" % bn]["gen"]) for r in gl)
            tab.append([name, len(x), len(gl), n0, n1])
        md += md_table(["系列", "試行", "作成で失った", "短い ICP の前（g0）から無かった", "短い ICP の前にあり短い ICP の後に無い（g0 = 1・g = 0）"], tab)
        js[bn] = tab
    RES["B1"] = {"check": chk}
    return md


# ---------------- B2 ----------------
def b2(rows):
    md = []; out = []
    keyf = lambda r: (r["data"], r["src"], r["a1"], r["a2"])   # noqa: E731
    by = defaultdict(list)
    for r in pop(rows):
        by[keyf(r)].append(r)
    for (data, src, a1, a2), x in by.items():
        row = {"データ": "Building A" if data == "M3" else "CRASLAB", "系列": series_of(x[0])}
        if data == "M3":
            sc, E = a2.split("__"); row.update({"スキャン": sc, "参照": E, "割合": a1.replace("p", "."), "部屋": "", "ρ": "", "ρ_N または追加": ""})
        else:
            row.update({"スキャン": "", "参照": "", "割合": "", "部屋": a1})
            if "_n" in a2:
                q, qn = a2.split("_n"); row.update({"ρ": q[1:].replace("p", "."), "ρ_N または追加": qn.replace("p", ".")})
            elif a2.startswith("q"):
                q, ad = a2.split("_"); row.update({"ρ": q[1:].replace("p", "."), "ρ_N または追加": ad})
            else:
                row.update({"ρ": "", "ρ_N または追加": a2})
        row["試行"] = len(x)
        for bn in BOUNDS:
            c = Counter(r["all_%s_class" % bn] for r in x)
            for k in CL:
                row["%s_%s" % ({"main": "主", "strict": "厳"}[bn], {"success": "成功", "generation": "作成", "pruning": "絞り込み", "selection": "選択"}[k])] = c[k]
        out.append(row)
    write_csv("b2_conditions.csv", out)
    md += ["", "#### B2 条件ごとの件数の要約（主の境界。条件 ＝ スキャン × 参照 × 割合、または部屋 × ρ × ρ_N（追加）。各条件 10 試行）", ""]
    tab = []
    for name in ("Building A 先頭の窓と全フレーム", "Building A 最後の窓", "CRASLAB 隣の部屋の系列（R69）", "CRASLAB 切り出しと追加（R68、重なりを除く）"):
        x = [r for r in out if r["系列"] == name]; s = [r["主_成功"] for r in x]
        tab.append([name, len(x), sum(r["試行"] for r in x), sum(v == 0 for v in s), sum(v == 10 for v in s), sum(0 < v < 10 for v in s),
                    sum(r["主_作成"] for r in x), sum(r["主_絞り込み"] for r in x), sum(r["主_選択"] for r in x),
                    sum(r["主_作成"] > 0 for r in x), sum(r["主_絞り込み"] > 0 for r in x), sum(r["主_選択"] > 0 for r in x)])
    for lab, ns in (("Building A 計", ("Building A 先頭の窓と全フレーム", "Building A 最後の窓")), ("CRASLAB 計", ("CRASLAB 隣の部屋の系列（R69）", "CRASLAB 切り出しと追加（R68、重なりを除く）"))):
        t = [r for r in tab if r[0] in ns]; tab.append([lab] + [sum(r[i] for r in t) for i in range(1, 12)])
    md += md_table(["系列", "条件", "試行", "成功 0/10 の条件", "成功 10/10 の条件", "その間の条件", "作成", "絞り込み", "選択", "作成で失った試行がある条件", "絞り込みで…", "選択で…"], tab)
    md += ["", "#### B2 失った試行の条件への集まり（主の境界）：段階ごとに、失った試行の多い順の条件で、その段階の件数の半分に届くまでの条件の数", ""]
    tab = []
    for name in ("Building A 計", "CRASLAB 計"):
        x = [r for r in out if r["データ"] == name.split(" 計")[0]]
        for k in ("作成", "絞り込み", "選択"):
            v = sorted((r["主_" + k] for r in x), reverse=True); tot = sum(v); acc = 0; n = 0
            for vv in v:
                if acc * 2 >= tot:
                    break
                acc += vv; n += 1
            tab.append([name, k, tot, sum(vv > 0 for vv in v), n, v[0] if v else 0])
    md += md_table(["データ", "段階", "失った試行", "1 件以上ある条件", "半分に届くまでの条件の数", "最も多い条件の件数"], tab)
    RES["B2"] = {"n_conditions": len(out)}
    return md


# ---------------- B3 ----------------
def b3(rows):
    md = ["", "#### B3 評価用の配置の残差（記録にあるもの）", ""]
    cs = json.load(open("Registration/output/diag/criterion_spread.json")); tab = []
    for sc in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
        s = cs["scenes"][sc]; g1 = next(x for x in s["results"] if x["id"] == 1); p0 = s["p0_disp_vs_1"]
        tab.append([sc, "%.3f" % g1["fitness"], "%.4f" % g1["inlier_rmse"], "%.4f" % max(v for k2, v in p0.items() if k2 != "1"),
                    " / ".join("%s: %.3f" % (k2, v) for k2, v in sorted(p0.items()) if k2 != "1")])
    md += ["Building A（表 4 の 4 スキャン）：G1 ＝ `Registration/output/diag/criterion_spread.json` の id 1（点対面 ICP、ゲート 0.30/0.15/0.08 m、voxel 0.03 m）。"
           "ほかの作り方 id 2〜6 との差 ＝ 同じ記録の `p0_disp_vs_1`（m）", ""]
    md += md_table(["スキャン", "G1 の fitness", "G1 の inlier RMSE（m）", "id 2〜6 との差の最大（m）", "id 2〜6 との差"], tab)
    g = json.load(open(H + "/craslab/r67b.json"))
    md += ["", "CRASLAB：G_C ＝ `~/rizu/craslab/r67b.json`（R67b、点対面 ICP 3 段）", ""]
    md += md_table(["段（対応の上限 m）", "fitness", "inlier RMSE（m）"], [[s["max_corr"], "%.4f" % s["fitness"], "%.4f" % s["inlier_rmse"]] for s in g["stages"]])
    md += ["", "G_C の後の距離：点群の壁 → IFC の中央値 %.4f m・90%% %.4f m、IFC（点群の外接箱の中）→ 点群の中央値 %.4f m・90%% %.4f m" %
           (g["pc_to_ifc"]["wall"]["median"], g["pc_to_ifc"]["wall"]["p90"], g["ifc_to_pc"]["all"]["median"], g["ifc_to_pc"]["all"]["p90"])]
    md += ["", "Building A の部分集合（先頭・最後の窓、割合）ごとの評価用の配置の残差：記録なし。どの部分集合もスキャンごとに同じ G1 を使う（`r49_score.truth(\"real\", t)` は t のスキャン名だけで決まる）"]
    return md


# ---------------- B4 ----------------
def b4(rows):
    md = ["", "#### B4 Ω を BIM の範囲の内側の点に限って数え直した 3 段階（Ω の全点との比較）", ""]
    tab = []
    for name, x in groups(rows):
        for bn in BOUNDS:
            ca = Counter(r["all_%s_class" % bn] for r in x); ci = Counter(r["in_%s_class" % bn] for r in x)
            ch = sum(r["all_%s_class" % bn] != r["in_%s_class" % bn] for r in x)
            tab.append([name, {"main": "主", "strict": "厳しい"}[bn], len(x), " / ".join(str(ca[k]) for k in CL), " / ".join(str(ci[k]) for k in CL), ch])
    md += md_table(["系列", "境界", "試行", "Ω 全点：成功 / 作成 / 絞り込み / 選択", "範囲の内側の Ω：成功 / 作成 / 絞り込み / 選択", "段階が変わった試行"], tab)
    md += ["", "Ω の点の数（範囲の内側 / 全点）", ""]
    seen = {}
    for r in pop(rows):
        key = (r["data"], r["a2"].split("__")[0] + " " + r["a2"].split("__")[1] if r["data"] == "M3" else r["a1"])
        seen[key] = (r["n_omega_in"], r["n_omega"])
    md += md_table(["データ", "スキャン・参照 / 参照の部屋", "内側", "全点", "割合"], [[k[0].replace("M3", "Building A"), k[1], v[0], v[1], "%.3f" % (v[0] / v[1])] for k, v in sorted(seen.items())])
    chg = Counter((series_of(r), r["all_main_class"], r["in_main_class"]) for r in pop(rows) if r["all_main_class"] != r["in_main_class"])
    md += ["", "主の境界で段階が変わった試行の内訳", ""] + (md_table(["系列", "Ω 全点", "範囲の内側の Ω", "試行"], [[a, b, c, n] for (a, b, c), n in sorted(chg.items())]) if chg else ["なし"])
    return md


# ---------------- B5 ----------------
def b5(rows):
    md = ["", "#### B5 成功した試行の最終の誤差（Ω 全点）：中央値〔25%, 75%〕と最大", ""]
    tab = []
    def q(v, f):
        return (f + "〔" + f + ", " + f + "〕") % (np.median(v), np.percentile(v, 25), np.percentile(v, 75)) if v else "—"
    for name, x in groups(rows):
        for bn in BOUNDS:
            s = [r["all_final"] for r in x if r["all_%s_class" % bn] == "success"]
            eR = [e["eR"] for e in s]; eO = [e["eO"] for e in s]; qq = [e["q"] for e in s]
            tab.append([name, {"main": "主", "strict": "厳しい"}[bn], len(s), q(eR, "%.2f"), ("%.2f" % max(eR)) if eR else "—", q(eO, "%.3f"), ("%.3f" % max(eO)) if eO else "—", q(qq, "%.4f")])
    md += md_table(["系列", "境界", "成功", "e_R（°）", "e_R の最大", "e_Ω（m）", "e_Ω の最大", "縮尺の相対誤差 q"], tab)
    return md


# ---------------- B6 ----------------
B6_TRIALS = [("M3 R52", ("0p4", "m3_cor_c__E3"), 2), ("M3 R52", ("0p6", "m3_cor_c__E3"), 8), ("M3 R52", ("0p8", "m3_cor_c__E2"), 7),
             ("M3 R66", ("0p6", "m3_cor_d__E3"), 3), ("M3 R66", ("0p8", "m3_cor_d__E2"), 6), ("M3 R66", ("0p8", "m3_cor_d__E2"), 8),
             ("CRASLAB R69", ("R2", "q0p75_n0p25"), 3), ("CRASLAB R69", ("R2", "q0p75_n0p5"), 3), ("CRASLAB R68", ("R2", "q0p75_dif"), 4),
             ("CRASLAB R72b", ("R2", "q0p75_dif"), 9), ("CRASLAB R72b", ("R2", "q0p75_p3_B0A2"), 9)]


def b6_job(a):
    """R79 の job と同じ採点を、指定した試行だけに（分類は問わない）"""
    import r79
    from regbim import metrics, preprocess
    from r41_rescore import per_trial
    data, key, ks = a
    cfg, src, dst, recs, G, om, inside, c = r79.setup(data, key); th = float(cfg["semantic_icp"]["max_corr_dist"])
    dp = preprocess.prepare(dst, cfg); insrc = inside(metrics.apply_sim3(G, src.points)); n_removed = int((~insrc).sum())
    variants = {"1": np.ones(len(insrc), bool), "2": insrc}
    for s in range(5):
        m = np.ones(len(insrc), bool); m[np.random.default_rng(s).choice(len(insrc), n_removed, replace=False)] = False; variants["3_s%d" % s] = m
    out = []
    for k in ks:
        r = recs[str(k)]; P = np.asarray(r["P"]); Ts = [np.asarray(T) for T in r["diag"]["after_icp"]]
        es = [per_trial(T, P, G, om, None) for T in Ts]; ok = [bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0) for e in es]
        fin = per_trial(np.asarray(r["T_est"]), P, G, om, None)
        rec_scores = np.asarray(r["diag"]["scores"], float); rec_top = int(np.argsort(-rec_scores, kind="stable")[0])
        row = {"source": data, "input": "|".join(key), "k": k, "n_src": int(len(insrc)), "n_removed": n_removed, "r_out": float(n_removed / len(insrc)), "ok": ok,
               "record_top": rec_top, "final_ok": bool(fin["v"] and fin["eR"] < 45 and fin["eO"] < 1.0), "final_eq_after_top": bool(np.array_equal(np.asarray(r["T_est"]), Ts[rec_top])), "variants": {}}
        for vn, m in variants.items():
            sp = preprocess.prepare(metrics.transform_cloud(r79.subset(src, m) if vn != "1" else src, P), cfg)
            sc = np.array([float(metrics.class_inlier_ratio(sp, dp, T, th)) for T in Ts]); top = int(np.argsort(-sc, kind="stable")[0])
            okm = [sc[i] for i in range(4) if ok[i]]; ngm = [sc[i] for i in range(4) if not ok[i]]
            row["variants"][vn] = {"scores": sc.tolist(), "top": top, "top_ok": ok[top], "best_ok": (max(okm) if okm else None), "best_notok": (max(ngm) if ngm else None)}
            if vn == "1":
                inside_q = inside(metrics.apply_sim3(G @ np.linalg.inv(P), sp.points)); row["cands"] = []
                for i, T in enumerate(Ts):
                    ni, no, tot = r79.breakdown(sp, dp, T, th, inside_q); row["cands"].append({"cand": i, "ok": ok[i], "score": float(sc[i]), "numerator_inside": ni, "numerator_outside": no, "denominator": tot})
        row["reproduced"] = row["variants"]["1"]["top"] == rec_top
        row["record_scores_maxdiff"] = float(np.abs(np.asarray(row["variants"]["1"]["scores"]) - rec_scores).max())
        out.append(row)
    return out


def b6(rows):
    p = OUT + "/b6_rows.json"
    if not os.path.exists(p):
        by = defaultdict(list)
        for d, key, k in B6_TRIALS:
            by[(d, key)].append(k)
        with Pool(8) as pool:
            new = [r for part in pool.map(b6_job, [(d, key, ks) for (d, key), ks in by.items()], chunksize=1) for r in part]
        json.dump({"rows": new}, open(p, "w"), indent=1, default=float)
    new = json.load(open(p))["rows"]
    old = [r for r in json.load(open(H + "/r79_data/rows.json"))["rows"] if r["record_class"] == "select"]
    md = ["", "#### B6 選択の失敗 96 試行（R79 の 85 ＋ ここで採点した 11）：最後の 4 候補を固定して採点し直した結果", "",
          "採点は R79 と同じ（`r79.setup`・`class_inlier_ratio`、0.3 m）。(2) 範囲の内側の点だけ、(3) 同じ数を無作為に除く（種 0〜4）。11 試行は R87 §3 やること 3 の表の試行（新の規則で選択、旧の規則で作成、g s a f = F T T F）", ""]
    def summ(x, s3key):
        rep = [r for r in x if r["reproduced"]]; s3 = [sum(r["variants"]["3_s%d" % s]["top_ok"] for r in rep) for s in range(5)]
        return [len(x), len(rep), sum(r["variants"]["2"]["top_ok"] for r in rep), "%d（%d〜%d）" % (int(np.median(s3)), min(s3), max(s3))]
    tab = []
    for dn, pre in (("Building A", "M3"), ("CRASLAB", "CRASLAB")):
        o = [r for r in old if r["data"] == pre]; n = [r for r in new if r["source"].startswith(pre)]
        tab.append([dn, "R79 の 85"] + summ(o, "")); tab.append([dn, "ここの 11"] + summ(n, "")); tab.append([dn, "計"] + summ(o + n, ""))
    md += md_table(["データ", "対象", "試行", "(1) で記録の選択を再現", "(2) で正しい候補が 1 位", "(3) で正しい候補が 1 位（中央値と範囲）"], tab)
    md += ["", "ここの 11 試行", ""]
    t2 = []
    for r in new:
        v = r["variants"]
        t2.append([r["source"], r["input"], r["k"], int(r["reproduced"]), "".join(str(int(x)) for x in r["ok"]), r["record_top"], int(v["1"]["top_ok"]), int(v["2"]["top_ok"]),
                   "".join(str(int(v["3_s%d" % s]["top_ok"])) for s in range(5)), "%.4f" % v["1"]["best_ok"] if v["1"]["best_ok"] is not None else "—",
                   "%.4f" % v["1"]["best_notok"] if v["1"]["best_notok"] is not None else "—", "%.4f" % v["2"]["best_ok"] if v["2"]["best_ok"] is not None else "—",
                   "%.4f" % v["2"]["best_notok"] if v["2"]["best_notok"] is not None else "—", "%.3f" % r["r_out"], "%.1e" % r["record_scores_maxdiff"], int(r["final_eq_after_top"])])
    md += md_table(["出どころ", "入力", "k", "(1) 再現", "4 候補の基準内", "記録の 1 位", "(1) 1 位が正しい", "(2) 1 位が正しい", "(3) 種 0〜4", "(1) 正しい候補の最高点", "(1) 正しくない最高点",
                    "(2) 正しい候補の最高点", "(2) 正しくない最高点", "r_out", "記録の得点との差の最大", "T_est ＝ 記録の 1 位"], t2)
    # P4（R79 と同じ比べ方）
    cands79 = list(csv.DictReader(open("/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r79/candidates.csv", encoding="utf-8-sig")))
    def p4_of_old(r):
        # candidates.csv に出どころの列が無い（R68 と R72b の R2|q0p75_dif は入力名・k が同じ）。4 候補の組を得点で rows.json の (1) と突き合わせる
        cs = [c for c in cands79 if c["data"] == r["data"] and c["input"] == r["input"] and int(c["k"]) == r["k"]]
        blocks = [cs[i:i + 4] for i in range(0, len(cs), 4)]
        want = r["variants"]["1"]["scores"]
        hit = [b for b in blocks if len(b) == 4 and max(abs(float(c["score"]) - want[int(c["cand"])]) for c in b) < 1e-9]
        assert len(hit) == 1, (r["source"], r["input"], r["k"], len(blocks), len(hit))
        cs = hit[0]
        sel = next(c for c in cs if int(c["cand"]) == r["record_top"]); okc = [c for c in cs if c["ok"] == "True"]
        best = max(okc, key=lambda c: float(c["score"]))
        return sel, best
    exc = []; p4c = Counter()
    for r in old:
        if not r["reproduced"]:
            continue
        sel, best = p4_of_old(r); ok_ = int(best["numerator_inside"]) > int(sel["numerator_inside"]) and int(sel["numerator_outside"]) > int(best["numerator_outside"])
        p4c[(r["data"], "R79", ok_)] += 1
        if not ok_:
            exc.append([r["source"], r["input"], r["k"], sel["cand"], "%.4f" % float(sel["score"]), sel["numerator_inside"], sel["numerator_outside"], best["cand"], "%.4f" % float(best["score"]),
                        best["numerator_inside"], best["numerator_outside"], sel["denominator"]])
    for r in new:
        if not r["reproduced"]:
            continue
        sel = r["cands"][r["record_top"]]; okc = [c for c in r["cands"] if c["ok"]]; best = max(okc, key=lambda c: c["score"])
        ok_ = best["numerator_inside"] > sel["numerator_inside"] and sel["numerator_outside"] > best["numerator_outside"]
        p4c[(r["source"].split()[0], "new", ok_)] += 1
        if not ok_:
            exc.append([r["source"], r["input"], r["k"], sel["cand"], "%.4f" % sel["score"], sel["numerator_inside"], sel["numerator_outside"], best["cand"], "%.4f" % best["score"],
                        best["numerator_inside"], best["numerator_outside"], sel["denominator"]])
    md += ["", "P4（R79 と同じ：選ばれた候補と、正しい候補のうち (1) の得点が最も高いもの。内側の一致の数は正しい候補が上、外側の一致の数は選ばれた候補が上）", ""]
    md += md_table(["データ", "対象", "当てはまる", "当てはまらない"], [[d.replace("M3", "Building A"), {"R79": "R79 の 85", "new": "ここの 11"}[w], p4c[(d, w, True)], p4c[(d, w, False)]]
                                                              for d in ("M3", "CRASLAB") for w in ("R79", "new")])
    md += ["", "P4 に当てはまらない試行の得点の内訳（(1)、分子 ＝ 同じクラスの参照の点が 0.3 m 以内にある source の点の数、内側・外側は正解の配置で範囲の内か外か）", ""]
    md += md_table(["出どころ", "入力", "k", "選ばれた候補", "得点", "内側の一致", "外側の一致", "正しい候補（最高点）", "得点", "内側の一致", "外側の一致", "分母"], exc)
    RES["B6"] = {"new_reproduced": sum(r["reproduced"] for r in new), "new_record_scores_maxdiff": max(r["record_scores_maxdiff"] for r in new)}
    return md


# ---------------- B7 ----------------
def b7(rows):
    md = ["", "#### B7-1 STSL の 5 回（R55、条件 A、`~/rizu/r55_data/trials.json` の `stsl_run1`〜`stsl_run5`）の成功の数（各 40 試行、主の線 = R55 `r55_score.ok`）", ""]
    r55 = json.load(open(H + "/r55_data/trials.json"))["rows"]
    okf = lambda e: bool(e is not None and e["v"] and e["eR"] < 45.0 and e["eO"] < 1.0)   # noqa: E731
    tab = []
    for E in ("E2", "E3"):
        for f in ("1p0", "0p6"):
            cells = []
            for m in ("stsl", "stsl_run1", "stsl_run2", "stsl_run3", "stsl_run4", "stsl_run5"):
                x = [r for r in r55 if r["method"] == m and r["cond"] == "A" and r["ref"] == E and r["f"] == f]
                cells.append("%d / %d / %d（%d）" % (sum(okf(r["raw"]) for r in x), sum(okf(r["refined"]) for r in x), sum(bool(r["no_candidate"]) for r in x), len(x)))
            tab.append([E, f.replace("p", ".")] + cells)
    md += ["各セル：調整前の成功 / 共通の調整の後の成功 / 推定なし（試行）。`stsl` は R55 の主の値（run 1）", ""]
    md += md_table(["参照", "f", "stsl（主）", "run 1", "run 2", "run 3", "run 4", "run 5"], tab)
    # ρ_N ごと（R69 の格子）
    g = [r for r in pop(rows) if r["data"] == "CRASLAB" and r["src"] == "r69" and "_n" in r["a2"]]
    md += ["", "#### B7-2 隣の部屋の系列（R69 の格子、400 試行）：ρ_N ごと（参照 R1・R2 と ρ 0.60〜1.00 をまとめる）、主の境界", ""]
    tab = []
    for qn in ("0", "0p25", "0p5", "0p75", "1p0"):
        for S in ("R2", "R1", "計"):
            x = [r for r in g if r["a2"].endswith("_n" + qn) and (S == "計" or r["a1"] == S)]; c = Counter(r["all_main_class"] for r in x)
            tab.append([qn.replace("p", "."), S, len(x)] + [c[k] for k in CL])
    md += md_table(["ρ_N", "参照", "試行"] + ["成功", "作成", "絞り込み", "選択"], tab)
    md += ["", "#### B7-3 切り出しの ρ = 0.25 と 1.00（R68 の R2、R69 の R1 の追加の条件と格子）、主の境界", ""]
    tab = []
    for r_ in sorted({(r["src"], r["a1"], r["a2"]) for r in rows if r["data"] == "CRASLAB" and (r["a2"].startswith("q0p25_") or r["a2"].startswith("q1p0_"))}):
        x = [r for r in rows if (r["src"], r["a1"], r["a2"]) == r_]; c = Counter(r["all_main_class"] for r in x)
        tab.append([{"r68": "R68", "r69": "R69", "r68_overlap": "R68（R69 と重なる。表 4 の外）"}[r_[0]], r_[1], r_[2], len(x)] + [c[k] for k in CL])
    md += md_table(["記録", "参照", "入力", "試行", "成功", "作成", "絞り込み", "選択"], tab)
    return md


# ---------------- B8 ----------------
def b8(rows):
    import r49_run as RR, r67_trial as TR
    from regbim import plan_correlate as PC
    md = ["", "#### B8-1 表 A.1 に足す候補の設定（記録の config とコード）", ""]
    cm = RR.config("real", "m3_cor_a__E2", "full"); cc = TR.cfg()
    def g_(c, *ks):
        for k in ks:
            c = c.get(k, {}) if isinstance(c, dict) else {}
        return c if c != {} else "—"
    tab = [["前処理の voxel（m）", g_(cm, "preprocess", "voxel_size"), g_(cc, "preprocess", "voxel_size"), "config `preprocess.voxel_size`"],
           ["法線の半径（m）", g_(cm, "preprocess", "normal_radius"), g_(cc, "preprocess", "normal_radius"), "config `preprocess.normal_radius`"],
           ["法線の近傍の上限", g_(cm, "preprocess", "normal_max_nn"), g_(cc, "preprocess", "normal_max_nn"), "config `preprocess.normal_max_nn`"],
           ["source の点の数（前処理の前）", g_(cm, "source", "n_points"), "入力の PLY の点（200,000）", "config `source.n_points`、CRASLAB は R68 の入力づくり"],
           ["参照の点の数", g_(cm, "reference", "n_points"), "200,000（切り出しの後に 200,000 を越えれば 200,000）", "config `reference.n_points`、R68 prep"],
           ["相関に使う点の上限（役割ごと）", PC.DEFAULTS.get("max_points_per_role", "—"), "同じ", "`plan_correlate.DEFAULTS`"],
           ["ICP の最小対応数", 3, 3, "`semantic_icp.py:130`（対応が 3 未満か重みの和が 1e-9 未満なら更新を止める）"]]
    md += md_table(["設定", "Building A", "CRASLAB", "出典"], tab)
    md += ["", "`plan_correlate.DEFAULTS` の全部：`" + json.dumps(PC.DEFAULTS, default=str) + "`"]
    md += ["", "#### B8-2 1 試行の計算時間（記録の `time_s`、s）：中央値〔25%, 75%〕と最小・最大", ""]
    tab = []
    for name, x in groups(rows):
        t = [r["time_s"] for r in x if r["time_s"] is not None]
        tab.append([name, len(t), "%.0f〔%.0f, %.0f〕" % (np.median(t), np.percentile(t, 25), np.percentile(t, 75)), "%.0f" % min(t), "%.0f" % max(t)])
    md += md_table(["系列", "記録のある試行", "time_s", "最小", "最大"], tab)
    md += ["", "並列の数（記録の実行の条件）：R52・R66・R68・R69 は 10 並列（各スクリプトの `Pool`）。time_s は 1 試行の `register` の経過時間（読み込みを含まない）"]
    return md


# ---------------- B9 ----------------
def b9(rows):
    from scipy.spatial import cKDTree
    md = ["", "#### B9-1 H5a の基準の比", ""]
    n90, n180 = 30, 1; n = n90 + n180
    from scipy.special import comb
    p_le = sum(comb(n, i, exact=True) * (1 / 3) ** i * (2 / 3) ** (n - i) for i in range(n180 + 1))
    md += ["正しい向き以外の向きの仮説は 3 つ（90°・180°・270°）で、90° と 270° の 2 つが四分の一回転、180° の 1 つが半回転。3 つから同じ確率で選ぶとき、その場の取り違えのうち半回転の割合は 1/3、四分の一回転は 2/3", ""]
    md += md_table(["", "四分の一回転（90°・270°）", "半回転（180°）", "計"], [["R72b の 200 試行、対象の部屋 R2・R3 のその場の取り違え（R75 §2-3）", n90, n180, n],
                                                                   ["1/3・2/3 のときの期待値", "%.2f" % (n * 2 / 3), "%.2f" % (n / 3), n]])
    md += ["", "半回転が 1 以下になる確率（二項、n = 31、p = 1/3）：%.2e" % p_le]
    # 自己一致の 90° と 270°
    m = json.load(open(H + "/r72_data/match.json")); md += ["", "#### B9-2 自己一致の 90° と 270° の窓の最大の違い（R72 `match.json`、許容 0.30 m）", ""]
    def exact(Xw, th, t, d=0.30):
        c = Xw.mean(0); r = np.radians(th); R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]); Y = (Xw - c) @ R.T + c + np.asarray(t)
        a = float((cKDTree(Xw).query(Y, k=1)[0] <= d).mean()); b = float((cKDTree(Y).query(Xw, k=1)[0] <= d).mean())
        return (2 * a * b / (a + b) if a + b > 0 else 0.0), a, b
    tab = []
    for e in m:
        if not (e["self"] and e["X"] in ("R2", "R3")):
            continue
        Xw = np.load(H + "/r72_data/lines/%s.npz" % e["X"])["wall"]
        for w in ("90", "270"):
            x = e["by_dist"]["0.30"][w]; th, t = x["theta"], np.array([x["tx"], x["ty"]])
            r = np.radians(th); R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]); ti = -(R.T @ t)   # 逆の姿勢：(−θ, −R⁻¹ t)
            Fe = exact(Xw, th, t); Fi = exact(Xw, (360 - th) % 360, ti)
            tab.append([e["X"], w, "%.4f" % x["F"], th, "(%.2f, %.2f)" % tuple(t), "%s" % (abs(t).max() >= 1.0 - 1e-9), "%.4f / %.4f / %.4f" % Fe,
                        (360 - th) % 360, "(%.3f, %.3f)" % tuple(ti), "%s" % (abs(ti).max() <= 1.0 + 1e-9), "%.4f / %.4f / %.4f" % Fi])
    md += ["一致度は X の線の点を重心のまわりに θ 回し、t（各成分 −1.0〜1.0 m、0.05 m おき）動かして測る（R72 §3-2）。同じ線どうし（自己一致）では、姿勢 (θ, t) とその逆 (−θ, −R(θ)⁻¹ t) で a と b が入れ替わり、"
           "調和平均の一致度は同じになる。下の「厳密」は 0.01 m の格子を使わず KD 木で距離を引いた値", ""]
    md += md_table(["部屋", "窓", "記録の最大 F", "θ（°）", "t（m）", "t が探索の端", "厳密 F / a / b", "逆の θ", "逆の t", "逆の t が探索の範囲の中", "逆の厳密 F / a / b"], tab)
    return md


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(OUTD, exist_ok=True); t0 = time.time()
    todo = sys.argv[1:] or ["b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9"]
    rows = load_rows(); print("rows", len(rows), "%.0fs" % (time.time() - t0), flush=True)
    md = []
    for nm in todo:
        md += globals()[nm](rows); print("done", nm, "%.0fs" % (time.time() - t0), flush=True)
    open(OUTD + "/tables_%s.md" % "_".join(todo), "w", encoding="utf-8").write("\n".join(md) + "\n")
    RES["time_s"] = time.time() - t0
    json.dump(RES, open(OUTD + "/check_%s.json" % "_".join(todo), "w"), indent=1, default=float); print(json.dumps(RES, default=float))


if __name__ == "__main__":
    main()
