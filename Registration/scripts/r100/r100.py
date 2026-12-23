"""R100：(1) 評価用の正解変換を G1〜G8 に替えた採点し直し（位置合わせは回さない）、(2) S3 の比較に使っていない条件で A・C を回す
（sni-slam の環境、ブランチ `exp/r100`、`exp/r99` から）。**回す前に commit する。**

(1) 対象：表 4 の Building A 720 試行（`r85.files()` の M3）。A ＝ 記録、C ＝ R99（`~/rizu/r99_data/C/M3_*`）。入力・P・Ω・候補・最終の変換は固定し、G だけを
  `r41_rescore.real_criteria(scene)` の G1〜G8 に替える。Ω は `Registration/output/diag/omega.npz[scene]`（`r49_score.truth` と同じ）。
  基準：主 45°・1.00 m、厳しい 10°・0.30 m。3 段階は R87 の規則（g0 ＝ gen、s ＝ short、a ＝ after_icp、f ＝ T_est）
使い方：python r100.py gt ／ gt_tables
出力：`~/rizu/r100_data/gt_trials.json`、Vault `Reports/assets/r100/`
"""
import json, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.join(os.path.expanduser("~/rizu/SNI-SLAM"), "Registration/scripts/r98"))
import r98 as R98                                               # noqa: E402

H = R98.H; OUT = H + "/r100_data"; OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r100"
BOUNDS = {"main": (45.0, 1.0), "strict": (10.0, 0.3)}
CL = ("success", "generation", "pruning", "selection")
GS = [str(j) for j in range(1, 9)]


def gt_job(a):
    from r41_rescore import per_trial, real_criteria
    data, w, x1, x2, path = a
    scene = x2.split("__")[0]
    Gs = {str(j): np.asarray(G) for j, G in real_criteria(scene).items()}
    om = np.load("Registration/output/diag/omega.npz")[scene]
    d79 = "M3 R52" if w == "head" else "M3 R66"
    rec = json.load(open(path))["rows"]; C = json.load(open("%s/r99_data/C/%s_%s.json" % (H, d79.replace(" ", "_"), "_".join((x1, x2)))))["rows"]
    out = []
    for k in range(10):
        r = rec[str(k)]; c = C[str(k)]; P = np.asarray(r["P"])
        srcs = {"A": {"gen": r["diag"]["gen"], "short": r["diag"]["short"], "after_icp": r["diag"]["after_icp"], "final": [r["T_est"]]},
                "C": {"gen": c["gen"], "short": c["short"], "after_icp": c["after_icp"], "final": [c["T_est"]]}}
        row = {"w": w, "f": x1, "target": x2, "scan": scene, "ref": x2.split("__")[1], "k": k}
        for cn, st in srcs.items():
            for g in GS:
                ev = {s: [per_trial(np.asarray(T), P, Gs[g], om, None) for T in Ts] for s, Ts in st.items()}
                for bn, (bR, bO) in BOUNDS.items():
                    ok = lambda e: bool(e["v"] and e["eR"] < bR and e["eO"] < bO)   # noqa: E731
                    fl = tuple(any(ok(e) for e in ev[s]) for s in ("gen", "short", "after_icp", "final"))
                    row["%s_G%s_%s" % (cn, g, bn)] = R98.cls3(fl)
        out.append(row)
    return out


def gt():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    jobs = [a for a in R98.r85.files() if a[0] == "M3"]
    with Pool(10) as pool:
        rows = [r for part in pool.map(gt_job, jobs, chunksize=1) for r in part]
    json.dump({"rows": rows, "time_s": time.time() - t0}, open(OUT + "/gt_trials.json", "w"))
    print("rows", len(rows), "%.0fs" % (time.time() - t0))


def gt_spread():
    """S5：スキャンごとに G1 と各 G の差（Ω 上の RMS、回転の角度）"""
    from r41_rescore import real_criteria
    from criterion_verdict import d_omega
    from regbim import metrics
    cs = json.load(open("Registration/output/diag/criterion_spread.json"))["scenes"]
    out = {}
    for sc in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
        Gs = {str(j): np.asarray(G) for j, G in real_criteria(sc).items()}; om = np.load("Registration/output/diag/omega.npz")[sc]
        R1, _, s1 = metrics.decompose_sim3(Gs["1"]); out[sc] = {}
        for g in GS:
            Rg, _, sg = metrics.decompose_sim3(Gs[g])
            out[sc][g] = {"eO_vs_G1": float(d_omega(Gs[g], Gs["1"], om)), "rot_vs_G1_deg": float(metrics.rotation_error_deg(Rg, R1)), "scale_ratio_vs_G1": float(sg / s1),
                          "centroid_disp_vs_G1_R97B3": cs[sc]["p0_disp_vs_1"].get(g)}
    return out


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def gt_tables():
    rows = json.load(open(OUT + "/gt_trials.json"))["rows"]; os.makedirs(OUTD, exist_ok=True); md = []; chk = {"n": len(rows)}
    BJ = {"main": "主（45°・1.00 m）", "strict": "厳しい（10°・0.30 m）"}
    # 照合：G1 で R99 §2 の件数
    chk["G1_counts"] = {"%s_%s" % (cn, bn): [Counter(r["%s_G1_%s" % (cn, bn)] for r in rows)[k] for k in CL] for cn in "AC" for bn in BOUNDS}
    for bn in BOUNDS:
        md += ["", "#### S1 G1〜G8 × A・C の 3 段階（%s、720 試行）" % BJ[bn], "", "G2〜G6 ＝ `criterion_spread.json` の作り方 2〜6、G7・G8 ＝ `r39_criteria.json`（G7 は壁だけの ICP、G8 は縮尺も動く）", ""]
        tab = []
        for g in GS:
            for cn in "AC":
                c = Counter(r["%s_G%s_%s" % (cn, g, bn)] for r in rows); tab.append(["G" + g, cn] + [c[k] for k in CL])
        md += md_table(["G", "条件", "成功", "作成", "絞り込み", "選択"], tab)
    for bn in BOUNDS:
        md += ["", "#### S2 スキャン別の成功（%s、各 180 試行）：A / C（C − A）" % BJ[bn], ""]
        tab = []
        for g in GS:
            cells = []
            for sc in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
                x = [r for r in rows if r["scan"] == sc]; a = sum(r["A_G%s_%s" % (g, bn)] == "success" for r in x); c = sum(r["C_G%s_%s" % (g, bn)] == "success" for r in x)
                cells.append("%d / %d（%+d）" % (a, c, c - a))
            tab.append(["G" + g] + cells)
        md += md_table(["G", "cor_a", "cor_b", "cor_c", "cor_d"], tab)
        md += ["", "スキャン別の 3 段階（成功 / 作成 / 絞り込み / 選択）は `assets/r100/gt_by_scan.csv`"]
    md += ["", "#### S3 A → C の回復数・喪失数（回復 ＝ A 失敗 → C 成功、喪失 ＝ A 成功 → C 失敗）", ""]
    tab = []
    for g in GS:
        tab.append(["G" + g] + ["%d / %d" % (sum(r["A_G%s_%s" % (g, bn)] != "success" and r["C_G%s_%s" % (g, bn)] == "success" for r in rows),
                                             sum(r["A_G%s_%s" % (g, bn)] == "success" and r["C_G%s_%s" % (g, bn)] != "success" for r in rows)) for bn in BOUNDS])
    md += md_table(["G", "主：回復 / 喪失", "厳しい：回復 / 喪失"], tab)
    md += ["", "#### S4 試行ごとの成否が G で一致するか（720 試行）", ""]
    tab = []
    for gset, gj in ((GS, "G1〜G8"), (GS[:6], "G1〜G6")):
        for cn in "AC":
            for bn in BOUNDS:
                v = [tuple(r["%s_G%s_%s" % (cn, g, bn)] == "success" for g in gset) for r in rows]
                tab.append([gj, cn, BJ[bn], sum(all(t) for t in v), sum(any(t) and not all(t) for t in v), sum(not any(t) for t in v)])
    md += md_table(["G の組", "条件", "境界", "全部で成功", "G によって変わる", "全部で失敗"], tab)
    sp = gt_spread()
    md += ["", "#### S5 スキャンごとの G1 と各 G の差（Ω 上の RMS e_Ω(G_i, G1)、回転の角度、縮尺の比、重心の変位〔R97 B3、`criterion_spread.json` の `p0_disp_vs_1`、G2〜G6 だけ〕）", ""]
    tab = []
    for sc, d in sp.items():
        for g in GS[1:]:
            x = d[g]; tab.append([sc, "G" + g, "%.4f" % x["eO_vs_G1"], "%.4f" % x["rot_vs_G1_deg"], "%.5f" % x["scale_ratio_vs_G1"],
                                  "%.4f" % x["centroid_disp_vs_G1_R97B3"] if x["centroid_disp_vs_G1_R97B3"] is not None else "記録なし"])
    md += md_table(["スキャン", "G", "e_Ω(G_i, G1)（m）", "回転の差（°）", "縮尺の比（G_i / G1）", "重心の変位（m）"], tab)
    import csv
    with open(OUTD + "/gt_by_scan.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh); wr.writerow(["G", "条件", "境界", "スキャン", "試行", "成功", "作成", "絞り込み", "選択"])
        for g in GS:
            for cn in "AC":
                for bn in BOUNDS:
                    for sc in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
                        x = [r for r in rows if r["scan"] == sc]; c = Counter(r["%s_G%s_%s" % (cn, g, bn)] for r in x)
                        wr.writerow(["G" + g, cn, bn, sc, len(x)] + [c[k] for k in CL])
    open(OUTD + "/gt_tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
    json.dump({"check": chk, "spread": sp}, open(OUTD + "/gt_check.json", "w"), indent=1); print(json.dumps(chk))


if __name__ == "__main__":
    {"gt": gt, "gt_tables": gt_tables}[sys.argv[1]]()
