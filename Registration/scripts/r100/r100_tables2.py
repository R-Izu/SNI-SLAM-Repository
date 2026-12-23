"""R100 (2) の集計 N1〜N7（sni-slam の環境、ブランチ `exp/r100`）。位置合わせは回さない（`r100.py run2` の出力を読む）。
基準：`per_trial(T, P, G, Ω, None)`、主 45°・1.00 m、厳しい 10°・0.30 m、3 段階は R87 の規則。G は P1 が G1（N6 は G2〜G8 も）、P2 が G_C。
エラー・推定なしは失敗（段階「エラー」）として数える。Wilson 95% は z = 1.959964
使い方：python r100_tables2.py
"""
import csv, json, os, sys
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r100 as R                                                # noqa: E402

CL = ("success", "generation", "pruning", "selection")
CJ = {"success": "成功", "generation": "作成", "pruning": "絞り込み", "selection": "選択", "error": "エラー"}
BOUNDS = {"main": (45.0, 1.0), "strict": (10.0, 0.3)}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def load():
    from r41_rescore import per_trial
    rows = []; errs = []
    for grp, name, pidx in R.conditions():
        Gs, om = R.truth2(grp, name)
        for mode in ("A", "C"):
            z = json.load(open("%s/runs/%s_%s.json" % (R.OUT, name, mode)))["rows"]
            for k in sorted(z, key=int):
                r = z[k]; P = np.asarray(r["P"]); row = {"grp": grp, "cond": name, "mode": mode, "k": int(k)}
                if "error" in r:
                    errs.append([name, mode, int(k), r["error"]])
                    for g in Gs:
                        for bn in BOUNDS:
                            row["G%s_%s" % (g, bn)] = "error"
                    row["eR"] = row["eO"] = None; rows.append(row); continue
                for g, G in Gs.items():
                    ev = {s: [per_trial(np.asarray(T), P, G, om, None) for T in r[s]] for s in ("gen", "short", "after_icp")}; ef = per_trial(np.asarray(r["T_est"]), P, G, om, None)
                    for bn, (bR, bO) in BOUNDS.items():
                        ok = lambda e: bool(e["v"] and e["eR"] < bR and e["eO"] < bO)   # noqa: E731
                        row["G%s_%s" % (g, bn)] = R.R98.cls3(tuple(any(ok(e) for e in ev[s]) for s in ("gen", "short", "after_icp")) + (ok(ef),))
                    if g == "1":
                        row["eR"] = float(ef["eR"]); row["eO"] = float(ef["eO"])
                rows.append(row)
    return rows, errs


def main():
    rows, errs = load(); md = []; os.makedirs(R.OUTD, exist_ok=True)
    conds = R.conditions()
    for bn, bj in (("main", "主（45°・1.00 m）"), ("strict", "厳しい（10°・0.30 m）")):
        md += ["", "#### N1 条件ごとの A・C（%s、各 10 試行）" % bj, ""]; tab = []
        for grp, name, _ in conds:
            for mode in "AC":
                x = [r for r in rows if r["cond"] == name and r["mode"] == mode]; c = Counter(r["G1_" + bn] for r in x); lo, hi = wilson(c["success"], len(x))
                tab.append([grp, name, mode, "%d/%d〔%.3f, %.3f〕" % (c["success"], len(x), lo, hi), c["generation"], c["pruning"], c["selection"], c["error"]])
        md += md_table(["群", "条件", "", "成功〔Wilson 95%〕", "作成", "絞り込み", "選択", "エラー"], tab)
    md += ["", "#### N2 群ごとの合計と A → C の移り変わり（主の境界）", ""]; tab = []
    for grp in ("P1", "P2"):
        for mode in "AC":
            x = [r for r in rows if r["grp"] == grp and r["mode"] == mode]; c = Counter(r["G1_main"] for r in x)
            tab.append([grp, mode, len(x)] + [c[k] for k in CL] + [c["error"]])
    md += md_table(["群", "", "試行", "成功", "作成", "絞り込み", "選択", "エラー"], tab)
    md += [""]; tab = []
    for grp in ("P1", "P2"):
        A = {(r["cond"], r["k"]): r["G1_main"] for r in rows if r["grp"] == grp and r["mode"] == "A"}; C = {(r["cond"], r["k"]): r["G1_main"] for r in rows if r["grp"] == grp and r["mode"] == "C"}
        for a in CL + ("error",):
            tab.append([grp, CJ[a]] + [sum(A[t] == a and C[t] == cc for t in A) for cc in CL + ("error",)])
    md += md_table(["群", "A \\ C"] + ["C " + CJ[c] for c in CL + ("error",)], tab)
    # N3
    md += ["", "#### N3 P1：スキャンの中で参照（E2・E3）を平均し、6 スキャンを同じ重みで平均した成功の割合（主の境界）", ""]
    scans = sorted({n.split("__")[0] for g, n, _ in conds if g == "P1"}); per = {}
    for mode in "AC":
        per[mode] = {}
        for s in scans:
            refs = [n for g, n, _ in conds if g == "P1" and n.startswith(s + "__")]
            per[mode][s] = float(np.mean([np.mean([r["G1_main"] == "success" for r in rows if r["cond"] == n and r["mode"] == mode]) for n in refs]))
    tab = [[s, "%.2f" % per["A"][s], "%.2f" % per["C"][s], "%+.2f" % (per["C"][s] - per["A"][s])] for s in scans]
    mA = float(np.mean(list(per["A"].values()))); mC = float(np.mean(list(per["C"].values())))
    tab.append(["6 スキャンの平均", "%.4f" % mA, "%.4f" % mC, "%+.4f" % (mC - mA)])
    md += md_table(["スキャン", "A", "C", "C − A"], tab)
    # N4
    md += ["", "#### N4 条件の数（主の境界）", ""]; tab = []
    for grp in ("P1", "P2", "計"):
        cs = [n for g, n, _ in conds if grp == "計" or g == grp]
        sA = {n: sum(r["G1_main"] == "success" for r in rows if r["cond"] == n and r["mode"] == "A") for n in cs}
        sC = {n: sum(r["G1_main"] == "success" for r in rows if r["cond"] == n and r["mode"] == "C") for n in cs}
        tab.append([grp, len(cs), sum(sC[n] > sA[n] for n in cs), sum(sC[n] == sA[n] for n in cs), sum(sC[n] < sA[n] for n in cs),
                    sum(sA[n] == 10 and sC[n] == 10 for n in cs), sum(sA[n] == 0 and sC[n] == 0 for n in cs)])
    md += md_table(["群", "条件", "C > A", "C = A", "C < A", "A も C も 10/10", "A も C も 0/10"], tab)
    # N5
    md += ["", "#### N5 成功した試行の最終の誤差（主の境界、G1・G_C）：中央値〔25%, 75%〕", ""]; tab = []
    for grp in ("P1", "P2"):
        for mode in "AC":
            x = [r for r in rows if r["grp"] == grp and r["mode"] == mode and r["G1_main"] == "success"]
            eR = [r["eR"] for r in x]; eO = [r["eO"] for r in x]
            q = lambda v, f: (f + "〔" + f + ", " + f + "〕") % (np.median(v), np.percentile(v, 25), np.percentile(v, 75)) if v else "—"   # noqa: E731
            tab.append([grp, mode, len(x), q(eR, "%.2f"), q(eO, "%.3f")])
    md += md_table(["群", "", "成功", "e_R（°）", "e_Ω（m）"], tab)
    # N6
    md += ["", "#### N6 P1 の成功を G1〜G8 で採点し直した件数（主の境界、100 試行）", ""]; tab = []
    for g in [str(j) for j in range(1, 9)]:
        tab.append(["G" + g] + [sum(r["G%s_main" % g] == "success" for r in rows if r["grp"] == "P1" and r["mode"] == mode) for mode in "AC"])
    md += md_table(["G", "A", "C"], tab)
    # N7
    pr = json.load(open(R.OUT + "/prep2.json")); au = json.load(open(R.OUT + "/audit_files.json"))
    md += ["", "#### N7 監査（2-2）", "", "点群の作り方（P1 の 6 スキャンと論文の 4 スキャン。各スキャンの `output/RealData/_TSDF/<scan>/run1/mesh/*_report.json`・`data/realdata/<scan>/conversion_report.json`・`label_report_semantic_class.json`）", ""]
    tab = []
    for s, e in au.items():
        t = e.get("tsdf_report") or {}; p = e.get("proj_report") or {}; c = e.get("conversion") or {}; l = e.get("labels") or {}
        tab.append([s, t.get("voxel_m"), t.get("sdf_trunc_m"), t.get("frame_stride"), t.get("max_depth_m"), t.get("poses"), p.get("frame_stride"), p.get("depth_tol_m"),
                    c.get("mode"), c.get("pose_convention"), (l.get("model") or "").split("/")[-1], l.get("k_rot90")])
    md += md_table(["スキャン", "TSDF voxel（m）", "切り捨て（m）", "フレームの間引き", "最大深度（m）", "姿勢", "投影の間引き", "投影の許容（m）", "変換", "姿勢の規約", "2D ラベル", "回転 k"], tab)
    md += ["", "条件ごとの G・Ω・参照と、範囲の外の点の割合 r_out（正解の配置で置いた source の点。範囲は P1 が `r76.m3_range(E)`、P2 が R3 の箱）、対象室の C_wall（δ 0.3 m。P1 は R66 `cells_E2` の壁の区画、P2 は R72b `cells_R3` の壁の区画）", ""]
    tab = []
    for k, v in pr["audit"].items():
        g, n = k.split("|"); tab.append([g, n, "G" + "・G".join(v["G"]) if len(v["G"]) < 8 else "G1〜G8", v["n_omega"], v["n_ref"], "%.4f" % v["r_out"], "%.3f" % v["C_wall_target_0p3"]])
    md += md_table(["群", "条件", "G", "Ω の点", "参照の点", "r_out", "C_wall"], tab)
    md += ["", "外した条件：なし（14 条件すべてで作り方が論文の 4 スキャン・R68 と同じで、ファイルがあった）"]
    out = []
    for grp, name, _ in conds:
        o = {"群": grp, "条件": name}
        for mode in "AC":
            for bn in BOUNDS:
                c = Counter(r["G1_" + bn] for r in rows if r["cond"] == name and r["mode"] == mode)
                for kk in CL:
                    o["%s_%s_%s" % (mode, bn, CJ[kk])] = c[kk]
        out.append(o)
    with open(R.OUTD + "/new_conditions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    open(R.OUTD + "/new_conditions_tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
    json.dump({"n": len(rows), "errors": errs, "N3": {"A": mA, "C": mC, "per_scan": per}}, open(R.OUTD + "/new_conditions_check.json", "w"), indent=1)
    print("errors", len(errs))


if __name__ == "__main__":
    main()
