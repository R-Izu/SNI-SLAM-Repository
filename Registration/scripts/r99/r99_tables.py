"""R99 の集計（sni-slam の環境、ブランチ `exp/r99`）。位置合わせは回さない（記録・R98 §2・`r99.py run`・`timing` の出力を読む）。

A ＝ 記録（絞り込み S0・選択 S0）、B ＝ 記録の最後の 4 候補を S3 で選んだもの（R98 §2 の `~/rizu/r98_data/score/`）、C ＝ `r99.py run`
基準：`per_trial(T, P, G, Ω, None)`。主の境界 e_R < 45°・e_Ω < 1.0 m、厳しい境界 10°・0.30 m。3 段階は R87 の規則（f、s ＝ 短い ICP の後、a ＝ 通常の ICP の後）
エラー・推定なしの試行は失敗として数え、段階は「エラー」とする
使い方：python r99_tables.py
出力：Vault `Reports/assets/r99/`（`tables.md`・`conditions.csv`・`check.json`・`t4_a_success_c_fail.csv`）
"""
import csv, json, os, sys
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "r98")); sys.path.insert(0, HERE)
import r98 as R98                                               # noqa: E402
import r98_tables as RT                                         # noqa: E402
import r99 as R99                                               # noqa: E402

BOUNDS = {"main": (45.0, 1.0), "strict": (10.0, 0.3)}
CL = ("success", "generation", "pruning", "selection")
CJ = {"success": "成功", "generation": "作成", "pruning": "絞り込み", "selection": "選択", "error": "エラー"}
SER = ["Building A 先頭の窓と全フレーム", "Building A 最後の窓", "Building A 計", "CRASLAB R69", "CRASLAB R68（重なりを除く）", "CRASLAB 計", "CRASLAB R72b（遠い壁の系列、表 4 の外）"]


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def series_of(d79, tag):
    if tag == "r72b":
        return SER[6]
    return {"M3 R52": SER[0], "M3 R66": SER[1], "CRASLAB R69": SER[3], "CRASLAB R68": SER[4]}[d79]


def in_group(name, s):
    return s == name or (name == SER[2] and s in SER[:2]) or (name == SER[5] and s in SER[3:5])


def truth_of(d79, key):
    if d79.startswith("M3"):
        from r49_score import truth
        Gs, om, _ = truth("real", key[1]); return np.asarray(Gs["1"]), om
    base = {"CRASLAB R69": "r69_data", "CRASLAB R68": "r68_data", "CRASLAB R72b": "r72_data"}[d79]
    return R98.X.GC(), np.load("%s/%s/refs/omega_%s.npy" % (R98.H, base, key[0]))


def top(sc):
    return int(np.argsort(-np.asarray(sc, dtype=float), kind="stable")[0])


def yaw_groups(gen):
    gen = np.asarray(gen); Rm = gen[:, :3, :3] / np.cbrt(np.linalg.det(gen[:, :3, :3]))[:, None, None]; reps = []; lab = []
    for M in Rm:
        hit = next((i for i, Q in enumerate(reps) if np.abs(Q - M).max() < 1e-6), None)
        if hit is None:
            reps.append(M); hit = len(reps) - 1
        lab.append(hit)
    return lab


def picks(lab, sc):
    out = []
    for g in sorted(set(lab)):
        idx = [i for i, l in enumerate(lab) if l == g]
        out.append(idx[int(np.argsort(-np.asarray([sc[i] for i in idx], dtype=float), kind="stable")[0])])
    return out


def load():
    from r41_rescore import per_trial
    from regbim import metrics
    rows = []; chk = defaultdict(list)
    for d79, key, tag in R99.targets():
        cp = "%s/C/%s_%s.json" % (R99.OUT, d79.replace(" ", "_"), "_".join(key)); bp = "%s/score/%s_%s.json" % (R98.OUT, d79.replace(" ", "_"), "_".join(key))
        if not os.path.exists(cp):
            continue
        Cz = json.load(open(cp))["rows"]; Bz = json.load(open(bp))["rows"]; rec = json.load(open(RT.record_path(d79, key)))["rows"]; G, om = truth_of(d79, key)
        RG, _, sG = metrics.decompose_sim3(G)
        for k in sorted(Cz, key=int):
            r = rec[k]; d = r["diag"]; c = Cz[k]; b = Bz[k]; P = np.asarray(r["P"])
            ev = lambda T: per_trial(np.asarray(T), P, G, om, None)   # noqa: E731
            def okb(e, bn):
                bR, bO = BOUNDS[bn]; return bool(e["v"] and e["eR"] < bR and e["eO"] < bO)
            row = {"d79": d79, "key": "|".join(key), "k": int(k), "tag": tag, "series": series_of(d79, tag)}
            eA = {st: [ev(T) for T in d[st]] for st in ("gen", "short", "after_icp")}; eAf = ev(r["T_est"])
            Bfin = d["after_icp"][top([x["S3"] for x in b["after"]])]; eBf = ev(Bfin)
            if "error" in c:
                eC = None; chk["errors"].append([d79, row["key"], int(k), c["error"]])
            else:
                eC = {st: [ev(T) for T in c[st]] for st in ("gen", "short", "after_icp", "selected_pre_icp")}; eCf = ev(c["T_est"])
            for bn in BOUNDS:
                fA = tuple(any(okb(e, bn) for e in eA[st]) for st in ("gen", "short", "after_icp")) + (okb(eAf, bn),)
                row["A_" + bn] = R98.cls3(fA)
                row["B_" + bn] = R98.cls3(fA[:3] + (okb(eBf, bn),))
                if eC is None:
                    row["C_" + bn] = "error"
                else:
                    fC = tuple(any(okb(e, bn) for e in eC[st]) for st in ("gen", "short", "after_icp")) + (okb(eCf, bn),)
                    row["C_" + bn] = R98.cls3(fC)
                    if bn == "main":
                        row["C_seed_ok"] = any(okb(e, bn) for e in eC["selected_pre_icp"]); row["C_a"] = fC[2]
            for lab_, T in (("A", r["T_est"]), ("C", None if eC is None else c["T_est"])):
                if T is None:
                    row["scale_" + lab_] = None; continue
                _, _, s = metrics.decompose_sim3(np.asarray(T) @ P); row["scale_" + lab_] = float(s / sG)
            row["C_eR"] = None if eC is None else float(eCf["eR"]); row["C_eO"] = None if eC is None else float(eCf["eO"])
            if eC is not None:
                chk["gen_maxdiff"].append(c["check"]["gen_maxdiff"]); chk["short_maxdiff"].append(c["check"]["short_maxdiff"])
                if c["check"]["gen_maxdiff"] > 0 or c["check"]["short_maxdiff"] > 0:
                    chk["gen_short_not_bit"].append([d79, row["key"], int(k), c["check"]["gen_maxdiff"], c["check"]["short_maxdiff"]])
                lab = yaw_groups(c["gen"]); pA = picks(lab, c["score_short"]); pC = picks(lab, c["score_prune"])
                pA_rec = None
                if d.get("selected_pre_icp"):
                    pA_rec = sorted(int(np.argmin([np.abs(np.asarray(S) - np.asarray(T)).max() for S in d["short"]])) for T in d["selected_pre_icp"])
                    chk["A_picks_vs_record"].append(sorted(pA) == pA_rec)
                row["same_seeds"] = sorted(pA) == sorted(pC)
                if row["same_seeds"]:
                    diff = float(np.abs(np.asarray(c["T_est"]) - np.asarray(Bfin)).max())
                    chk["same_seed_C_eq_B_maxdiff"].append(diff)
                    if diff > 1e-12:
                        chk["same_seed_C_ne_B"].append([d79, row["key"], int(k), diff])
            rows.append(row)
    return rows, chk


def main():
    rows, chk = load(); os.makedirs(R99.OUTD, exist_ok=True); md = []
    summ = {"n": len(rows), "errors": len(chk["errors"]), "error_list": chk["errors"],
            "gen_maxdiff": max(chk["gen_maxdiff"]), "short_maxdiff": max(chk["short_maxdiff"]), "gen_short_not_bit": len(chk["gen_short_not_bit"]),
            "gen_short_not_bit_by_source": dict(Counter(x[0] + " " + x[1].split("|")[0] for x in chk["gen_short_not_bit"])),
            "A_picks_vs_record": [sum(chk["A_picks_vs_record"]), len(chk["A_picks_vs_record"])],
            "same_seed_trials": len(chk["same_seed_C_eq_B_maxdiff"]), "same_seed_C_eq_B": sum(x <= 1e-12 for x in chk["same_seed_C_eq_B_maxdiff"]),
            "same_seed_C_eq_B_maxdiff": max(chk["same_seed_C_eq_B_maxdiff"]) if chk["same_seed_C_eq_B_maxdiff"] else None, "same_seed_C_ne_B": chk["same_seed_C_ne_B"]}
    # T1
    for bn, bj in (("main", "主の境界（45°・1.0 m）"), ("strict", "厳しい境界（10°・0.30 m）")):
        md += ["", "#### T1 A・B・C の 3 段階（%s）" % bj, ""]; tab = []
        for name in SER:
            x = [r for r in rows if in_group(name, r["series"])]
            for cnd in "ABC":
                c = Counter(r["%s_%s" % (cnd, bn)] for r in x)
                tab.append([name, cnd, len(x)] + [c[k] for k in CL] + [c["error"]])
        md += md_table(["系列", "条件", "試行", "成功", "作成", "絞り込み", "選択", "エラー"], tab)
    # T2
    for src_c in "AB":
        md += ["", "#### T2 %s → C の移り変わり（主の境界。行 ＝ %s、列 ＝ C）" % (src_c, src_c), ""]; tab = []
        for name in SER:
            x = [r for r in rows if in_group(name, r["series"])]
            for a in CL:
                tab.append([name, CJ[a]] + [sum(r[src_c + "_main"] == a and r["C_main"] == cc for r in x) for cc in CL + ("error",)])
        md += md_table(["系列", src_c] + ["C " + CJ[cc] for cc in CL + ("error",)], tab)
    # T3
    md += ["", "#### T3 表 4 の絞り込みでの損失（A、主の境界）", ""]; tab = []
    for name in SER[:6]:
        x = [r for r in rows if in_group(name, r["series"]) and r["A_main"] == "pruning"]
        if x:
            tab.append([name, len(x), sum(bool(r.get("C_seed_ok")) for r in x), sum(bool(r.get("C_a")) for r in x), sum(r["C_main"] == "success" for r in x)])
    md += md_table(["系列", "A で絞り込みの損失", "C の種（通常の ICP の前）に基準内", "C の通常の ICP の後に基準内", "C で成功"], tab)
    # T4
    t4 = [r for r in rows if r["A_main"] == "success" and r["C_main"] != "success"]
    with open(R99.OUTD + "/t4_a_success_c_fail.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["series", "source", "input", "k", "C_stage", "C_eR_deg", "C_eO_m"])
        for r in t4:
            w.writerow([r["series"], r["d79"], r["key"], r["k"], r["C_main"], "%.2f" % r["C_eR"] if r["C_eR"] is not None else "", "%.3f" % r["C_eO"] if r["C_eO"] is not None else ""])
    md += ["", "#### T4 A で成功 → C で失敗（主の境界）：%d 試行" % len(t4), ""]
    md += md_table(["系列", "出どころ", "入力", "k", "C の段階", "e_R（°）", "e_Ω（m）"],
                   [[r["series"], r["d79"], r["key"], r["k"], CJ[r["C_main"]], "%.2f" % r["C_eR"] if r["C_eR"] is not None else "—", "%.3f" % r["C_eO"] if r["C_eO"] is not None else "—"] for r in t4])
    # T5
    by = defaultdict(list)
    for r in rows:
        by[(r["series"], r["d79"], r["key"])].append(r)
    out = []
    for (s, d, kk), x in by.items():
        out.append({"系列": s, "出どころ": d, "入力": kk, "試行": len(x), "A 成功": sum(r["A_main"] == "success" for r in x), "B 成功": sum(r["B_main"] == "success" for r in x),
                    "C 成功": sum(r["C_main"] == "success" for r in x)})
    with open(R99.OUTD + "/conditions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    md += ["", "#### T5 条件ごとの成功の数（主の境界）：A より C が多い・同じ・少ない条件の数（全条件は `conditions.csv`）", ""]; tab = []
    for name, f in (("Building A", lambda s: s.startswith("Building A")), ("CRASLAB（表 4）", lambda s: s in SER[3:5]), ("CRASLAB R72b", lambda s: s == SER[6])):
        x = [o for o in out if f(o["系列"])]
        tab.append([name, len(x), sum(o["C 成功"] > o["A 成功"] for o in x), sum(o["C 成功"] == o["A 成功"] for o in x), sum(o["C 成功"] < o["A 成功"] for o in x),
                    sum(o["A 成功"] for o in x), sum(o["B 成功"] for o in x), sum(o["C 成功"] for o in x)])
    md += md_table(["データ", "条件", "C > A", "C = A", "C < A", "A 成功の計", "B 成功の計", "C 成功の計"], tab)
    # T6
    md += ["", "#### T6 最終の変換の縮尺の比（推定の縮尺 ÷ 評価用の配置の縮尺、T・P と G から）：中央値〔25%, 75%〕と最小・最大", ""]; tab = []
    def q(v):
        return ("%.4f〔%.4f, %.4f〕" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75)), "%.4f" % min(v), "%.4f" % max(v)) if v else ("—", "—", "—")
    for dn, f in (("Building A", lambda s: s.startswith("Building A")), ("CRASLAB（表 4）", lambda s: s in SER[3:5]), ("CRASLAB R72b", lambda s: s == SER[6])):
        for cnd in "AC":
            for ok_, oj in ((True, "成功"), (False, "失敗")):
                v = [r["scale_" + cnd] for r in rows if f(r["series"]) and r["scale_" + cnd] is not None and ((r[cnd + "_main"] == "success") == ok_)]
                tab.append([dn, cnd, oj, len(v), *q(v)])
    md += md_table(["データ", "条件", "最終", "試行", "中央値〔25%, 75%〕", "最小", "最大"], tab)
    # T7
    tl = []
    for d79, key, tag in R99.targets():
        p = "%s/timing/%s_%s.json" % (R99.OUT, d79.replace(" ", "_"), "_".join(key))
        if os.path.exists(p):
            z = json.load(open(p))["rows"]["0"]; z.update(series=series_of(d79, tag)); tl.append(z)
    md += ["", "#### T7 処理時間（表 4 の条件ごとに試行 0、%d 本。A と C を同じ作業の中で続けて測った、s）" % len(tl), ""]
    if tl:
        def q2(v):
            return "%.1f〔%.1f, %.1f〕" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75)), "%.1f" % min(v), "%.1f" % max(v)
        tab = []
        for name in ("Building A", "CRASLAB", "計"):
            x = [z for z in tl if name == "計" or z["series"].startswith(name)]
            for lab, v in (("A", [z["A_time_s"] for z in x]), ("C", [z["C_time_s"] for z in x]), ("C − A（試行ごと）", [z["C_time_s"] - z["A_time_s"] for z in x]),
                           ("C のうち S3 の計算", [z["C_t_s3"] for z in x])):
                tab.append([name, lab, len(v), *q2(v)])
        md += md_table(["データ", "", "本数", "中央値〔25%, 75%〕", "最小", "最大"], tab)
        summ["timing_A_eq_record"] = [sum(z["A_T_eq_record"] for z in tl), len(tl)]
        summ["timing_n_s3_median"] = float(np.median([z["C_n_s3"] for z in tl]))
    open(R99.OUTD + "/tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
    json.dump(summ, open(R99.OUTD + "/check.json", "w"), indent=1, default=float); print(json.dumps({k: v for k, v in summ.items() if k not in ("error_list", "same_seed_C_ne_B")}, default=float))


if __name__ == "__main__":
    main()
