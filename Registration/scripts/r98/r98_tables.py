"""R98 の集計（sni-slam の環境、ブランチ `exp/r98`）。位置合わせは回さない（`r98.py budget`・`score` の出力を読む）。

budget：上限 K（4・8・16・32）ごとの 3 段階（R87 の規則、主の境界）、作成の後（g0 ＝ 短い ICP の前、s ＝ 短い ICP の後）に基準内がある試行の数、
  表 4 で作成に数えた失敗（K = 4）のうち K = 8・16・32 で短い ICP の後に基準内が入る数、1 試行の時間の中央値、
  r*（向きごとの順位で、短い ICP の前に基準内の候補が現れる最小の順位。1 始まり。K = 32 まで）の分布。
  時間：t_K ＝ 相関 + 先頭 K 個の短い ICP の時間の和 + register の残り（K = 4 の register は K = 32 の候補づくりを含むので、それを引く）
score：S0〜S3 の首位が基準内か。記録の 3 段階で分けて数える。絞り込み：向きごとに得点の最大を選んだとき基準内が入るか
使い方：python r98_tables.py budget ／ score
"""
import csv, json, glob, os, sys
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r98 as R                                                 # noqa: E402

CL = ("success", "generation", "pruning", "selection")
CJ = {"success": "成功", "generation": "作成", "pruning": "絞り込み", "selection": "選択"}


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def truth(data, w, x1, x2):
    if data == "M3":
        from r49_score import truth as tr
        Gs, om, _ = tr("real", x2); return np.asarray(Gs["1"]), om
    return R.X.GC(), np.load("%s/%s_data/refs/omega_%s.npy" % (R.H, w, x1))


def series(data, w):
    return {("M3", "head"): "Building A 先頭の窓と全フレーム", ("M3", "tail"): "Building A 最後の窓", ("CRASLAB", "r69"): "CRASLAB R69",
            ("CRASLAB", "r68"): "CRASLAB R68（重なりを除く）"}[(data, w)]


SER = ["Building A 先頭の窓と全フレーム", "Building A 最後の窓", "Building A 計", "CRASLAB R69", "CRASLAB R68（重なりを除く）", "CRASLAB 計"]


def in_group(name, s):
    return s == name or (name == "Building A 計" and s.startswith("Building A")) or (name == "CRASLAB 計" and s.startswith("CRASLAB"))


def budget_rows():
    from r41_rescore import per_trial
    rows = []
    for data, w, x1, x2, path in R.r85.files():
        p = "%s/budget/%s_%s_%s_%s.json" % (R.OUT, data, w, x1, x2)
        if not os.path.exists(p):
            continue
        G, om = truth(data, w, x1, x2); B = json.load(open(p))["rows"]; rec = json.load(open(path))["rows"]
        for k in sorted(B, key=int):
            b = B[k]; P = np.asarray(rec[k]["P"])
            ok = lambda T: (lambda e: bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0))(per_trial(np.asarray(T), P, G, om, None))   # noqa: E731
            row = {"series": series(data, w), "cond": (data, w, x1, x2), "k": int(k), "check4": b["check4"], "t_corr": b["t_corr"], "K": {}}
            KM = str(max(int(x) for x in b if x.isdigit()))      # 回した上限の最大（16）
            ok_gen32 = [ok(T) for T in b[KM]["gen"]]
            rd = rec[k]["diag"]
            row["rec"] = {"class": R.cls3((any(ok(T) for T in rd["gen"]), any(ok(T) for T in rd["short"]), any(ok(T) for T in rd["after_icp"]), ok(rec[k]["T_est"]))),
                          "f": ok(rec[k]["T_est"])}
            # r*：向きごとに、短い ICP の前に基準内の候補が現れる最小の順位（1 始まり）
            rs = {}
            for y, rk, o in zip(b[KM]["yaw"], b[KM]["rank"], ok_gen32):
                if o:
                    rs[y] = min(rs.get(y, 99), rk + 1)
            row["r_star"] = min(rs.values()) if rs else None; row["r_star_by_yaw"] = rs
            row["n_after_dedup"] = b[KM]["n_after_dedup"]
            t_build = b["t_corr"] + b[KM]["t_short_sum"]
            for K in R.KS:
                x = b[str(K)]; g0 = any(o for o, rk in zip(ok_gen32, b[KM]["rank"]) if rk < K)
                s = any(ok(T) for T in x["short"]); a = any(ok(T) for T in x["after_icp"]); f = ok(x["T_est"])
                t_rest = x["t_register"] - (t_build if K == 4 else 0.0)
                row["K"][K] = {"g0": g0, "s": s, "a": a, "f": f, "class": R.cls3((g0, s, a, f)), "t": b["t_corr"] + x["t_short_sum"] + t_rest,
                               "n_cand": len(x["gen"])}
            rows.append(row)
    return rows


def budget():
    rows = budget_rows(); md = []; os.makedirs(R.OUTD, exist_ok=True)
    SERX = [nm for nm in SER if any(in_group(nm, r["series"]) for r in rows)]   # 結果のある系列だけ
    n = len(rows); chk = Counter(all(r["check4"][k] for k in ("T_bit", "gen_bit", "short_bit", "after_bit", "scores_bit")) for r in rows)
    md += ["#### (1) 上限 K ごとの 3 段階（主の境界）", "", "試行：%d（K = 4 が記録とビット一致：%d）" % (n, chk[True]), ""]
    tab = []
    for name in SERX:
        x = [r for r in rows if in_group(name, r["series"])]
        for K in R.KS:
            c = Counter(r["K"][K]["class"] for r in x); t = [r["K"][K]["t"] for r in x]
            tab.append([name, K, len(x)] + [c[k] for k in CL] + [sum(r["K"][K]["g0"] for r in x), sum(r["K"][K]["s"] for r in x),
                                                                 "%.0f" % np.median(t), "%.1f" % np.mean([r["K"][K]["n_cand"] for r in x])])
    md += md_table(["系列", "K", "試行", "成功", "作成", "絞り込み", "選択", "短い ICP の前に基準内（g0）", "短い ICP の後に基準内（s）", "1 試行の時間の中央値（s）", "候補の数の平均"], tab)
    md += ["", "#### (1) 今回の K = 4 の回し直しと記録の照合（K = 8・16 の比較の基準は今回の K = 4）", ""]
    tab = []
    for name in SERX:
        x = [r for r in rows if in_group(name, r["series"])]
        tab.append([name, len(x), sum(all(r["check4"][q] for q in ("T_bit", "gen_bit", "short_bit", "after_bit", "scores_bit")) for r in x),
                    sum(r["check4"]["scores_bit"] for r in x), sum(r["rec"]["class"] == r["K"][4]["class"] for r in x), sum(r["rec"]["f"] == r["K"][4]["f"] for r in x),
                    "%.1e" % max(r["check4"]["T_maxdiff"] for r in x)])
    md += md_table(["系列", "試行", "すべてビット一致", "最後の 4 候補の得点がビット一致", "3 段階が同じ", "成否が同じ", "T_est の差の最大"], tab)
    md += ["", "#### (1) 表 4 で作成に数えた失敗（K = 4）のうち、K を増やしたとき", ""]
    tab = []
    for name in SERX:
        x = [r for r in rows if in_group(name, r["series"]) and r["K"][4]["class"] == "generation"]
        for K in [K_ for K_ in R.KS if K_ > 4]:
            c = Counter(r["K"][K]["class"] for r in x)
            tab.append([name, K, len(x), sum(r["K"][K]["g0"] for r in x), sum(r["K"][K]["s"] for r in x)] + [c[k] for k in CL])
    md += md_table(["系列", "K", "K = 4 で作成の失敗", "短い ICP の前に基準内", "短い ICP の後に基準内", "成功", "作成", "絞り込み", "選択"], tab)
    md += ["", "#### (1) K = 4 から K を増やしたときの最終の結果の変わり方（主の境界）", ""]
    tab = []
    for name in SERX:
        x = [r for r in rows if in_group(name, r["series"])]
        for K in [K_ for K_ in R.KS if K_ > 4]:
            tab.append([name, K, sum((not r["K"][4]["f"]) and r["K"][K]["f"] for r in x), sum(r["K"][4]["f"] and not r["K"][K]["f"] for r in x)])
    md += md_table(["系列", "K", "失敗 → 成功", "成功 → 失敗"], tab)
    md += ["", "#### (1) r*（向きの仮説ごとの順位で、短い ICP の前に基準内の候補が現れる最小の順位、全向きでの最小。回した上限 16 まで見た）", ""]
    bins = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
    tab = []
    for name in SERX:
        x = [r for r in rows if in_group(name, r["series"])]
        v = [r["r_star"] for r in x]
        tab.append([name, len(x)] + [sum(a <= (s or 99) <= b for s in v) for a, b in bins] + [sum(s is None for s in v)])
    md += md_table(["系列", "試行", "r* = 1", "2", "3〜4", "5〜8", "9〜16", "16 位までに無い"], tab)
    md += ["", "向きの仮説ごとの重複除去の後の候補の数（上限で切る前、`n_after_dedup`）：中央値〔25%, 75%〕と最小・最大", ""]
    tab = []
    for name in SERX:
        v = [n for r in rows if in_group(name, r["series"]) for n in r["n_after_dedup"]]
        tab.append([name, len(v), "%.0f〔%.0f, %.0f〕" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75)), min(v), max(v)])
    md += md_table(["系列", "向きの数（試行 × 向き）", "中央値〔25%, 75%〕", "最小", "最大"], tab)
    with open(R.OUTD + "/budget_trials.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["series", "data", "src", "a1", "a2", "k", "r_star"] + ["K%d_%s" % (K, q) for K in R.KS for q in ("class", "g0", "s", "a", "f", "t_s", "n_cand")])
        for r in rows:
            w.writerow([r["series"], *r["cond"], r["k"], r["r_star"]] + [v for K in R.KS for v in (r["K"][K]["class"], int(r["K"][K]["g0"]), int(r["K"][K]["s"]), int(r["K"][K]["a"]),
                                                                                                    int(r["K"][K]["f"]), "%.1f" % r["K"][K]["t"], r["K"][K]["n_cand"])])
    open(R.OUTD + "/budget_tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
    json.dump({"n": n, "check4_all": chk[True], "check4_fail": [list(r["cond"]) + [r["k"]] for r in rows if not all(r["check4"][q] for q in ("T_bit", "gen_bit", "short_bit", "after_bit", "scores_bit"))]},
              open(R.OUTD + "/budget_check.json", "w"), indent=1)


def score():
    rows = []
    for d79, key, tag in R.score_targets():
        p = "%s/score/%s_%s.json" % (R.OUT, d79.replace(" ", "_"), "_".join(key))
        if not os.path.exists(p):
            continue
        z = json.load(open(p))
        for k, r in z["rows"].items():
            r.update(source=d79, input="|".join(key), k=int(k), tag=tag, range=z["range"]); rows.append(r)
    md = []; chk = {"n": len(rows)}
    top = lambda sc: int(np.argsort(-np.asarray(sc), kind="stable")[0])   # noqa: E731
    # 照合：S0 と記録の得点
    chk["S0_vs_record_scores_maxdiff"] = max(max(abs(c["S0"] - s) for c, s in zip(r["after"], r["rec_scores"])) for r in rows)
    chk["S0_vs_record_score_short_maxdiff"] = max(max(abs(c["S0"] - s) for c, s in zip(r["short"], r["rec_score_short"])) for r in rows if r.get("rec_score_short"))
    chk["T_est_is_after_top"] = sum(r["T_est_is_after_top"] for r in rows)
    chk["S0_top_ok_eq_final"] = sum(r["ok_after"][top([c["S0"] for c in r["after"]])] == r["gsaf"][3] for r in rows)
    chk["n_inside_zero"] = {s: sum(c["n_inside"] == 0 for r in rows for c in r["after"]) for s in ("S1",)}
    def ser(r):
        if r["tag"] == "r72b":
            return "CRASLAB R72b（遠い壁の系列、表 4 の外）"
        return {"M3 R52": "Building A 先頭の窓と全フレーム", "M3 R66": "Building A 最後の窓", "CRASLAB R69": "CRASLAB R69", "CRASLAB R68": "CRASLAB R68（重なりを除く）"}[r["source"]]
    for r in rows:
        r["series"] = ser(r)
        for s in R.SCORES:
            r["top_ok_" + s] = r["ok_after"][top([c[s] for c in r["after"]])]
    SER2 = SER + ["CRASLAB R72b（遠い壁の系列、表 4 の外）"]
    def grp(name, r):
        return in_group(name, r["series"]) and not (name == "CRASLAB 計" and r["tag"] == "r72b") if name != "CRASLAB R72b（遠い壁の系列、表 4 の外）" else r["tag"] == "r72b"
    md += ["#### (2) 最後の 4 候補（`diag.after_icp`）を S0〜S3 で採点し直したときの首位", "",
           "各セル：首位が基準内の試行の数。S0 は記録の得点（記録の選択と同じ首位）", ""]
    tab = []
    for name in SER2:
        for cl in CL:
            x = [r for r in rows if grp(name, r) and r["class"] == cl]
            if not x:
                continue
            tab.append([name, CJ[cl], len(x)] + [sum(r["top_ok_" + s] for r in x) for s in R.SCORES])
    md += md_table(["系列", "記録の段階", "試行", "S0", "S1", "S2", "S3"], tab)
    md += ["", "#### (2) 変わった数：選択の失敗のうち首位が基準内に変わった数 / 成功のうち首位が基準外に変わった数", ""]
    tab = []
    for name in SER2:
        xs = [r for r in rows if grp(name, r) and r["class"] == "selection"]; xo = [r for r in rows if grp(name, r) and r["class"] == "success"]
        tab.append([name, len(xs), len(xo)] + ["%d / %d" % (sum(r["top_ok_" + s] for r in xs), sum(not r["top_ok_" + s] for r in xo)) for s in ("S1", "S2", "S3")])
    md += md_table(["系列", "選択の失敗", "成功", "S1", "S2", "S3"], tab)
    # R79 の 69 の成功
    r79s = {(x["source"], x["input"], x["k"]) for x in json.load(open(R.H + "/r79_data/rows.json"))["rows"] if x["record_class"] == "success"}
    x = [r for r in rows if (r["source"], r["input"], r["k"]) in r79s]
    md += ["", "R79 の成功 69 試行（R79 `rows.json` の record_class = success、ここで見つかった %d）：首位が基準外に変わった数 S1 %d・S2 %d・S3 %d（3 段階の成功は %d）" %
           (len(x), sum(not r["top_ok_S1"] for r in x), sum(not r["top_ok_S2"] for r in x), sum(not r["top_ok_S3"] for r in x), sum(r["class"] == "success" for r in x))]
    # 絞り込み
    md += ["", "#### (2) 絞り込みの段階：向きごとに 4 つの短い ICP の後の候補から得点の最大を選んだとき、選んだ候補（通常の ICP の前）に基準内が 1 つ以上ある試行の数", "",
           "向きの組は候補の回転（`T_gen` の回転部 ÷ 縮尺）が同じものでまとめた。S0 で選んだ候補と記録の `selected_pre_icp` の一致も数える", ""]
    tab = []; pre_chk = [0, 0]
    for r in rows:
        r["pick_ok"] = {}
    # 向きの組：記録の gen から作る（score の出力に gen が無いので、記録を読み直す）
    by_file = defaultdict(list)
    for r in rows:
        by_file[(r["source"], r["input"])].append(r)
    for (src_, inp), xs in by_file.items():
        key = tuple(inp.split("|"))
        rec = json.load(open(record_path(src_, key)))["rows"]
        for r in xs:
            gen = np.asarray(rec[str(r["k"])]["diag"]["gen"]); Rm = gen[:, :3, :3] / np.cbrt(np.linalg.det(gen[:, :3, :3]))[:, None, None]
            labels = []; reps = []
            for M in Rm:
                hit = next((i for i, Q in enumerate(reps) if np.abs(Q - M).max() < 1e-6), None)
                if hit is None:
                    reps.append(M); hit = len(reps) - 1
                labels.append(hit)
            for s in R.SCORES:
                pk = []
                for g in sorted(set(labels)):
                    idx = [i for i, l in enumerate(labels) if l == g]; v = [r["short"][i][s] for i in idx]
                    pk.append(idx[int(np.argsort(-np.asarray(v), kind="stable")[0])])
                r["pick_ok"][s] = any(r["ok_short"][i] for i in pk)
                if s == "S0" and r.get("pre") is not None:
                    pre_chk[0] += 1; pre_chk[1] += int(sorted(pk) == sorted(r["pre"]))
    chk["S0_prune_picks_eq_selected_pre_icp"] = pre_chk
    for name in SER2:
        x = [r for r in rows if grp(name, r) and r["class"] == "pruning"]
        if x:
            tab.append([name, len(x)] + [sum(r["pick_ok"][s] for r in x) for s in R.SCORES])
    md += md_table(["系列", "絞り込みで失った試行", "S0", "S1", "S2", "S3"], tab)
    # 条件別の CSV
    out = []
    for (src_, inp), xs in by_file.items():
        row = {"系列": xs[0]["series"], "出どころ": src_, "入力": inp, "試行": len(xs)}
        for cl in CL:
            row[CJ[cl]] = sum(r["class"] == cl for r in xs)
        for s in R.SCORES:
            row["%s 首位が基準内（選択の失敗）" % s] = sum(r["top_ok_" + s] for r in xs if r["class"] == "selection")
            row["%s 首位が基準外（成功）" % s] = sum(not r["top_ok_" + s] for r in xs if r["class"] == "success")
            row["%s 絞り込みで基準内を選ぶ（絞り込みの失敗）" % s] = sum(r["pick_ok"][s] for r in xs if r["class"] == "pruning")
        out.append(row)
    with open(R.OUTD + "/score_conditions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    md += ["", "#### (2) 範囲の内側の点の数（S1 の分母のもと）が 0 の候補：%d（最後の 4 候補、全試行）" % chk["n_inside_zero"]["S1"]]
    ties = {s: sum(len(set(np.round([c[s] for c in r["after"]], 12))) < len(r["after"]) for r in rows) for s in R.SCORES}
    md += ["", "首位の同点（最後の 4 候補で同じ得点がある試行の数）：" + "、".join("%s %d" % (s, ties[s]) for s in R.SCORES)]
    chk["ties"] = ties
    open(R.OUTD + "/score_tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
    json.dump(chk, open(R.OUTD + "/score_check.json", "w"), indent=1, default=float); print(json.dumps(chk, default=float))


def record_path(src_, key):
    if src_ == "M3 R52":
        f, t = key
        return (R.H + "/r49_data/results/real/full/%s.json" % t) if f == "1p0" else (R.H + "/r52_data/results/f%s/%s.json" % (f, t))
    if src_ == "M3 R66":
        f, t = key
        return R.H + "/r66_data/results/tail_f%s/%s.json" % (f, t)
    d = {"CRASLAB R68": "r68_data", "CRASLAB R69": "r69_data", "CRASLAB R72b": "r72_data"}[src_]
    return "%s/%s/results/%s_%s.json" % (R.H, d, key[0], key[1])


if __name__ == "__main__":
    {"budget": budget, "score": score}[sys.argv[1]]()
