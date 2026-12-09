"""R79：選択で失った試行すべてで、BIM の範囲の外の点を除いて採点し直す（sni-slam の環境、ブランチ `exp/r79`）。**回す前に commit する。位置合わせは回さない。**

対象（回す前に固定）：R76 §5 の `~/rizu/r76_data/rout.json` で「選択で失った」≥ 1 の入力（M3 R52・R66、CRASLAB R68・R69・R72b。R66b の採点のやり直しの点群は除く）。
  各入力の、記録の分類が select の試行と success の試行。分類は R76 §5 と同じ記録（M3 R52：R54 の main.class、M3 R66：`trials_tail` の class、CRASLAB：各 `trials.json` の class）
記録：M3 R52 は `r52_data/results/f<f>/`（f 1.0 は `r49_data/results/real/full/`）、M3 R66 は `r66_data/results/tail_f<f>/`、CRASLAB は各 `results/<参照>_<入力>.json`。
  最後の 4 候補 ＝ 記録の `diag.after_icp`、記録の選択 ＝ 記録の `diag.scores` の最大（同点は前）
採点（R66b §4-1 と同じ）：source を P で動かし（`metrics.transform_cloud`）、`preprocess.prepare`（記録と同じ config）を通し、参照も `preprocess.prepare` を通して、
  `metrics.class_inlier_ratio(src_p, dst_p, T, cfg["semantic_icp"]["max_corr_dist"])`（0.3 m）。M3 の config は R49・R52・R66 の config、CRASLAB は `r67_trial.cfg()`
点群（前処理の前の source の点で作る）
  (1) 元：記録と同じ source（M3 は slam_mesh の 200,000 点・seed 0、CRASLAB は入力の PLY の点）
  (2) 範囲の内側だけ：(1) の点を正解（G1・G_C）で置いたとき、範囲の内側にある点だけ。範囲は R76 §5 の r_out と同じ
      （CRASLAB：参照の部屋の箱（R68 §2-1 を各辺 0.35 m 広げたもの、R2d は R2）の xy。M3：参照の床の区画（R66 の `cells_E2`・`cells_E3` の床、0.25 m）の和から 0.35 m 以内、0.01 m の格子の距離変換）
  (3) (1) から、(2) で除いた点と同じ数の点を内外を問わず `default_rng(s)` で除いたもの（s = 0〜4）
正しい候補：`per_trial(T, P, G, Ω, None)` で e_R < 45° かつ e_Ω < 1.0 m の候補（Ω は記録と同じ：M3 は `truth`、CRASLAB は Ω_R）
P4 の内訳（点群 (1)）：前処理の後の source の点 q（P で動かした座標）を正解の配置 G P⁻¹ q に戻し、範囲の内か外かを決める。候補 T で置いた点のうち、同じクラスの参照の点が 0.3 m 以内にある点（分子）を
  内側・外側に分けて数える。分子の和が `class_inlier_ratio` × 分母と一致することを確かめる
1 位の候補の失敗の形：R71 の `decompose`・`kind`（中心も R71 と同じ）
出力：`~/rizu/r79_data/rows.json`、Vault `Reports/assets/r79/`（`trials.csv`・`candidates.csv`・`tables.md`・`check.json`）
使い方：python r79.py
"""
import csv, json, os, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52", "Registration/scripts/r60", "Registration/scripts/r66",
          "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r71", "Registration/scripts/r76"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r79_data"; OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r79"
CRD = {"CRASLAB R68": "r68_data", "CRASLAB R69": "r69_data", "CRASLAB R72b": "r72_data"}


def targets():
    r = json.load(open(H + "/r76_data/rout.json"))["rows"]
    return [(a["data"], tuple(a["key"])) for a in r if a["data"] != "M3 rescore A" and a["class"].get("select", 0) > 0]


def classes(data, key):
    if data == "M3 R52":
        r54 = {(r["f"], r["target"], r["k"]): r["main"]["class"] for r in json.load(open(H + "/r54_data/trials.json"))["rows"] if r["method"] == "full" and r["data"] == "real"}
        return {k: r54[(key[0], key[1], k)] for k in range(10)}
    if data == "M3 R66":
        return {r["k"]: r["class"] for r in json.load(open(H + "/r66_data/trials_tail.json"))["rows"] if r["f"] == key[0] and r["target"] == key[1]}
    return {r["k"]: r["class"] for r in json.load(open("%s/%s/trials.json" % (H, CRD[data])))["rows"] if r["ref"] == key[0] and r["input"] == key[1]}


def setup(data, key):
    """(cfg, src, dst, recs, G, om, inside_fn, center)"""
    from regbim import io_utils
    from regbim.labels import LabeledCloud
    import r71 as R71
    import r76 as R76
    if data.startswith("M3"):
        import r49_run as RR, r52_run as R52, r66_run as R66
        from r49_score import truth
        f, t = key
        if data == "M3 R52":
            cfg = RR.config("real", t, "full") if f == "1p0" else R52.config(t, f)
            path = (H + "/r49_data/results/real/full/%s.json" % t) if f == "1p0" else (H + "/r52_data/results/f%s/%s.json" % (f, t))
        else:
            cfg = R66.config(t, f); path = H + "/r66_data/results/tail_f%s/%s.json" % (f, t)
        src = io_utils.load_source_cloud(cfg); dst = io_utils.load_reference_cloud(cfg)
        Gs, om, _ = truth("real", t); G = np.asarray(Gs["1"]); E = t.split("__")[1]
        ins = R76.m3_range(E); inside = lambda Y: ins(Y[:, :2]); c = R71.m3_centers()[E]
    else:
        import r67_trial as TR
        S, n = key; d = CRD[data]; cfg = TR.cfg(); cfg["source"] = {"type": "points_ply", "mesh_path": "%s/%s/inputs/%s_%s.ply" % (H, d, S, n)}
        src = io_utils.load_source_cloud(cfg); z = np.load("%s/%s/refs/%s.npz" % (H, d, S)); dst = LabeledCloud(points=z["points"], labels=z["labels"], normals=z["normals"], meta={})
        path = "%s/%s/results/%s_%s.json" % (H, d, S, n); G = X.GC(); om = np.load("%s/%s/refs/omega_%s.npy" % (H, d, S))
        box = X.box("R2" if S == "R2d" else S); inside = lambda Y: X.inbox(Y, box); c = R71.cr_centers()["R2" if S == "R2d" else S]
    return cfg, src, dst, json.load(open(path))["rows"], G, om, inside, c


def subset(cloud, m):
    from regbim.labels import LabeledCloud
    return LabeledCloud(points=cloud.points[m], labels=cloud.labels[m], normals=(cloud.normals[m] if cloud.normals is not None else None), meta=dict(cloud.meta))


def breakdown(sp, dp, T, th, inside_q):
    from regbim import metrics
    moved = metrics.apply_sim3(np.asarray(T), sp.points); n_in = n_out = total = 0
    for cl in set(np.unique(sp.labels)) & set(np.unique(dp.labels)):
        sm, dm = sp.labels == cl, dp.labels == cl
        if not sm.any() or not dm.any():
            continue
        d, _ = cKDTree(dp.points[dm]).query(moved[sm], k=1); hit = d < th; total += int(sm.sum())
        n_in += int((hit & inside_q[sm]).sum()); n_out += int((hit & ~inside_q[sm]).sum())
    return n_in, n_out, total


def job(a):
    from regbim import metrics, preprocess
    from r41_rescore import per_trial
    import r71 as R71
    data, key = a; t0 = time.time()
    cfg, src, dst, recs, G, om, inside, c = setup(data, key); cls = classes(data, key); th = float(cfg["semantic_icp"]["max_corr_dist"])
    dp = preprocess.prepare(dst, cfg)
    insrc = inside(metrics.apply_sim3(G, src.points)); n_removed = int((~insrc).sum())
    variants = {"1": np.ones(len(insrc), bool), "2": insrc}
    for s in range(5):
        m = np.ones(len(insrc), bool); m[np.random.default_rng(s).choice(len(insrc), n_removed, replace=False)] = False; variants["3_s%d" % s] = m
    out = []; cand_rows = []
    for k in sorted(cls):
        if cls[k] not in ("select", "success"):
            continue
        r = recs[str(k)]; P = np.asarray(r["P"]); Ts = [np.asarray(T) for T in r["diag"]["after_icp"]]
        es = [per_trial(T, P, G, om, None) for T in Ts]; ok = [bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0) for e in es]
        rec_scores = np.asarray(r["diag"]["scores"], float); rec_top = int(np.argsort(-rec_scores, kind="stable")[0])
        row = {"data": data.split()[0], "source": data, "input": "|".join(key), "k": k, "record_class": cls[k], "n_src": int(len(insrc)), "n_removed": n_removed,
               "r_out": float(n_removed / len(insrc)), "ok": ok, "record_top": rec_top, "record_top_ok": ok[rec_top], "variants": {}}
        for vn, m in variants.items():
            sp = preprocess.prepare(metrics.transform_cloud(subset(src, m) if vn != "1" else src, P), cfg)
            sc = np.array([float(metrics.class_inlier_ratio(sp, dp, T, th)) for T in Ts]); top = int(np.argsort(-sc, kind="stable")[0])
            okm = [sc[i] for i in range(4) if ok[i]]; ngm = [sc[i] for i in range(4) if not ok[i]]
            row["variants"][vn] = {"scores": sc.tolist(), "top": top, "top_ok": ok[top], "best_ok": (max(okm) if okm else None), "best_notok": (max(ngm) if ngm else None), "n_prepared": int(len(sp.points))}
            if vn == "1":
                inside_q = inside(metrics.apply_sim3(G @ np.linalg.inv(P), sp.points)); chk = []
                for i, T in enumerate(Ts):
                    ni, no, tot = breakdown(sp, dp, T, th, inside_q); chk.append(abs((ni + no) / max(tot, 1) - sc[i]))
                    cand_rows.append({"data": row["data"], "input": row["input"], "k": k, "record_class": cls[k], "cand": i, "ok": ok[i], "selected_record": i == rec_top,
                                      "top_rescore1": i == top, "score": sc[i], "denominator": tot, "numerator_inside": ni, "numerator_outside": no})
                row["breakdown_check_maxdiff"] = float(max(chk))
        E = Ts[row["variants"]["1"]["top"]] @ np.linalg.inv(G @ np.linalg.inv(P)); s_, tilt, yaw, d = R71.decompose(E, c)
        row["top1_kind"] = None if ok[row["variants"]["1"]["top"]] else R71.kind(tilt, yaw, float(np.hypot(*d)))
        row["reproduced"] = row["variants"]["1"]["top"] == rec_top
        row["record_scores_maxdiff"] = float(np.abs(np.asarray(row["variants"]["1"]["scores"]) - rec_scores).max())
        out.append(row)
    print("done", data, key, len(out), "%.0fs" % (time.time() - t0), flush=True)
    return out, cand_rows


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(OUTD, exist_ok=True); t0 = time.time()
    with Pool(8) as pool:
        res = pool.map(job, targets(), chunksize=1)
    rows = [r for a, _ in res for r in a]; cands = [c for _, b in res for c in b]
    json.dump({"rows": rows, "time_s": time.time() - t0}, open(OUT + "/rows.json", "w"), indent=1, default=float)
    def tr(r):
        v = r["variants"]; s3 = [v["3_s%d" % s]["top_ok"] for s in range(5)]
        return {"データ": r["data"], "出どころ": r["source"], "入力": r["input"], "試行": r["k"], "記録の結果": {"select": "選択で失った", "success": "成功"}[r["record_class"]],
                "(1)の再現": int(r["reproduced"]), "(1)で1位が正しい": int(v["1"]["top_ok"]), "(2)で1位が正しい": int(v["2"]["top_ok"]),
                "(3)で1位が正しい_種0-4": "".join(str(int(x)) for x in s3), "(1)正しい候補の得点": v["1"]["best_ok"], "(1)正しくない候補の最高点": v["1"]["best_notok"],
                "(2)正しい候補の得点": v["2"]["best_ok"], "(2)正しくない候補の最高点": v["2"]["best_notok"], "r_out": "%.4f" % r["r_out"], "除いた点の数": r["n_removed"],
                "1位の候補の失敗の形_(1)": r["top1_kind"] or "", "記録の得点との差の最大": "%.2e" % r["record_scores_maxdiff"]}
    tr_rows = [tr(r) for r in rows]
    with open(OUTD + "/trials.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(tr_rows[0].keys())); w.writeheader(); w.writerows(tr_rows)
    with open(OUTD + "/candidates.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cands[0].keys())); w.writeheader(); w.writerows(cands)
    # 集計
    md = []; chk = {"breakdown_maxdiff": max(r["breakdown_check_maxdiff"] for r in rows), "record_scores_maxdiff": max(r["record_scores_maxdiff"] for r in rows),
                    "time_s": time.time() - t0}
    def summ(x):
        rep = [r for r in x if r["reproduced"]]; s3 = [sum(r["variants"]["3_s%d" % s]["top_ok"] for r in rep) for s in range(5)]
        return len(x), len(rep), sum(r["variants"]["2"]["top_ok"] for r in rep), s3
    md += ["#### (1) の再現（記録の選択と、点群 (1) で採点し直した 1 位）", "", "| データ | 試行の種類 | 試行 | 一致 | 不一致 |", "|---|---|---|---|---|"]
    for dname in ("M3", "CRASLAB"):
        for cl, cj in (("select", "選択で失った"), ("success", "成功")):
            x = [r for r in rows if r["data"] == dname and r["record_class"] == cl]; md.append("| %s | %s | %d | %d | %d |" % (dname, cj, len(x), sum(r["reproduced"] for r in x), sum(not r["reproduced"] for r in x)))
    md += ["", "不一致の試行：" + ("、".join("%s %s k%d（%s）" % (r["source"], r["input"], r["k"], r["record_class"]) for r in rows if not r["reproduced"]) or "なし"), ""]
    md += ["#### データごと（P1〜P3 の集計は (1) で再現した試行だけ）", "", "| データ | 試行の種類 | 試行の数 | (1) で再現 | (2) で正しい候補が 1 位 | (3) で正しい候補が 1 位（種 0〜4：中央値と範囲） |", "|---|---|---|---|---|---|"]
    for dname in ("M3", "CRASLAB"):
        for cl, cj in (("select", "選択で失った"), ("success", "成功")):
            n, nr, n2, s3 = summ([r for r in rows if r["data"] == dname and r["record_class"] == cl])
            md.append("| %s | %s | %d | %d | %d | %d（%d〜%d） |" % (dname, cj, n, nr, n2, int(np.median(s3)), min(s3), max(s3)))
    md += ["", "#### 入力ごと", "", "| データ | 出どころ | 入力 | 試行の種類 | 試行の数 | (1) で再現 | (2) で正しい候補が 1 位 | (3) で正しい候補が 1 位（中央値と範囲） | r_out |", "|---|---|---|---|---|---|---|---|---|"]
    keys = []
    for r in rows:
        if (r["source"], r["input"]) not in keys:
            keys.append((r["source"], r["input"]))
    for src_, inp in keys:
        for cl, cj in (("select", "選択で失った"), ("success", "成功")):
            x = [r for r in rows if r["source"] == src_ and r["input"] == inp and r["record_class"] == cl]
            if x:
                n, nr, n2, s3 = summ(x); md.append("| %s | %s | %s | %s | %d | %d | %d | %d（%d〜%d） | %.3f |" % (x[0]["data"], src_, inp, cj, n, nr, n2, int(np.median(s3)), min(s3), max(s3), x[0]["r_out"]))
    # P4
    md += ["", "#### P4（選択で失い (1) で再現した試行：内側の一致の数は正しい候補が上、外側の一致の数は選ばれた候補が上）", "", "| データ | 再現した選択の失敗 | 当てはまる試行 |", "|---|---|---|"]
    p4 = {}
    for dname in ("M3", "CRASLAB"):
        x = [r for r in rows if r["data"] == dname and r["record_class"] == "select" and r["reproduced"]]; cnt = 0
        for r in x:
            cs = [c for c in cands if c["data"] == dname and c["input"] == r["input"] and c["k"] == r["k"]]
            sel = next(c for c in cs if c["cand"] == r["record_top"]); okc = [c for c in cs if c["ok"]]
            if okc:
                best = max(okc, key=lambda c: c["score"])
                cnt += int(best["numerator_inside"] > sel["numerator_inside"] and sel["numerator_outside"] > best["numerator_outside"])
        p4[dname] = (len(x), cnt); md.append("| %s | %d | %d |" % (dname, len(x), cnt))
    md += ["", "P4 の比べ方：選ばれた候補（記録の 1 位）と、正しい候補のうち点群 (1) の得点が最も高いもの。"]
    md += ["", "#### 1 位の候補の失敗の形（点群 (1)、選択で失い再現した試行）", "", "| データ | 平行移動 | 90° | 180°・その場 | 180°・ずれあり | 傾き | その他 |", "|---|---|---|---|---|---|---|"]
    for dname in ("M3", "CRASLAB"):
        c = Counter(r["top1_kind"] for r in rows if r["data"] == dname and r["record_class"] == "select" and r["reproduced"])
        md.append("| %s | %s |" % (dname, " | ".join(str(c.get(k, 0)) for k in ("trans", "90", "180_here", "180_shift", "tilt", "other"))))
    chk["P4"] = p4
    open(OUTD + "/tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); json.dump(chk, open(OUTD + "/check.json", "w"), indent=1, default=float)
    print("\n".join(md)); print(json.dumps(chk, default=float))


if __name__ == "__main__":
    main()
