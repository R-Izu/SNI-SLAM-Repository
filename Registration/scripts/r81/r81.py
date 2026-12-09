"""R81：ゼミ用の図 S5〜S7（sni-slam の環境、ブランチ `exp/r81`）。**回す前に commit する。位置合わせは回さない。値は記録から。**

- S5：M3 撮影 C（m3_cor_c）・参照 1 室（E2 = 411）。点群は R49 の config（f 1.0、全フレーム）の source（slam_mesh、200,000 点、seed 0）。BIM は参照（`load_reference_cloud`）の壁のラベルの点を
  半透明の青で描く（面の代わり）。(a) 摂動 P（`r49_run.perturbations("real", "m3_cor_c__E2")[0]`、R60 の k 0 と同じ）で置いた点、(b) 正解 G1 で置いた点。
  matplotlib の 3 次元の散布図（Open3D のオフスクリーンは WSL で落ちる、R70）。視点は (a)(b) で同じ（仰角 28°・方位角 −58°）、表示の範囲は (a)(b) の点群の 1〜99% の範囲の和
- S6：CRASLAB R69 の入力の PLY（R2・q0p75_n1p0、R1・SC）の全点を G_C で置く。範囲の内外は R79 §2-1 と同じ（参照の部屋の箱、R68 §2-1 を各辺 0.35 m 広げたもの、の xy）
- S7：R79 の `~/rizu/r79_data/rows.json` の CRASLAB R69 R1・SC のうち、選択で失った・(2) で 1 位が正しい・(3) 種 0 で 1 位が正しくない試行で k が最小のもの。
  点群は R79 と同じ手順で作り直す（(1) PLY の点、(2) 範囲の内側だけ、(3) 同じ数を `default_rng(0)` で除く。P で動かして `preprocess.prepare`）。
  上段：前処理の後の点を正解の位置（G P⁻¹ q）に置いたもの。下段：1 位の候補 T で置いた点。得点は R79 と同じ式で計算し直し、R79 の記録と比べる
出力：Vault `Reports/assets/r81/`
使い方：python r81.py
"""
import csv, json, os, sys
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r71",
          "Registration/scripts/r76", "Registration/scripts/r79"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r81"
FONT = "/mnt/c/Windows/Fonts/NotoSansJP-VF.ttf"
BLUE, ORANGE, PURPLE, GREEN, VERM = "#0072B2", "#E69F00", "#CC79A7", "#009E73", "#D55E00"
KJ = {"trans": "平行移動した候補", "90": "90° 回った候補", "180_here": "180° 回った候補", "180_shift": "180° 回ってずれた候補", "tilt": "傾いた候補", "other": "その他の誤った候補"}


def plt_setup():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fm.fontManager.addfont(FONT); name = fm.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"font.family": name, "font.size": 14, "axes.titlesize": 15, "pdf.fonttype": 42, "axes.unicode_minus": False})
    return plt


def save(fig, name):
    os.makedirs(OUTD, exist_ok=True); fig.savefig("%s/%s.pdf" % (OUTD, name), bbox_inches="tight"); fig.savefig("%s/%s.png" % (OUTD, name), dpi=300, bbox_inches="tight")


def wcsv(name, rows):
    with open("%s/%s.csv" % (OUTD, name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def ifc_walls():
    from regbim.labels import NAME_TO_ID
    z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); W = z["points"][z["labels"] == NAME_TO_ID["wall"]]
    return W[np.random.default_rng(0).choice(len(W), 200000, replace=False)]


def plan(ax, W, S):
    inS = X.inbox(W, X.box(S))
    ax.scatter(W[~inS, 0], W[~inS, 1], s=0.05, c="0.82", rasterized=True); ax.scatter(W[inS, 0], W[inS, 1], s=0.08, c=BLUE, rasterized=True)
    for nn, (x0, x1, y0, y1) in X.ROOMS.items():
        ax.text((x0 + x1) / 2, y1 - 1.0, nn, ha="center", fontsize=14, color="0.35")
    ax.set_aspect("equal"); ax.set_xlim(-11, 9.5); ax.set_ylim(-6, 21); ax.set_xticks([]); ax.set_yticks([])


def figS5(plt):
    from regbim import io_utils, metrics
    from regbim.labels import NAME_TO_ID
    import r49_run as RR
    from r49_score import truth
    t = "m3_cor_c__E2"; cfg = RR.config("real", t, "full"); s = io_utils.load_source_cloud(cfg); d = io_utils.load_reference_cloud(cfg)
    P = np.asarray(RR.perturbations("real", t)[0]); G = np.asarray(truth("real", t)[0]["1"]); rg = np.random.default_rng(0)
    W = d.points[d.labels == NAME_TO_ID["wall"]]; W = W[rg.choice(len(W), min(len(W), 30000), replace=False)]
    i = rg.choice(len(s.points), 25000, replace=False); YA, YB = metrics.apply_sim3(P, s.points[i]), metrics.apply_sim3(G, s.points[i])
    allp = np.vstack([np.percentile(YA, [1, 99], axis=0), np.percentile(YB, [1, 99], axis=0), W.min(0, keepdims=True), W.max(0, keepdims=True)])
    lo, hi = allp.min(0), allp.max(0); ctr = (lo + hi) / 2; half = (hi - lo).max() / 2   # 表示の範囲：(a)(b) の点群の 1〜99% と壁の外接箱（縦横の比は実寸）
    fig = plt.figure(figsize=(13.33, 6.0))
    for j, Y in enumerate((YA, YB)):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], s=0.5, c=ORANGE, alpha=0.25, depthshade=False, rasterized=True)
        ax.scatter(W[:, 0], W[:, 1], W[:, 2], s=1.5, c=BLUE, alpha=0.55, depthshade=False, rasterized=True)   # 壁は点群の後に描く
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(tuple(hi - lo))
        ax.view_init(elev=28, azim=-58); ax.set_axis_off(); ax.dist = 7.5
    fig.tight_layout(); save(fig, "figS5_overlay"); plt.close(fig)
    return {"target": t, "k": 0, "n_points_drawn": 25000, "n_wall_points_drawn": int(len(W)), "elev": 28, "azim": -58, "limits_lo": lo.tolist(), "limits_hi": hi.tolist()}


def figS6(plt, W):
    from regbim import io_utils, metrics
    rout = {(r["key"][0], r["key"][1]): r["r_out"] for r in json.load(open(H + "/r76_data/rout.json"))["rows"] if r["data"] == "CRASLAB R69"}
    G = X.GC(); fig, axs = plt.subplots(1, 2, figsize=(13.33, 8.6)); rows = []
    for ax, (S, n, title) in zip(axs, (("R2", "q0p75_n1p0", "(1) 対象の部屋＋よく似た隣の部屋"), ("R1", "SC", "(2) 対象の部屋＋廊下"))):
        src = io_utils.load_source_cloud({"source": {"type": "points_ply", "mesh_path": "%s/r69_data/inputs/%s_%s.ply" % (H, S, n)}})
        Y = metrics.apply_sim3(G, src.points); ins = X.inbox(Y, X.box(S)); plan(ax, W, S)
        ax.scatter(Y[ins, 0], Y[ins, 1], s=0.15, c=ORANGE, alpha=0.6, rasterized=True); ax.scatter(Y[~ins, 0], Y[~ins, 1], s=0.15, c=PURPLE, alpha=0.6, rasterized=True)
        frac = float((~ins).mean()); ax.set_title(title)
        ax.text(0.5, -0.02, "入力の点 %s 点、BIM の範囲の外 %.1f%%" % (f"{len(Y):,}", 100 * frac), transform=ax.transAxes, ha="center", va="top", fontsize=14)
        rows.append({"入力": "%s・%s" % (S, n), "点の数": len(Y), "外の点の数": int((~ins).sum()), "割合": "%.6f" % frac, "R76_r_out": "%.6f" % rout[(S, n)], "差": "%.2e" % abs(frac - rout[(S, n)])})
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c="0.82", lw=3, label="建物の壁"), Line2D([], [], c=BLUE, lw=3, label="参照に使った部屋の壁"),
         Line2D([], [], marker="o", ls="", mfc=ORANGE, mec=ORANGE, ms=9, label="観測（BIM の範囲の内側）"), Line2D([], [], marker="o", ls="", mfc=PURPLE, mec=PURPLE, ms=9, label="観測（BIM の範囲の外）")]
    fig.tight_layout(); fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03)); save(fig, "figS6_inputs"); plt.close(fig)
    wcsv("figS6_counts", rows); return rows


def figS7(plt, W):
    from regbim import io_utils, metrics, preprocess
    from regbim.labels import LabeledCloud
    from r41_rescore import per_trial
    import r67_trial as TR
    import r71 as R71
    rows79 = [r for r in json.load(open(H + "/r79_data/rows.json"))["rows"] if r["source"] == "CRASLAB R69" and r["input"] == "R1|SC"]
    cand = sorted([r for r in rows79 if r["record_class"] == "select" and r["variants"]["2"]["top_ok"] and not r["variants"]["3_s0"]["top_ok"]], key=lambda r: r["k"])
    if not cand:
        return None
    sel = cand[0]; k = sel["k"]; S, n = "R1", "SC"
    cfg = TR.cfg(); cfg["source"] = {"type": "points_ply", "mesh_path": "%s/r69_data/inputs/%s_%s.ply" % (H, S, n)}; src = io_utils.load_source_cloud(cfg)
    z = np.load("%s/r69_data/refs/%s.npz" % (H, S)); dst = LabeledCloud(points=z["points"], labels=z["labels"], normals=z["normals"], meta={}); dp = preprocess.prepare(dst, cfg)
    rec = json.load(open("%s/r69_data/results/%s_%s.json" % (H, S, n)))["rows"][str(k)]; P = np.asarray(rec["P"]); Ts = [np.asarray(T) for T in rec["diag"]["after_icp"]]
    G = X.GC(); om = np.load("%s/r69_data/refs/omega_%s.npy" % (H, S)); th = float(cfg["semantic_icp"]["max_corr_dist"]); box = X.box(S)
    ok = [bool((lambda e: e["v"] and e["eR"] < 45 and e["eO"] < 1.0)(per_trial(T, P, G, om, None))) for T in Ts]
    ins = X.inbox(metrics.apply_sim3(G, src.points), box); nrem = int((~ins).sum())
    m3 = np.ones(len(ins), bool); m3[np.random.default_rng(0).choice(len(ins), nrem, replace=False)] = False
    sub = lambda m: LabeledCloud(points=src.points[m], labels=src.labels[m], normals=(src.normals[m] if src.normals is not None else None), meta=dict(src.meta))
    fig, axs = plt.subplots(2, 3, figsize=(13.33, 11.5)); vals = []; c = R71.cr_centers()[S]; chk = []
    for j, (vn, m, title) in enumerate((("1", None, "(1) 元の点群"), ("2", ins, "(2) BIM の範囲の外を除く"), ("3_s0", m3, "(3) 同じ数を無作為に除く"))):
        sp = preprocess.prepare(metrics.transform_cloud(src if m is None else sub(m), P), cfg)
        sc = np.array([float(metrics.class_inlier_ratio(sp, dp, T, th)) for T in Ts]); top = int(np.argsort(-sc, kind="stable")[0])
        chk.append({"variant": vn, "scores_maxdiff_vs_r79": float(np.abs(sc - np.asarray(sel["variants"][vn]["scores"])).max()), "top_same_as_r79": top == sel["variants"][vn]["top"]})
        Yt = metrics.apply_sim3(G @ np.linalg.inv(P), sp.points); it = X.inbox(Yt, box); Yc = metrics.apply_sim3(Ts[top], sp.points)
        ax = axs[0, j]; plan(ax, W, S); ax.scatter(Yt[it, 0], Yt[it, 1], s=0.4, c=ORANGE, alpha=0.7, rasterized=True); ax.scatter(Yt[~it, 0], Yt[~it, 1], s=0.4, c=PURPLE, alpha=0.7, rasterized=True)
        ax.set_title(title); ax.text(0.5, -0.03, "点の数 %s" % f"{len(sp.points):,}", transform=ax.transAxes, ha="center", va="top", fontsize=14)
        E = Ts[top] @ np.linalg.inv(G @ np.linalg.inv(P)); s_, tilt, yaw, d = R71.decompose(E, c); kd = None if ok[top] else R71.kind(tilt, yaw, float(np.hypot(*d)))
        ax = axs[1, j]; plan(ax, W, S); ax.scatter(Yc[:, 0], Yc[:, 1], s=0.4, c=GREEN if ok[top] else VERM, alpha=0.7, rasterized=True)
        ax.text(0.5, -0.03, "1 位：%s（得点 %.3f）" % ("正しい候補" if ok[top] else KJ[kd], sc[top]), transform=ax.transAxes, ha="center", va="top", fontsize=14)
        vals.append({"試行k": k, "点群": vn, "点の数_前処理の後": len(sp.points), "点の数_前処理の前": int(len(src.points) if m is None else m.sum()),
                     **{"候補%d_得点" % i: "%.5f" % sc[i] for i in range(4)}, **{"候補%d_正しい" % i: int(ok[i]) for i in range(4)},
                     "1位の候補": top, "1位が正しい": int(ok[top]), "失敗の形": kd or ""})
    fig.tight_layout(); save(fig, "figS7_rescore_clouds"); plt.close(fig); wcsv("figS7_values", vals)
    return {"k": k, "candidates_k": [r["k"] for r in cand], "check": chk}


def main():
    import time
    t0 = time.time(); plt = plt_setup(); os.makedirs(OUTD, exist_ok=True); W = ifc_walls()
    res = {"S5": figS5(plt), "S6": figS6(plt, W), "S7": figS7(plt, W), "time_s": None}
    res["time_s"] = time.time() - t0
    json.dump(res, open(OUTD + "/check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float); print(json.dumps(res, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
