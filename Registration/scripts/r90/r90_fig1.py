"""R90（§1-3）：Fig. 1 の凡例の e_R・e_Ω を下付きの数式表記にする。R88b の r88b.py を写し、凡例の文字と出力先だけを変えた（値・試行・描き方は R88b と同じ）。
出力：Vault `Reports/assets/r90/fig1_pipeline.png`・`.pdf`、`fig1_values.json`

R88b の説明（元のまま）：
R88b：Fig. 1（手法の流れ：inputs → generation → candidate pruning → selection）を、R70 の demo_1 と同じ保存済みの点群から英語で作る
（sni-slam の環境、ブランチ `exp/r88`）。**回す前に commit する。位置合わせは回さない。値は書き出し済みのフォルダの transforms.csv から読む。**

- 試行：R70 の demo_1（R59 の成功例、M3・m3_cor_a・E2・k 0）。点群は R70 と同じ書き出し済みのフォルダ `Reports/assets/r59_fig41/`（voxel 0.10 m の版）
  の `1_gt/bim_reference.ply`・`2_initial/slam_initial.ply`・`4_icp16/cand_*.ply`・`5_prune4/cand_*.ply`・`6_final/slam_final.ply`。各雲から最大 20,000 点（`default_rng(0)`、R70 と同じ）
- 描き方：R70 の 3 次元の静止画は 1 枚に 1 候補なので、同じ点群を上から見た xy の図（平面図）で並べる。表示の範囲はどの枠も同じ（全候補と参照の点の 1〜99% の外接箱 ± 1.0 m を横 3：縦 2 に広げたもの）
- (b) generation：短い ICP の後の 16 候補（4 向き × 4 位置。行＝向き yaw_index、列＝その向きの中の順）。次に進む候補は、方式の規則（`proposed.py` の `best_per_yaw`：
  向きごとに短い ICP の採点 score_short が最大の候補）で決める。R59 の記録に score_short は無いため、書き出しの `score_short_recomputed` を使う
- (c) candidate pruning：通常の ICP の後の 4 候補（`5_prune4`）。選ばれた候補は `selected`
- (d) selection：最終（`6_final`）。採点は記録の score（同じクラスの点の重なりの割合）
- 色：BIM 青、観測オレンジ、残らない候補は灰、基準内（e_R < 45°・e_Ω < 1.0 m、`correct_main`）は緑の枠、次に進む候補・選ばれた候補は太い枠
出力：Vault `Reports/assets/r88/fig1_pipeline.png`（300 dpi）・`.pdf`、`fig1_values.json`
使い方：python r88b.py
"""
import csv, json, os
import numpy as np

V = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets"; SRC = V + "/r59_fig41"; OUTD = V + "/r90"
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
MM = 1 / 25.4


def read_ply(p):
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(p).points)


def sub(X, n=20000):
    return X if len(X) <= n else X[np.sort(np.random.default_rng(0).choice(len(X), n, replace=False))]


def rows(s):
    return list(csv.DictReader(open("%s/%s/transforms.csv" % (SRC, s))))


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import matplotlib.patches
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "text.color": "black"})
    ref = sub(read_ply(SRC + "/1_gt/bim_reference.ply")); init = sub(read_ply(SRC + "/2_initial/slam_initial.ply"))
    st = {s: rows(s) for s in ("4_icp16", "5_prune4", "6_final")}
    cl = {s: [sub(read_ply("%s/%s/%s" % (SRC, s, r["file"]))) for r in st[s]] for s in st}
    best = {}
    for i, r in enumerate(st["4_icp16"]):
        y = int(r["yaw_index"]); sc = float(r["score_short_recomputed"])
        if y not in best or sc > best[y][1]:
            best[y] = (i, sc)
    adv = {v[0] for v in best.values()}

    # 表示の範囲：全候補（短い ICP の後・通常の ICP の後・最終）と参照の点の 1〜99% の外接箱を、どの枠でも同じにする
    lo, hi = ref.min(0) - 8.0, ref.max(0) + 8.0   # 参照の外接箱 ± 8 m（誤った候補は一部が枠の外に出る）
    span = max(hi[0] - lo[0], (hi[1] - lo[1]) * 1.5); cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    lo[0], hi[0], lo[1], hi[1] = cx - span / 2, cx + span / 2, cy - span / 3, cy + span / 3   # 横 3：縦 2 の枠
    W, Hh = 190 * MM, 100 * MM
    fig = plt.figure(figsize=(W, Hh))

    def axes(x, y, w):   # 横 3：縦 2 の枠（図の座標で x, y, 幅）
        return fig.add_axes([x, y, w, w * W / Hh * 2 / 3])

    def plan(ax, X, col, frame="0.75", fw=0.6, ls="-", alpha=0.85, s=0.25):
        if X is not None:
            ax.scatter(X[:, 0], X[:, 1], s=s, c=col, alpha=alpha, rasterized=True, linewidths=0)
        ax.scatter(ref[:, 0], ref[:, 1], s=0.04, c=BLUE, alpha=0.35, rasterized=True, linewidths=0)   # BIM は候補の上に半透明で
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(frame); sp.set_linewidth(fw); sp.set_linestyle(ls)

    def style(go, ok):   # 枠の色・太さ・線の種類
        if go:
            return (GREEN if ok else "black"), 2.0, "-"
        return (GREEN, 1.2, "--") if ok else ("0.75", 0.6, "-")
    top = 0.90
    # (a)
    fig.text(0.0, 0.97, "(a) Inputs", fontsize=9, fontweight="bold", va="top")
    ax = axes(0.0, 0.56, 0.17); plan(ax, None, ORANGE); ax.set_title("BIM reference point cloud\n(class-labelled)", fontsize=7)
    ax = axes(0.0, 0.20, 0.17); plan(ax, init, ORANGE, s=0.2); ax.set_title("observed point cloud\n(class-labelled, input pose)", fontsize=7)
    # (b)
    fig.text(0.20, 0.97, "(b) Generation", fontsize=9, fontweight="bold", va="top"); fig.text(0.20, 0.925, "16 candidates: 4 orientations × 4 positions,\nafter short ICP", fontsize=7.5, va="top")
    tw = 0.085; vals_b = []
    for i, r in enumerate(st["4_icp16"]):
        y, j = int(r["yaw_index"]), i % 4; ok = r["correct_main"] == "1"; go = i in adv
        ax = axes(0.225 + j * (tw + 0.006), 0.66 - y * 0.155, tw); f, w_, l_ = style(go, ok)
        plan(ax, cl["4_icp16"][i], ORANGE if go else "0.55", f, w_, l_, alpha=0.85 if go else 0.5, s=0.12)
        if j == 0:
            ax.set_ylabel("orient. %d" % (y + 1), fontsize=7)
        if y == 0:
            ax.set_title("position %d" % (j + 1), fontsize=7)
        vals_b.append({"cand": i, "yaw": y, "eO": float(r["eO_m"]), "eR": float(r["eR_deg"]), "score_short_recomputed": float(r["score_short_recomputed"]), "advances": go, "qualifying": ok})
    # (c)
    fig.text(0.60, 0.97, "(c) Candidate pruning", fontsize=9, fontweight="bold", va="top"); fig.text(0.60, 0.925, "final four: one per orientation,\nafter ICP", fontsize=7.5, va="top"); vals_c = []
    for i, r in enumerate(st["5_prune4"]):
        ok = r["correct_main"] == "1"; sel = r["selected"] == "1"
        ax = axes(0.605 + (i % 2) * 0.105, 0.55 - (i // 2) * 0.30, 0.10); f, w_, l_ = style(sel, ok)
        plan(ax, cl["5_prune4"][i], ORANGE if sel else "0.55", f, w_, l_, alpha=0.85 if sel else 0.5, s=0.15)
        ax.set_title("orient. %d\noverlap %.3f" % (int(r["yaw_index"]) + 1, float(r["score_record"])), fontsize=7)
        vals_c.append({"cand": i, "yaw": int(r["yaw_index"]), "score": float(r["score_record"]), "eO": float(r["eO_m"]), "eR": float(r["eR_deg"]), "selected": sel, "qualifying": ok})
    # (d)
    fig.text(0.83, 0.97, "(d) Selection", fontsize=9, fontweight="bold", va="top"); fig.text(0.83, 0.925, "candidate with the highest\nsame-class overlap", fontsize=7.5, va="top")
    r = st["6_final"][0]; ok = r["correct_main"] == "1"; ax = axes(0.83, 0.40, 0.17)
    plan(ax, cl["6_final"][0], ORANGE, GREEN if ok else "black", 2.0, "-", s=0.2)
    ax.set_xlabel("overlap %.3f\nrotation error %.1f°\ndisplacement error %.2f m" % (float(r["score_record"]), float(r["eR_deg"]), float(r["eO_m"])), fontsize=7)
    for x in (0.585, 0.815):   # 段階の間の矢印
        fig.patches.append(matplotlib.patches.FancyArrow(x, 0.48, 0.012, 0, width=0.006, head_width=0.03, head_length=0.008, transform=fig.transFigure, color="0.3"))
    fig.patches.append(matplotlib.patches.FancyArrow(0.185, 0.48, 0.012, 0, width=0.006, head_width=0.03, head_length=0.008, transform=fig.transFigure, color="0.3"))
    h = [Line2D([], [], marker="o", ls="", mfc=BLUE, mec=BLUE, ms=4, label="BIM reference point cloud"),
         Line2D([], [], marker="o", ls="", mfc=ORANGE, mec=ORANGE, ms=4, label="observed point cloud, candidate that advances / is selected"),
         Line2D([], [], marker="o", ls="", mfc="0.55", mec="0.55", ms=4, label="observed point cloud, candidate that does not advance"),
         Patch(facecolor="none", edgecolor="black", lw=2.0, label="advances to the next stage / selected"),
         Patch(facecolor="none", edgecolor=GREEN, lw=2.0, label=r"qualifying candidate ($e_{R} < 45^{\circ}$, $e_{\Omega} < 1.0$ m)"),
         Patch(facecolor="none", edgecolor=GREEN, lw=1.2, ls="--", label="qualifying candidate that does not advance")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.10), ncol=2, frameon=False, fontsize=7.5)
    os.makedirs(OUTD, exist_ok=True)
    fig.savefig(OUTD + "/fig1_pipeline.pdf", bbox_inches="tight"); fig.savefig(OUTD + "/fig1_pipeline.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    res = {"trial": "M3, m3_cor_a, E2, k 0 (R59 / R70 demo_1)", "advancing_short_icp_candidates": sorted(adv), "generation": vals_b, "pruning": vals_c,
           "final": {"score": float(r["score_record"]), "eR": float(r["eR_deg"]), "eO": float(r["eO_m"]), "qualifying": ok, "after_icp_index": int(r["selected_after_icp_index"])},
           "view_xy": [lo[:2].tolist(), hi[:2].tolist()]}
    json.dump(res, open(OUTD + "/fig1_values.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ("generation",)}))


if __name__ == "__main__":
    main()
