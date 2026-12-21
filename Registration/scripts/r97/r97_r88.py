"""R97 B10：r91/r91_r88.py を写し、次の置き換えと出力先（Reports/assets/r97/）だけを変えた。値・試行・色・描き方は元と同じ。
- `ax.set_ylabel("best displacement error\nafter generation $b_{gen}$ [m]")` → `ax.set_ylabel("best displacement error\nbefore short ICP $b_{gen}$ [m]")`
- `ROLE_CR = {"R2": "target room", "R1": "similar adjacent room", "C": "corridor", "L": "left room", "R3": "other room"}` → `ROLE_CR = {"R2": "Room 2", "R1": "Room 1", "C": "corridor", "L": "left room", "R3": "Room 3"}`
- `F4 = [("Target room, 75% depth", "r69", "R2", "q0p75_n0"), ("Target room 75% + similar adjacent room", "r69", "R2", "q0p75_n1p0"),
      ("Similar adjacent room alone", "r69", "R1", "q1p0_n0"), ("Similar adjacent room + corridor", "r69", "R1", "SC"),` → `F4 = [("Target Room 2, 75% depth", "r69", "R2", "q0p75_n0"), ("Target Room 2, 75% + Room 1", "r69", "R2", "q0p75_n1p0"),
      ("Target Room 1 alone", "r69", "R1", "q1p0_n0"), ("Target Room 1 + corridor", "r69", "R1", "SC"),`
- `F4S = ["Target\n75%", "Target 75%\n+ similar\nadjacent", "Similar\nadjacent\nalone", "Similar\nadjacent\n+ corridor",` → `F4S = ["Room 2\n75%", "Room 2\n75%\n+ Room 1", "Room 1\nalone", "Room 1\n+ corridor",`

元の説明：
R91：図の中の文字を本文の記号と呼び名に合わせる（W19）。r88.py を写し、次の置き換えと出力先（Reports/assets/r91/）だけを変えた。値・試行・色・描き方は元と同じ。
- `("prop", "Proposed")` → `("prop", "Evaluated pipeline")`
- `"Example 1: proposed succeeded, STSL failed"` → `"Example 1: evaluated pipeline succeeded, STSL failed"`
- `"Example 2: proposed failed, STSL succeeded"` → `"Example 2: evaluated pipeline failed, STSL succeeded"`
- `(δ = 0.30 m)"` → `($\tau$ = 0.30 m)"`

元の説明：
R88：論文の図を英語・3 段階・本人の指摘に合わせて描き直す（sni-slam の環境、ブランチ `exp/r88`、`exp/r87` から）。
**回す前に commit する。位置合わせは回さない。値・試行・規則は変えない（記録から読む）。**

図と元
- Fig. 2：R83 `figS8_comparison`（R55 の `trials.json`、条件 A、共通の調整の後）。例 1 は R83 と同じ試行（E2・f 0.6・m3_cor_a・k 0、本手法が成功・STSL が推定なし）。
  例 2 は「本手法が失敗し STSL が成功」の 12 試行（条件 A・調整の後）から、参照 E2 → E3、f 0.6 → 1.0、scan a → d、k の順で最初のもの。
  正解の置き方を青、推定はどの手法もオレンジ。BIM の壁は薄い灰、参照の壁は濃い灰
- Fig. 3：R77 `fig1b_coverage_bgen`（R77 の `fig1_points` と同じ点）。凡例を図の外に。対数の縦軸と線形の縦軸の 2 版
- Fig. 4(a)(b)：R77 `fig2ab_stages_modes` の 6 入力。段階は 3 つ（R87 の数え方：作成〔短い ICP を含む〕＝ s、絞り込み＝ a、最終＝ f）。
  (b) は最終の結果を、成功と失った段階（作成・絞り込み・選択）で積み上げる。割合の版と件数の版。失敗の形（R71）の積み上げの版も同じ色の規則で別に出す
- Fig. 4(c)：R77 `fig2c_final_poses`（同じ 2 試行）。縦軸の単位、凡例（線・印・矢印）、部屋の名前を壁から離す
- Fig. 5：R81 `figS7_rescore_clouds`（同じ試行・同じ点群・同じ得点の式）。文字を英語に
- 平面図（新）：Building A（IFC の 410・411、R66 の曲線と同じ軌跡、E2・E3 の範囲＝参照の床の点）と CRASLAB（IFC の壁、R68 §2-1 の部屋の箱）
段階の色（全図で共通）：作成 = 朱 #D55E00、絞り込み = 赤紫 #CC79A7、選択 = 青 #0072B2、成功 = 薄い灰 0.80
呼び名：Building A の対象の部屋 = 411、隣の部屋 = 410。CRASLAB の対象の部屋 = R2、似た隣の部屋 = R1、廊下 = C、左の部屋 = L、R3 = 反対側の部屋
出力：Vault `Reports/assets/r88/`（PNG 300 dpi・PDF、`values.json`）
使い方：python r88.py
"""
import csv, json, math, os, sys
from collections import Counter
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52", "Registration/scripts/r55", "Registration/scripts/r60",
          "Registration/scripts/r66", "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r71", "Registration/scripts/r76",
          "Registration/scripts/r77", "Registration/scripts/r79"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r97"
MM = 1 / 25.4
BLUE, ORANGE, SKY, GREEN, YELLOW, VERM, PURPLE = "#0072B2", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#D55E00", "#CC79A7"
ST = {"generation": VERM, "pruning": PURPLE, "selection": BLUE, "success": "0.80"}
ROLE_CR = {"R2": "Room 2", "R1": "Room 1", "C": "corridor", "L": "left room", "R3": "Room 3"}
VALS = {}


def okv(e):
    return bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0)


def new_cls(t):
    g, s, a, f = t
    return "success" if f else "generation" if not s else "pruning" if not a else "selection"


def plt_setup():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black"})
    return plt


def save(fig, name):
    os.makedirs(OUTD, exist_ok=True); fig.savefig("%s/%s.pdf" % (OUTD, name), bbox_inches="tight"); fig.savefig("%s/%s.png" % (OUTD, name), dpi=300, bbox_inches="tight")


# ---------------- Fig. 2 ----------------
def fig2(plt):
    from regbim import io_utils, metrics
    from regbim.labels import NAME_TO_ID
    from r41_rescore import per_trial
    from r49_score import truth
    import r49_run as RR
    import r55_common as C55
    okr = lambda x: bool(x.get("refined") and x["refined"]["v"] and x["refined"]["eR"] < 45 and x["refined"]["eO"] < 1.0)
    none_est = lambda x: (not x.get("valid")) or bool(x.get("no_candidate")) or bool(x.get("prep_failed")) or x.get("refined") is None
    R = [r for r in json.load(open(H + "/r55_data/trials.json"))["rows"] if r["cond"] == "A"]
    idx = {(r["method"], r["ref"], r["f"], r["scan"], r["k"]): r for r in R}
    order = [(e, f, s, k) for e in ("E2", "E3") for f in ("0p6", "1p0") for s in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d") for k in range(10)]
    ex2 = [o for o in order if okr(idx[("stsl",) + o]) and not okr(idx[("prop",) + o])]
    picks = [("Example 1: evaluated pipeline succeeded, STSL failed", ("E2", "0p6", "m3_cor_a", 0)), ("Example 2: evaluated pipeline failed, STSL succeeded", ex2[0])]
    VALS["fig2"] = {"n_stsl_only": len(ex2), "stsl_only": ex2, "picks": [p[1] for p in picks]}
    Wb = []
    for sp in ("411", "410"):
        z = np.load("Registration/output/ifc/m3_ifc_%s.npz" % sp); m = np.isin(z["labels"], [NAME_TO_ID["wall"], NAME_TO_ID["door"], NAME_TO_ID["window"]]); Wb.append(z["points"][m])
    Wb = np.vstack(Wb); Wb = Wb[np.random.default_rng(0).choice(len(Wb), min(len(Wb), 120000), replace=False)]
    XL, YL = (-16.0, 8.0), (-6.0, 10.0)
    cols = [(None, "Evaluation alignment"), ("prop", "Evaluated pipeline"), ("stsl", "STSL"), ("fpfh", "FPFH + RANSAC"), ("fgr", "FGR")]
    fig, axs = plt.subplots(2, 5, figsize=(190 * MM, 74 * MM)); out = []
    for i, (lab, (E, f, s, k)) in enumerate(picks):
        t = "%s__%s" % (s, E); cfgE = RR.config("real", t, "full"); ref = io_utils.load_reference_cloud(cfgE); Wr = ref.points[ref.labels == NAME_TO_ID["wall"]]
        cfg = C55.cfg_of(t, f)
        src = io_utils.load_source_cloud(cfg); pts = src.points[np.random.default_rng(0).choice(len(src.points), 30000, replace=False)]
        Gs, om, omb = truth("real", t); G = np.asarray(Gs["1"])
        for j, (m, title) in enumerate(cols):
            ax = axs[i, j]; ax.scatter(Wb[:, 0], Wb[:, 1], s=0.04, c="0.85", rasterized=True); ax.scatter(Wr[:, 0], Wr[:, 1], s=0.06, c="0.35", rasterized=True, zorder=3)
            ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontweight="bold")
            if j == 0:
                ax.set_ylabel("Example %d\n%s" % (i + 1, "first 60%" if f == "0p6" else "all frames"), fontsize=8, fontweight="bold")
            if m is None:
                Y = metrics.apply_sim3(G, pts); ax.scatter(Y[:, 0], Y[:, 1], s=0.12, c=BLUE, alpha=0.6, rasterized=True, zorder=2); continue
            x = idx[(m, E, f, s, k)]
            if none_est(x):
                ax.text(0.5, 0.5, "no estimate", transform=ax.transAxes, ha="center", va="center", fontsize=9, zorder=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.85))
                ax.set_xlabel("failure: no estimate"); out.append({"ex": i + 1, "method": m, "result": "no estimate"}); continue
            T, P = np.asarray(x["T_refined"]), np.asarray(x["P_eff"]); e = per_trial(T, P, G, om, omb)
            Y = metrics.apply_sim3(T @ P, pts); good = okr(x); inview = float(((Y[:, 0] >= XL[0]) & (Y[:, 0] <= XL[1]) & (Y[:, 1] >= YL[0]) & (Y[:, 1] <= YL[1])).mean())
            ax.scatter(Y[:, 0], Y[:, 1], s=0.12, c=ORANGE, alpha=0.6, rasterized=True, zorder=2)
            if inview < 0.5:
                ax.text(0.5, 0.5, "most points\noutside the view", transform=ax.transAxes, ha="center", va="center", fontsize=8, zorder=10,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.85))
            ax.set_xlabel("%s: %.1f°, %.2f m" % ("success" if good else "failure", x["refined"]["eR"], x["refined"]["eO"]))
            out.append({"ex": i + 1, "method": m, "result": "success" if good else "failure", "eR": x["refined"]["eR"], "eO": x["refined"]["eO"], "eR_recomputed_diff": abs(e["eR"] - x["refined"]["eR"]),
                        "eO_recomputed_diff": abs(e["eO"] - x["refined"]["eO"]), "inview": inview})
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc=BLUE, mec=BLUE, ms=4, label="observed point cloud, evaluation alignment"),
         Line2D([], [], marker="o", ls="", mfc=ORANGE, mec=ORANGE, ms=4, label="observed point cloud, estimated placement"),
         Line2D([], [], c="0.35", lw=2, label="BIM walls of the reference (target room)"), Line2D([], [], c="0.85", lw=2, label="other BIM walls, doors and windows")]
    fig.tight_layout(); fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.02)); save(fig, "fig2_comparison"); plt.close(fig)
    VALS["fig2"]["panels"] = out


# ---------------- Fig. 3 ----------------
def fig3(plt):
    import r77
    pts = r77.fig1_points(); from matplotlib.lines import Line2D
    mk = {"E2": "o", "E3": "s", "R1": "^", "R2": "o", "R3": "D", "R2d": "v"}
    lab = {"E2": "Building A, BIM extent: target room", "E3": "Building A, BIM extent: target + adjacent room",
           "R2": "CRASLAB, target room", "R1": "CRASLAB, similar adjacent room as target", "R2d": "CRASLAB, target room, denser reference"}
    lab["R3"] = "CRASLAB, third room as target"
    v = [p["b_gen"][0] for p in pts] + [p["b_gen"][1] for p in pts] + [p["b_gen"][2] for p in pts]
    VALS["fig3"] = {"n_points": len(pts), "median_min": min(p["b_gen"][0] for p in pts), "median_max": max(p["b_gen"][0] for p in pts), "q25_min": min(p["b_gen"][1] for p in pts),
                    "q75_max": max(p["b_gen"][2] for p in pts), "n": Counter(p["data"] for p in pts)}
    for scale in ("log", "linear"):
        fig, ax = plt.subplots(figsize=(120 * MM, 88 * MM))
        for p in pts:
            col = ORANGE if p["data"] == "M3" else BLUE; m, lo, hi = p["b_gen"]
            ax.plot([p["C_wall"], p["C_wall"]], [lo, hi], "-", c=col, lw=0.7, alpha=0.8)
            ax.scatter([p["C_wall"]], [m], marker=mk[p["reference"]], s=16, facecolors=col if p["data"] == "M3" else "none", edgecolors=col, lw=0.9, zorder=3)
        ax.axhline(1.0, c="k", lw=0.8, ls="--"); ax.set_yscale(scale); ax.set_xlim(-0.02, 1)
        if scale == "linear":
            ax.set_ylim(0, None)
        ax.set_xlabel(r"target-room wall coverage $C_{wall}$ ($\tau$ = 0.30 m)"); ax.set_ylabel("best displacement error\nbefore short ICP $b_{gen}$ [m]")
        h = [Line2D([], [], marker=mk[r], ls="", mfc=ORANGE, mec=ORANGE, ms=5, label=lab[r]) for r in ("E2", "E3")]
        h += [Line2D([], [], marker=mk[r], ls="", mfc="none", mec=BLUE, ms=5, label=lab[r]) for r in ("R2", "R1", "R3", "R2d")]
        h += [Line2D([], [], ls="--", c="k", lw=0.8, label="1.0 m displacement bound"), Line2D([], [], ls="-", c="0.4", lw=0.8, label="interquartile range (10 perturbations)")]
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=2, fontsize=7.5)
        fig.tight_layout(); save(fig, "fig3_coverage_bgen_%s" % scale); plt.close(fig)


# ---------------- Fig. 4 ----------------
F4 = [("Target Room 2, 75% depth", "r69", "R2", "q0p75_n0"), ("Target Room 2, 75% + Room 1", "r69", "R2", "q0p75_n1p0"),
      ("Target Room 1 alone", "r69", "R1", "q1p0_n0"), ("Target Room 1 + corridor", "r69", "R1", "SC"),
      ("Building A, pattern A, last 60%", "tail", "0p6", "m3_cor_c__E2"), ("Building A, pattern A, last 80%", "tail", "0p8", "m3_cor_c__E2")]
F4S = ["Room 2\n75%", "Room 2\n75%\n+ Room 1", "Room 1\nalone", "Room 1\n+ corridor", "Building\nA, last\n60%", "Building\nA, last\n80%"]
IN_COL = ["#000000", ORANGE, GREEN, SKY, "#8C6D00", "0.55"]; IN_MK = ["o", "s", "^", "D", "v", "X"]


def fig4ab(plt):
    import r77
    err = json.load(open(H + "/r71_data/errors.json"))["rows"]; rows = []
    KN = [("trans", "translation"), ("90", "90° rotation (in place)"), ("180_here", "180° rotation (in place)"), ("180_shift", "180° rotation (shifted)")]
    for lab, src, a, b in F4:
        x = r77.f2_rows(src, a, b); ts = [tuple(bool(v) for v in r["gsaf"]) for r in x]
        e = [r for r in err if (r["data"] == "CRASLAB" and r.get("src") == "r69" and r["ref"] == a and r["input"] == b) or (src == "tail" and r["data"] == "M3" and r.get("window") == "tail" and r["f"] == a and r["target"] == b)]
        rows.append({"input": lab, "n": len(ts), "after_generation": sum(t[1] for t in ts), "after_pruning": sum(t[2] for t in ts), "final": sum(t[3] for t in ts),
                     **{c: sum(new_cls(t) == c for t in ts) for c in ("success", "generation", "pruning", "selection")}, **{"mode_" + k: sum(r["kind"] == k for r in e) for k, _ in KN}})
    VALS["fig4ab"] = rows

    def panel_a(ax):
        for j, r in enumerate(rows):
            ax.plot(np.arange(3) + (j - 2.5) * 0.05, [r["after_generation"], r["after_pruning"], r["final"]], "-", marker=IN_MK[j], c=IN_COL[j], ms=5, lw=1.3, label=r["input"])
        ax.set_xticks(range(3)); ax.set_xticklabels(["after generation\n(incl. short ICP)", "after pruning\n(final four)", "final\nestimate"])
        for tl, c in zip(ax.get_xticklabels(), (ST["generation"], ST["pruning"], ST["selection"])):
            tl.set_color(c); tl.set_fontweight("bold")
        ax.set_ylim(-0.5, 10.5); ax.set_xlim(-0.3, 2.3); ax.set_ylabel("trials with a qualifying candidate (of 10)")
        ax.set_title("(a) Qualifying candidates by stage")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)

    def panel_b(ax, prop, kind):
        x = np.arange(len(rows)); bottom = np.zeros(len(rows)); n = np.array([r["n"] for r in rows], float)
        if kind == "stage":
            parts = [("success", "success"), ("lost at generation", "generation"), ("lost at pruning", "pruning"), ("lost at selection", "selection")]
            cols = [ST["success"], ST["generation"], ST["pruning"], ST["selection"]]; key = lambda c: c
        else:
            parts = [("success", "success")] + [(lb, "mode_" + k) for k, lb in KN]; cols = [ST["success"], "white", "white", "white", "white"]; key = lambda c: c
        hat = [None, "////", "xxxx", "....", "\\\\\\\\"] if kind == "mode" else [None] * 4   # 失敗の形は段階の色と混ざらないよう、白地の模様で分ける
        for (lb, c), cc, ht in zip(parts, cols, hat):
            v = np.array([r[key(c)] for r in rows], float); v = v / n if prop else v
            ax.bar(x, v, width=0.7, bottom=bottom, color=cc, edgecolor="0.2", lw=0.5, hatch=ht, label=lb)
            for xi, (vi, bi) in enumerate(zip(v, bottom)):
                if vi > 0:
                    ax.text(xi, bi + vi / 2, ("%d" % round(vi * n[xi])) if prop else "%d" % vi, ha="center", va="center", fontsize=7, color="white" if cc in (ST["generation"], ST["selection"]) else "black",
                            bbox=None if cc != "white" else dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none"))
            bottom += v
        ax.set_xticks(x); ax.set_xticklabels(F4S, fontsize=6.5); ax.tick_params(axis="x", pad=11)
        for xi in x:
            ax.plot(xi, -0.045, IN_MK[xi], c=IN_COL[xi], ms=5, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_ylabel("fraction of trials" if prop else "trials (of 10)"); ax.set_ylim(0, 1.0 if prop else 10)
        ax.set_title("(b) Final outcome by %s (%s)" % ("loss stage" if kind == "stage" else "failure mode", "fraction" if prop else "count"))
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)

    for kind in ("stage", "mode"):
        for prop in (True, False):
            fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 100 * MM), gridspec_kw={"width_ratios": [1, 1.15]})
            panel_a(axs[0]); panel_b(axs[1], prop, kind); fig.tight_layout()
            save(fig, "fig4ab_%s_%s" % (kind, "fraction" if prop else "count")); plt.close(fig)


def fig4c(plt):
    from regbim import metrics, io_utils as IO
    from regbim.labels import NAME_TO_ID
    z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); W = z["points"][z["labels"] == NAME_TO_ID["wall"]]; rg = np.random.default_rng(0); W = W[rg.choice(len(W), 200000, replace=False)]
    G = X.GC(); fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 118 * MM)); out = []
    for ax, (lab, S, n, tag) in zip(axs, (("target room 75% + similar adjacent room", "R2", "q0p75_n1p0", "(c1)"), ("similar adjacent room + corridor", "R1", "SC", "(c2)"))):
        rec = json.load(open("%s/r69_data/results/%s_%s.json" % (H, S, n)))["rows"]; T = [r for r in json.load(open(H + "/r69_data/trials.json"))["rows"] if r["ref"] == S and r["input"] == n]
        k = min(r["k"] for r in T if r["class"] != "success"); r = rec[str(k)]; om = np.load("%s/r69_data/refs/omega_%s.npy" % (H, S)); e = next(x for x in T if x["k"] == k)
        Te = np.asarray(r["T_est"]) @ np.asarray(r["P"]); Pf = metrics.apply_sim3(Te, om); Pt = metrics.apply_sim3(G, om)
        inS = X.inbox(W, X.box(S))
        ax.scatter(W[~inS, 0], W[~inS, 1], s=0.05, c="0.7", rasterized=True); ax.scatter(W[inS, 0], W[inS, 1], s=0.08, c=BLUE, rasterized=True)
        ax.scatter(Pt[:, 0], Pt[:, 1], s=0.3, c="0.55", alpha=0.5, rasterized=True); ax.scatter(Pf[:, 0], Pf[:, 1], s=0.3, c=ORANGE, alpha=0.4, rasterized=True)
        src = IO.load_source_cloud({"source": {"type": "points_ply", "mesh_path": "%s/r69_data/inputs/%s_%s.ply" % (H, S, n)}})
        dw = np.isin(src.labels, [NAME_TO_ID["door"], NAME_TO_ID["window"]]); De = metrics.apply_sim3(Te, src.points[dw]); Dt = metrics.apply_sim3(G, src.points[dw])
        ax.scatter(Dt[:, 0], Dt[:, 1], s=0.6, c=GREEN, rasterized=True); ax.scatter(De[:, 0], De[:, 1], s=0.6, c="#C00000", rasterized=True)
        cs = {}
        for M_, cc, mkr, nm in ((G, GREEN, "+", "true"), (Te, "#C00000", "x", "est")):
            c0 = metrics.apply_sim3(M_, om).mean(0); dx = (M_[:3, :3] @ np.array([1.0, 0, 0]))[:2]; dx = dx / np.linalg.norm(dx) * 3.0; cs[nm] = c0[:2].tolist()
            ax.annotate("", xy=(c0[0] + dx[0], c0[1] + dx[1]), xytext=(c0[0], c0[1]), arrowprops=dict(arrowstyle="-|>", color=cc, lw=1.6), zorder=8)
            ax.plot(c0[0], c0[1], mkr, c=cc, ms=9, mew=2.2, zorder=9)
        for nn, (x0, x1, y0, y1) in X.ROOMS.items():
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "-", c="0.45", lw=0.5)
            if nn == "C":
                ax.text((x0 + x1) / 2, 16.0, "corridor", ha="center", va="center", fontsize=7, rotation=90, zorder=10, bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))
            else:   # 部屋の名前は部屋の左上の角に、白地で（壁と点の上）
                ax.text(x0 + 0.3, y1 - 0.3, ROLE_CR[nn], ha="left", va="top", fontsize=7, zorder=10, bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))
        ax.set_xlim(-11.0, 9.5); ax.set_ylim(-6.0, 21.0); ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.set_title("%s CRASLAB, %s\nk = %d, lost at %s, displacement error %.2f m" % (tag, lab, k, new_cls(tuple(bool(v) for v in e["gsaf"])), e["final"]["EO"]))
        out.append({"panel": tag, "input": "%s|%s" % (S, n), "k": k, "class_old": e["class"], "class_new": new_cls(tuple(bool(v) for v in e["gsaf"])), "final_eO": e["final"]["EO"], "final_eR": e["final"]["eR"],
                    "centroid_true": cs["true"], "centroid_est": cs["est"]})
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c="0.7", lw=2, label="IFC walls (other rooms)"), Line2D([], [], c=BLUE, lw=2, label="IFC walls of the reference room"),
         Line2D([], [], marker="o", ls="", mfc="0.55", mec="0.55", ms=4, label="evaluation points Ω, true placement"), Line2D([], [], marker="o", ls="", mfc=ORANGE, mec=ORANGE, ms=4, label="evaluation points Ω, estimated placement"),
         Line2D([], [], marker="o", ls="", mfc=GREEN, mec=GREEN, ms=4, label="observed doors/windows, true placement"), Line2D([], [], marker="o", ls="", mfc="#C00000", mec="#C00000", ms=4, label="observed doors/windows, estimated placement"),
         Line2D([], [], marker="+", ls="-", c=GREEN, ms=9, mew=2, lw=1.6, label="centroid of Ω and +x axis of the observation (3 m arrow), true"),
         Line2D([], [], marker="x", ls="-", c="#C00000", ms=8, mew=2, lw=1.6, label="centroid of Ω and +x axis of the observation (3 m arrow), estimated")]
    fig.tight_layout(); fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.02)); save(fig, "fig4c_final_poses"); plt.close(fig)
    VALS["fig4c"] = out


# ---------------- Fig. 5 ----------------
def fig5(plt):
    from regbim import io_utils, metrics, preprocess
    from regbim.labels import LabeledCloud, NAME_TO_ID
    from r41_rescore import per_trial
    import r67_trial as TR
    import r71 as R71
    KE = {"trans": "translated candidate", "90": "90°-rotated candidate", "180_here": "180°-rotated candidate", "180_shift": "180°-rotated, shifted candidate", "tilt": "tilted candidate", "other": "other candidate"}
    z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); W = z["points"][z["labels"] == NAME_TO_ID["wall"]]; W = W[np.random.default_rng(0).choice(len(W), 200000, replace=False)]
    rows79 = [r for r in json.load(open(H + "/r79_data/rows.json"))["rows"] if r["source"] == "CRASLAB R69" and r["input"] == "R1|SC"]
    sel = sorted([r for r in rows79 if r["record_class"] == "select" and r["variants"]["2"]["top_ok"] and not r["variants"]["3_s0"]["top_ok"]], key=lambda r: r["k"])[0]; k = sel["k"]; S, n = "R1", "SC"
    cfg = TR.cfg(); cfg["source"] = {"type": "points_ply", "mesh_path": "%s/r69_data/inputs/%s_%s.ply" % (H, S, n)}; src = io_utils.load_source_cloud(cfg)
    zz = np.load("%s/r69_data/refs/%s.npz" % (H, S)); dst = LabeledCloud(points=zz["points"], labels=zz["labels"], normals=zz["normals"], meta={}); dp = preprocess.prepare(dst, cfg)
    rec = json.load(open("%s/r69_data/results/%s_%s.json" % (H, S, n)))["rows"][str(k)]; P = np.asarray(rec["P"]); Ts = [np.asarray(T) for T in rec["diag"]["after_icp"]]
    G = X.GC(); om = np.load("%s/r69_data/refs/omega_%s.npy" % (H, S)); th = float(cfg["semantic_icp"]["max_corr_dist"]); box = X.box(S)
    ok = [okv(per_trial(T, P, G, om, None)) for T in Ts]
    ins = X.inbox(metrics.apply_sim3(G, src.points), box); nrem = int((~ins).sum())
    m3 = np.ones(len(ins), bool); m3[np.random.default_rng(0).choice(len(ins), nrem, replace=False)] = False
    sub = lambda m: LabeledCloud(points=src.points[m], labels=src.labels[m], normals=(src.normals[m] if src.normals is not None else None), meta=dict(src.meta))

    def plan(ax):
        inS = X.inbox(W, box); ax.scatter(W[~inS, 0], W[~inS, 1], s=0.04, c="0.82", rasterized=True); ax.scatter(W[inS, 0], W[inS, 1], s=0.06, c=BLUE, rasterized=True)
        ax.set_aspect("equal"); ax.set_xlim(-11, 9.5); ax.set_ylim(-6, 21); ax.set_xticks([]); ax.set_yticks([])
    fig, axs = plt.subplots(2, 3, figsize=(190 * MM, 170 * MM)); c = R71.cr_centers()[S]; out = []
    for j, (vn, m, title) in enumerate((("1", None, "(1) Original\npoint cloud"), ("2", ins, "(2) Points outside the\nBIM extent removed"), ("3_s0", m3, "(3) Same number of\npoints removed at random"))):
        sp = preprocess.prepare(metrics.transform_cloud(src if m is None else sub(m), P), cfg)
        sc = np.array([float(metrics.class_inlier_ratio(sp, dp, T, th)) for T in Ts]); top = int(np.argsort(-sc, kind="stable")[0])
        Yt = metrics.apply_sim3(G @ np.linalg.inv(P), sp.points); it = X.inbox(Yt, box); Yc = metrics.apply_sim3(Ts[top], sp.points)
        ax = axs[0, j]; plan(ax); ax.scatter(Yt[it, 0], Yt[it, 1], s=0.3, c=ORANGE, alpha=0.7, rasterized=True); ax.scatter(Yt[~it, 0], Yt[~it, 1], s=0.3, c=PURPLE, alpha=0.7, rasterized=True)
        ax.set_title(title); ax.set_xlabel("%s points after preprocessing" % f"{len(sp.points):,}")
        E = Ts[top] @ np.linalg.inv(G @ np.linalg.inv(P)); s_, tilt, yaw, d = R71.decompose(E, c); kd = None if ok[top] else R71.kind(tilt, yaw, float(np.hypot(*d)))
        ax = axs[1, j]; plan(ax); ax.scatter(Yc[:, 0], Yc[:, 1], s=0.3, c=GREEN if ok[top] else VERM, alpha=0.7, rasterized=True)
        ax.set_xlabel("first-ranked: %s\n(score %.3f)" % ("qualifying candidate" if ok[top] else KE[kd], sc[top]))
        out.append({"variant": vn, "n_points": len(sp.points), "scores": sc.tolist(), "top": top, "top_ok": ok[top], "kind": kd, "scores_maxdiff_vs_r79": float(np.abs(sc - np.asarray(sel["variants"][vn]["scores"])).max())})
    axs[0, 0].set_ylabel("evaluation alignment", fontsize=9, fontweight="bold"); axs[1, 0].set_ylabel("first-ranked candidate", fontsize=9, fontweight="bold")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c="0.82", lw=2, label="other IFC walls"), Line2D([], [], c=BLUE, lw=2, label="IFC walls of the reference room"),
         Line2D([], [], marker="o", ls="", mfc=ORANGE, mec=ORANGE, ms=4, label="points inside the BIM extent"), Line2D([], [], marker="o", ls="", mfc=PURPLE, mec=PURPLE, ms=4, label="points outside the BIM extent"),
         Line2D([], [], marker="o", ls="", mfc=GREEN, mec=GREEN, ms=4, label="placed by a qualifying candidate"), Line2D([], [], marker="o", ls="", mfc=VERM, mec=VERM, ms=4, label="placed by a nonqualifying candidate")]
    fig.tight_layout(); fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01)); save(fig, "fig5_rescore_clouds"); plt.close(fig)
    VALS["fig5"] = {"k": k, "variants": out}


# ---------------- 平面図 ----------------
def shared(Wa, Wb, tol=0.3):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(Wb[:, :2]).query(Wa[:, :2]); return d < tol


def plan_A(plt):
    from regbim import metrics
    from regbim.labels import NAME_TO_ID
    from r49_score import truth
    from matplotlib.lines import Line2D
    rg = np.random.default_rng(0); Z = {sp: np.load("Registration/output/ifc/m3_ifc_%s.npz" % sp) for sp in ("411", "410")}
    sel = lambda sp, c: Z[sp]["points"][Z[sp]["labels"] == NAME_TO_ID[c]]
    W411, W410 = sel("411", "wall"), sel("410", "wall"); F411, F410 = sel("411", "floor"), sel("410", "floor")
    DW = np.vstack([sel(sp, c) for sp in ("411", "410") for c in ("door", "window") if (Z[sp]["labels"] == NAME_TO_ID[c]).any()])
    sh = shared(W410, W411)
    sub = lambda A, n: A[rg.choice(len(A), min(len(A), n), replace=False)]
    trajs = {}
    for lab, scan in (("A", "m3_cor_c"), ("B", "m3_cor_d")):
        nfr = int(json.load(open("%s/r66_data/curve_%s.json" % (H, scan)))["n_frames"])
        rows = [ln.split() for ln in open("data/realdata/%s/traj.txt" % scan) if ln.strip()]; c2w = np.asarray([[float(v) for v in r] for r in rows]).reshape(-1, 4, 4)[:nfr]
        G = np.asarray(truth("real", scan + "__E2")[0]["1"]); trajs[lab] = metrics.apply_sim3(G, c2w[:, :3, 3])[:, :2]
    fig, axs = plt.subplots(2, 1, figsize=(190 * MM, 120 * MM))
    for ax, lab in zip(axs, ("A", "B")):
        f4, f0 = sub(F411, 30000), sub(F410, 15000)
        ax.scatter(f0[:, 0], f0[:, 1], s=0.3, c="#D9EAF7", rasterized=True, zorder=0); ax.scatter(f4[:, 0], f4[:, 1], s=0.3, c="#9CC5E6", rasterized=True, zorder=0)
        w4, w0 = sub(W411, 30000), sub(W410[~sh], 15000); ws = sub(W410[sh], 10000); d = sub(DW, 8000)
        ax.scatter(w4[:, 0], w4[:, 1], s=0.3, c=BLUE, rasterized=True, zorder=2); ax.scatter(w0[:, 0], w0[:, 1], s=0.3, c=PURPLE, rasterized=True, zorder=2)
        ax.scatter(ws[:, 0], ws[:, 1], s=0.6, c="k", rasterized=True, zorder=3); ax.scatter(d[:, 0], d[:, 1], s=0.3, c="0.5", rasterized=True, zorder=2)
        xy = trajs[lab]; ax.plot(xy[:, 0], xy[:, 1], "-", c=ORANGE, lw=0.9, zorder=4)
        for f in (0.15, 0.35, 0.55, 0.75, 0.9):
            i = int(f * (len(xy) - 1)); j = min(len(xy) - 1, i + 15)
            ax.annotate("", xy=xy[j], xytext=xy[i], arrowprops=dict(arrowstyle="-|>", color=VERM, lw=1.2), zorder=5)
        ax.plot(*xy[0], "o", c="k", ms=5, zorder=6); ax.plot(*xy[-1], "s", c="k", ms=5, zorder=6)
        so, eo = ((6, -4), (6, -10)) if lab == "A" else ((8, 4), (8, -12))
        for t_, p_, o_ in (("start", xy[0], so), ("end", xy[-1], eo)):
            ax.annotate(t_, p_, xytext=o_, textcoords="offset points", fontsize=8, zorder=7, bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85))
        for txt, (x, y) in (("target room", (-1.5, -2.0)), ("adjacent room", (-10.3, 2.6)), ("corridor (outside the BIM extent)", (18.0, 9.0))):
            ax.text(x, y, txt, fontsize=8, ha="center", va="center", zorder=7, bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
        ax.set_aspect("equal"); ax.set_xlim(-15, 35); ax.set_ylim(-5.5, 10.0); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.set_title("(%s) Building A, capture pattern %s: %s" % ("a" if lab == "A" else "b", lab,
                     "starts in the adjacent room, walks the corridor and ends in the target room" if lab == "A" else "starts in the target room, visits the adjacent room and corridor and returns"))
    h = [Line2D([], [], marker="s", ls="", mfc="#9CC5E6", mec="#9CC5E6", ms=7, label="BIM extent of reference 1 (target room)"),
         Line2D([], [], marker="s", ls="", mfc="#D9EAF7", mec="#D9EAF7", ms=7, label="added to reference 2 (target + adjacent room)"),
         Line2D([], [], c=BLUE, lw=2, label="BIM walls, target room"), Line2D([], [], c=PURPLE, lw=2, label="BIM walls, adjacent room"),
         Line2D([], [], c="k", lw=2, label="walls shared by the two rooms"), Line2D([], [], c="0.5", lw=2, label="BIM doors and windows"),
         Line2D([], [], c=ORANGE, lw=1.2, label="camera path"), Line2D([], [], marker=r"$\rightarrow$", ls="", c=VERM, ms=9, label="walking direction"),
         Line2D([], [], marker="o", ls="", c="k", ms=5, label="start"), Line2D([], [], marker="s", ls="", c="k", ms=5, label="end")]
    fig.tight_layout(); fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02)); save(fig, "plan_building_A"); plt.close(fig)
    VALS["plan_A"] = {"n_frames": {k: len(v) for k, v in trajs.items()}, "shared_wall_points_410": int(sh.sum()), "wall_points_410": int(len(W410)),
                      "start": {k: v[0].tolist() for k, v in trajs.items()}, "end": {k: v[-1].tolist() for k, v in trajs.items()}}


def plan_C(plt):
    from regbim.labels import NAME_TO_ID
    from matplotlib.lines import Line2D
    z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); rg = np.random.default_rng(0)
    W = z["points"][z["labels"] == NAME_TO_ID["wall"]]; W = W[rg.choice(len(W), 200000, replace=False)]
    DW = z["points"][np.isin(z["labels"], [NAME_TO_ID["door"], NAME_TO_ID["window"]])]; DW = DW[rg.choice(len(DW), min(len(DW), 30000), replace=False)]
    i2, i1 = X.inbox(W, X.box("R2")), X.inbox(W, X.box("R1")); sh = i2 & i1
    fig, ax = plt.subplots(figsize=(120 * MM, 150 * MM))
    ax.scatter(W[~(i1 | i2), 0], W[~(i1 | i2), 1], s=0.05, c="0.75", rasterized=True)
    ax.scatter(W[i2 & ~sh, 0], W[i2 & ~sh, 1], s=0.08, c=BLUE, rasterized=True); ax.scatter(W[i1 & ~sh, 0], W[i1 & ~sh, 1], s=0.08, c=PURPLE, rasterized=True)
    ax.scatter(W[sh, 0], W[sh, 1], s=0.1, c="k", rasterized=True); ax.scatter(DW[:, 0], DW[:, 1], s=0.05, c="0.5", rasterized=True)
    for S, ls, lab in (("R2", "-", "reference 1"), ("R1", "--", "reference 2")):
        b = X.box(S); ax.plot([b[0], b[1], b[1], b[0], b[0]], [b[2], b[2], b[3], b[3], b[2]], ls, c="k", lw=1.0)
    for q, ls in ((0.5, ":"), (0.75, "-.")):
        b = X.box("R2", q); ax.plot([b[0], b[1]], [b[3], b[3]], ls, c=VERM, lw=1.3)
    for nn, (x0, x1, y0, y1) in X.ROOMS.items():
        t = {"R2": "target room", "R1": "similar\nadjacent room", "C": "corridor", "L": "left room", "R3": "other room"}[nn]
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, t, ha="center", va="center", fontsize=8, rotation=90 if nn == "C" else 0,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_aspect("equal"); ax.set_xlim(-11, 9.5); ax.set_ylim(-6, 21); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title("CRASLAB dataset: rooms, BIM extents and depth cuts")
    h = [Line2D([], [], c=BLUE, lw=2, label="IFC walls, target room"), Line2D([], [], c=PURPLE, lw=2, label="IFC walls, similar adjacent room"),
         Line2D([], [], c="k", lw=2, label="wall shared by the two rooms"), Line2D([], [], c="0.75", lw=2, label="other IFC walls"), Line2D([], [], c="0.5", lw=2, label="IFC doors and windows"),
         Line2D([], [], c="k", lw=1.0, ls="-", label="BIM extent, reference 1 (target room)"), Line2D([], [], c="k", lw=1.0, ls="--", label="BIM extent, reference 2 (similar adjacent room)"),
         Line2D([], [], c=VERM, lw=1.3, ls=":", label="target-room crop, 50% depth"), Line2D([], [], c=VERM, lw=1.3, ls="-.", label="target-room crop, 75% depth")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False, ncol=2, fontsize=7.5)
    fig.tight_layout(); save(fig, "plan_craslab"); plt.close(fig)
    VALS["plan_C"] = {"box_R2": X.box("R2"), "box_R1": X.box("R1"), "room_R2": X.ROOMS["R2"], "room_R1": X.ROOMS["R1"], "shared_wall_points": int(sh.sum())}


def main():
    plt = plt_setup(); os.makedirs(OUTD, exist_ok=True)
    for f in (fig3, fig4ab):   # R97：Fig. 5 と Fig. 6(a)(b)
        f(plt); print("done", f.__name__, flush=True)
    json.dump(VALS, open(OUTD + "/values.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(VALS, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))[:3000])


if __name__ == "__main__":
    main()
