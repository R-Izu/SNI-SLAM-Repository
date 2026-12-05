"""R77：論文の図 1・図 2 と表 2・表 3 の数値（sni-slam の環境、ブランチ `exp/r77`）。**回す前に commit する。位置合わせは回さない。値は記録から読む。**

記録（回す前に固定）
- 図 1(b) M3：C_wall は R66 の `cover.json`（先頭の窓）・`cover_tail.json`（最後の窓）の δ 0.3。b_gen は R60 の `trials.json`（group obs、先頭の窓、f 0.2〜1.0）と
  R66 の `trials_tail.json`（最後の窓、f 0.2〜0.8）の b_gen.EO。成功は R60 の r54_class・`trials_tail` の class
- 図 1(b) CRASLAB：「対象室のみ」の入力。R68 の R2・q0p25_none・q0p5_none（R68 の `cover.json`・`trials.json`）、R69 の q*_n0（R2・R1）と R1 の q0p25_none・q0p5_none、
  R2d の q*_none（R69 の `cover.json`・`trials.json`。R2d の C_wall は R2 の区画）、R72b の S のみ（C_wall は R72b の `checks4b`・`checks4b_0p75` の C_wall_S、b_gen は R72b の `trials.json`）
- 図 2(a)：段階ごとに基準内の候補が 1 つでもあるか（記録の gsaf：作成の 16、短い ICP の後の 16、最後の 4 候補（after_icp）、最終）。R69 の `trials.json`、R66 の `trials_tail.json`
- 図 2(b)：R71 の `errors.json` の種類
- 図 2(c)：k の小さい方から最初の失敗。IFC の壁（`craslab_ifc_dense5m_n.npz` の壁、20 万点に間引き）、Ω_R を T_est·P と G_C で置いた点
- 表 2：R66b `rescore.json`（点群 1〜5）・R66c `rescore_c.json`（6・7）・R75 `rescore_r75.json`（8〜10）・R73 `rescore_r73.json`（条件 1〜4）、種の範囲は R74 `rescore.json`。
  R74 の全工程は R74 の `trials.json`
- 表 3：R76 の `trials.json`。遷移の「90°」は R71 の種類が 90°（その場かどうかは問わない）の失敗
- 区間：成功の数の Wilson の 95% 区間（z = 1.96）
確かめ：b_gen（図 1）と gsaf（図 2(a)）を記録の変換から計算し直した値との差、表 2 の選ばれた候補を記録の採点の最大から選び直した数、表 3 の成否を R76 の記録の run_eO・run_eR と比べた数
出力：`Reports/assets/r77/`（`/mnt/d/...`）に図（PDF・PNG 300 dpi）・CSV・md
使い方：python r77.py fig1 ／ fig2 ／ tab2 ／ tab3 ／ check
"""
import csv, json, os, sys
from collections import Counter
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52", "Registration/scripts/r60", "Registration/scripts/r66",
          "Registration/scripts/r67", "Registration/scripts/r68"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r77"
OI = {"blue": "#0072B2", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "verm": "#D55E00", "purple": "#CC79A7", "black": "#000000"}
MM = 1 / 25.4


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def q3(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))) if v else (None, None, None)


def plt_setup():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42})
    return plt


def save(fig, name):
    os.makedirs(OUTD, exist_ok=True); fig.savefig("%s/%s.pdf" % (OUTD, name), bbox_inches="tight"); fig.savefig("%s/%s.png" % (OUTD, name), dpi=300, bbox_inches="tight")


def wcsv(name, rows):
    os.makedirs(OUTD, exist_ok=True)
    with open("%s/%s.csv" % (OUTD, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


# ---------------- 図 1 ----------------
def fig1_points():
    pts = []
    r60 = [r for r in json.load(open(H + "/r60_data/trials.json"))["rows"] if r["group"] == "obs" and r["method"] == "full"]
    tail = json.load(open(H + "/r66_data/trials_tail.json"))["rows"]
    for win, cov, T, ck in (("head", H + "/r66_data/cover.json", r60, "r54_class"), ("tail", H + "/r66_data/cover_tail.json", tail, "class")):
        for c in json.load(open(cov)):
            if abs(c["delta"] - 0.3) > 1e-9:
                continue
            t = "%s__%s" % (c["scan"], c["ref"]); x = [r for r in T if r["target"] == t and r["f"] == c["f"]]
            pts.append({"data": "M3", "source": "R60/R52 head" if win == "head" else "R66 tail", "reference": c["ref"], "input": "%s %s f%s" % (c["scan"], win, c["f"].replace("p", ".")),
                        "C_wall": c["C_wall"], "b_gen": q3([r["b_gen"]["EO"] for r in x]), "n": len(x), "success": sum(r[ck] == "success" for r in x), "_rows": x})
    def cr(src, d, ref, inp, cw):
        T = [r for r in json.load(open("%s/%s/trials.json" % (H, d)))["rows"] if r["ref"] == ref and r["input"] == inp]
        pts.append({"data": "CRASLAB", "source": src, "reference": ref, "input": inp, "C_wall": cw, "b_gen": q3([r["b_gen"]["EO"] for r in T]), "n": len(T),
                    "success": sum(r["class"] == "success" for r in T), "_rows": T})
    c68 = {(c["ref"], c["input"]): c["C_wall"] for c in json.load(open(H + "/r68_data/cover.json")) if abs(c["delta"] - 0.3) < 1e-9}
    for inp in ("q0p25_none", "q0p5_none"):
        cr("R68", "r68_data", "R2", inp, c68[("R2", inp)])
    c69 = {(c["ref"], c["input"]): c["C_wall"] for c in json.load(open(H + "/r69_data/cover.json")) if abs(c["delta"] - 0.3) < 1e-9}
    for ref in ("R2", "R1"):
        for q in ("0p6", "0p75", "0p9", "1p0"):
            cr("R69", "r69_data", ref, "q%s_n0" % q, c69[(ref, "q%s_n0" % q)])
    for inp in ("q0p25_none", "q0p5_none"):
        cr("R69", "r69_data", "R1", inp, c69[("R1", inp)])
    for inp in ("q0p5_none", "q0p75_none", "q1p0_none"):
        cr("R69", "r69_data", "R2d", inp, c69[("R2d", inp)])
    ck = json.load(open(H + "/r72_data/checks4b.json")); ck75 = json.load(open(H + "/r72_data/checks4b_0p75.json"))
    cw = {("R2", "q0p75_Sonly"): ck["2|0p75"]["coverage"]["Sonly"]["C_wall_S"], ("R1", "q0p9_Sonly"): ck["4|0p9"]["coverage"]["Sonly"]["C_wall_S"]}
    for q in ("0p75", "0p9", "1p0"):
        cw[("R3", "q%s_Sonly" % q)] = ck["1|%s" % q]["coverage"]["Sonly"]["C_wall_S"]
    assert abs(ck75["1|0p75"]["coverage"]["Sonly"]["C_wall_S"] - cw[("R3", "q0p75_Sonly")]) < 1e-12
    for (ref, inp), v in cw.items():
        cr("R72b", "r72_data", ref, inp, v)
    return pts


def fig1():
    from regbim import io_utils, metrics
    from regbim.labels import NAME_TO_ID
    import r49_run as RR, r52_run as R52, r66_run as R66
    from r49_score import truth
    plt = plt_setup(); pts = fig1_points()
    wcsv("fig1b_points", [{"data": p["data"], "source": p["source"], "reference": p["reference"], "input": p["input"], "C_wall_delta0.30": "%.4f" % p["C_wall"],
                            "b_gen_median_m": "%.4f" % p["b_gen"][0], "b_gen_q25_m": "%.4f" % p["b_gen"][1], "b_gen_q75_m": "%.4f" % p["b_gen"][2], "n_trials": p["n"], "n_success": p["success"]} for p in pts])
    # (a) M3（R77 §9-1：先頭と最後を左右 2 枚に分け、壁を観測の点の上に、x −16〜8 m、題に C_wall（E2、δ 0.3 m））
    t = "m3_cor_c__E3"; G = np.asarray(truth("real", t)[0]["1"]); cfgE = RR.config("real", t, "full"); ref = io_utils.load_reference_cloud(cfgE)
    rw = ref.points[ref.labels == NAME_TO_ID["wall"]]; rg = np.random.default_rng(0)
    cwE2 = {}
    for win, fn in (("head", "cover.json"), ("tail", "cover_tail.json")):
        cwE2[win] = next(c["C_wall"] for c in json.load(open(H + "/r66_data/" + fn)) if c["scan"] == "m3_cor_c" and c["f"] == "0p6" and c["ref"] == "E2" and abs(c["delta"] - 0.3) < 1e-9)
    obs = {}
    for win, cfg in (("head", R52.config(t, "0p6")), ("tail", R66.config(t, "0p6"))):
        sc = io_utils.load_source_cloud(cfg); Y = metrics.apply_sim3(G, sc.points); obs[win] = Y[rg.choice(len(Y), 30000, replace=False)]
    fig, axs = plt.subplots(1, 3, figsize=(190 * MM, 80 * MM), gridspec_kw={"width_ratios": [1, 1, 0.75]})
    iw = rg.choice(len(rw), min(len(rw), 40000), replace=False)
    for ax, (win, lab, tag) in zip(axs[:2], (("head", "first 60%", "(a1)"), ("tail", "last 60%", "(a2)"))):
        Y = obs[win]; ax.scatter(Y[:, 0], Y[:, 1], s=0.1, c=OI["orange"], alpha=0.5, rasterized=True, label="observation (m3_cor_c, %s)" % lab, zorder=1)
        ax.scatter(rw[iw, 0], rw[iw, 1], s=0.15, c=OI["blue"], rasterized=True, label="BIM walls (410+411)", zorder=3)
        ax.set_xlim(-16, 8); ax.set_ylim(-6, 10); ax.set_aspect("equal"); ax.set_xlabel("x [m]")
        ax.set_title("%s M3, %s: C_wall (E2) = %.3f" % (tag, lab, cwE2[win]))
        ax.legend(markerscale=20, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=1)
    axs[0].set_ylabel("y [m]")
    ax = axs[2]; z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); W = z["points"][z["labels"] == NAME_TO_ID["wall"]]; i = rg.choice(len(W), 200000, replace=False)
    ax.scatter(W[i, 0], W[i, 1], s=0.05, c=OI["blue"], rasterized=True, label="IFC walls")
    for n, (x0, x1, y0, y1) in X.ROOMS.items():
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "-", c="0.3", lw=0.8); ax.text((x0 + x1) / 2, (y0 + y1) / 2, n, ha="center", va="center", fontsize=9)
    for q, ls in ((0.5, "--"), (0.75, ":")):
        b = X.box("R2", q); ax.plot([b[0], b[1]], [b[3], b[3]], ls, c=OI["verm"], lw=1.2, label="R2 cut, q = %.2f" % q)
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_title("(b) CRASLAB rooms and cuts"); ax.legend(markerscale=20, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=1)
    fig.tight_layout(); save(fig, "fig1a_plans"); plt.close(fig)
    # (b) scatter
    fig, ax = plt.subplots(figsize=(90 * MM, 75 * MM))
    mk = {"E2": "o", "E3": "s", "R1": "^", "R2": "o", "R3": "D", "R2d": "v"}
    for p in pts:
        col = OI["orange"] if p["data"] == "M3" else OI["blue"]; m, lo, hi = p["b_gen"]
        ax.plot([p["C_wall"], p["C_wall"]], [lo, hi], "-", c=col, lw=0.6, alpha=0.7)
        ax.scatter([p["C_wall"]], [m], marker=mk[p["reference"]], s=14, facecolors=col if p["data"] == "M3" else "none", edgecolors=col, lw=0.8)
    ax.axhline(1.0, c="k", lw=0.7, ls="--"); ax.set_yscale("log"); ax.set_xlabel("wall coverage C_wall (δ = 0.30 m)"); ax.set_ylabel("best error after generation b_gen [m]")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=mk[r], ls="", mfc=OI["orange"], mec=OI["orange"], label="M3, %s" % r) for r in ("E2", "E3")]
    h += [Line2D([], [], marker=mk[r], ls="", mfc="none", mec=OI["blue"], label="CRASLAB, %s" % r) for r in ("R1", "R2", "R3", "R2d")]
    ax.legend(handles=h, loc="upper right", frameon=False, ncol=1); ax.set_xlim(-0.02, 1)   # §9-2
    fig.tight_layout(); save(fig, "fig1b_coverage_bgen"); plt.close(fig)
    print("fig1", len(pts), "points", Counter(p["data"] for p in pts))


# ---------------- 図 2 ----------------
F2 = [("CRASLAB R2, q 0.75, q_N 0", "r69", "R2", "q0p75_n0"), ("CRASLAB R2, q 0.75, q_N 1.0", "r69", "R2", "q0p75_n1p0"),
      ("CRASLAB R1, q 1.0, q_N 0", "r69", "R1", "q1p0_n0"), ("CRASLAB R1, S+C", "r69", "R1", "SC"),
      ("M3 cor_c E2, last 60%", "tail", "0p6", "m3_cor_c__E2"), ("M3 cor_c E2, last 80%", "tail", "0p8", "m3_cor_c__E2")]


def f2_rows(src, a, b):
    if src == "r69":
        return sorted([r for r in json.load(open(H + "/r69_data/trials.json"))["rows"] if r["ref"] == a and r["input"] == b], key=lambda r: r["k"])
    return sorted([r for r in json.load(open(H + "/r66_data/trials_tail.json"))["rows"] if r["f"] == a and r["target"] == b], key=lambda r: r["k"])


def fig2():
    from regbim import metrics
    from regbim.labels import NAME_TO_ID
    plt = plt_setup(); err = json.load(open(H + "/r71_data/errors.json"))["rows"]; rowsA, rowsB = [], []
    KN = ["translation", "90° rotation", "180° rotation (in place)", "180° rotation (shifted)", "tilt", "other"]; KM = {"trans": 0, "90": 1, "180_here": 2, "180_shift": 3, "tilt": 4, "other": 5}
    for lab, src, a, b in F2:
        x = f2_rows(src, a, b); g = [sum(r["gsaf"][i] for r in x) for i in range(4)]
        rowsA.append({"input": lab, "n": len(x), "generation_16": g[0], "after_short_ICP_16": g[1], "final_four_candidates": g[2], "final": g[3]})
        if src == "r69":
            e = [r for r in err if r["data"] == "CRASLAB" and r.get("src") == "r69" and r["ref"] == a and r["input"] == b]
        else:
            e = [r for r in err if r["data"] == "M3" and r.get("window") == "tail" and r["f"] == a and r["target"] == b]
        c = Counter(r["kind"] for r in e); rowsB.append(dict({"input": lab, "n": len(x), "success": g[3], "n_fail_in_R71": len(e)}, **{KN[KM[k]]: c.get(k, 0) for k in KM}))
    wcsv("fig2a_stages", rowsA); wcsv("fig2b_failure_modes", rowsB)
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 105 * MM)); cols = ["0.0", "0.0", "0.35", "0.35", "0.6", "0.6"]; mks = ["o", "s", "^", "D", "v", "P"]; lss = ["-", "--", "-", "--", "-", "--"]   # §9-3：(a) は灰色の濃淡・線の種類・印
    ax = axs[0]; st = ["generation_16", "after_short_ICP_16", "final_four_candidates", "final"]
    for j, (r, cc, m) in enumerate(zip(rowsA, cols, mks)):   # 同じ値の線が重なって見えなくならないよう、横に少しずらす（値は変えない）
        ax.plot(np.arange(4) + (j - 2.5) * 0.04, [r[s] for s in st], lss[j], marker=m, c=cc, mfc="white" if j % 2 else cc, ms=4, lw=1.0, label=r["input"])
    ax.set_xticks(range(4)); ax.set_xticklabels(["gener-\nation\n(16)", "short\nICP\n(16)", "final\nfour", "final"]); ax.set_ylim(-0.5, 10.5)
    ax.set_ylabel("trials with a correct candidate (of 10)"); ax.set_title("(a) where the correct candidate is lost"); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax = axs[1]; kc = [OI["green"], OI["verm"], OI["purple"], OI["sky"], OI["yellow"], "0.6"]; bottom = np.array([r["success"] for r in rowsB], float)
    ax.bar(range(6), bottom, width=0.7, color="0.85", edgecolor="0.5", lw=0.5, label="success")
    for kn, cc in zip(KN, kc):
        v = np.array([r[kn] for r in rowsB], float)
        if v.sum():
            ax.bar(range(6), v, width=0.7, bottom=bottom, color=cc, label=kn); bottom += v
    ax.set_xticks(range(6)); ax.set_xticklabels(["R2\nq_N 0", "R2\nq_N 1", "R1\nq_N 0", "R1\nS+C", "M3\n60%", "M3\n80%"], fontsize=8)
    ax.set_ylabel("trials (of 10)"); ax.set_title("(b) outcome and failure mode"); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout(); save(fig, "fig2ab_stages_modes"); plt.close(fig)
    # (c)
    z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); W = z["points"][z["labels"] == NAME_TO_ID["wall"]]; rg = np.random.default_rng(0); W = W[rg.choice(len(W), 200000, replace=False)]
    G = X.GC(); fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 110 * MM)); crow = []
    for ax, (lab, S, n, tag) in zip(axs, (("R2, q 0.75, q_N 1.0", "R2", "q0p75_n1p0", "(c1)"), ("R1, S+C", "R1", "SC", "(c2)"))):
        rec = json.load(open("%s/r69_data/results/%s_%s.json" % (H, S, n)))["rows"]; T = [r for r in json.load(open(H + "/r69_data/trials.json"))["rows"] if r["ref"] == S and r["input"] == n]
        k = min(r["k"] for r in T if r["class"] != "success"); r = rec[str(k)]; om = np.load("%s/r69_data/refs/omega_%s.npy" % (H, S))
        Pf = metrics.apply_sim3(np.asarray(r["T_est"]) @ np.asarray(r["P"]), om); Pt = metrics.apply_sim3(G, om); e = next(x for x in T if x["k"] == k)
        ax.scatter(W[:, 0], W[:, 1], s=0.05, c=OI["blue"], rasterized=True, label="IFC walls")
        ax.scatter(Pt[:, 0], Pt[:, 1], s=0.3, c="0.75", alpha=0.6, rasterized=True, label="observation, ground-truth pose")
        ax.scatter(Pf[:, 0], Pf[:, 1], s=0.3, c=OI["orange"], alpha=0.35, rasterized=True, label="observation, estimated pose")
        from regbim import io_utils as IO   # §9-4：観測の扉・窓のラベルの点と、観測の座標の +x の向き
        src = IO.load_source_cloud({"source": {"type": "points_ply", "mesh_path": "%s/r69_data/inputs/%s_%s.ply" % (H, S, n)}})
        dw = np.isin(src.labels, [NAME_TO_ID["door"], NAME_TO_ID["window"]]); Te = np.asarray(r["T_est"]) @ np.asarray(r["P"])
        De = metrics.apply_sim3(Te, src.points[dw]); Dt = metrics.apply_sim3(G, src.points[dw])
        ax.scatter(Dt[:, 0], Dt[:, 1], s=0.6, c=OI["green"], rasterized=True, label="doors/windows, ground-truth pose")
        ax.scatter(De[:, 0], De[:, 1], s=0.6, c="#C00000", rasterized=True, label="doors/windows, estimated pose")
        for M_, cc, lb in ((Te, "#C00000", "+x of observation, estimated"), (G, OI["green"], "+x of observation, ground truth")):
            c0 = metrics.apply_sim3(M_, om).mean(0); dx = (M_[:3, :3] @ np.array([1.0, 0, 0]))[:2]; dx = dx / np.linalg.norm(dx) * 3.0
            ax.annotate("", xy=(c0[0] + dx[0], c0[1] + dx[1]), xytext=(c0[0], c0[1]), arrowprops=dict(arrowstyle="-|>", color=cc, lw=1.6))
            ax.plot([], [], "-", c=cc, lw=1.6, label=lb)
        for nn, (x0, x1, y0, y1) in X.ROOMS.items():
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "-", c="0.4", lw=0.6); ax.text((x0 + x1) / 2, y1 - 0.8, nn, ha="center", fontsize=8)
        XL, YL = (-11.0, 9.5), (-6.0, 21.0)   # 両方の枚で同じ表示の範囲（建物の範囲）。外に出た扉・窓の点の数は CSV に
        n_out = int((~((De[:, 0] >= XL[0]) & (De[:, 0] <= XL[1]) & (De[:, 1] >= YL[0]) & (De[:, 1] <= YL[1]))).sum())
        ax.set_xlim(*XL); ax.set_ylim(*YL)
        ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_title("%s CRASLAB %s, k = %d: e_Ω = %.2f m" % (tag, lab, k, e["final"]["EO"]))
        ax.legend(markerscale=15, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=1)
        crow.append({"panel": tag, "input": lab, "k": k, "class": e["class"], "final_eO_m": "%.4f" % e["final"]["EO"], "final_eR_deg": "%.3f" % e["final"]["eR"],
                     "n_door_window_points": int(dw.sum()), "n_door_window_estimated_outside_view": n_out, "estimated_centroid_x": "%.3f" % Pf[:, 0].mean(), "estimated_centroid_y": "%.3f" % Pf[:, 1].mean(), "true_centroid_x": "%.3f" % Pt[:, 0].mean(), "true_centroid_y": "%.3f" % Pt[:, 1].mean()})
    fig.tight_layout(); save(fig, "fig2c_final_poses"); plt.close(fig); wcsv("fig2c_trials", crow)
    print("fig2", rowsA, rowsB, crow)


# ---------------- 表 2 ----------------
def tab2():
    RS = H + "/r66_data/rescore"; rows = []
    src = [("rescore.json", None), ("rescore_c.json", None), ("rescore_r75.json", None)]
    allr = []
    for fn, _ in src:
        for r in json.load(open("%s/%s" % (RS, fn)))["rows"]:
            pair = {"A": "A", "Ac": "A", "r75": "A", "B": "B"}[r["pair"]]; allr.append(dict(r, pair=pair, src=fn))
    r73 = json.load(open(RS + "/rescore_r73.json"))["rows"]
    r74 = json.load(open(H + "/r74_data/rescore.json"))["rows"]
    DESC_A = {"1": "less (first 60% of tail) only", "2": "less + corridor faces (added)", "6": "more (80%) without the added corridor faces", "7": "more (80%) as is",
              "8": "2 + new overlap faces inside the reference", "9": "2 + new overlap faces outside the reference", "10": "2 + all new overlap faces"}
    DESC_B = {"1": "less only", "2": "less + all added faces", "3": "less + added faces inside the reference", "4": "less + added faces in 410 (E2 only)", "5": "less + added faces elsewhere"}
    def cnt(x):
        return sum(r["top_ok"] for r in x), len(x)
    def seedrange(pair, E, c, cs):
        x = [r for r in r74 if r["pair"] == pair and r["ref"] == E and r["cloud"] == c and r["cands"] == cs]
        if not x:
            return "n/a"
        per = [sum(r["top_ok"] for r in x if r["seed"] == s) for s in range(10)]; return "%d–%d" % (min(per), max(per))
    for pair, desc, cs in (("A", DESC_A, "M"), ("B", DESC_B, "L")):
        for c in desc:
            row = {"pair": pair, "point_cloud": c, "content": desc[c], "candidates": cs}
            for E in ("E2", "E3"):
                x = [r for r in allr if r["pair"] == pair and r["ref"] == E and r["cloud"] == c and r["cands"] == cs]
                if pair == "A" and c == "2":                     # R66b と R75 の両方にある（同じ値）。R66b の分を使う
                    x = [r for r in x if r["src"] == "rescore.json"]
                k, n = cnt(x); row["%s_selected_correct" % E] = "%d / %d" % (k, n) if n else "n/a"; row["%s_seed0-9_range_per10" % E] = seedrange(pair, E, c, cs)
            rows.append(row)
    DC = {"1": "overlap labels from less, no corridor", "2": "overlap labels from less, with corridor", "3": "overlap labels from more, no corridor", "4": "overlap labels from more, with corridor"}
    for c, d in DC.items():
        row = {"pair": "A (R73)", "point_cloud": "condition %s" % c, "content": d, "candidates": "M"}
        for E in ("E2", "E3"):
            x = [r for r in r73 if r["ref"] == E and r["condition"] == c and r["cands"] == "M"]; k, n = cnt(x); row["%s_selected_correct" % E] = "%d / %d" % (k, n); row["%s_seed0-9_range_per10" % E] = "n/a"
        rows.append(row)
    wcsv("table2_rescoring", rows)
    T = json.load(open(H + "/r74_data/trials.json"))["rows"]; rows2 = []
    for tg in sorted({r["target"] for r in T}, key=lambda t: [r["target"] for r in T].index(t)):
        succ = [sum(r["success"] for r in T if r["target"] == tg and r["seed"] == s) for s in range(5)]
        aft = [sum(r["after_has_ok"] for r in T if r["target"] == tg and r["seed"] == s) for s in range(5)]
        rows2.append({"target": tg.replace("|", " "), "success_seed0-4_per10": " ".join(map(str, succ)), "success_range": "%d–%d" % (min(succ), max(succ)),
                      "final_four_has_correct_range": "%d–%d" % (min(aft), max(aft))})
    wcsv("table2b_seed_pipeline", rows2)
    md = ["| Pair | Point cloud | Content | Candidates | E2 selected correct | E2 seeds 0–9 (per 10) | E3 selected correct | E3 seeds 0–9 (per 10) |", "|---|---|---|---|---|---|---|---|"]
    md += ["| %s | %s | %s | %s | %s | %s | %s | %s |" % (r["pair"], r["point_cloud"], r["content"], r["candidates"], r["E2_selected_correct"], r["E2_seed0-9_range_per10"], r["E3_selected_correct"], r["E3_seed0-9_range_per10"]) for r in rows]
    md += ["", "| Target | Success, seeds 0–4 (per 10) | Range | Final four with a correct candidate (range) |", "|---|---|---|---|"]
    md += ["| %s | %s | %s | %s |" % (r["target"], r["success_seed0-4_per10"], r["success_range"], r["final_four_has_correct_range"]) for r in rows2]
    open(OUTD + "/table2.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


# ---------------- 表 3 ----------------
def tab3():
    T = json.load(open(H + "/r76_data/trials.json"))["rows"]
    names = {1: "R2, q 0.75, target only", 2: "R2, q 0.75, + walls of C and L", 3: "R3, q 0.75, + B0 + side walls (B)", 4: "R3, q 0.75, + walls of C and L",
             5: "R1, q 0.9, + B0", 6: "R1, target room + corridor", 7: "R2, q 0.75, + whole adjacent room", 8: "R1, q 0.75, + whole adjacent room",
             9: "R2, q 0.75, target only (200k)", 10: "R3, q 0.75, target only", 11: "M3 cor_c E2, last 80%", 12: "M3 cor_c E3, last 80%"}
    KN = {"trans": "translation", "90": "90° rotation", "180_here": "180° (in place)", "180_shift": "180° (shifted)", "tilt": "tilt", "other": "other"}
    rows = []; tr = Counter()
    for i in range(1, 13):
        for cond in ("B", "A"):
            x = [r for r in T if r["id"] == i and r["cond"] == cond]; k = sum(r["success"] for r in x); lo, hi = wilson(k, len(x)); c = Counter(r["class"] for r in x); kd = Counter(r["kind"] for r in x if r["kind"])
            rows.append({"input_id": i, "input": names[i], "condition": cond, "success": "%d / %d" % (k, len(x)), "wilson95": "%.2f–%.2f" % (lo, hi),
                         "stage_success/generation/shortICP/pruning/selection": " / ".join(str(c.get(s, 0)) for s in ("success", "make", "short", "narrow", "select")),
                         "failure_modes": "; ".join("%s %d" % (KN[kk], v) for kk, v in kd.items()) or "-"})
        tt = Counter()
        for k in range(10):
            b = next(r for r in T if r["id"] == i and r["cond"] == "B" and r["k"] == k); a = next(r for r in T if r["id"] == i and r["cond"] == "A" and r["k"] == k)
            if b["kind"] == "90" and a["success"]:
                tt["90->success"] += 1
            elif b["kind"] == "90" and not a["success"] and a["kind"] != "90":
                tt["90->other failure"] += 1
            elif b["kind"] == "90" and a["kind"] == "90":
                tt["90->90"] += 1
            if b["kind"] != "90" and a["kind"] == "90":
                tt["other->90"] += 1
        rows[-1].update({}); tr.update(tt)
        for r in rows[-2:]:
            r.update({"transition_90_to_success": tt["90->success"], "transition_90_to_other_failure": tt["90->other failure"], "transition_90_to_90": tt["90->90"], "transition_other_to_90": tt["other->90"]})
    wcsv("table3_conditionA_B", rows)
    md = ["| # | Input | Cond. | Success | Wilson 95% | Success / generation / short ICP / pruning / selection | Failure modes |", "|---|---|---|---|---|---|---|"]
    md += ["| %d | %s | %s | %s | %s | %s | %s |" % (r["input_id"], r["input"], r["condition"], r["success"], r["wilson95"], r["stage_success/generation/shortICP/pruning/selection"], r["failure_modes"]) for r in rows]
    md += ["", "| # | 90° → success | 90° → other failure | 90° → 90° | other → 90° |", "|---|---|---|---|---|"]
    md += ["| %d | %d | %d | %d | %d |" % (r["input_id"], r["transition_90_to_success"], r["transition_90_to_other_failure"], r["transition_90_to_90"], r["transition_other_to_90"]) for r in rows[::2]]
    md += ["| total | %d | %d | %d | %d |" % (tr["90->success"], tr["90->other failure"], tr["90->90"], tr["other->90"])]
    open(OUTD + "/table3.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


# ---------------- 確かめ ----------------
def check():
    from r60_rescore import ev
    from r49_score import truth
    res = {}
    okv = lambda e: bool(e["v"] and e["eR"] < 45 and e["EO"] < 1.0)
    # 図 1(b)：b_gen を記録の gen の変換から計算し直す
    pts = fig1_points(); dmax = 0.0; n = 0
    for p in pts:
        for r in p["_rows"]:
            if p["data"] == "M3":
                t = r["target"]; f = r["f"]; Gs, om, _ = truth("real", t); G = np.asarray(Gs["1"])
                path = (H + "/r49_data/results/real/full/%s.json" % t) if f == "1p0" else (H + "/r52_data/results/f%s/%s.json" % (f, t) if p["source"].startswith("R60") else H + "/r66_data/results/tail_f%s/%s.json" % (f, t))
            else:
                G = X.GC(); d = {"R68": "r68_data", "R69": "r69_data", "R72b": "r72_data"}[p["source"]]; om = np.load("%s/%s/refs/omega_%s.npy" % (H, d, p["reference"]))
                path = "%s/%s/results/%s_%s.json" % (H, d, p["reference"], p["input"])
            rec = json.load(open(path))["rows"][str(r["k"])]; P = np.asarray(rec["P"])
            b = min(ev(np.asarray(T), P, G, om, None)["EO"] for T in rec["diag"]["gen"]); dmax = max(dmax, abs(b - r["b_gen"]["EO"])); n += 1
    res["fig1_bgen"] = {"n": n, "max_abs_diff_m": dmax}
    # 図 2(a)：gsaf
    G = X.GC(); mism = 0; n = 0
    for lab, src, a, b in F2:
        for r in f2_rows(src, a, b):
            if src == "r69":
                rec = json.load(open("%s/r69_data/results/%s_%s.json" % (H, a, b)))["rows"][str(r["k"])]; om = np.load("%s/r69_data/refs/omega_%s.npy" % (H, a)); GG = G
            else:
                rec = json.load(open("%s/r66_data/results/tail_f%s/%s.json" % (H, a, b)))["rows"][str(r["k"])]; Gs, om, _ = truth("real", b); GG = np.asarray(Gs["1"])
            P = np.asarray(rec["P"]); d = rec["diag"]
            g = [any(okv(ev(np.asarray(T), P, GG, om, None)) for T in d[s]) for s in ("gen", "short", "after_icp")] + [okv(ev(np.asarray(rec["T_est"]), P, GG, om, None))]
            mism += int(g != list(r["gsaf"])); n += 1
    res["fig2a_gsaf"] = {"n": n, "n_mismatch": mism}
    # 表 2：選ばれた候補
    RS = H + "/r66_data/rescore"; mism = 0; n = 0
    for fn in ("rescore.json", "rescore_c.json", "rescore_r75.json", "rescore_r73.json"):
        for r in json.load(open("%s/%s" % (RS, fn)))["rows"]:
            top = int(np.argsort(-np.asarray(r["scores"]), kind="stable")[0]); mism += int(top != r["top"] or r["ok"][top] != r["top_ok"]); n += 1
    res["table2_top"] = {"n": n, "n_mismatch": mism}
    # 表 3：成否
    T = json.load(open(H + "/r76_data/trials.json"))["rows"]; A = json.load(open(H + "/r76_data/results_A.json")); mism = 0
    for r in T:
        if r["cond"] == "A":
            x = A["%d|%d" % (r["id"], r["k"])]; mism += int(bool(x["run_v"] and x["run_eR"] < 45 and x["run_eO"] < 1.0) != r["success"])
    res["table3_success_A"] = {"n": sum(r["cond"] == "A" for r in T), "n_mismatch": mism}
    os.makedirs(OUTD, exist_ok=True); json.dump(res, open(OUTD + "/check.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"fig1": fig1, "fig2": fig2, "tab2": tab2, "tab3": tab3, "check": check}[sys.argv[1]]()
