"""R78：ゼミ用の撮影範囲と壁の被覆の曲線（図 S1・S2）、図 2 のスライド版（図 S3・S4）（sni-slam の環境、ブランチ `exp/r78`）。**回す前に commit する。位置合わせは回さない。**

値の出どころ（回す前に固定）
- 曲線：R66 §3-1 (c) の `~/rizu/r66_data/curve_m3_cor_<x>.json` の `E2|head`（先頭から）・`E2|tail`（最後から）の C_wall（深度、画素の間引き 4、δ 0.3 m、1% ごと）。計算し直さない
- 位置合わせの点の成功の数（参照 1 室 = E2）：先頭から 20〜80% と 100% は R60 の `trials.json`（group obs、r54_class）、最後から 20〜80% は R66 の `trials_tail.json`（class）。
  照合：E2・E3 を全撮影で足した数が R66 の表 1（`Reports/assets/r66/tables_tail.md`）と一致するか
- 壁の被覆（TSDF）：R66 の `cover.json`（先頭から）・`cover_tail.json`（最後から）の E2・δ 0.3 の C_wall
- 軌跡：R66 の曲線と同じ `data/realdata/<scan>/traj.txt`（OpenCV の c2w）のカメラの位置を、正解 G1（`r49_score.truth("real", scan + "__E2")`）で置いた xy。フレームは曲線と同じ n（R66 の json の n_frames）まで。
  60% の印は、先頭から 60% の最後のフレーム（ceil(0.6 n) − 1）と、最後から 60% の最初のフレーム（floor(0.4 n)）
- 壁の線：R72 §3-1 の部屋の内側の壁の線（`~/rizu/r72_data/lines/411.npz`・`410.npz` の壁の線の点）
- 図 S3・S4：R77 の `fig2a_stages.csv`・`fig2c_trials.csv` と、同じ試行の記録（R69 の `results/`、k 0）。S4 の建物の壁は IFC の標本化の壁、参照に使った部屋の壁は
  その部屋の箱（R68 §2-1 を 0.35 m 広げたもの）の中の IFC の壁
- 文字：Noto Sans JP（`/mnt/c/Windows/Fonts/NotoSansJP-VF.ttf`）、14 pt 以上
出力：Vault `Reports/assets/r78/`（図 S1〜S4 の PNG 300 dpi・PDF、`curve_1pct.csv`・`points_20pct.csv`・`trajectory.csv`・`check.json`）
使い方：python r78.py
"""
import csv, json, math, os, sys
from collections import Counter
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67", "Registration/scripts/r68"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r78"
R77 = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r77"
SCANS = {"A": "m3_cor_a", "B": "m3_cor_b", "C": "m3_cor_c", "D": "m3_cor_d"}
SKY, PUR, BLUE, ORANGE, GREEN, RED = "#56B4E9", "#CC79A7", "#0072B2", "#E69F00", "#009E73", "#C00000"
FONT = "/mnt/c/Windows/Fonts/NotoSansJP-VF.ttf"


def plt_setup():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fm.fontManager.addfont(FONT); name = fm.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"font.family": name, "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14,
                         "legend.fontsize": 14, "pdf.fonttype": 42, "axes.unicode_minus": False})
    return plt


def save(fig, name):
    os.makedirs(OUTD, exist_ok=True); fig.savefig("%s/%s.pdf" % (OUTD, name), bbox_inches="tight"); fig.savefig("%s/%s.png" % (OUTD, name), dpi=300, bbox_inches="tight")


def wcsv(name, rows):
    with open("%s/%s.csv" % (OUTD, name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def data():
    from r49_score import truth
    from regbim import metrics
    r60 = [r for r in json.load(open(H + "/r60_data/trials.json"))["rows"] if r["group"] == "obs" and r["method"] == "full"]
    tail = json.load(open(H + "/r66_data/trials_tail.json"))["rows"]
    covh = {(c["scan"], c["f"], c["ref"]): c["C_wall"] for c in json.load(open(H + "/r66_data/cover.json")) if abs(c["delta"] - 0.3) < 1e-9}
    covt = {(c["scan"], c["f"], c["ref"]): c["C_wall"] for c in json.load(open(H + "/r66_data/cover_tail.json")) if abs(c["delta"] - 0.3) < 1e-9}
    D = {}
    for lab, scan in SCANS.items():
        cj = json.load(open("%s/r66_data/curve_%s.json" % (H, scan))); n = int(cj["n_frames"])
        cur = {d: {round(r["f"] * 100): r["C_wall"] for r in cj["curves"]["E2|%s" % d]} for d in ("head", "tail")}
        rows = [ln.split() for ln in open("data/realdata/%s/traj.txt" % scan) if ln.strip()]
        c2w = np.asarray([[float(v) for v in r] for r in rows]).reshape(-1, 4, 4)[:n]
        G = np.asarray(truth("real", scan + "__E2")[0]["1"]); P = metrics.apply_sim3(G, c2w[:, :3, 3])
        pts = []
        for d, fs in (("head", (20, 40, 60, 80, 100)), ("tail", (20, 40, 60, 80))):
            for f in fs:
                fk = {20: "0p2", 40: "0p4", 60: "0p6", 80: "0p8", 100: "1p0"}[f]
                if d == "head":
                    x = [r for r in r60 if r["target"] == scan + "__E2" and r["f"] == fk]; ok = sum(r["r54_class"] == "success" for r in x)
                    src = "r60_data/trials.json (group obs, r54_class)"; tsdf = covh.get((scan, fk, "E2"))
                else:
                    x = [r for r in tail if r["target"] == scan + "__E2" and r["f"] == fk]; ok = sum(r["class"] == "success" for r in x)
                    src = "r66_data/trials_tail.json (class)"; tsdf = covt.get((scan, fk, "E2"))
                pts.append({"scan": lab, "direction": d, "f_pct": f, "C_wall_depth": cur[d][f], "C_wall_tsdf": tsdf, "n_success": ok, "n_trials": len(x), "source": src})
        D[lab] = {"n": n, "curve": cur, "xy": P[:, :2], "points": pts}
    return D, r60, tail


def check_r66(r60, tail):
    """E2・E3 を全撮影で足した成功の数を、R66 の表 1 と比べる"""
    t1 = {"head": {"0p2": 18, "0p4": 43, "0p6": 43, "0p8": 64, "1p0": 76}, "tail": {"0p2": 15, "0p4": 22, "0p6": 59, "0p8": 61}}   # R66 表 1（tables_tail.md）
    res = {}
    for f, v in t1["head"].items():
        res["head|" + f] = {"r66_table1": v, "recount": sum(r["r54_class"] == "success" for r in r60 if r["f"] == f)}
    for f, v in t1["tail"].items():
        res["tail|" + f] = {"r66_table1": v, "recount": sum(r["class"] == "success" for r in tail if r["f"] == f)}
    return res


def walls():
    z = {r: np.load("%s/r72_data/lines/%s.npz" % (H, r))["wall"] for r in ("411", "410")}
    return z


def draw_traj(ax, d, W, lab, show_legend=False):
    import matplotlib.pyplot as plt
    ax.scatter(W["410"][:, 0], W["410"][:, 1], s=1.5, c="0.7", zorder=1)
    ax.scatter(W["411"][:, 0], W["411"][:, 1], s=1.5, c=BLUE, zorder=2)
    xy = d["xy"]; n = len(xy); cm = plt.get_cmap("Greys")
    seg = np.linspace(0.25, 1.0, n)
    ax.scatter(xy[:, 0], xy[:, 1], c=seg, cmap=cm, vmin=0, vmax=1, s=0.6, zorder=3, rasterized=True)
    ax.plot(*xy[0], "o", c="k", ms=8, zorder=5); ax.annotate("始", xy[0], xytext=(6, 4), textcoords="offset points", fontsize=14)
    ax.plot(*xy[-1], "s", c="k", ms=8, zorder=5); ax.annotate("終", xy[-1], xytext=(6, 4), textcoords="offset points", fontsize=14)
    ih, it = math.ceil(0.6 * n) - 1, math.floor(0.4 * n)
    ax.plot(*xy[ih], "v", c=SKY, mec="k", ms=10, zorder=6); ax.plot(*xy[it], "^", c=PUR, mec="k", ms=10, zorder=6)
    ax.set_aspect("equal"); ax.set_xlim(-14.5, 35); ax.set_ylim(-5.5, 13); ax.set_xticks([]); ax.set_yticks([])   # 4 つの撮影の軌跡が全部入る範囲
    ax.set_title("撮影 %s" % lab)
    return ih, it


def draw_curve(ax, d, lab):
    fs = np.arange(1, 101)
    ax.plot(fs, [d["curve"]["head"][f] for f in fs], "-", c=SKY, lw=2.2, label="先頭から使う")
    ax.plot(fs, [d["curve"]["tail"][f] for f in fs], "--", c=PUR, lw=2.2, label="最後から使う")
    ax.axvline(60, ls=":", c="0.4", lw=1.2)
    for p in d["points"]:
        c = SKY if p["direction"] == "head" else PUR; y = p["C_wall_depth"]
        ax.plot(p["f_pct"], y, "o", ms=8, mfc="white", mec=c, mew=2, zorder=5)
        dy = 10 if p["direction"] == "head" else -18
        ax.annotate("%d/%d" % (p["n_success"], p["n_trials"]), (p["f_pct"], y), xytext=(-12, dy), textcoords="offset points", fontsize=14, color=c)
    ax.set_xlim(0, 103); ax.set_ylim(0, 1.05); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xticklabels(["0", "20", "40", "60", "80", "100"])
    ax.set_xlabel("撮影に使った割合（%）"); ax.set_ylabel("壁の被覆"); ax.set_title("撮影 %s（参照：1 室）" % lab)


def main():
    plt = plt_setup(); os.makedirs(OUTD, exist_ok=True)
    D, r60, tail = data(); W = walls(); chk = {"r66_table1": check_r66(r60, tail)}
    # CSV
    wcsv("curve_1pct", [{"撮影": lab, "向き": {"head": "先頭から", "tail": "最後から"}[dd], "割合_pct": f, "壁の被覆_深度": "%.4f" % D[lab]["curve"][dd][f]}
                        for lab in SCANS for dd in ("head", "tail") for f in range(1, 101)])
    wcsv("points_20pct", [{"撮影": lab, "向き": {"head": "先頭から", "tail": "最後から"}[p["direction"]], "割合_pct": p["f_pct"], "壁の被覆_深度": "%.4f" % p["C_wall_depth"],
                           "壁の被覆_TSDF": ("%.4f" % p["C_wall_tsdf"]) if p["C_wall_tsdf"] is not None else "", "成功の数": p["n_success"], "試行の数": p["n_trials"], "出典": p["source"]}
                          for lab in SCANS for p in D[lab]["points"]])
    trows = []
    for lab in SCANS:
        n = D[lab]["n"]
        for i in range(0, n, 10):
            trows.append({"撮影": lab, "フレーム番号": i, "割合_pct": "%.2f" % (100.0 * (i + 1) / n), "x": "%.3f" % D[lab]["xy"][i, 0], "y": "%.3f" % D[lab]["xy"][i, 1]})
    wcsv("trajectory", trows)
    # 図 S1
    fig, axs = plt.subplots(2, 2, figsize=(13.33, 8.6), gridspec_kw={"height_ratios": [0.45, 1]})
    for j, lab in enumerate(("C", "D")):
        draw_traj(axs[0, j], D[lab], W, lab); draw_curve(axs[1, j], D[lab], lab)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c=SKY, lw=2.2, label="先頭から使う"), Line2D([], [], c=PUR, lw=2.2, ls="--", label="最後から使う"),
         Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", mew=2, ms=8, label="位置合わせを回した点（成功の数/試行）"),
         Line2D([], [], marker="v", ls="", mfc=SKY, mec="k", ms=10, label="先頭から 60% の終わり"), Line2D([], [], marker="^", ls="", mfc=PUR, mec="k", ms=10, label="最後から 60% の始まり"),
         Line2D([], [], c=BLUE, lw=3, label="参照の部屋の壁"), Line2D([], [], c="0.7", lw=3, label="隣の部屋の壁")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(); save(fig, "figS1_C_D"); plt.close(fig)
    # 図 S2（曲線 2 × 2、軌跡 2 × 2）
    fig, axs = plt.subplots(2, 2, figsize=(13.33, 9.0))
    for ax, lab in zip(axs.ravel(), SCANS):
        draw_curve(ax, D[lab], lab)
    fig.legend(handles=h[:3], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0)); fig.tight_layout(); save(fig, "figS2_curves_ABCD"); plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(13.33, 5.6))
    for ax, lab in zip(axs.ravel(), SCANS):
        draw_traj(ax, D[lab], W, lab)
    fig.legend(handles=h[3:], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0)); fig.tight_layout(); save(fig, "figS2_trajectories_ABCD"); plt.close(fig)
    # 図 S3
    rows = {r["input"]: r for r in csv.DictReader(open(R77 + "/fig2a_stages.csv", encoding="utf-8"))}
    S3 = [("CRASLAB R2, q 0.75, q_N 1.0", "対象の部屋＋よく似た隣の部屋の全体", "k", "-", "o"), ("CRASLAB R1, S+C", "対象の部屋＋廊下", ORANGE, "--", "s")]
    st = ["generation_16", "after_short_ICP_16", "final_four_candidates", "final"]; s3vals = {}
    fig, ax = plt.subplots(figsize=(6.67, 4.6))
    for key, lab, cc, ls, mk in S3:
        v = [int(rows[key][s]) for s in st]; s3vals[lab] = v
        ax.plot(range(4), v, ls, c=cc, marker=mk, ms=9, lw=2.2)
        ax.annotate(lab, (3, v[3]), xytext=(10, 0), textcoords="offset points", va="center", fontsize=14, color=cc)
    ax.set_xticks(range(4)); ax.set_xticklabels(["作成\n（16）", "短い\nICP\n（16）", "最後の\n4 候補", "最終"]); ax.set_ylim(-0.5, 10.5); ax.set_xlim(-0.2, 3.2)
    ax.set_ylabel("正しい候補が残っていた試行\n（10 回中）")
    fig.tight_layout(); save(fig, "figS3_stages"); plt.close(fig)
    chk["S3_values"] = {lab: {"csv": [int(rows[k][s]) for s in st], "plotted": s3vals[lab]} for k, lab, *_ in S3}
    # 図 S4
    from regbim import metrics
    from regbim.labels import NAME_TO_ID
    z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); Wc = z["points"][z["labels"] == NAME_TO_ID["wall"]]; rg = np.random.default_rng(0); Wc = Wc[rg.choice(len(Wc), 200000, replace=False)]
    G = X.GC(); c4 = {r["panel"]: r for r in csv.DictReader(open(R77 + "/fig2c_trials.csv", encoding="utf-8"))}
    fig, axs = plt.subplots(1, 2, figsize=(13.33, 8.0)); s4 = {}
    for ax, (S, n, tag, title) in zip(axs, (("R2", "q0p75_n1p0", "(c1)", "(1) 隣の部屋を加えた：一部屋分ずれる"), ("R1", "SC", "(c2)", "(2) 廊下を加えた：90° 回る"))):
        k = int(c4[tag]["k"]); r = json.load(open("%s/r69_data/results/%s_%s.json" % (H, S, n)))["rows"][str(k)]; om = np.load("%s/r69_data/refs/omega_%s.npy" % (H, S))
        Te = np.asarray(r["T_est"]) @ np.asarray(r["P"]); Pf = metrics.apply_sim3(Te, om); Pt = metrics.apply_sim3(G, om)
        inS = X.inbox(Wc, X.box(S))
        ax.scatter(Wc[~inS, 0], Wc[~inS, 1], s=0.05, c="0.8", rasterized=True)
        ax.scatter(Wc[inS, 0], Wc[inS, 1], s=0.08, c=BLUE, rasterized=True)
        ax.scatter(Pt[:, 0], Pt[:, 1], s=0.3, c="0.55", alpha=0.6, rasterized=True)
        ax.scatter(Pf[:, 0], Pf[:, 1], s=0.3, c=ORANGE, alpha=0.45, rasterized=True)
        cf, ct = Pf.mean(0), Pt.mean(0)
        for M_, c0, cc in ((G, ct, GREEN), (Te, cf, RED)):
            dx = (M_[:3, :3] @ np.array([1.0, 0, 0]))[:2]; dx = dx / np.linalg.norm(dx) * 3.0
            ax.annotate("", xy=(c0[0] + dx[0], c0[1] + dx[1]), xytext=(c0[0], c0[1]), arrowprops=dict(arrowstyle="-|>", color=cc, lw=2.5))
        for nn, (x0, x1, y0, y1) in X.ROOMS.items():
            ax.text((x0 + x1) / 2, y1 - 1.0, nn, ha="center", fontsize=14, color="0.3")
        if S == "R2":
            dist = float(np.linalg.norm(cf[:2] - ct[:2])); ax.annotate("", xy=(cf[0] - 2.2, cf[1]), xytext=(ct[0] - 2.2, ct[1]), arrowprops=dict(arrowstyle="<->", color="k", lw=1.5))
            ax.text(ct[0] - 2.6, (cf[1] + ct[1]) / 2, "%.1f m" % dist, ha="right", va="center", fontsize=15); s4["shift_m"] = dist
        else:
            ang = float(c4[tag]["final_eR_deg"]); ax.text(cf[0] - 0.8, cf[1] - 2.2, "%.0f°" % ang, ha="right", fontsize=15); s4["rotation_deg"] = ang
        ax.set_aspect("equal"); ax.set_xlim(-11, 9.5); ax.set_ylim(-6, 21); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    h4 = [Line2D([], [], c="0.8", lw=3, label="建物の壁"), Line2D([], [], c=BLUE, lw=3, label="参照に使った部屋の壁"),
          Line2D([], [], marker="o", ls="", mfc="0.55", mec="0.55", ms=9, label="観測（正解の位置）"), Line2D([], [], marker="o", ls="", mfc=ORANGE, mec=ORANGE, ms=9, label="観測（推定の位置）"),
          Line2D([], [], c=GREEN, lw=2.5, label="観測の向き（正解）"), Line2D([], [], c=RED, lw=2.5, label="観測の向き（推定）")]
    fig.legend(handles=h4, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0)); fig.tight_layout(); save(fig, "figS4_final_poses"); plt.close(fig)
    chk["S4"] = s4
    chk["values_for_report"] = {"C_60_head": D["C"]["curve"]["head"][60], "C_60_tail": D["C"]["curve"]["tail"][60], "D_20_head": D["D"]["curve"]["head"][20], "D_60_tail": D["D"]["curve"]["tail"][60]}
    json.dump(chk, open(OUTD + "/check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False); print(json.dumps(chk, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
