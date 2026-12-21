"""R97 B10：r90/r90_fig5c.py を写し、次の置き換えと出力先（Reports/assets/r97/）だけを変えた。値・試行・色・描き方は元と同じ。
- `(("target room 75% + similar adjacent room", "R2", "q0p75_n1p0", "(c1)"), ("similar adjacent room + corridor", "R1", "SC", "(c2)"))` → `(("target Room 2, 75% depth + Room 1", "R2", "q0p75_n1p0", "(c1)"), ("target Room 1 + corridor", "R1", "SC", "(c2)"))`
- `label="IFC walls of the reference room"` → `label="IFC walls of the target room (reference)"`

元の説明：
R90（§1-2）：Fig. 5(c) の各パネルの題を記号つき（e_Ω）にし、参照の部屋の中心の水平変位 |d|（R71 の errors.json の d、表 A.4 の量）を併記する。
R89 の r89.py を写し、題と出力先だけを変えた（値・試行・凡例は R89 と同じ）。出力：Vault `Reports/assets/r90/fig5c_final_poses.*`

R89 の説明（元のまま）：
R89：Fig. 5(c)（R88 の `fig4c_final_poses`）の凡例と矢印を直す（sni-slam の環境、ブランチ `exp/r89`、`exp/r88` から）。
**回す前に commit する。位置合わせは回さない。値・試行は R88 と同じ（R69 の記録、R2・q0p75_n1p0 と R1・SC の最初の失敗の試行 k 0）。**

R88 からの変更（指示書）
1. 凡例を分ける：Ω の重心は記号だけ（＋＝evaluation alignment、×＝estimated alignment、線なし）。矢印は別の凡例項目
   「+x axis of the observed point cloud (3 m), evaluation / estimated alignment」として矢印の形で描く
2. 図の中の矢印の先に小さく「+x」を添える
3. ほかは R88 と同じ。凡例の「true placement」は「evaluation alignment」に、「estimated placement」は「estimated alignment」にそろえた
出力：Vault `Reports/assets/r89/fig5c_final_poses.png`（300 dpi）・`.pdf`、`fig5c_values.json`
使い方：python r89.py
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.expanduser("~/rizu/SNI-SLAM"), "Registration/scripts/r97"))
import r97_r88 as R                                                  # noqa: E402  （図の決まり・呼び名・定数を R88 と共通にする）

OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r97"
RED = "#C00000"


def main():
    from regbim import metrics, io_utils as IO
    from regbim.labels import NAME_TO_ID
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrow
    from matplotlib.legend_handler import HandlerPatch
    plt = R.plt_setup(); H, X, MM = R.H, R.X, R.MM

    class HandlerArrow(HandlerPatch):   # 凡例の中に矢印を描く
        def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
            a = FancyArrow(0, height / 2, width, 0, length_includes_head=True, head_width=0.75 * height, head_length=0.35 * width, width=0.12 * height,
                           color=orig.get_facecolor()); a.set_transform(trans); return [a]

    z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); W = z["points"][z["labels"] == NAME_TO_ID["wall"]]; rg = np.random.default_rng(0); W = W[rg.choice(len(W), 200000, replace=False)]
    E71 = json.load(open(H + "/r71_data/errors.json"))["rows"]
    G = X.GC(); fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 118 * MM)); out = []
    for ax, (lab, S, n, tag) in zip(axs, (("target Room 2, 75% depth + Room 1", "R2", "q0p75_n1p0", "(c1)"), ("target Room 1 + corridor", "R1", "SC", "(c2)"))):
        rec = json.load(open("%s/r69_data/results/%s_%s.json" % (H, S, n)))["rows"]; T = [r for r in json.load(open(H + "/r69_data/trials.json"))["rows"] if r["ref"] == S and r["input"] == n]
        k = min(r["k"] for r in T if r["class"] != "success"); r = rec[str(k)]; om = np.load("%s/r69_data/refs/omega_%s.npy" % (H, S)); e = next(x for x in T if x["k"] == k)
        Te = np.asarray(r["T_est"]) @ np.asarray(r["P"]); Pf = metrics.apply_sim3(Te, om); Pt = metrics.apply_sim3(G, om)
        inS = X.inbox(W, X.box(S))
        ax.scatter(W[~inS, 0], W[~inS, 1], s=0.05, c="0.7", rasterized=True); ax.scatter(W[inS, 0], W[inS, 1], s=0.08, c=R.BLUE, rasterized=True)
        ax.scatter(Pt[:, 0], Pt[:, 1], s=0.3, c="0.55", alpha=0.5, rasterized=True); ax.scatter(Pf[:, 0], Pf[:, 1], s=0.3, c=R.ORANGE, alpha=0.4, rasterized=True)
        src = IO.load_source_cloud({"source": {"type": "points_ply", "mesh_path": "%s/r69_data/inputs/%s_%s.ply" % (H, S, n)}})
        dw = np.isin(src.labels, [NAME_TO_ID["door"], NAME_TO_ID["window"]]); De = metrics.apply_sim3(Te, src.points[dw]); Dt = metrics.apply_sim3(G, src.points[dw])
        ax.scatter(Dt[:, 0], Dt[:, 1], s=0.6, c=R.GREEN, rasterized=True); ax.scatter(De[:, 0], De[:, 1], s=0.6, c=RED, rasterized=True)
        cs = {}
        for M_, cc, mkr, nm in ((G, R.GREEN, "+", "true"), (Te, RED, "x", "est")):
            c0 = metrics.apply_sim3(M_, om).mean(0); dx = (M_[:3, :3] @ np.array([1.0, 0, 0]))[:2]; dx = dx / np.linalg.norm(dx); cs[nm] = c0[:2].tolist()
            ax.annotate("", xy=(c0[0] + 3.0 * dx[0], c0[1] + 3.0 * dx[1]), xytext=(c0[0], c0[1]), arrowprops=dict(arrowstyle="-|>", color=cc, lw=1.6), zorder=8)
            ax.text(c0[0] + 3.9 * dx[0], c0[1] + 3.9 * dx[1], "+x", color=cc, fontsize=7, fontweight="bold", ha="center", va="center", zorder=11,
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.8))
            ax.plot(c0[0], c0[1], mkr, c=cc, ms=9, mew=2.2, zorder=9)
        for nn, (x0, x1, y0, y1) in X.ROOMS.items():
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "-", c="0.45", lw=0.5)
            if nn == "C":
                ax.text((x0 + x1) / 2, 16.0, "corridor", ha="center", va="center", fontsize=7, rotation=90, zorder=10, bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))
            else:
                ax.text(x0 + 0.3, y1 - 0.3, R.ROLE_CR[nn], ha="left", va="top", fontsize=7, zorder=10, bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))
        ax.set_xlim(-11.0, 9.5); ax.set_ylim(-6.0, 21.0); ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        cl = R.new_cls(tuple(bool(v) for v in e["gsaf"]))
        d71 = next(x for x in E71 if x["data"] == "CRASLAB" and x["src"] == "r69" and x["ref"] == S and x["input"] == n and x["k"] == k)["d"]   # R71 の d（表 A.4）
        ax.set_title("%s CRASLAB, %s\nk = %d, lost at %s, $e_{\Omega}$ = %.2f m, $|\mathbf{d}|$ = %.2f m" % (tag, lab, k, cl, e["final"]["EO"], d71))
        out.append({"panel": tag, "input": "%s|%s" % (S, n), "k": k, "class_new": cl, "final_eO": e["final"]["EO"], "final_eR": e["final"]["eR"], "centroid_true": cs["true"], "centroid_est": cs["est"], "d_r71": d71,
                    "centroid_shift": float(np.hypot(cs["est"][0] - cs["true"][0], cs["est"][1] - cs["true"][1]))})
    ar_t = FancyArrow(0, 0, 1, 0, color=R.GREEN); ar_e = FancyArrow(0, 0, 1, 0, color=RED)
    h = [Line2D([], [], c="0.7", lw=2, label="IFC walls (other rooms)"), Line2D([], [], c=R.BLUE, lw=2, label="IFC walls of the target room (reference)"),
         Line2D([], [], marker="o", ls="", mfc="0.55", mec="0.55", ms=4, label="evaluation points Ω, evaluation alignment"),
         Line2D([], [], marker="o", ls="", mfc=R.ORANGE, mec=R.ORANGE, ms=4, label="evaluation points Ω, estimated alignment"),
         Line2D([], [], marker="o", ls="", mfc=R.GREEN, mec=R.GREEN, ms=4, label="observed doors/windows, evaluation alignment"),
         Line2D([], [], marker="o", ls="", mfc=RED, mec=RED, ms=4, label="observed doors/windows, estimated alignment"),
         Line2D([], [], marker="+", ls="", c=R.GREEN, ms=9, mew=2, label="centroid of Ω, evaluation alignment"),
         Line2D([], [], marker="x", ls="", c=RED, ms=8, mew=2, label="centroid of Ω, estimated alignment"),
         ar_t, ar_e]
    labels = [x.get_label() for x in h[:8]] + ["+x axis of the observed point cloud (3 m), evaluation alignment", "+x axis of the observed point cloud (3 m), estimated alignment"]
    fig.tight_layout()
    fig.legend(handles=h, labels=labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.02), handler_map={FancyArrow: HandlerArrow()})
    os.makedirs(OUTD, exist_ok=True)
    fig.savefig(OUTD + "/fig5c_final_poses.pdf", bbox_inches="tight"); fig.savefig(OUTD + "/fig5c_final_poses.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    json.dump(out, open(OUTD + "/fig5c_values.json", "w"), indent=1); print(json.dumps(out))


if __name__ == "__main__":
    main()
