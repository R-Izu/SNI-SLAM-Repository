"""R94：どんな建物かが分かる 3D の入力の図（sni-slam の環境、ブランチ `exp/r94`、`exp/r91` から）。**回す前に commit する。位置合わせは回さない。既存のデータから描くだけ。**

- (a) Building A の参照 BIM E3（410＋411）：IFC を標本化した参照の点群 `Registration/output/ifc/m3_ifc_411_410.npz`（200,000 点、クラス付き）
- (b) Building A の観測点群 pattern A（m3_cor_c）の全フレーム：`r49_run.config("real", "m3_cor_c__E3", "full")` の source（slam_mesh、200,000 点、seed 0。
  R49 と同じ）を評価用の配置 G₁（`r49_score.truth("real", "m3_cor_c__E3")` の "1"）で置く。BIM の範囲の内外は R76 の `m3_range("E3")`
  （E3 の参照の床の区画から水平 0.35 m 以内）で分け、範囲の外の点を灰で描く
- (c1) CRASLAB の参照 Room 2：`~/rizu/r69_data/refs/R2.npz`（R69 の参照の点群）。建物のほかの壁を薄い灰で（`craslab_ifc_dense5m_n.npz`）
- (c2) CRASLAB の観測：Room 2 の 75% ＋ 隣の Room 1 の全体（R69 の `inputs/R2_q0p75_n1p0.ply`、図 5(c1) と同じ入力）を G_C で置く。
  範囲の内外は R68 の Room 2 の箱（0.35 m 広げたもの）で分ける
- クラスの色：`Registration/regbim/labels.py` の `LABEL_COLORS`（点群の頂点色と同じクラスの色）。天井のクラスは描かず、床から 2.5 m より上の点も描かない（室内が見えるように）
- 3 次元の散布図（matplotlib、R70・R81 と同じ。Open3D のオフスクリーンは WSL で落ちる）。点は各雲から間引く（`default_rng(0)`）
出力：Vault `Reports/assets/r94/fig_3d_inputs.png`（300 dpi）・`.pdf`、パネル別の `fig_3d_a.png`・`fig_3d_b.png`・`fig_3d_c1.png`・`fig_3d_c2.png`、`values.json`
使い方：python r94.py
"""
import json, os, sys
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r76"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r94"
MM = 1 / 25.4; CUT = 2.5; ELEV, AZIM = 38.0, -62.0
DIST = {"a": 6.0, "b": 6.0, "c1": 6.2, "c2": 6.2}
AZ = {"a": -80.0, "b": -80.0, "c1": AZIM, "c2": AZIM}   # Building A は長い廊下が横に並ぶ向き   # 3 次元の図の視点の距離（小さいほど大きく写る）。Building A は横に長いので近づける
VALS = {}


def setup():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "text.color": "black"})
    return plt


def sub(P, L, n, seed=0):
    if len(P) <= n:
        return P, L
    i = np.random.default_rng(seed).choice(len(P), n, replace=False); return P[i], L[i]


def colors(L):
    from regbim.labels import LABEL_COLORS
    return LABEL_COLORS[L] / 255.0


def keep(P, L, z0):
    from regbim.labels import NAME_TO_ID
    m = (L != NAME_TO_ID["ceiling"]) & (P[:, 2] <= z0 + CUT); return P[m], L[m]


def draw(ax, layers, lim, title, notes=(), azim=AZIM, fs=7.5):
    for P, c, s, a in layers:
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=s, c=c, alpha=a, depthshade=False, rasterized=True, linewidths=0).set_clip_on(False)   # 3 次元の軸は縦横比をそろえると枠が狭まり、横に長い建物の端が切れるため、点を枠で切らない
    for nt in notes:   # (文字, 位置) か (文字, 位置, 指す先)。指す先があれば細い線で結ぶ
        txt, xyz = nt[0], nt[1]
        if len(nt) > 2:
            ax.plot(*[[xyz[i], nt[2][i]] for i in range(3)], "-", c="black", lw=0.6 * fs / 7.5, zorder=19).__getitem__(0).set_clip_on(False)
        ax.text(*xyz, txt, fontsize=fs, color="black", zorder=20, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    (x0, x1), (y0, y1), (z0, z1) = lim
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(z0, z1); ax.set_box_aspect((x1 - x0, y1 - y0, (z1 - z0) * 1.0))
    ax.view_init(elev=ELEV, azim=azim); ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=8.5, loc="left", pad=0)


def data():
    from regbim import io_utils, metrics
    from regbim.labels import NAME_TO_ID
    import r49_run as RR
    from r49_score import truth
    import r76 as R76
    from regbim import io_utils as IO
    D = {}
    z = np.load("Registration/output/ifc/m3_ifc_411_410.npz"); P, L = z["points"], z["labels"].astype(int); z0A = float(np.percentile(P[L == NAME_TO_ID["floor"], 2], 50))
    D["a"] = keep(*sub(P, L, 120000), z0A)
    t = "m3_cor_c__E3"; cfg = RR.config("real", t, "full"); src = io_utils.load_source_cloud(cfg); G = np.asarray(truth("real", t)[0]["1"])
    Y = metrics.apply_sim3(G, src.points); Pb, Lb = keep(*sub(Y, src.labels.astype(int), 120000), z0A)
    inside = R76.m3_range("E3")(Pb[:, :2]); D["b"] = (Pb, Lb, inside)
    VALS["building_A"] = {"bim": "Registration/output/ifc/m3_ifc_411_410.npz", "observation_config": "r49_run.config('real','m3_cor_c__E3','full')", "mesh_path": cfg["source"]["mesh_path"],
                          "n_source": int(len(src.points)), "G1": G.tolist(), "floor_z": z0A, "outside_fraction_drawn": float(1 - inside.mean())}
    z = np.load(H + "/r69_data/refs/R2.npz"); P, L = z["points"], z["labels"].astype(int); z0C = float(np.percentile(P[L == NAME_TO_ID["floor"], 2], 50))
    D["c1"] = keep(P, L, z0C)
    zz = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); W = zz["points"][zz["labels"] == NAME_TO_ID["wall"]]; W = W[np.random.default_rng(1).choice(len(W), 150000, replace=False)]
    D["ctx"] = W[W[:, 2] <= z0C + CUT]
    s2 = IO.load_source_cloud({"source": {"type": "points_ply", "mesh_path": H + "/r69_data/inputs/R2_q0p75_n1p0.ply"}}); GC = X.GC()
    Y = metrics.apply_sim3(GC, s2.points); Pc, Lc = keep(*sub(Y, s2.labels.astype(int), 120000), z0C); ins = X.inbox(Pc, X.box("R2")); D["c2"] = (Pc, Lc, ins)
    VALS["craslab"] = {"reference": "~/rizu/r69_data/refs/R2.npz", "observation": "~/rizu/r69_data/inputs/R2_q0p75_n1p0.ply", "G_C": GC.tolist(), "floor_z": z0C,
                       "context_walls": "~/rizu/craslab/craslab_ifc_dense5m_n.npz", "outside_fraction_drawn": float(1 - ins.mean())}
    VALS["view"] = {"elev_deg": ELEV, "azim_deg": AZIM, "dist": DIST, "azim_by_panel": AZ, "limits_building_A_xy": [[-15.0, 22.0], [-6.0, 9.5]], "limits_craslab_xy": [[-10.5, 9.0], [-5.0, 20.5]], "cut_above_floor_m": CUT, "ceiling_class_removed": True, "points_per_cloud_max": 120000}
    return D, z0A, z0C


def crop(path, pad=20, keep_width=False):
    """余白（白）を切る。bbox_inches="tight" は 3 次元の軸の枠で切るため、枠の外に描いた点まで切れる"""
    from PIL import Image
    im = Image.open(path).convert("RGB"); a = np.asarray(im); m = (a < 250).any(axis=2); ys, xs = np.where(m)
    x0, x1 = (0, a.shape[1]) if keep_width else (max(xs.min() - pad, 0), min(xs.max() + pad, a.shape[1]))   # 1 枚の図は全幅（190 mm＝2244 px）を保つ
    im.crop((x0, max(ys.min() - pad, 0), x1, min(ys.max() + pad, a.shape[0]))).save(path, dpi=(300, 300))


def main():
    plt = setup(); from matplotlib.lines import Line2D
    from regbim.labels import LABEL_COLORS, CLASS_NAMES
    D, z0A, z0C = data(); os.makedirs(OUTD, exist_ok=True)
    limA = ((-15.0, 22.0), (-6.0, 9.5), (z0A - 0.1, z0A + CUT + 0.1)); limC = ((-10.5, 9.0), (-5.0, 20.5), (z0C - 0.1, z0C + CUT + 0.1))
    PA, LA = D["a"]; PB, LB, inB = D["b"]; PC1, LC1 = D["c1"]; PC2, LC2, inC = D["c2"]; W = D["ctx"]
    GRAY = (0.72, 0.72, 0.72)
    panels = {
        "a": (limA, "(a) Building A: BIM reference E3 (Rooms 410 and 411)", [(PA, colors(LA), 0.25, 0.9)],
              [("corridor: not in the BIM", (14.0, 7.5, z0A + 0.2))]),
        "b": (limA, "(b) Building A: observed point cloud (pattern A, all frames), evaluation alignment",
              [(PB[~inB], [GRAY], 0.15, 0.35), (PB[inB], colors(LB[inB]), 0.15, 0.8)], [("corridor: outside the BIM extent", (14.0, 10.5, z0A + 2.3))]),
        "c1": (limC, "(c1) CRASLAB: BIM reference of Room 2", [(W, [(0.85, 0.85, 0.85)], 0.05, 0.4), (PC1, colors(LC1), 0.5, 0.9)],
               [("Room 2", (4.6, 7.0, z0C + CUT)), ("Room 1", (4.6, -3.4, z0C + 0.05), (4.6, -1.2, z0C + 0.05))]),
        "c2": (limC, "(c2) CRASLAB: Room 2 (75%) + Room 1,\nevaluation alignment",
               [(W, [(0.85, 0.85, 0.85)], 0.05, 0.4), (PC2[~inC], [GRAY], 0.15, 0.35), (PC2[inC], colors(LC2[inC]), 0.15, 0.8)],
               [("Room 2", (4.6, 7.0, z0C + CUT)), ("Room 1", (4.6, -3.4, z0C + 0.05), (4.6, -1.2, z0C + 0.05))]),
    }
    cls = [c for c in CLASS_NAMES if c != "ceiling"]
    hl = [Line2D([], [], marker="o", ls="", mfc=LABEL_COLORS[CLASS_NAMES.index(c)] / 255, mec="none", ms=5, label=c) for c in cls]
    hl += [Line2D([], [], marker="o", ls="", mfc=GRAY, mec="none", ms=5, label="observed points outside the BIM extent"),
           Line2D([], [], marker="o", ls="", mfc=(0.85, 0.85, 0.85), mec="none", ms=5, label="other IFC walls (context)")]
    # R94b：各パネルを 1 枚の図と同じ配置で 600 dpi に描き、(a)(b) と (c1)(c2) の組ごとに同じ範囲で白い余白を切ってから、
    # 全幅 190 mm（300 dpi で 2244 px）の図に並べる。組の 2 枚は同じ切り方なので、縮尺と位置は組の中で同じ
    pos = {"a": [0.0, 0.69, 1.0, 0.29], "b": [0.0, 0.41, 1.0, 0.29], "c1": [0.0, 0.06, 0.5, 0.34], "c2": [0.5, 0.06, 0.5, 0.34]}
    W_mm, gap, tt, tt2, leg = 190.0, 2.0, 4.5, 8.0, 15.0
    wC = (W_mm - gap) / 2

    def render(fs):
        img = {}
        for k, (lim, title, layers, notes) in panels.items():
            fig = plt.figure(figsize=(190 * MM, 210 * MM), dpi=600); ax = fig.add_axes(pos[{"b": "a", "c2": "c1"}.get(k, k)], projection="3d")   # 組の 2 枚は同じ位置に描く（同じ範囲で切るため）
            draw(ax, layers, lim, None, notes, AZ[k], fs[k]); ax.dist = DIST[k]
            fig.canvas.draw(); img[k] = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(); plt.close(fig)
        return img
    # 1 回目で切る範囲から拡大率を出し、図の中の文字が最後に 7.5 pt になるよう 2 回目の文字の大きさを決める
    img = render({k: 7.5 for k in panels}); fs = {}
    for pair, wout in ((("a", "b"), W_mm), (("c1", "c2"), wC)):
        m = np.zeros(img[pair[0]].shape[:2], bool)
        for k in pair:
            m |= (img[k] < 250).any(axis=2)
        xs = np.where(m.any(axis=0))[0]; scale = wout / ((xs.max() - xs.min() + 60) / 600 * 25.4)
        for k in pair:
            fs[k] = 7.5 / scale
    VALS["note_fontsize_before_scaling_pt"] = fs
    img = render(fs)
    box = {}
    for pair in (("a", "b"), ("c1", "c2")):
        m = np.zeros(img[pair[0]].shape[:2], bool)
        for k in pair:
            m |= (img[k] < 250).any(axis=2)
        ys, xs = np.where(m); pad = 30
        bx = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, m.shape[1]), min(ys.max() + pad, m.shape[0]))
        for k in pair:
            box[k] = bx; img[k] = img[k][bx[1]:bx[3], bx[0]:bx[2]]
    VALS["crop_600dpi_px"] = {k: list(map(int, v)) for k, v in box.items()}
    hA = W_mm * img["a"].shape[0] / img["a"].shape[1]; hB = W_mm * img["b"].shape[0] / img["b"].shape[1]
    hC = wC * img["c1"].shape[0] / img["c1"].shape[1]
    Ht = tt + hA + tt + hB + tt2 + hC + leg
    fig = plt.figure(figsize=(W_mm * MM, Ht * MM))
    def put(k, x, ytop, w, h, title):
        ax = fig.add_axes([x / W_mm, 1 - (ytop + h) / Ht, w / W_mm, h / Ht]); ax.imshow(img[k], interpolation="lanczos"); ax.set_axis_off()
        fig.text(x / W_mm, 1 - (ytop - 0.6) / Ht, title, fontsize=8.5, ha="left", va="bottom")
    y = tt; put("a", 0, y, W_mm, hA, panels["a"][1]); y += hA + tt
    put("b", 0, y, W_mm, hB, panels["b"][1]); y += hB + tt
    y += tt2 - tt   # (c2) の題は 2 行
    put("c1", 0, y, wC, hC, panels["c1"][1]); put("c2", wC + gap, y, wC, hC, panels["c2"][1])
    fig.legend(handles=hl, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=7.5,
               title="classes (ceiling not drawn; points above %.1f m from the floor not drawn)" % CUT, title_fontsize=7.5)
    fig.savefig(OUTD + "/fig_3d_inputs.pdf"); fig.savefig(OUTD + "/fig_3d_inputs.png", dpi=300); plt.close(fig)
    # パネル別：切った画像を 300 dpi 相当（半分）にして保存（題は付けない。題は 1 枚の図と報告にある）
    from PIL import Image
    for k in panels:
        im = Image.fromarray(img[k]); im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS); im.save(OUTD + "/fig_3d_%s.png" % k, dpi=(300, 300))
    json.dump(VALS, open(OUTD + "/values.json", "w"), indent=1); print(json.dumps({k: v for k, v in VALS.items() if k != "building_A"}, default=str)[:800])


if __name__ == "__main__":
    main()
