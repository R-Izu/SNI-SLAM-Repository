"""R70：保存済みの試行の位置合わせの各段階を mp4 にする（sni-slam の環境、ブランチ `exp/r70`）。**回す前に commit する。計算はやり直さない。**

- 描き方：matplotlib の 3 次元の散布図（Agg）。Open3D の `OffscreenRenderer` は WSL で GLX のエラー（GLXBadFBConfig）で落ちたため（指示書 §3-2 の代わりの手段）
- 入力：書き出し済みのフォルダ（voxel 0.10 m の版）。点は各雲から最大 20,000 点（`default_rng(0)`）
  1：R59 の成功例 `Reports/assets/r59_fig41/`、2：M3 の選択の失敗 `Reports/assets/r66_demo_select/`、3：CRASLAB の選択の失敗 `Reports/assets/r68_demo/`、
  4（2026-12-03 追加）：R69 の R2・q 0.75・q_N 1.0・k 0 `Reports/assets/r69_demo/`（`r69_score.py export`）
- 場面 1 の「正解で置いた点群」：2_initial の点（P をかけた入力）に G · P⁻¹ をかけたもの。G と P は記録から読む（1・2 は G1 と R49・R52 の記録の P、3 は G_C と R68 の記録の P）
- 場面（指示書 §3-1）：1 参照＋正解の点群を回す 6 s／2 初期 3 s／3 作成の 16 候補 各 0.4 s／4 短い ICP の 16 候補 各 0.4 s／5 絞り込みの 4 候補を 2 × 2 に並べて 6 s／
  6 最終を回す 6 s。基準内の候補は緑の縁取り。値（e_Ω・採点）は `transforms.csv` から読む
- 視点：場面 1・6 の回転以外は、参照の重心を中心にした仰角 35°・方位角 −60° の固定の視点（ax.dist 6）。表示の範囲は参照の外接箱の最大の辺 × 0.55 の立方体（外の点は描かない）
- 文字は英語（DejaVu Sans）。日本語のフォント（Droid Sans Fallback）は英数字の字形を持たず、matplotlib 3.4.3 にフォントの代替が無いため
- 1280 × 720、30 fps、ffmpeg の libx264（crf 23、yuv420p）。静止の場面は 1 枚を描いて同じ画を繰り返す
  ffmpeg は環境変数 R70_FFMPEG（sni-slam の環境の ffmpeg は libopenh264.so.5 が無く起動しないため、bim-ifc の環境の ffmpeg 8.1.1 を使った）
- 確かめ（§3-3）：間引く前のフォルダで、6_final の変換（transforms.csv の T）を 2_initial の点にかけた点と `6_final/slam_final.ply` の点の差の最大
出力：`Reports/assets/r70/demo_<n>.mp4`・`demo_<n>_scene<m>.png`・`r70_info.json`
使い方：python r70_demo.py <1,2,3>
"""
import csv, json, os, subprocess, sys, time
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r68"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
V = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets"; OUTD = V + "/r70"
DEMOS = {1: (V + "/r59_fig41", "Registration/output/fig/r59_fig41", "R59 success (M3, m3_cor_a, E2, k 0)"),
         2: (V + "/r66_demo_select", "Registration/output/fig/r66_demo_select", "M3, f 0.6, m3_cor_c, E3, k 3 (lost at selection)"),
         3: (V + "/r68_demo", "Registration/output/fig/r68_demo", "CRASLAB, R2, q 0.75, dissimilar added, k 1 (lost at selection)"),
         4: (V + "/r69_demo", "Registration/output/fig/r69_demo", "CRASLAB, R2, q 0.75, q_N 1.0, k 0 (final placed in R3)")}
BLUE, ORANGE, GREEN = np.array([0, 114, 178]) / 255, np.array([230, 159, 0]) / 255, np.array([0, 158, 115]) / 255
W, H, FPS = 1280, 720, 30


def read_ply(p):
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(p).points)


def sub(X, n=20000):
    return X if len(X) <= n else X[np.sort(np.random.default_rng(0).choice(len(X), n, replace=False))]


def rows(folder):
    return list(csv.DictReader(open(folder + "/transforms.csv")))


def Tof(r):
    return np.array([[float(r["T%d%d" % (a, b)]) for b in range(4)] for a in range(4)])


def truth(n):
    if n == 1:
        from r41_rescore import real_criteria
        info = json.load(open(DEMOS[1][1] + "/_info.json")); t, k = info["selected"]["target"], info["selected"]["k"]
        G = np.asarray(real_criteria(t.split("__")[0])[1]); P = np.asarray(json.load(open(os.path.expanduser("~/rizu/r49_data/results/real/full/%s.json" % t)))["rows"][str(k)]["P"])
    elif n == 2:
        from r41_rescore import real_criteria
        info = json.load(open(DEMOS[2][1] + "/_info.json")); t, k = info["selected"]["target"], info["selected"]["k"]
        G = np.asarray(real_criteria(t.split("__")[0])[1]); P = np.asarray(json.load(open(os.path.expanduser("~/rizu/r52_data/results/f0p6/%s.json" % t)))["rows"][str(k)]["P"])
    else:
        info = json.load(open(DEMOS[n][1] + "/_info.json")); s = info["selected"]; base = "r68_data" if n == 3 else "r69_data"
        G = np.asarray(json.load(open(os.path.expanduser("~/rizu/craslab/r67b.json")))["G_C"])
        P = np.asarray(json.load(open(os.path.expanduser("~/rizu/%s/results/%s_%s.json" % (base, s["ref"], s["input"]))))["rows"][str(s["k"])]["P"])
    return G, P, info


def apply(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def main(n):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams["font.family"] = "DejaVu Sans"   # 文字は英語（日本語のフォントは英数字の字形を持たず、matplotlib 3.4 はフォントの代替が無い）
    t0 = time.time(); src, raw, title = DEMOS[n]; os.makedirs(OUTD, exist_ok=True)
    ref = sub(read_ply(src + "/1_gt/bim_reference.ply")); init = read_ply(src + "/2_initial/slam_initial.ply")
    G, P, info = truth(n); gt = sub(apply(G @ np.linalg.inv(P), init)); init_s = sub(init)
    st = {s: rows(src + "/" + s) for s in ("3_gen16", "4_icp16", "5_prune4", "6_final")}
    clouds = {s: [sub(read_ply(src + "/%s/%s" % (s, r["file"]))) for r in st[s]] for s in st}
    c = ref.mean(0); hs = 0.55 * float((ref.max(0) - ref.min(0)).max())
    lim = [(c[i] - hs, c[i] + hs) for i in range(3)]
    def inside(X):
        return X[np.all((X >= [l[0] for l in lim]) & (X <= [l[1] for l in lim]), 1)]
    def frame(panels, label, az=-60.0, foot="Replay of saved computation results (offline)"):
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        k = len(panels); shape = (1, 1) if k == 1 else (2, 2)
        for i, (X, txt, good, sel) in enumerate(panels):
            ax = fig.add_axes([0.0, 0.04, 1.0, 0.88] if k == 1 else [(i % 2) * 0.5, 0.48 - (i // 2) * 0.46, 0.5, 0.44], projection="3d")
            R = inside(ref); ax.scatter(R[:, 0], R[:, 1], R[:, 2], s=0.3, c=[BLUE], alpha=0.35, depthshade=False)
            if X is not None:
                Y = inside(X); ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], s=0.4, c=[ORANGE], depthshade=False)
            ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_zlim(*lim[2]); ax.view_init(elev=35, azim=az); ax.dist = 6.0; ax.set_axis_off()
            if txt:
                ax.text2D(0.02, 0.93, txt, transform=ax.transAxes, fontsize=10 if k > 1 else 12, va="top")
            if good:
                ax.add_artist(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=GREEN, lw=6))
            if sel:
                ax.text2D(0.02, 0.05, "selected", transform=ax.transAxes, fontsize=11, color="k")
        fig.text(0.01, 0.98, label, fontsize=14, va="top"); fig.text(0.5, 0.01, foot, fontsize=11, ha="center")
        fig.text(0.99, 0.98, title, fontsize=10, ha="right", va="top")
        fig.canvas.draw(); img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(); plt.close(fig); return img
    out = "%s/demo_%d.mp4" % (OUTD, n)
    ff = subprocess.Popen([os.environ.get("R70_FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], stdin=subprocess.PIPE)
    shown = {}; nfr = 0
    def put(img, sec, scene):
        nonlocal nfr
        for _ in range(int(round(sec * FPS))):
            ff.stdin.write(img.tobytes()); nfr += 1
        shown.setdefault(scene, img)
    # 場面 1：参照＋正解の点群を回す
    for i in range(6 * FPS):
        img = frame([(gt, None, False, False)], "Reference (BIM, blue) and point cloud placed by the ground truth (orange)", az=-60 + 360.0 * i / (6 * FPS)); put(img, 1 / FPS, 1)
    put(frame([(init_s, None, False, False)], "Initial position (perturbed point cloud)"), 3, 2)
    disp = {}
    for scene, s, name, key in ((3, "3_gen16", "Generation", None), (4, "4_icp16", "Short ICP", "score_short_record")):
        for i, r in enumerate(st[s]):
            sc = r.get(key) if key else None
            if s == "4_icp16" and not sc:
                sc = r.get("score_short_recomputed")
            txt = "candidate %d / %d   e_Omega %.2f m   score %s" % (i + 1, len(st[s]), float(r["eO_m"]), ("%.4f" % float(sc)) if sc else "—")
            disp["%s|%d" % (s, i)] = {"eO": "%.2f" % float(r["eO_m"]), "score": ("%.4f" % float(sc)) if sc else None}
            put(frame([(clouds[s][i], txt, r["correct_main"] == "1", False)], "%s (%d candidates); green frame = within the criterion" % (name, len(st[s]))), 0.4, scene)
    pan = []
    for i, r in enumerate(st["5_prune4"]):
        pan.append((clouds["5_prune4"][i], "candidate %d   score %.4f   e_Omega %.2f m" % (i + 1, float(r["score_record"]), float(r["eO_m"])), r["correct_main"] == "1", r.get("selected") == "1"))
        disp["5_prune4|%d" % i] = {"eO": "%.2f" % float(r["eO_m"]), "score": "%.4f" % float(r["score_record"])}
    put(frame(pan, "Pruning (4 candidates) and their scores"), 6, 5)
    r = st["6_final"][0]; disp["6_final|0"] = {"eO": "%.2f" % float(r["eO_m"]), "eR": "%.2f" % float(r["eR_deg"])}
    for i in range(6 * FPS):
        img = frame([(clouds["6_final"][0], "e_R %.2f deg   e_Omega %.2f m" % (float(r["eR_deg"]), float(r["eO_m"])), r["correct_main"] == "1", False)], "Selection (final)",
                    az=-60 + 360.0 * i / (6 * FPS))
        put(img, 1 / FPS, 6)
    ff.stdin.close(); ff.wait()
    for scene, img in shown.items():
        plt.imsave("%s/demo_%d_scene%d.png" % (OUTD, n, scene), img)
    # 確かめ：間引く前のフォルダで 6_final の T を 2_initial にかけた点と slam_final.ply
    Ti = Tof(rows(raw + "/6_final")[0]); a = apply(Ti, read_ply(raw + "/2_initial/slam_initial.ply")); b = read_ply(raw + "/6_final/slam_final.ply")
    chk = float(np.abs(a - b).max()) if a.shape == b.shape else "shape %s vs %s" % (a.shape, b.shape)
    csv_chk = all(abs(float(v["eO"]) - round(float(rr["eO_m"]), 2)) < 1e-9 for s in st for i, rr in enumerate(st[s]) for k_, v in disp.items() if k_ == "%s|%d" % (s, i))
    res = {"demo": n, "title": title, "method": "matplotlib 3D scatter (Agg)", "frames": nfr, "seconds": nfr / FPS, "mp4_bytes": os.path.getsize(out),
           "final_points_max_diff_vs_slam_final": chk, "displayed_values_match_csv": bool(csv_chk), "elapsed_s": time.time() - t0, "displayed": disp}
    p = OUTD + "/r70_info.json"; allr = json.load(open(p)) if os.path.exists(p) else {}; allr[str(n)] = res; json.dump(allr, open(p, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "displayed"}, ensure_ascii=False))


if __name__ == "__main__":
    for n in map(int, sys.argv[1].split(",")):
        main(n)
