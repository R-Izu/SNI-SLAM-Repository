"""R66 §3-1 (c)：フレームごとの被覆の曲線（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。位置合わせは回さない。**
被覆の計算には正解 G1 を使う（評価のためだけ）。

- 深度：`data/realdata/<scan>/depth/depth_*.png`（mm、`png_depth_scale` 1000）、姿勢 `traj.txt`（OpenCV の c2w、TSDF と同じ）、カメラは `configs/RealData/_D/<scan>.yaml` の `cam`。
  深度の上限 5.0 m（TSDF の `--max-depth` の既定と同じ）。深度 0 の画素は使わない
- **画素の間引き（回す前に固定）**：縦横 4 画素おき（1200 × 680 → 300 × 170）。全画素は 1 フレーム 816,000 点で重いため
- 逆投影：p_c = ((u − cx) z / fx, (v − cy) z / fy, z)、p_w = c2w · p_c、BIM の座標 = G1 · p_w
- 全フレーム（間隔 1）を 1 回処理し、フレームごとに「代表点から 0.3 m 以内に点がある区画」の番号（フレームの点の木を作り、区画の代表点から最近点を引く）（`r66_data/cells_<E2|E3>.json` の区画）と、参照の床の外形の外の点の数を記録する
- 床の外形：参照の床の区画の xy の格子（0.25 m、floor(xy / 0.25)）の集合。点の xy のセルが集合に無ければ外。E2 では、外の点を「E3 の床の格子にある（410 室）」と「それ以外」に分ける
- 曲線：f = 0.01〜1.00（1% ごと）について、
  先頭から：フレーム range(0, ceil(n f), 2)（R52 の TSDF と同じ選び方）、最後から：range(floor(n (1 − f)), n, 2)（R66 §3-2 の後半の TSDF と同じ選び方）。
  選んだフレームの和集合で、C_wall・向きごとの壁の被覆・床・天井の被覆（δ 0.3 m）と、外の点の累積数
- 角の欄は出さない（§4 S6：§3-1 (a) の角の一覧が平面図と合わないため）
- 環境変数 R66_CELLS=cells2（§7-2、2026-12-02）：区画と角を `cells2_<E>.json` から読み、1% ごとに観測済みの角（§3-1 (b) と同じ定義）の番号も出し、
  図に各角が初めて観測済みになった f の印を付ける。出力 `curve_<scan>_c2.json`・`curve_<scan>_c2.png`
出力：`~/rizu/r66_data/curve_<scan>.json`、図 `Registration/output/diag/r66/curve_<scan>.png`
使い方：python r66_curve.py <scan,...>（スキャンごとに 1 プロセス）
"""
import glob, json, math, os, re, sys
from multiprocessing import Pool
import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("", "Registration", "Registration/scripts", "Registration/scripts/r49"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
H = os.path.expanduser("~/rizu"); OUT = H + "/r66_data"; DIAG = "Registration/output/diag/r66"
PIX = 4; MAXD = 5.0; DELTA = 0.3; CELL = 0.25
ORI = ["+x", "-x", "+y", "-y"]


def frame_no(p):
    m = re.findall(r"\d+", os.path.basename(p)); return int(m[0]) if m else -1


def run(scan):
    import cv2
    from src import config as sni_config
    from r49_score import truth
    from regbim import metrics
    cam = sni_config.load_config("configs/RealData/_D/%s.yaml" % scan, "configs/SNI-SLAM.yaml")["cam"]
    fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
    sc = float(cam.get("png_depth_scale", 1000.0))
    rows = [ln.split() for ln in open("data/realdata/%s/traj.txt" % scan) if ln.strip()]
    c2w = np.asarray([[float(v) for v in r] for r in rows]).reshape(-1, 4, 4)
    deps = sorted(glob.glob("data/realdata/%s/depth/depth_*.png" % scan), key=frame_no)
    rgbs = sorted(glob.glob("data/realdata/%s/rgb/rgb_*.png" % scan), key=frame_no)
    n = min(len(c2w), len(deps), len(rgbs))
    G = truth("real", scan + "__E2")[0]["1"]
    CN = os.environ.get("R66_CELLS", "cells"); SFX = "_c2" if CN == "cells2" else ""
    C = {E: json.load(open("%s/%s_%s.json" % (OUT, CN, E))) for E in ("E2", "E3")}
    reps = {E: np.array([c["rep"] for c in C[E]["cells"]]) for E in C}; 
    key = lambda xy: (np.floor(xy / CELL).astype(np.int64) + 100000) @ np.array([1, 1000000], dtype=np.int64)
    fl = {E: np.unique(key(np.array([c["rep"] for c in C[E]["cells"] if c["cls"] == "floor"])[:, :2])) for E in C}
    h, w = cv2.imread(deps[0], cv2.IMREAD_UNCHANGED).shape[:2]
    vv, uu = np.mgrid[0:h:PIX, 0:w:PIX]; uu = uu.ravel().astype(np.float64); vv = vv.ravel().astype(np.float64)
    seen = {E: [] for E in C}; outside = {"E2_410": [], "E2_other": [], "E3": []}; npts = []
    for i in range(n):
        d = cv2.imread(deps[i], cv2.IMREAD_UNCHANGED).astype(np.float64)[0:h:PIX, 0:w:PIX].ravel() / sc
        m = (d > 0) & (d <= MAXD); z = d[m]
        pc = np.stack([(uu[m] - cx) * z / fx, (vv[m] - cy) * z / fy, z, np.ones_like(z)], 1)
        pw = (pc @ c2w[i].T)[:, :3]; Y = metrics.apply_sim3(G, pw); npts.append(int(len(Y)))
        tp = cKDTree(Y) if len(Y) else None
        for E in C:
            if tp is None:
                seen[E].append(np.zeros(0, np.int64)); continue
            dd = tp.query(reps[E], k=1, distance_upper_bound=DELTA)[0]
            seen[E].append(np.where(dd <= DELTA)[0])
        ky = key(Y[:, :2]) if len(Y) else np.zeros(0, np.int64)
        in2 = np.isin(ky, fl["E2"]); in3 = np.isin(ky, fl["E3"])
        outside["E2_410"].append(int((~in2 & in3).sum())); outside["E2_other"].append(int((~in2 & ~in3).sum())); outside["E3"].append(int((~in3).sum()))
        if (i + 1) % 500 == 0:
            print(scan, i + 1, n, flush=True)
    res = {"scan": scan, "n_frames": n, "pixel_stride": PIX, "max_depth": MAXD, "delta": DELTA, "depth_shape": [h, w], "curves": {}}
    for E in C:
        cells = C[E]["cells"]; cls = np.array([c["cls"] for c in cells]); ori = np.array([c.get("ori", "") for c in cells])
        sel = {"C_wall": cls == "wall", "C_floor": cls == "floor", "C_ceiling": cls == "ceiling", **{"C_wall_" + o: ori == o for o in ORI}}
        for direction in ("head", "tail"):
            cur = []
            for pct in range(1, 101):
                f = pct / 100.0
                fr = range(0, int(math.ceil(n * f)), 2) if direction == "head" else range(int(math.floor(n * (1 - f + 1e-12))), n, 2)
                obs = np.zeros(len(cells), bool)
                ids = np.concatenate([seen[E][i] for i in fr]) if len(fr) else np.zeros(0, np.int64)
                obs[np.unique(ids)] = True
                row = {"f": f, "n_frames_used": len(fr), "n_points": int(sum(npts[i] for i in fr))}
                for k, s in sel.items():
                    row[k] = float(obs[s].mean()) if s.any() else None
                if SFX:
                    wall_ids = [j for j, c in enumerate(cells) if c["cls"] == "wall"]; seenc = []
                    for cn in C[E]["corners"]:
                        if all(any(obs[wall_ids[i]] and np.hypot(*(reps[E][wall_ids[i]][:2] - np.asarray(cn["xy"]))) <= 1.0 for i in sc_) for sc_ in cn["cells"]):
                            seenc.append(cn["id"])
                    row["corners_seen"] = seenc
                if E == "E2":
                    row["outside_410"] = int(sum(outside["E2_410"][i] for i in fr)); row["outside_other"] = int(sum(outside["E2_other"][i] for i in fr))
                else:
                    row["outside"] = int(sum(outside["E3"][i] for i in fr))
                cur.append(row)
            res["curves"]["%s|%s" % (E, direction)] = cur
    json.dump(res, open("%s/curve_%s%s.json" % (OUT, scan, SFX), "w"))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for E, ls in (("E2", "-"), ("E3", "--")):
        for direction, c in (("head", "#0072B2"), ("tail", "#D55E00")):
            cur = res["curves"]["%s|%s" % (E, direction)]
            ax.plot([r["f"] for r in cur], [r["C_wall"] for r in cur], ls, c=c, label="%s %s" % (E, "from start" if direction == "head" else "from end"))
            if SFX:
                first = {}
                for r in cur:
                    for cid in r.get("corners_seen", []):
                        first.setdefault(cid, r)
                for cid, r in first.items():
                    ax.plot(r["f"], r["C_wall"], "o" if E == "E2" else "s", c=c, ms=5, mfc="none")
                    ax.annotate("%s-%d" % (E, cid), (r["f"], r["C_wall"]), fontsize=6, xytext=(2, -8 if direction == "tail" else 3), textcoords="offset points", color=c)
    ax.set_xlabel("f (fraction of frames)"); ax.set_ylabel("C_wall (delta 0.3 m)"); ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("%s: cumulative wall coverage of the reference (depth, pixel stride %d)" % (scan, PIX), fontsize=9)
    os.makedirs(DIAG, exist_ok=True); fig.tight_layout(); fig.savefig("%s/curve_%s%s.png" % (DIAG, scan, SFX), dpi=110); plt.close(fig)
    print(scan, "done", flush=True)
    return scan


if __name__ == "__main__":
    scans = sys.argv[1].split(",")
    with Pool(len(scans)) as pool:
        for s in pool.imap_unordered(run, scans):
            print("finished", s, flush=True)
