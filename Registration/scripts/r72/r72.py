"""R72：部屋の似ている度合いと、隣の部屋の遠い壁（sni-slam の環境、ブランチ `exp/r72`）。**回す前に commit する。方式・部屋の範囲・§3〜§5 の決まりは変えない。**

§3 内側の壁の線（図面だけ。回す前に固定した実装）
- IFC の点：CRASLAB は R67 §5-1 の IFC の標本化（`craslab_ifc_dense5m_n.npz`、5,000,000 点、法線つき）、M3 は `m3_ifc_411.npz` と `m3_ifc_410.npz` を合わせた点
- 部屋の範囲：CRASLAB は R68 §2-1 の長方形（R1・R2・R3）。M3 は R66 の区画の床（411 ＝ `cells_E2` の床の 0.25 m の区画、410 ＝ `cells_E3` の床の区画のうち `cells_E2` に無いもの）。
  中心は範囲の外接箱の中心（M3 は区画の正方形の外接箱）。0.35 m 広げた範囲：CRASLAB は各辺を 0.35 m、M3 は区画の和から 0.35 m 以内（0.01 m の格子の距離変換）
- 壁の面の点：壁のラベルの点のうち、広げた範囲の中にあり、法線が水平（|n_z| ≤ 0.1）で、水平の法線 n が中心の側を向く（n · (c − p) > 0）もの
- 線：法線の向きを 1° に丸めた角 a、面の位置 u = p · n_a を 0.01 m に丸めた値で面を分け、面ごとに面に沿う座標 v を 0.05 m の区間に分け、点のある区間の中央を線の点にする（線の点 1 つ ＝ 長さ 0.05 m）
- 開口：扉・窓のラベルの点（法線は問わない）のうち、広げた範囲の中にあり、平面図の切断の高さ（範囲の中の床のラベルの点の z の中央値 + 0.95〜1.45 m）にあるものから、
  水平に 0.20 m 以内にある線の点を「開口の線」とし、壁の線から除く
  （2026-12-03 直し：最初の実装は高さを問わなかった。CRASLAB の部屋の境の壁と東の壁は長さ全体に高い位置の窓（z 2.29〜2.77 m）があり、壁の線がまるごと開口になったため、
  一致度を出す前に切断の高さを入れた）
§3-2 一致度：X の線の点を、X の重心のまわりに θ 回し、重心を Y の重心に合わせ、さらに (t_x, t_y) 動かす。θ 0〜359°（1°）、t ±1.0 m（0.05 m）。
  距離は 0.01 m の格子の距離変換で引く（格子に丸める誤差は 0.01 m の格子の半対角まで）。a・b・一致度 2ab/(a+b)。同点は θ・t_x・t_y の小さい方。
  記録：最大と、0°・90°・180°・270° の ±15° の窓ごとの最大（自己一致は 90°・180°・270° だけ）。各姿勢で、X の開口の線のうち Y の開口の線から 0.30 m 以内の長さと、その逆
使い方：python r72.py lines ／ match
出力：`~/rizu/r72_data/lines/<部屋>.npz`・`lines.json`・`match.json`、図 `Registration/output/diag/r72/`
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67", "Registration/scripts/r68"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r72_data"; DIAG = "Registration/output/diag/r72"; M = 0.35; STEP = 0.05; GR = 0.01
ROOMS_C = ["R1", "R2", "R3"]; ROOMS_M = ["410", "411"]
PAIRS3 = [("R1", "R2"), ("R2", "R3"), ("R1", "R3"), ("410", "411")]; DISTS = (0.30, 0.20, 0.10)


def ifc_points(room):
    if room in ROOMS_C:
        z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz"); return z["points"].astype(np.float64), z["labels"], z["normals"].astype(np.float64)
    zs = [np.load("Registration/output/ifc/m3_ifc_%s.npz" % s) for s in ("411", "410")]
    return (np.vstack([z["points"] for z in zs]).astype(np.float64), np.concatenate([z["labels"] for z in zs]), np.vstack([z["normals"] for z in zs]).astype(np.float64))


def m3_cells():
    k = lambda E: {tuple(np.floor(np.asarray(c["rep"][:2]) / 0.25).astype(int)) for c in json.load(open(H + "/r66_data/cells_%s.json" % E))["cells"] if c["cls"] == "floor"}
    e2, e3 = k("E2"), k("E3"); return {"411": sorted(e2), "410": sorted(e3 - e2)}


def range_of(room):
    """(中心 c (x, y), 広げた範囲の中にあるかの関数, 範囲の外形の描画用)"""
    if room in ROOMS_C:
        x0, x1, y0, y1 = X.ROOMS[room]; c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        return c, (lambda xy: (xy[:, 0] >= x0 - M) & (xy[:, 0] <= x1 + M) & (xy[:, 1] >= y0 - M) & (xy[:, 1] <= y1 + M)), [(x0, x1, y0, y1)]
    cl = np.array(m3_cells()[room]); lo = cl.min(0) * 0.25; hi = (cl.max(0) + 1) * 0.25; c = (lo + hi) / 2
    org = lo - 1.0; shp = np.ceil((hi - lo + 2.0) / GR).astype(int) + 1; m = np.zeros(shp, bool)
    for i, j in cl:
        a = np.floor(((np.array([i, j]) * 0.25) - org) / GR + 1e-9).astype(int); m[a[0]:a[0] + int(round(0.25 / GR)), a[1]:a[1] + int(round(0.25 / GR))] = True
    dist = ndi.distance_transform_edt(~m) * GR

    def inside(xy):
        ij = np.floor((xy - org) / GR).astype(int); ok = (ij >= 0).all(1) & (ij[:, 0] < shp[0]) & (ij[:, 1] < shp[1]); out = np.zeros(len(xy), bool)
        out[ok] = dist[ij[ok, 0], ij[ok, 1]] <= M; return out
    return c, inside, [(i * 0.25, (i + 1) * 0.25, j * 0.25, (j + 1) * 0.25) for i, j in cl]


def lines():
    from regbim.labels import NAME_TO_ID
    os.makedirs(OUT + "/lines", exist_ok=True); os.makedirs(DIAG, exist_ok=True); info = {}
    for room in ROOMS_C + ROOMS_M:
        P, L, N = ifc_points(room); c, inside, rect = range_of(room); xy = P[:, :2]; ins = inside(xy)
        nh = N[:, :2]; nn = np.linalg.norm(nh, axis=1)
        w = ins & (L == NAME_TO_ID["wall"]) & (np.abs(N[:, 2]) <= 0.1) & (nn > 0)
        w &= (np.einsum("ij,ij->i", nh, c[None] - xy) > 0)
        idx = np.where(w)[0]; ang = np.round(np.degrees(np.arctan2(nh[idx, 1], nh[idx, 0]))).astype(int) % 360
        na = np.stack([np.cos(np.radians(ang)), np.sin(np.radians(ang))], 1); ta = np.stack([-na[:, 1], na[:, 0]], 1)
        u = np.round(np.einsum("ij,ij->i", xy[idx], na) / 0.01).astype(np.int64); v = np.floor(np.einsum("ij,ij->i", xy[idx], ta) / STEP).astype(np.int64)
        key = np.unique(np.stack([ang, u, v], 1), axis=0)
        a_ = np.radians(key[:, 0]); n_ = np.stack([np.cos(a_), np.sin(a_)], 1); t_ = np.stack([-n_[:, 1], n_[:, 0]], 1)
        pts = n_ * (key[:, 1:2] * 0.01) + t_ * ((key[:, 2:3] + 0.5) * STEP)
        zf = float(np.median(P[ins & (L == NAME_TO_ID["floor"]), 2]))
        op = ins & np.isin(L, [NAME_TO_ID["door"], NAME_TO_ID["window"]]) & (P[:, 2] >= zf + 0.95) & (P[:, 2] <= zf + 1.45)
        isop = (cKDTree(xy[op]).query(pts, k=1)[0] <= 0.20) if op.any() else np.zeros(len(pts), bool)
        face = np.unique(key[:, :2], axis=0, return_inverse=True)[1]
        np.savez_compressed("%s/lines/%s.npz" % (OUT, room), wall=pts[~isop], wall_ang=key[~isop, 0], wall_face=face[~isop], opening=pts[isop], opening_ang=key[isop, 0],
                            center=c, n_wall_points=len(idx))
        info[room] = {"center": c.tolist(), "floor_z": zf, "n_opening_points_cut": int(op.sum()), "n_wall_surface_points": int(len(idx)), "wall_len_m": float((~isop).sum() * STEP), "opening_len_m": float(isop.sum() * STEP),
                      "n_faces": int(face.max() + 1), "wall_len_by_dir_m": {d: float(((~isop) & (np.abs(((key[:, 0] - a0 + 180) % 360) - 180) <= 45)).sum() * STEP)
                                                                         for d, a0 in (("+x", 0), ("+y", 90), ("-x", 180), ("-y", 270))}}
        print(room, info[room], flush=True)
    json.dump(info, open(OUT + "/lines.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"+x": "#D55E00", "+y": "#0072B2", "-x": "#E69F00", "-y": "#56B4E9"}
    for name, rooms in (("CRASLAB", ROOMS_C), ("M3", ROOMS_M)):
        fig, axs = plt.subplots(1, len(rooms), figsize=(6 * len(rooms), 7))
        for ax, room in zip(axs, rooms):
            z = np.load("%s/lines/%s.npz" % (OUT, room)); _, _, rect = range_of(room)
            for (x0, x1, y0, y1) in rect:
                ax.fill([x0, x1, x1, x0], [y0, y0, y1, y1], color="#eeeeee", lw=0, zorder=0)   # matplotlib 3.4 は塗りを散布図の後に描くので zorder で下に
            for d, a0 in (("+x", 0), ("+y", 90), ("-x", 180), ("-y", 270)):
                s = np.abs(((z["wall_ang"] - a0 + 180) % 360) - 180) <= 45
                ax.scatter(z["wall"][s, 0], z["wall"][s, 1], s=2, c=col[d], zorder=2, label="wall, normal %s (%.1f m)" % (d, s.sum() * STEP))
            ax.scatter(z["opening"][:, 0], z["opening"][:, 1], s=4, c="k", marker="x", zorder=3, label="opening (%.1f m)" % (len(z["opening"]) * STEP))
            ax.plot(*z["center"], "k+", ms=12); ax.set_aspect("equal"); ax.legend(fontsize=7, loc="best"); ax.set_title("%s %s: inner wall lines" % (name, room), fontsize=9)
        fig.tight_layout(); fig.savefig("%s/lines_%s.png" % (DIAG, name), dpi=110); plt.close(fig)


def load_lines(room):
    z = np.load("%s/lines/%s.npz" % (OUT, room)); return z["wall"], z["opening"]


def match_one(a):
    Xn, Yn, self_ = a; Xw, Xo = load_lines(Xn); Yw, Yo = load_lines(Yn); t0 = time.time()
    cx, cy = Xw.mean(0), Yw.mean(0); X0, Xo0 = Xw - cx, Xo - cx; rX = np.linalg.norm(X0, axis=1).max()
    lo = np.minimum(Yw.min(0), cy - rX) - 1.0 - 0.5; hi = np.maximum(Yw.max(0), cy + rX) + 1.0 + 0.5; shp = np.ceil((hi - lo) / GR).astype(int) + 1
    def raster(pts):
        m = np.ones(shp, bool); ij = np.floor((pts - lo) / GR).astype(int); ok = (ij >= 0).all(1) & (ij[:, 0] < shp[0]) & (ij[:, 1] < shp[1]); m[ij[ok, 0], ij[ok, 1]] = False
        return ndi.distance_transform_edt(m) * GR
    DY = raster(Yw); K = int(round(STEP / GR)); offs = np.arange(-20, 21) * K; tvals = np.arange(-20, 21) * STEP
    def look(D, ij):   # ij (n, 2) を基準に offs の全組み合わせ → (41, 41, n)
        I = ij[:, 0][None, None, :] + offs[:, None, None]; J = ij[:, 1][None, None, :] + offs[None, :, None]; I, J = np.broadcast_arrays(I, J)
        ok = (I >= 0) & (J >= 0) & (I < shp[0]) & (J < shp[1]); out = np.full(I.shape, np.inf); out[ok] = D[I[ok], J[ok]]; return out
    iy = np.floor((Yw - lo) / GR).astype(int); best = {d: [] for d in DISTS}
    for th in range(360):
        r = np.radians(th); R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]); Xr = X0 @ R.T + cy
        ix = np.floor((Xr - lo) / GR).astype(int); da = look(DY, ix)                         # a：X の点 + t から Y への距離
        DX = raster(Xr); db = look(DX, iy)                                         # b：Y の点 − t から X への距離（offs の符号を逆に）
        db = db[::-1, ::-1]
        for d in DISTS:
            A = (da <= d).mean(2); B = (db <= d).mean(2); F = np.where(A + B > 0, 2 * A * B / np.where(A + B > 0, A + B, 1), 0.0)
            i, j = np.unravel_index(np.argmax(F), F.shape)
            best[d].append((float(F[i, j]), th, float(tvals[i]), float(tvals[j]), float(A[i, j]), float(B[i, j])))
    res = {"X": Xn, "Y": Yn, "self": self_, "n_X": int(len(Xw)), "n_Y": int(len(Yw)), "time_s": None, "by_dist": {}}
    for d in DISTS:
        rows = best[d]; ent = {}
        wins = [("max", range(360))] if not self_ else []
        wins += [(str(w), [(w + k) % 360 for k in range(-15, 16)]) for w in ((0, 90, 180, 270) if not self_ else (90, 180, 270))]
        for wn, ths in wins:
            ths = sorted(ths); F, th, tx, ty, A, B = max((rows[t] for t in ths), key=lambda x: (x[0], -x[1]))
            r = np.radians(th); R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]); Xot = Xo0 @ R.T + cy + np.array([tx, ty])
            ox = float((cKDTree(Yo).query(Xot, k=1)[0] <= 0.30).sum() * STEP) if len(Yo) and len(Xot) else 0.0
            oy = float((cKDTree(Xot).query(Yo, k=1)[0] <= 0.30).sum() * STEP) if len(Yo) and len(Xot) else 0.0
            ent[wn] = {"F": F, "theta": th, "tx": tx, "ty": ty, "a": A, "b": B, "opening_X_near_Y_m": ox, "opening_Y_near_X_m": oy}
        res["by_dist"]["%.2f" % d] = ent
    res["time_s"] = time.time() - t0; print(Xn, "->", Yn, json.dumps(res["by_dist"]["0.30"]), "%.0fs" % res["time_s"], flush=True)
    return res


def match():
    jobs = [(a, b, False) for a, b in PAIRS3] + [(b, a, False) for a, b in PAIRS3] + [(r, r, True) for r in ROOMS_C + ROOMS_M]
    with Pool(min(len(jobs), 10)) as pool:
        res = pool.map(match_one, jobs, chunksize=1)
    json.dump(res, open(OUT + "/match.json", "w"), indent=1)


if __name__ == "__main__":
    {"lines": lines, "match": match}[sys.argv[1]]()
