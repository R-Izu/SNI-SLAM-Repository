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
使い方：python r72.py lines ／ match ／ prep4 ／ checks4 ／ inputs4 ／ run4（§4 の docstring）
出力：`~/rizu/r72_data/lines/<部屋>.npz`・`lines.json`・`match.json`、図 `Registration/output/diag/r72/`
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r60", "Registration/scripts/r67", "Registration/scripts/r68"):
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


# ---------------- §4 遠い壁の対照実験 ----------------
"""§4（回す前に固定した実装）
- 参照・Ω_R・摂動・方式・記録は R68 と同じ（`r68.job` をそのまま、置き場所だけ `~/rizu/r72_data/`）。R1・R2 の参照・Ω_R・P・区画は R68 のものを写す。
  R3 の参照・Ω_R は R68 と同じ規則（R67b の参照を R3 の箱で切る、Ω_R は R3 の箱の点群の壁・床・天井から 20,000 点）、区画は `r68_score.cells` と同じ規則
- 点群：R67 の 2 cm の点群、G_C で置いた座標で切り、入力には元の座標の点。クラスは `r67_trial.MAP`
- N の 4 つの壁（§3-1 の N の線から）：S が N の y の大きい側にあれば共有の壁は法線 −y、遠い壁は +y。逆なら逆。横の壁は法線 +x（西）と −x（東）。
  それぞれ、その向きの面（角 a・位置 u）のうち線の点が最も多い面。面の位置（y または x）をその壁の位置とする
- N の点：N の箱（0.35 m 広げた）の点で、S の箱（0.35 m 広げた）に入らないもの。奥行き：共有の壁の位置 y_s から遠い壁の位置 y_f まで。前半 ＝ y_s からの距離が |y_f − y_s| / 2 未満
- B0：N の点のうち［壁のラベルで |y − y_s| ≤ 0.30］∪［壁のラベルで前半かつ横の壁の位置から 0.30 m 以内］∪［床・天井のラベルで前半］から 30,000 点
- A：N の点のうち壁のラベルで |y − y_f| ≤ 0.30、かつ横の壁の位置から 0.30 m より離れたもの
- B：N の点のうち壁のラベルで横の壁の位置から 0.30 m 以内、後半、かつ |y − y_f| > 1.0
- 異：C ∪ L の箱の点で壁のラベル、S の箱に入らないものから 50,000 点。乱数はどれも `default_rng(0)`（選んだ点の番号を並べてから）
- S のみと S＋異 は S と q だけで決まるので、組 2・3（S = R2）は同じ入力を 1 回だけ回して両方に使う
- 確かめ（§4-5）：A の点の遠い壁の線（N の §3-1 の線のうち遠い壁の面の線の点）からの水平の距離、B の点の同じ距離、
  N の壁の区画（R66 の規則、δ 0.3 m）のうち S＋B0＋A・S＋B0＋B で覆われ S＋B0 で覆われないものの数（差 ＝ |n_A − n_B| / max(n_A, n_B)）、C_wall(S)
- N の壁の区画の 4 つの壁への割り当て：区画の向き（±x は x の壁、±y は y の壁）が合い、壁の位置から 0.5 m 以内で最も近い壁。どれにも入らなければ「その他」
使い方：python r72.py prep4 ／ prep4b（§10） ／ checks4 [R3 の q] ／ inputs4 [R3 の q] ／ run4 <r3q|pairs> ／ score4 ／ diag4（§4-5 が外れたときの内訳） ／ tables3
"""
PAIRS4 = {1: ("R3", "R2"), 2: ("R2", "R3"), 3: ("R2", "R1"), 4: ("R1", "R2")}; QS4 = {"R2": "0p75", "R1": "0p9"}; R3Q = ["0p75", "0p9", "1p0"]


def cloud2cm():
    from r67_align import read_ply
    import r67_trial as TR
    from regbim.labels import NAME_TO_ID
    P, L = read_ply(); G = X.GC(); Y = P @ G[:3, :3].T + G[:3, 3]
    lab = np.array([NAME_TO_ID[TR.MAP[x]] if x in TR.MAP else NAME_TO_ID["background"] for x in range(64)])[L]
    return P, L, Y, lab


def n_walls(S, N):
    z = np.load("%s/lines/%s.npz" % (OUT, N)); w, ang, face = z["wall"], z["wall_ang"], z["wall_face"]
    up = X.ROOMS[S][2] > X.ROOMS[N][2]

    def pk(a):
        m = ang == a
        if not m.any():
            return None
        f, n = np.unique(face[m], return_counts=True); fb = f[np.argmax(n)]; sel = m & (face == fb)
        return {"angle": int(a), "pos": float(np.median(w[sel, 1] if a in (90, 270) else w[sel, 0])), "n_line": int(sel.sum()), "len_m": float(sel.sum() * STEP), "line": w[sel]}
    return {"shared": pk(270 if up else 90), "far": pk(90 if up else 270), "west": pk(0), "east": pk(180)}


def save_input(name, P, lab, idx):
    import open3d as o3d
    from regbim.labels import LABEL_COLORS
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[idx])); pc.colors = o3d.utility.Vector3dVector(LABEL_COLORS[lab[idx]] / 255.0)
    o3d.io.write_point_cloud("%s/inputs/%s.ply" % (OUT, name), pc)


def pick(idx, n):
    idx = np.sort(np.asarray(idx)); return idx if len(idx) <= n else np.sort(np.random.default_rng(0).choice(idx, n, replace=False))


def prep4():
    import shutil
    from regbim import io_utils
    from regbim.labels import NAME_TO_ID, CLASS_NAMES
    import r67_trial as TR
    for d in ("inputs", "refs", "results"):
        os.makedirs("%s/%s" % (OUT, d), exist_ok=True)
    R68D = X.OUT
    for S in ("R1", "R2"):
        for f in ("refs/%s.npz" % S, "refs/omega_%s.npy" % S, "cells_%s.json" % S):
            shutil.copy("%s/%s" % (R68D, f), "%s/%s" % (OUT, f))
    shutil.copy(R68D + "/P.npy", OUT + "/P.npy")
    P, L, Y, lab = cloud2cm(); W = NAME_TO_ID["wall"]; info = {"refs": {}, "walls": {}}
    c = TR.cfg(); c["reference"] = dict(c["reference"], inner_only=False); dst = io_utils.load_reference_cloud(c)
    idx = np.where(X.inbox(dst.points, X.box("R3")))[0]
    if len(idx) > 200000:
        idx = np.sort(np.random.default_rng(0).choice(idx, 200000, replace=False))
    np.savez_compressed(OUT + "/refs/R3.npz", points=dst.points[idx], labels=dst.labels[idx], normals=dst.normals[idx])
    om_i = np.where(X.inbox(Y, X.box("R3")) & np.isin(L, [1, 2, 3]))[0]; om_i = np.sort(np.random.default_rng(0).choice(om_i, 20000, replace=False)); np.save(OUT + "/refs/omega_R3.npy", P[om_i])
    info["refs"]["R3"] = {"n_ref": int(len(idx)), "ref_by_class": {n: int((dst.labels[idx] == i).sum()) for i, n in enumerate(CLASS_NAMES)},
                          "omega_by_class": {n: int((lab[om_i] == i).sum()) for i, n in enumerate(CLASS_NAMES)}}
    import r68_score as S68
    S68.OUT = OUT; S68.DIAG = DIAG; X.OUT = OUT; refs0 = X.REFS; X.REFS = ["R3"]; S68.cells(); X.REFS = refs0
    sets = {}
    for S, q in list(QS4.items()) + [("R3", q) for q in R3Q]:
        sets["%s_q%s_Sonly" % (S, q)] = pick(np.where(X.inbox(Y, X.box(S, float(q.replace("p", ".")))))[0], 150000)
    for S in ("R1", "R2", "R3"):
        sbox = X.inbox(Y, X.box(S)); sets["%s_dif" % S] = pick(np.where((X.inbox(Y, X.box("C")) | X.inbox(Y, X.box("L"))) & ~sbox & (lab == W))[0], 50000)
    for pr, (S, N) in PAIRS4.items():
        wl = n_walls(S, N); info["walls"][pr] = {k: {kk: vv for kk, vv in v.items() if kk != "line"} for k, v in wl.items()}
        ys, yf, xw, xe = wl["shared"]["pos"], wl["far"]["pos"], wl["west"]["pos"], wl["east"]["pos"]
        npt = X.inbox(Y, X.box(N)) & ~X.inbox(Y, X.box(S)); dep = abs(yf - ys); front = np.abs(Y[:, 1] - ys) < dep / 2
        side = (np.abs(Y[:, 0] - xw) <= 0.30) | (np.abs(Y[:, 0] - xe) <= 0.30); wall = lab == W; fc = np.isin(lab, [NAME_TO_ID["floor"], NAME_TO_ID["ceiling"]])
        b0 = npt & ((wall & (np.abs(Y[:, 1] - ys) <= 0.30)) | (wall & front & side) | (fc & front))
        A = npt & wall & (np.abs(Y[:, 1] - yf) <= 0.30) & ~side
        B = npt & wall & side & ~front & (np.abs(Y[:, 1] - yf) > 1.0)
        nab = min(20000, int(A.sum()), int(B.sum()))
        sets["p%d_B0" % pr] = pick(np.where(b0)[0], 30000); sets["p%d_A" % pr] = pick(np.where(A)[0], nab); sets["p%d_B" % pr] = pick(np.where(B)[0], nab)
        info["walls"][pr].update({"depth_m": dep, "n_B0_pool": int(b0.sum()), "n_A_pool": int(A.sum()), "n_B_pool": int(B.sum()), "n_AB": nab,
                                  "B0_pool_parts": {"shared_wall": int((npt & wall & (np.abs(Y[:, 1] - ys) <= 0.30)).sum()), "side_front_wall": int((npt & wall & front & side).sum()),
                                                    "floor_ceiling_front": int((npt & fc & front).sum())}})
    np.savez_compressed(OUT + "/sets.npz", **sets)
    json.dump(info, open(OUT + "/prep4.json", "w"), indent=1, default=float)
    print(json.dumps(info, indent=1, default=float)); print({k: len(v) for k, v in sets.items()})


def inputs_of(pr, q=None):
    S, N = PAIRS4[pr]; q = q or QS4[S]; s = "%s_q%s_Sonly" % (S, q)
    return {"Sonly": [s], "B0": [s, "p%d_B0" % pr], "B0A": [s, "p%d_B0" % pr, "p%d_A%s" % (pr, SUF)], "B0B": [s, "p%d_B0" % pr, "p%d_B%s" % (pr, SUF)], "dif": [s, "%s_dif" % S]}


def run_name(pr, inp, q=None):
    """結果の名前（参照 S、入力の名前）。S のみ・異は組によらず S と q で決まる"""
    S, N = PAIRS4[pr]; q = q or QS4[S]
    return S, ("q%s_Sonly" % q if inp == "Sonly" else ("q%s_dif" % q if inp == "dif" else "q%s_p%d_%s%s" % (q, pr, inp, SUF if inp in ("B0A", "B0B") else "")))


def checks4(r3q=None):
    """§4-5 の確かめと、入力ごとの被覆・クラス・距離・図。r3q を与えれば組 1 はその q だけ、与えなければ組 1 は R3 の q の候補すべて"""
    from regbim.labels import CLASS_NAMES
    P, L, Y, lab = cloud2cm(); sets = dict(np.load(OUT + "/sets.npz")); res = {}

    def cells_of(R):
        return [c for c in json.load(open("%s/cells_%s.json" % (OUT, R)))["cells"] if c["cls"] == "wall"]
    for pr, (S, N) in PAIRS4.items():
        wl = n_walls(S, N); cS = cells_of(S); cN = cells_of(N); rS = np.array([c["rep"] for c in cS]); rN = np.array([c["rep"] for c in cN])
        pos = {k: wl[k]["pos"] for k in ("shared", "far", "west", "east")}; asg = []
        for c in cN:
            cand = [(abs(c["rep"][1] - pos[k]), k) for k in ("shared", "far")] if c["ori"] in ("+y", "-y") else [(abs(c["rep"][0] - pos[k]), k) for k in ("west", "east")]
            d, k = min(cand); asg.append(k if d <= 0.5 else "other")
        asg = np.array(asg); tf = cKDTree(wl["far"]["line"])
        dA = tf.query(Y[sets["p%d_A%s" % (pr, SUF)], :2], k=1)[0]; dB = tf.query(Y[sets["p%d_B%s" % (pr, SUF)], :2], k=1)[0]
        for q in ([r3q] if (S == "R3" and r3q) else (R3Q if S == "R3" else [QS4[S]])):
            cov = {}
            for nm, parts in inputs_of(pr, q).items():
                idx = np.concatenate([sets[p] for p in parts]); t = cKDTree(Y[idx]); oS = t.query(rS, k=1)[0] <= 0.30; oN = t.query(rN, k=1)[0] <= 0.30
                cov[nm] = {"n_points": int(len(idx)), "C_wall_S": float(oS.mean()), "C_wall_N": float(oN.mean()),
                           "C_wall_N_by_wall": {k: (float(oN[asg == k].mean()) if (asg == k).any() else None) for k in ("shared", "far", "west", "east", "other")}, "_oN": oN}
            newA = int((cov["B0A"]["_oN"] & ~cov["B0"]["_oN"]).sum()); newB = int((cov["B0B"]["_oN"] & ~cov["B0"]["_oN"]).sum())
            chk = {"A_far": bool((dA <= 0.30).mean() >= 0.90), "B_not_far": int((dB <= 1.0).sum()) == 0, "area": bool(abs(newA - newB) <= 0.20 * max(newA, newB, 1)),
                   "S_same": cov["B0A"]["C_wall_S"] == cov["B0B"]["C_wall_S"]}
            cS0 = np.array([(X.ROOMS[S][0] + X.ROOMS[S][1]) / 2, (X.ROOMS[S][2] + X.ROOMS[S][3]) / 2])
            qd = lambda d: {"median": float(np.median(d)), "q25": float(np.percentile(d, 25)), "q75": float(np.percentile(d, 75))}
            parts = ("p%d_B0" % pr, "p%d_A%s" % (pr, SUF), "p%d_B%s" % (pr, SUF), "%s_dif" % S)
            res["%d|%s" % (pr, q)] = {"pair": pr, "S": S, "N": N, "q": q, "A_within_0.30_of_far_line": float((dA <= 0.30).mean()), "B_within_1.0_of_far_line": int((dB <= 1.0).sum()),
                                      "B_min_dist_far_line": float(dB.min()) if len(dB) else None, "new_cells_A": newA, "new_cells_B": newB,
                                      "new_cells_diff_frac": float(abs(newA - newB) / max(newA, newB, 1)), "C_wall_S_B0A": cov["B0A"]["C_wall_S"], "C_wall_S_B0B": cov["B0B"]["C_wall_S"],
                                      "check": chk, "n_N_wall_cells_by_wall": {k: int((asg == k).sum()) for k in ("shared", "far", "west", "east", "other")},
                                      "coverage": {k: {kk: vv for kk, vv in v.items() if kk != "_oN"} for k, v in cov.items()},
                                      "added_dist_from_S_center": {p: qd(np.linalg.norm(Y[sets[p], :2] - cS0, axis=1)) for p in parts},
                                      "added_by_class": {p: {n: int((lab[sets[p]] == i).sum()) for i, n in enumerate(CLASS_NAMES)} for p in parts}}
            r = res["%d|%s" % (pr, q)]
            print(pr, q, chk, {k: r[k] for k in ("A_within_0.30_of_far_line", "B_within_1.0_of_far_line", "new_cells_A", "new_cells_B", "new_cells_diff_frac", "C_wall_S_B0A", "C_wall_S_B0B")}, flush=True)
    json.dump(res, open(OUT + "/checks4%s%s.json" % ("b" if SUF else "", "" if r3q is None else "_" + r3q), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 4, figsize=(20, 13)); rg = np.random.default_rng(0)
    for col_, (pr, (S, N)) in enumerate(PAIRS4.items()):
        q = r3q if (S == "R3" and r3q) else (R3Q[0] if S == "R3" else QS4[S]); wl = n_walls(S, N)
        for row_, ad in enumerate(("A", "B")):
            ax = axs[row_, col_]
            for p, cc_, lb in (("%s_q%s_Sonly" % (S, q), "#999999", "S_q"), ("p%d_B0" % pr, "#0072B2", "B0"), ("p%d_%s%s" % (pr, ad, SUF), "#D55E00", ad + ("'" if SUF else ""))):
                i = sets[p]; i = rg.choice(i, min(len(i), 20000), replace=False); ax.scatter(Y[i, 0], Y[i, 1], s=0.3, c=cc_, label="%s (%d)" % (lb, len(sets[p])))
            for k, cc_ in (("shared", "k"), ("far", "m"), ("west", "g"), ("east", "g")):
                ln = wl[k]["line"]; ax.scatter(ln[:, 0], ln[:, 1], s=2, c=cc_, zorder=3)
            for n in X.ROOMS:
                x0, x1, y0, y1 = X.ROOMS[n]; ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "-", c="0.6", lw=0.6)
            ax.set_xlim(-1, 9.5); ax.set_ylim(-5, 21); ax.set_aspect("equal"); ax.legend(markerscale=15, fontsize=7, loc="upper left")
            ax.set_title("pair %d: S=%s (q %s), N=%s, S+B0+%s\nlines: shared (black), far (magenta), side (green)" % (pr, S, q.replace("p", "."), N, ad), fontsize=9)
    fig.tight_layout(); fig.savefig("%s/inputs4%s%s.png" % (DIAG, "b" if SUF else "", "" if r3q is None else "_" + r3q), dpi=100); plt.close(fig)
    return res


def write_inputs(r3q=None):
    P, L, Y, lab = cloud2cm(); sets = dict(np.load(OUT + "/sets.npz")); done = set()
    for pr, (S, N) in PAIRS4.items():
        qs = ([r3q] if r3q else []) if S == "R3" else [QS4[S]]
        for q in qs:
            for inp, parts in inputs_of(pr, q).items():
                S_, nm = run_name(pr, inp, q)
                if (S_, nm) in done:
                    continue
                save_input("%s_%s" % (S_, nm), P, lab, np.concatenate([sets[p] for p in parts])); done.add((S_, nm))
    if r3q is None:
        for q in R3Q:
            save_input("R3_q%s_Sonly" % q, P, lab, sets["R3_q%s_Sonly" % q]); done.add(("R3", "q%s_Sonly" % q))
    print("written", sorted(done))


def run4(which, npar=10):
    from failure_decomposition import provenance
    X.OUT = OUT
    if which == "r3q":
        sets = [("R3", "q%s_Sonly" % q) for q in R3Q]
    else:
        r3q = json.load(open(OUT + "/r3q.json"))["q"]; sets = []
        for pr in PAIRS4:
            if PAIRS4[pr][0] == "R3" and r3q is None:
                continue
            for inp in ("Sonly", "B0", "B0A", "B0B", "dif"):
                sn = run_name(pr, inp, r3q if PAIRS4[pr][0] == "R3" else None)
                if sn not in sets:
                    sets.append(sn)
    have, todo = {}, []
    for S, n in sets:
        p = "%s/results/%s_%s.json" % (OUT, S, n); have[(S, n)] = json.load(open(p)) if os.path.exists(p) else {"provenance": provenance(), "rows": {}}
        todo += [(S, n, k) for k in range(10) if str(k) not in have[(S, n)]["rows"]]
    print("todo", len(todo), flush=True); t0 = time.time()
    with Pool(npar) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(X.job, todo, chunksize=1)):
            S, n, k = a; have[(S, n)]["rows"][str(k)] = r; json.dump(have[(S, n)], open("%s/results/%s_%s.json" % (OUT, S, n), "w"))
            print("done", i + 1, len(todo), a, "%.0fs" % r["time_s"], "eO %.3f eR %.1f" % (r["run_eO"], r["run_eR"]), "elapsed %.0fs" % (time.time() - t0), flush=True)
    if which == "r3q":
        res = {}
        for q in R3Q:
            rows = json.load(open("%s/results/R3_q%s_Sonly.json" % (OUT, q)))["rows"].values(); res[q] = sum(bool(r["run_v"] and r["run_eR"] < 45 and r["run_eO"] < 1.0) for r in rows)
        qq = next((q for q in R3Q if res[q] >= 9), None); json.dump({"success": res, "q": qq}, open(OUT + "/r3q.json", "w"), indent=1); print("R3 q", res, "->", qq, "S3" if qq is None else "")


def score4():
    """§5・§6：試行ごとの値（R69 の trials.json と同じ欄に組・入力・置かれた場所）と表。置かれた場所は R69 §1-1 の規則（Ω_R に T · P をかけた点の重心の xy、R68 §2-1 の範囲）"""
    from collections import Counter
    from regbim import metrics
    from r60_rescore import stages_row, ev
    G = X.GC(); r3 = json.load(open(OUT + "/r3q.json")); rows = []

    def okv(e):
        return bool(e["v"] and e["eR"] < 45 and e["EO"] < 1.0)

    def room_of(xy):
        for n, (x0, x1, y0, y1) in X.ROOMS.items():
            if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1:
                return n
        return "other"
    runs = {}
    for pr, (S, N) in PAIRS4.items():
        q = r3["q"] if S == "R3" else QS4[S]
        if q is None:
            continue
        for inp in ("Sonly", "B0", "B0A", "B0B", "dif"):
            runs.setdefault(run_name(pr, inp, q), []).append((pr, inp))
    for q in R3Q:
        runs.setdefault(("R3", "q%s_Sonly" % q), []).append((0, "r3q"))
    cache = {}
    for (S, n), uses in runs.items():
        p = "%s/results/%s_%s.json" % (OUT, S, n)
        if not os.path.exists(p):
            continue
        rec = json.load(open(p))["rows"]; om = np.load("%s/refs/omega_%s.npy" % (OUT, S))
        for k in sorted(rec, key=int):
            r = rec[k]; d = r["diag"]; P = np.asarray(r["P"])
            row = {"ref": S, "input": n, "k": int(k), "time_s": r["time_s"]}
            row.update(stages_row({"gen": d["gen"], "short": d["short"], "pre": d["selected_pre_icp"], "after": d["after_icp"]}, r["T_est"], P, G, om, None))
            okc = [okv(ev(np.asarray(T), P, G, om, None)) for T in d["after_icp"]]
            fl = [any(okv(ev(np.asarray(T), P, G, om, None)) for T in d[s]) for s in ("gen", "short")] + [any(okc), okv(row["final"])]
            row["gsaf"] = fl; row["after_has_ok"] = fl[2]; row["chk"] = abs(row["final"]["EO"] - r["run_eO"]) if row["final"]["v"] else None
            row["class"] = "success" if fl[3] else (["make", "short", "narrow"][fl.index(False)] if False in fl[:3] else "select")
            sc = np.asarray(d["scores"]); o = list(np.argsort(-sc)); row["drho"] = float(sc[o[0]] - sc[o[1]])
            okm = [sc[i] for i in range(4) if okc[i]]; ngm = [sc[i] for i in range(4) if not okc[i]]
            row["ok_minus_notok"] = float(max(okm) - max(ngm)) if okm and ngm else None; row["ok_ranks"] = [o.index(i) + 1 for i in range(4) if okc[i]]
            place = lambda T: room_of(metrics.apply_sim3(np.asarray(T) @ P, om).mean(0)[:2])
            row["placed_final"] = place(r["T_est"]); row["placed_after"] = [place(T) for T in d["after_icp"]]
            row["uses"] = [{"pair": a, "input": b} for a, b in uses]
            rows.append(row)
    json.dump({"rows": rows, "r3q": r3}, open(OUT + "/trials.json", "w"), indent=1, default=float)
    print("trials", len(rows), "chk max", max(r["chk"] or 0 for r in rows))

    def q3(v, f="%.2f"):
        v = [x for x in v if x is not None and np.isfinite(x)]
        return "—" if not v else (f + "〔" + f + ", " + f + "〕") % (np.median(v), np.percentile(v, 25), np.percentile(v, 75))
    byuse = {}
    for r in rows:
        for u in r["uses"]:
            byuse.setdefault((u["pair"], u["input"]), []).append(r)
    md = ["#### R3 の q（S のみ、150,000 点）", "", "| q | 成功 |", "|---|---|"] + ["| %s | %d / 10 |" % (q.replace("p", "."), r3["success"][q]) for q in R3Q] + ["", "選んだ q：%s" % r3["q"], ""]
    IJ = {"Sonly": "S のみ", "B0": "S＋B0", "B0A": "S＋B0＋A′", "B0B": "S＋B0＋B", "dif": "S＋異"}
    md += ["#### 組 × 入力", "", "| 組 | S | N | 入力 | 入力の名前 | 成功 | 分類（成功/作成/短い ICP/絞り込み/選択） | 最後の 4 候補に基準内 | 作成直後の 16 候補に基準内 | b gen | b after | l | Δρ | 最終の置かれた部屋 | 最後の 4 候補の置かれた部屋 |",
           "|---" * 15 + "|"]
    for pr, (S, N) in PAIRS4.items():
        for inp in ("Sonly", "B0", "B0A", "B0B", "dif"):
            x = sorted(byuse.get((pr, inp), []), key=lambda r: r["k"])
            if not x:
                continue
            c = Counter(r["class"] for r in x); pf = Counter(r["placed_final"] for r in x); pa = Counter(p for r in x for p in r["placed_after"])
            md.append("| %d | %s | %s | %s | %s | %d / %d | %s | %d | %d | %s | %s | %s | %s | %s | %s |" % (
                pr, S, N, IJ[inp], x[0]["input"], c.get("success", 0), len(x), " / ".join(str(c.get(k, 0)) for k in ("success", "make", "short", "narrow", "select")),
                sum(r["after_has_ok"] for r in x), sum(r["gsaf"][0] for r in x), q3([r["b_gen"]["EO"] for r in x]), q3([r["b_after"]["EO"] for r in x]),
                q3([r["l"]["O"] for r in x]), q3([r["drho"] for r in x], "%.4f"), "・".join("%s %d" % kv for kv in sorted(pf.items())), "・".join("%s %d" % kv for kv in sorted(pa.items()))))
    md += ["", "#### n_A・n_B（同じ k の S＋B0＋A と S＋B0＋B を対にし、最後の 4 候補に基準内があるかで数える）", "",
           "| 行 | 組 | S | N | n_A（A で失い B で残った k） | n_B（B で失い A で残った k） | 両方あり | 両方なし | 表の言葉（§5） |", "|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for grp, prs in (("確認", (1, 2)), ("仕組みの確認", (3, 4))):
        for pr in prs:
            S, N = PAIRS4[pr]; A = {r["k"]: r["after_has_ok"] for r in byuse.get((pr, "B0A"), [])}; B = {r["k"]: r["after_has_ok"] for r in byuse.get((pr, "B0B"), [])}
            if len(A) < 10 or len(B) < 10:
                md.append("| %s | %d | %s | %s | — | — | — | — | 回していない |" % (grp, pr, S, N)); continue
            nA = sum((not A[k]) and B[k] for k in range(10)); nB = sum((not B[k]) and A[k] for k in range(10))
            word = "予測の向き" if nA > nB else ("向きなし" if nA == nB else "逆の向き"); res[pr] = {"n_A": nA, "n_B": nB, "word": word}
            md.append("| %s | %d | %s | %s | %d | %d | %d | %d | %s |" % (grp, pr, S, N, nA, nB, sum(A[k] and B[k] for k in range(10)), sum((not A[k]) and (not B[k]) for k in range(10)), word))
    md += ["", "#### 試行ごと（最後の 4 候補に基準内があるか：A / B、最終の成功：A / B）", "", "| 組 | k | 4 候補 A | 4 候補 B | 最終 A | 最終 B | 置かれた部屋 A | 置かれた部屋 B |", "|---|---|---|---|---|---|---|---|"]
    for pr in PAIRS4:
        A = {r["k"]: r for r in byuse.get((pr, "B0A"), [])}; B = {r["k"]: r for r in byuse.get((pr, "B0B"), [])}
        for k in range(10):
            if k in A and k in B:
                md.append("| %d | %d | %s | %s | %s | %s | %s | %s |" % (pr, k, "T" if A[k]["after_has_ok"] else "F", "T" if B[k]["after_has_ok"] else "F", "T" if A[k]["gsaf"][3] else "F",
                                                                     "T" if B[k]["gsaf"][3] else "F", A[k]["placed_final"], B[k]["placed_final"]))
    json.dump(res, open(OUT + "/nAnB.json", "w"), indent=1)
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables4.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


def tables3():
    """§3 の表：線の長さ、一致度（距離 0.30 m が本文、0.10・0.20 m が付録）"""
    li = json.load(open(OUT + "/lines.json")); mt = json.load(open(OUT + "/match.json"))
    md = ["#### 部屋ごとの内側の壁の線", "", "| 部屋 | 中心 (x, y) | 床の z | 壁の面の点 | 面の数 | 壁の線 [m] | 法線 +x | +y | −x | −y | 開口の線 [m] |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ROOMS_C + ROOMS_M:
        v = li[r]; d = v["wall_len_by_dir_m"]
        md.append("| %s | (%.2f, %.2f) | %.3f | %d | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |" % (r, *v["center"], v["floor_z"], v["n_wall_surface_points"], v["n_faces"], v["wall_len_m"],
                                                                                         d["+x"], d["+y"], d["-x"], d["-y"], v["opening_len_m"]))
    for dist in ("0.30", "0.20", "0.10"):
        md += ["", "#### 一致度（距離 %s m%s）" % (dist, "、本文" if dist == "0.30" else "、付録"), "",
               "| X → Y | 窓 | 一致度 | θ [°] | t_x [m] | t_y [m] | a | b | X の開口のうち Y の開口から 0.30 m 以内 [m] | Y の開口のうち X の開口から 0.30 m 以内 [m] |", "|---|---|---|---|---|---|---|---|---|---|"]
        for m in mt:
            for w, e in m["by_dist"][dist].items():
                md.append("| %s → %s | %s | %.3f | %d | %.2f | %.2f | %.3f | %.3f | %.2f | %.2f |" % (m["X"], m["Y"], "最大" if w == "max" else w + "° ±15°", e["F"], e["theta"], e["tx"], e["ty"],
                                                                                      e["a"], e["b"], e["opening_X_near_Y_m"], e["opening_Y_near_X_m"]))
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables3.md", "w").write("\n".join(md) + "\n"); print("\n".join(md[:40]))


def diag4():
    """§4-5 が外れたときの内訳（位置合わせは回さない）：A・B が新しく覆った N の壁の区画を 4 つの壁ごとに、A・B の点の壁ごとの数、A・B の元の点（間引く前）の数"""
    P, L, Y, lab = cloud2cm(); sets = dict(np.load(OUT + "/sets.npz")); out = {}
    for pr, (S, N) in PAIRS4.items():
        wl = n_walls(S, N); cN = [c for c in json.load(open("%s/cells_%s.json" % (OUT, N)))["cells"] if c["cls"] == "wall"]; rN = np.array([c["rep"] for c in cN])
        pos = {k: wl[k]["pos"] for k in ("shared", "far", "west", "east")}; asg = []
        for c in cN:
            cand = [(abs(c["rep"][1] - pos[k]), k) for k in ("shared", "far")] if c["ori"] in ("+y", "-y") else [(abs(c["rep"][0] - pos[k]), k) for k in ("west", "east")]
            d, k = min(cand); asg.append(k if d <= 0.5 else "other")
        asg = np.array(asg); q = QS4.get(S, R3Q[0]); base = np.concatenate([sets["%s_q%s_Sonly" % (S, q)], sets["p%d_B0" % pr]])
        o0 = cKDTree(Y[base]).query(rN, k=1)[0] <= 0.30; e = {"q_used": q}
        for ad in ("A", "B"):
            idx = np.concatenate([base, sets["p%d_%s%s" % (pr, ad, SUF)]]); o = cKDTree(Y[idx]).query(rN, k=1)[0] <= 0.30; new = o & ~o0
            pts = Y[sets["p%d_%s%s" % (pr, ad, SUF)]]
            e[ad] = {"new_cells_by_wall": {k: int((new & (asg == k)).sum()) for k in ("shared", "far", "west", "east", "other")},
                     "points_near_west_0.30": int((np.abs(pts[:, 0] - pos["west"]) <= 0.30).sum()), "points_near_east_0.30": int((np.abs(pts[:, 0] - pos["east"]) <= 0.30).sum()),
                     "y_range": [float(pts[:, 1].min()), float(pts[:, 1].max())] if len(pts) else None}
        e["N_wall_cells_by_wall"] = {k: int((asg == k).sum()) for k in ("shared", "far", "west", "east", "other")}
        e["walls"] = {k: {kk: vv for kk, vv in wl[k].items() if kk != "line"} for k in wl}
        out[pr] = e; print(pr, json.dumps(e), flush=True)
    json.dump(out, open(OUT + "/diag4%s.json" % ("b" if SUF else ""), "w"), indent=1)


# ---------------- §10 A′（遠い壁の中央の区間） ----------------
"""§10（2026-12-03、指示書 R72 §10-2。位置合わせの前の直し。回す前に固定した実装）
- A′：A（§4 の規則の、間引く前の点）のうち、遠い壁の線の中点（遠い壁の線の点の x の最小と最大の中央）を中心に、x が ±L/2 の中にある点
- L は 0.05 m から遠い壁の線の長さ（x の最大 − 最小、0.05 m の倍数に切り上げ）まで 0.05 m 刻みで全部試し、|n_A′ − n_B| が最小の L（同じなら短い方）
  - 各 L で M = min(A′ の点、B の点（§4 の規則の、間引く前）、20,000)。A′・B とも `default_rng(0)` で M 点（選んだ点の番号を並べてから）
  - n は、S_q＋B0 で覆われず、S_q＋B0＋（足した点）で覆われる N の壁の区画の数（R66 の区画、δ 0.3 m）。組 1 は R3 の q の候補の最初（0.75）の S_q で探す
    （§4 の確かめで、n_A・n_B は R3 の q によらず同じだった）
- 入力の名前：S＋B0＋A′ は `q<q>_p<組>_B0A2`、S＋B0＋B（M 点）は `q<q>_p<組>_B0B2`。S のみ・S＋B0・S＋異は §4 のまま
- §4-5 の確かめは A を A′ に、B を M 点の B に読み替えて当て直す（`checks4b.json`、図 `inputs4b.png`）
"""
SUF = "2"


def pools(pr, Y, lab):
    from regbim.labels import NAME_TO_ID
    S, N = PAIRS4[pr]; wl = n_walls(S, N); W = NAME_TO_ID["wall"]
    ys, yf, xw, xe = wl["shared"]["pos"], wl["far"]["pos"], wl["west"]["pos"], wl["east"]["pos"]
    npt = X.inbox(Y, X.box(N)) & ~X.inbox(Y, X.box(S)); dep = abs(yf - ys); front = np.abs(Y[:, 1] - ys) < dep / 2
    side = (np.abs(Y[:, 0] - xw) <= 0.30) | (np.abs(Y[:, 0] - xe) <= 0.30); wall = lab == W
    A = npt & wall & (np.abs(Y[:, 1] - yf) <= 0.30) & ~side
    B = npt & wall & side & ~front & (np.abs(Y[:, 1] - yf) > 1.0)
    return wl, np.where(A)[0], np.where(B)[0]


def prep4b():
    P, L, Y, lab = cloud2cm(); sets = dict(np.load(OUT + "/sets.npz")); info = {}
    for pr, (S, N) in PAIRS4.items():
        wl, Ai, Bi = pools(pr, Y, lab); fl = wl["far"]["line"]; x0, x1 = fl[:, 0].min(), fl[:, 0].max(); xm = (x0 + x1) / 2; Lf = x1 - x0
        cN = [c for c in json.load(open("%s/cells_%s.json" % (OUT, N)))["cells"] if c["cls"] == "wall"]; rN = np.array([c["rep"] for c in cN])
        q = QS4.get(S, R3Q[0]); base = np.concatenate([sets["%s_q%s_Sonly" % (S, q)], sets["p%d_B0" % pr]])
        o0 = cKDTree(Y[base]).query(rN, k=1)[0] <= 0.30; free = ~o0
        def newc(idx):
            return int((free & (cKDTree(Y[idx]).query(rN, k=1)[0] <= 0.30)).sum()) if len(idx) else 0
        scan = []; best = None
        for i in range(1, int(np.ceil(Lf / 0.05 - 1e-9)) + 1):
            Lc = round(i * 0.05, 2); Ap = Ai[np.abs(Y[Ai, 0] - xm) <= Lc / 2]; M = min(len(Ap), len(Bi), 20000)
            a, b = pick(Ap, M), pick(Bi, M); na, nb = newc(a), newc(b); scan.append({"L": Lc, "n_A2_pool": int(len(Ap)), "M": M, "n_A2": na, "n_B": nb})
            if best is None or abs(na - nb) < abs(best[0]["n_A2"] - best[0]["n_B"]):
                best = (scan[-1], a, b)
        s0, a, b = best; sets["p%d_A2" % pr] = a; sets["p%d_B2" % pr] = b
        info[pr] = {"far_line_x": [float(x0), float(x1)], "far_line_mid_x": float(xm), "far_line_len_m": float(Lf), "chosen": s0, "L_over_far_len": s0["L"] / Lf,
                    "n_A_pool": int(len(Ai)), "n_B_pool": int(len(Bi)), "scan": scan}
        print(pr, S, N, "far len %.2f" % Lf, "chosen", s0, "ratio %.3f" % (s0["L"] / Lf), flush=True)
    np.savez_compressed(OUT + "/sets.npz", **sets); json.dump(info, open(OUT + "/prep4b.json", "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    {"lines": lines, "match": match, "prep4": prep4, "checks4": lambda: checks4(a[2] if len(a) > 2 else None), "inputs4": lambda: write_inputs(a[2] if len(a) > 2 else None),
     "run4": lambda: run4(a[2], int(a[3]) if len(a) > 3 else 10),
     "score4": score4, "tables3": tables3, "diag4": diag4, "prep4b": prep4b}[a[1]]()

