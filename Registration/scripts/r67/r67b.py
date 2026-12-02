"""R67 §7-2：CRASLAB の正解 G_C（ICP）、参照の読み込み（inner_only なし）、クラスの写し、1 試行（sni-slam の環境、ブランチ `exp/r67`）。**回す前に commit する。方式は変えない。**

(1) G_C（評価のためだけ。方式には渡さない）
- source：§3-2 の 2 cm の間引き（`craslab_v2cm.ply`）の壁・床・天井（CRASLAB の 3・2・1）を、Open3D の `voxel_down_sample(0.05)` で 5 cm に間引いたもの
- target：§5-1 の IFC の点（`craslab_ifc_dense5m_n.npz`、法線つき）
- 初期値：並進 (9.98, 0.34, 0)、回転なし（指示書の値。`python r67b.py` の既定）。
  2026-12-02 追記：指示書の値では ICP の対応点が 0 で止まったため、本人の判断で符号を逆にした (−9.98, −0.34, 0) でも回す（`python r67b.py neg`）。
  出力は既定が `r67b_init_plus.json`、neg が `r67b.json`。Open3D 0.13 の点から面の ICP（剛体）を、対応の距離の上限 0.5 → 0.2 → 0.05 m の 3 段で。
  各段の反復の上限 50、relative_fitness = relative_rmse = 1e-6（R55 の局所調整と同じ値。いま固定）
- 出すもの：変換（回転の角度・軸、並進）、各段の fitness・inlier_rmse、変換をかけた後の §5-2 と同じ距離の表（両方向・クラス別）、重ねた図
- 止める線：変換の後、点群（壁）→ IFC の距離の中央値が 0.10 m を越えたら、(2) 以降に進まない
(2) 参照：`r67_trial.cfg()` の reference（R49 の指定で path・cache_path・spaces・storeys を差し替えたもの）に、`inner_only: false` だけを変えたもの。
  キャッシュは §6 で作った `craslab_ifc_ref.npz`（同じ IFC・同じ指定）。`io_utils.load_reference_cloud` で読み、クラスごとの点の数
(3) クラスの写し：`r67_trial.MAP`（名前の一致だけ。0 unassigned も背景）
(4) 1 試行：source は 2 cm の間引きから 200,000 点（seed 0、`r67_trial.py` と同じ）、元の座標のまま（P は単位行列）。方式は R49 の完全（`proposed`）。
  正解は G_C。e_R（T と G_C の回転の差）、e_Ω（source の点 x で sqrt(mean |T x − G_C x|²)）、経過の時間、各段階の候補の数
出力：`~/rizu/craslab/r67b.json`、図 `Registration/output/diag/r67/overlay_GC_top.png`
"""
import copy, json, os, sys, time, traceback
import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r67_trial as TR                                          # noqa: E402
from r67_align import read_ply, q, PC, IF                       # noqa: E402

C = os.path.expanduser("~/rizu/craslab"); DIAG = "Registration/output/diag/r67"


def main():
    import open3d as o3d
    from regbim import io_utils, metrics
    from regbim.labels import LABEL_COLORS, NAME_TO_ID
    from regbim.methods import get_method
    res = {}
    P, L = read_ply(); z = np.load(C + "/craslab_ifc_dense5m_n.npz"); Q = z["points"].astype(np.float64); M = z["labels"].astype(int); N = z["normals"].astype(np.float64)
    m = np.isin(L, [1, 2, 3]); src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[m])).voxel_down_sample(0.05)
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)); tgt.normals = o3d.utility.Vector3dVector(N)
    sign = -1.0 if (len(sys.argv) > 1 and sys.argv[1] == "neg") else 1.0; OUTJ = C + ("/r67b.json" if sign < 0 else "/r67b_init_plus.json")
    T = np.eye(4); T[:3, 3] = [sign * 9.98, sign * 0.34, 0.0]; res["init"] = T.tolist(); res["n_src_icp"] = int(len(src.points)); stages = []
    reg = o3d.pipelines.registration
    for d in (0.5, 0.2, 0.05):
        r = reg.registration_icp(src, tgt, d, T, reg.TransformationEstimationPointToPlane(),
                                 reg.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=50))
        T = np.asarray(r.transformation); stages.append({"max_corr": d, "fitness": float(r.fitness), "inlier_rmse": float(r.inlier_rmse), "T": T.tolist()})
    G = T; R = G[:3, :3]; ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    w, v = np.linalg.eig(R); ax = np.real(v[:, np.argmin(np.abs(w - 1))]); ax = ax / np.linalg.norm(ax)
    res.update(stages=stages, G_C=G.tolist(), rot_deg=ang, rot_axis=ax.tolist(), translation=G[:3, 3].tolist())
    Pg = P @ R.T + G[:3, 3]
    tq = cKDTree(Q); d1 = tq.query(Pg[m], k=1)[0]
    res["pc_to_ifc"] = {"all_wall_floor_ceiling": q(d1), **{PC[c]: q(d1[L[m] == c]) for c in (1, 2, 3)}}
    lo, hi = Pg.min(0), Pg.max(0); inb = np.all((Q >= lo) & (Q <= hi), 1); d2 = cKDTree(Pg).query(Q[inb], k=1)[0]
    res["ifc_to_pc"] = {"n_inside_pc_bbox": int(inb.sum()), "all": q(d2), **{IF[c]: q(d2[M[inb] == c]) for c in IF}}
    res["stop"] = bool(res["pc_to_ifc"]["wall"]["median"] > 0.10)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0); fig, axp = plt.subplots(figsize=(10, 10))
    i = np.where(L == 3)[0]; i = rng.choice(i, min(len(i), 300000), replace=False); axp.scatter(Pg[i, 0], Pg[i, 1], s=0.2, c="#0072B2", label="point cloud wall (G_C applied)")
    i = np.where(M == 1)[0]; i = rng.choice(i, min(len(i), 200000), replace=False); axp.scatter(Q[i, 0], Q[i, 1], s=0.2, c="#D55E00", label="IFC wall")
    axp.set_aspect("equal"); axp.legend(markerscale=20, fontsize=8); axp.set_title("overlay with G_C: point cloud walls (blue) and IFC walls (vermillion)")
    fig.tight_layout(); fig.savefig(DIAG + ("/overlay_GC_top.png" if sign < 0 else "/overlay_GC_top_init_plus.png"), dpi=110); plt.close(fig)
    if res["stop"]:
        json.dump(res, open(OUTJ, "w"), indent=1); print(json.dumps(res, indent=1)); return
    c = TR.cfg(); c["reference"] = dict(c["reference"], inner_only=False); res["reference_spec"] = c["reference"]
    try:
        dst = io_utils.load_reference_cloud(c)
    except Exception:
        res["loader_error"] = traceback.format_exc(); json.dump(res, open(OUTJ, "w"), indent=1); print(res["loader_error"]); return
    res["reference_n"] = int(len(dst.points)); res["reference_by_class"] = {k: int((dst.labels == v).sum()) for k, v in NAME_TO_ID.items()}
    lab = np.array([NAME_TO_ID[TR.MAP[x]] if x in TR.MAP else NAME_TO_ID["background"] for x in range(64)])[L]
    res["mapped"] = {"%d→%s" % (k, TR.MAP[k]): int((L == k).sum()) for k in TR.MAP}
    res["not_mapped"] = {"%d %s" % (k, TR.NAMES.get(k, "?")): int((L == k).sum()) for k in np.unique(L) if k not in TR.MAP}
    idx = np.random.default_rng(0).choice(len(P), 200000, replace=False)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[idx])); pc.colors = o3d.utility.Vector3dVector(LABEL_COLORS[lab[idx]] / 255.0)
    o3d.io.write_point_cloud(c["source"]["mesh_path"], pc)
    s = io_utils.load_source_cloud(c); res["source_by_class"] = {k: int((s.labels == v).sum()) for k, v in NAME_TO_ID.items()}
    meth = get_method("proposed"); t0 = time.perf_counter()
    Te = np.asarray(meth.register(s, dst, c), dtype=np.float64); dt = time.perf_counter() - t0
    Re, _, se = metrics.decompose_sim3(Te)
    y, yg = metrics.apply_sim3(Te, s.points), metrics.apply_sim3(G, s.points)
    pd_, yd = meth.last_plan_diag, meth.last_yaw_diag
    res.update(T_est=Te.tolist(), scale=float(se), eR_deg=float(metrics.rotation_error_deg(Re, R)), eO_m=float(np.sqrt(((y - yg) ** 2).sum(1).mean())), time_s=dt,
               n_gen=len(pd_["stage_candidates"]), n_short=len(pd_["stage_candidates"]), n_after_icp=len(yd["candidate_T"]), scores=yd["candidate_scores"],
               diag={"gen": [x["T_gen"] for x in pd_["stage_candidates"]], "short": [x["T_short"] for x in pd_["stage_candidates"]], "after_icp": yd["candidate_T"]})
    def e_of(T):
        T = np.asarray(T); Rt, _, _ = metrics.decompose_sim3(T)
        return {"eR": float(metrics.rotation_error_deg(Rt, R)), "eO": float(np.sqrt(((metrics.apply_sim3(T, s.points) - yg) ** 2).sum(1).mean()))}
    res["stage_best"] = {st: min((e_of(T) for T in res["diag"][st]), key=lambda e: e["eO"]) for st in ("gen", "short", "after_icp")}
    json.dump(res, open(OUTJ, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "diag"}, indent=1))


if __name__ == "__main__":
    main()
