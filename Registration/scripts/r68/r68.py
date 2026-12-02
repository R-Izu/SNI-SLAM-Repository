"""R68：CRASLAB の部分的な参照（sni-slam の環境、ブランチ `exp/r68`）。**回す前に commit する。方式のパラメータ・既定は変えない。**

固定（指示書 §2・§3。回す前に、指示書に無い細部もここで固定する）
- 点群：R67 の 2 cm の間引き（`~/rizu/craslab/craslab_v2cm.ply`、5,143,452 点、CRASLAB のラベル）。G_C（R67b、`r67b.json`）で IFC の座標に置いて範囲で切り、
  入力には元の座標の点を使う（評価のために人が作った入力）
- 部屋の範囲（IFC の座標の xy）は指示書 §2-1 の表。どの部屋も各辺を外へ 0.35 m 広げた箱で切る（z は切らない）
- 参照：R67b の参照（`r67_trial.cfg()` の reference に `inner_only: false`、`load_reference_cloud` で 200,000 点）を、参照の部屋（R2・R1）の箱で切ったもの。
  200,000 点を越えれば `default_rng(0)` で 200,000 点（越えなければ全点）
- Ω_R：参照の部屋の箱の内側の点群の点（壁・床・天井、CRASLAB の 3・2・1）から `default_rng(0)` で 20,000 点。元の座標で保存し、参照ごとに 1 つに固定
- 入力（参照の部屋 S、似た隣の部屋 N：S = R2 なら N = R1、S = R1 なら N = R2）
  - q（0.25・0.5・0.75・1.0）：S の箱の y の範囲 [y0, y1] のうち [y0, y0 + q (y1 − y0)]（x は箱の全幅）の点 = S_q
  - 足すもの：0＝S_q だけ。似＝S_q ∪（N の箱の点）。異＝S_q ∪（C ∪ L の箱の点で S_q に無い点から、「似」で足した点の数（N の箱の点で S_q に無いもの）と同じ数を `default_rng(0)` で）
  - 広い：全＝点群全体、S＋C＝S の箱 ∪ C の箱
  - source：選んだ点から `default_rng(0)` で 200,000 点（足りなければ全点）。クラスは `r67_trial.MAP`（名前の一致だけ）で写し、色で `points_ply` に書く
- 摂動：R37 と同じ生成器（`default_rng(cfg["eval"]["seed"])` から `metrics.random_sim3(rng, cfg["eval"]["perturb"])` を 10 回。R49 の config の eval）
- 方式：R49 の完全（`proposed`）、config は `r67_trial.cfg()`（source・reference だけ差し替え）。参照は切ったもの（LabeledCloud）をそのまま渡す
- 記録：R66 と同じ（gen・short・score_short・selected_pre_icp・after_icp・scores・T_est・P）。誤差 `per_trial(T, P, G_C, Ω_R, None)`、基準内 e_R < 45°・e_Ω < 1.0 m
使い方：python r68.py prep ／ run <all|rest> [並列数] [参照,…]（2026-12-02 追記：§5 S3 で R1 の「全」が 0/10 だったため、本人の判断で rest は R2 だけ回す）
出力：`~/rizu/r68_data/`（inputs/・refs/・results/）、図 `Registration/output/diag/r68/`
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r67_trial as TR                                          # noqa: E402

C = os.path.expanduser("~/rizu/craslab"); OUT = os.path.expanduser("~/rizu/r68_data"); DIAG = "Registration/output/diag/r68"
ROOMS = {"R1": (1.2, 8.1, -4.3, 2.95), "R2": (1.2, 8.1, 2.95, 10.9), "R3": (0.6, 8.1, 10.9, 19.9), "C": (-2.0, 0.6, -4.5, 19.9), "L": (-9.9, -2.1, -0.9, 19.9)}
M = 0.35; QS = ["0p25", "0p5", "0p75", "1p0"]; ADDS = ["none", "sim", "dif"]; REFS = ["R2", "R1"]; NB = {"R2": "R1", "R1": "R2"}


def box(name, q=1.0):
    x0, x1, y0, y1 = ROOMS[name]; x0, x1, y0, y1 = x0 - M, x1 + M, y0 - M, y1 + M
    return x0, x1, y0, y0 + q * (y1 - y0)


def inbox(Y, b):
    return (Y[:, 0] >= b[0]) & (Y[:, 0] <= b[1]) & (Y[:, 1] >= b[2]) & (Y[:, 1] <= b[3])


def GC():
    return np.asarray(json.load(open(C + "/r67b.json"))["G_C"])


def inputs_of(S, Y):
    N = NB[S]; res = {}
    nb = inbox(Y, box(N)); cl = inbox(Y, box("C")) | inbox(Y, box("L"))
    for q in QS:
        sq = inbox(Y, box(S, float(q.replace("p", "."))))
        add_sim = nb & ~sq; n_add = int(add_sim.sum())
        pool_ = np.where(cl & ~sq)[0]; pick = np.random.default_rng(0).choice(pool_, min(n_add, len(pool_)), replace=False)
        dif = sq.copy(); dif[pick] = True
        res["q%s_none" % q] = sq; res["q%s_sim" % q] = sq | nb; res["q%s_dif" % q] = dif
        res["_added_sim_q%s" % q] = add_sim; res["_added_dif_q%s" % q] = np.isin(np.arange(len(Y)), pick)
    res["all"] = np.ones(len(Y), bool); res["SC"] = inbox(Y, box(S)) | inbox(Y, box("C"))
    return res


def prep():
    import open3d as o3d
    from regbim import io_utils, metrics
    from regbim.labels import LABEL_COLORS, NAME_TO_ID, CLASS_NAMES
    from r67_align import read_ply
    os.makedirs(OUT + "/inputs", exist_ok=True); os.makedirs(OUT + "/refs", exist_ok=True); os.makedirs(DIAG, exist_ok=True)
    P, L = read_ply(); G = GC(); Y = P @ G[:3, :3].T + G[:3, 3]
    lab = np.array([NAME_TO_ID[TR.MAP[x]] if x in TR.MAP else NAME_TO_ID["background"] for x in range(64)])[L]
    c = TR.cfg(); c["reference"] = dict(c["reference"], inner_only=False); dst = io_utils.load_reference_cloud(c)
    info = {"rooms": ROOMS, "margin": M, "refs": {}, "inputs": {}}
    for S in REFS:
        m = inbox(dst.points, box(S)); idx = np.where(m)[0]
        if len(idx) > 200000:
            idx = np.sort(np.random.default_rng(0).choice(idx, 200000, replace=False))
        np.savez_compressed("%s/refs/%s.npz" % (OUT, S), points=dst.points[idx], labels=dst.labels[idx], normals=dst.normals[idx])
        om_i = np.where(inbox(Y, box(S)) & np.isin(L, [1, 2, 3]))[0]; om_i = np.sort(np.random.default_rng(0).choice(om_i, 20000, replace=False))
        np.save("%s/refs/omega_%s.npy" % (OUT, S), P[om_i])
        info["refs"][S] = {"n_ref": int(len(idx)), "ref_by_class": {n: int((dst.labels[idx] == i).sum()) for i, n in enumerate(CLASS_NAMES)},
                           "omega_by_class": {n: int((lab[om_i] == i).sum()) for i, n in enumerate(CLASS_NAMES)}, "n_omega": int(len(om_i))}
        sets = inputs_of(S, Y)
        for name, msk in sets.items():
            if name.startswith("_"):
                info["inputs"]["%s|%s" % (S, name)] = {n: int((lab[msk] == i).sum()) for i, n in enumerate(CLASS_NAMES)}; continue
            ii = np.where(msk)[0]; sel = np.sort(np.random.default_rng(0).choice(ii, min(200000, len(ii)), replace=False))
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[sel])); pc.colors = o3d.utility.Vector3dVector(LABEL_COLORS[lab[sel]] / 255.0)
            o3d.io.write_point_cloud("%s/inputs/%s_%s.ply" % (OUT, S, name), pc)
            info["inputs"]["%s|%s" % (S, name)] = {"n_selected_2cm": int(len(ii)), "n_source": int(len(sel)),
                                                  "by_class_2cm": {n: int((lab[ii] == i).sum()) for i, n in enumerate(CLASS_NAMES)}}
    cfg = TR.cfg(); rng = np.random.default_rng(int(cfg["eval"]["seed"])); Ps = [metrics.random_sim3(rng, cfg["eval"]["perturb"]) for _ in range(10)]
    import r49_run as RR
    P49 = RR.perturbations("real", "m3_cor_a__E2"); info["P_equal_r37_m3_cor_a__E2"] = float(max(np.abs(a - b).max() for a, b in zip(Ps, P49)))
    np.save(OUT + "/P.npy", np.array(Ps))
    json.dump(info, open(OUT + "/prep.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    z = np.load(C + "/craslab_ifc_dense5m_n.npz"); Q = z["points"]; QM = z["labels"]; rg = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(10, 12))
    i = np.where(L == 3)[0]; i = rg.choice(i, 300000, replace=False); ax.scatter(Y[i, 0], Y[i, 1], s=0.2, c="#0072B2", label="point cloud wall (G_C)")
    i = np.where(QM == 1)[0]; i = rg.choice(i, 200000, replace=False); ax.scatter(Q[i, 0], Q[i, 1], s=0.2, c="#D55E00", label="IFC wall")
    for n, colr in (("R1", "#009E73"), ("R2", "#CC79A7"), ("R3", "#E69F00"), ("C", "#56B4E9"), ("L", "#000000")):
        x0, x1, y0, y1 = ROOMS[n]; ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "-", c=colr, lw=1.5)
        b = box(n); ax.plot([b[0], b[1], b[1], b[0], b[0]], [b[2], b[2], b[3], b[3], b[2]], "--", c=colr, lw=0.8)
        ax.annotate(n, ((x0 + x1) / 2, (y0 + y1) / 2), fontsize=12, color=colr, ha="center")
    ax.set_aspect("equal"); ax.legend(markerscale=20, fontsize=8); ax.set_title("R68 room ranges (solid) and 0.35 m boxes (dashed) on IFC walls and point cloud walls")
    fig.tight_layout(); fig.savefig(DIAG + "/rooms.png", dpi=110); plt.close(fig)
    print(json.dumps({k: v for k, v in info.items() if k != "inputs"}, indent=1))
    for k, v in info["inputs"].items():
        print(k, v if k.split("|")[1].startswith("_") else (v["n_selected_2cm"], v["n_source"]))


_C = {}


def job(a):
    from regbim import io_utils, metrics
    from regbim.labels import LabeledCloud
    from regbim.methods import get_method
    from r41_rescore import per_trial
    S, name, k = a
    if (S, name) not in _C:
        z = np.load("%s/refs/%s.npz" % (OUT, S)); dst = LabeledCloud(points=z["points"], labels=z["labels"], normals=z["normals"], meta={"r68_ref": S})
        c = TR.cfg(); c["source"] = {"type": "points_ply", "mesh_path": "%s/inputs/%s_%s.ply" % (OUT, S, name)}
        _C.clear(); _C[(S, name)] = (io_utils.load_source_cloud(c), dst, c)
    src, dst, c = _C[(S, name)]; P = np.load(OUT + "/P.npy")[k]; G = GC(); om = np.load("%s/refs/omega_%s.npy" % (OUT, S))
    meth = get_method("proposed"); t0 = time.perf_counter()
    T = np.asarray(meth.register(metrics.transform_cloud(src, P), dst, c), dtype=np.float64); dt = time.perf_counter() - t0
    pd, yd, sd = meth.last_plan_diag, meth.last_yaw_diag, meth.last_stage_diag
    diag = {"gen": [x["T_gen"] for x in pd["stage_candidates"]], "short": [x["T_short"] for x in pd["stage_candidates"]],
            "score_short": [float(x["score_short"]) for x in pd["stage_candidates"]], "selected_pre_icp": sd["seeds"],
            "after_icp": yd["candidate_T"], "scores": yd["candidate_scores"]}
    e = per_trial(T, P, G, om, None)
    return a, {"T_est": T.tolist(), "P": P.tolist(), "time_s": dt, "diag": diag, "run_eO": float(e["eO"]), "run_eR": float(e["eR"]), "run_v": bool(e["v"])}


def run(which, npar, refs=None):
    from failure_decomposition import provenance
    names = (["all"] if which == "all" else [n for n in ["q%s_%s" % (q, a) for q in QS for a in ADDS] + ["SC"]])
    have, todo = {}, []
    for S in (refs or REFS):
        for n in names:
            p = "%s/results/%s_%s.json" % (OUT, S, n); have[(S, n)] = json.load(open(p)) if os.path.exists(p) else {"provenance": provenance(), "rows": {}}
            todo += [(S, n, k) for k in range(10) if str(k) not in have[(S, n)]["rows"]]
    print("todo", len(todo), flush=True); t0 = time.time(); os.makedirs(OUT + "/results", exist_ok=True)
    with Pool(npar) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(job, todo, chunksize=1)):
            S, n, k = a; have[(S, n)]["rows"][str(k)] = r; json.dump(have[(S, n)], open("%s/results/%s_%s.json" % (OUT, S, n), "w"))
            ok = r["run_v"] and r["run_eR"] < 45 and r["run_eO"] < 1.0
            print("done", i + 1, len(todo), a, "%.0fs" % r["time_s"], "eO %.3f eR %.1f ok %d" % (r["run_eO"], r["run_eR"], ok), "elapsed %.0fs" % (time.time() - t0), flush=True)
    if which == "all":
        for S in (refs or REFS):
            rows = json.load(open("%s/results/%s_all.json" % (OUT, S)))["rows"].values()
            print("S3", S, "all ok", sum(bool(r["run_v"] and r["run_eR"] < 45 and r["run_eO"] < 1.0) for r in rows), "/ 10")


if __name__ == "__main__":
    {"prep": prep, "run": lambda: run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10, sys.argv[4].split(",") if len(sys.argv) > 4 else None)}[sys.argv[1]]()
