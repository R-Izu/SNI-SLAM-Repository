"""R69：CRASLAB の似た隣の部屋の観測の量（sni-slam の環境、ブランチ `exp/r69`）。**回す前に commit する。方式のパラメータ・既定は変えない。**

R68 §2 のすべてを使う（`r68.py` の関数・部屋の範囲・参照・Ω_R・摂動・方式・記録。1 試行は `r68.job` そのもの）。出力の置き場所だけ `~/rizu/r69_data/`
- 3-1（固定）：S_q ＝ S の箱の y の小さい方から q（R68 と同じ）。N_{q_N} ＝ N の箱を S に接する側から q_N
  （S = R2 → N = R1 の箱の y の大きい方から [y1 − q_N (y1 − y0), y1]、S = R1 → N = R2 の箱の y の小さい方から [y0, y0 + q_N (y1 − y0)]）。q_N = 0 は N の点なし。
  入力 ＝ S_q ∪ N_{q_N}。source は R68 と同じく選んだ点から `default_rng(0)` で 200,000 点。名前 `q<q>_n<q_N>`
  q_N = 0 は R68 の「足さない」、q_N = 1.0 は R68 の「似」と同じ点の集合になる（§3-1 の回し直しの照合）
- 3-2：R68 の R1 の入力 q0p25・q0p5 × none・sim・dif と SC（R68 の `inputs/` の PLY を写して使う）
- 3-3（固定した実装）：R2 の密な参照 `R2d`。R67 §5-1 の IFC の標本化（`build_ifc_cloud`、5,000,000 点、keep_classes 5 クラス）の点のうち R2 の箱の内側から
  `default_rng(0)` で 200,000 点（箱で切ってから 200,000 点に標本化）。Ω_R・摂動は R2 と同じ。入力は R68 の R2 の q0p5・q0p75・q1p0 × none・sim と all
使い方：python r69.py prep ／ run <check|grid|r1rest|dense> [並列数]
"""
import json, os, shutil, sys, time
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67", "Registration/scripts/r68"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

R68D = X.OUT; OUT = os.path.expanduser("~/rizu/r69_data"); C = X.C
QS = ["0p6", "0p75", "0p9", "1p0"]; QN = ["0", "0p25", "0p5", "0p75", "1p0"]
R1REST = ["q0p25_none", "q0p25_sim", "q0p25_dif", "q0p5_none", "q0p5_sim", "q0p5_dif", "SC"]
DENSE = ["q0p5_none", "q0p5_sim", "q0p75_none", "q0p75_sim", "q1p0_none", "q1p0_sim", "all"]
CHECK = [("R2", "q0p75_n0", "q0p75_none"), ("R2", "q0p75_n1p0", "q0p75_sim"), ("R2", "q1p0_n0", "q1p0_none"), ("R2", "q1p0_n1p0", "q1p0_sim")]


def fq(s):
    return float(s.replace("p", "."))


def nbox(S, qn):
    N = X.NB[S]; x0, x1, y0, y1 = X.box(N)
    return (x0, x1, y1 - qn * (y1 - y0), y1) if S == "R2" else (x0, x1, y0, y0 + qn * (y1 - y0))


def grid_mask(S, q, qn, Y):
    m = X.inbox(Y, X.box(S, fq(q)))
    if fq(qn) > 0:
        m = m | X.inbox(Y, nbox(S, fq(qn)))
    return m


def prep():
    import open3d as o3d
    from regbim.labels import LABEL_COLORS, NAME_TO_ID, CLASS_NAMES
    from r67_align import read_ply
    import r67_trial as TR
    for d in ("inputs", "refs", "results"):
        os.makedirs("%s/%s" % (OUT, d), exist_ok=True)
    P, L = read_ply(); G = X.GC(); Y = P @ G[:3, :3].T + G[:3, 3]
    lab = np.array([NAME_TO_ID[TR.MAP[x]] if x in TR.MAP else NAME_TO_ID["background"] for x in range(64)])[L]
    info = {"inputs": {}}
    for S in X.REFS:
        for q in QS:
            for qn in QN:
                m = grid_mask(S, q, qn, Y); ii = np.where(m)[0]; sel = np.sort(np.random.default_rng(0).choice(ii, min(200000, len(ii)), replace=False))
                pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[sel])); pc.colors = o3d.utility.Vector3dVector(LABEL_COLORS[lab[sel]] / 255.0)
                o3d.io.write_point_cloud("%s/inputs/%s_q%s_n%s.ply" % (OUT, S, q, qn), pc)
                nm = X.inbox(Y, nbox(S, fq(qn))) & ~X.inbox(Y, X.box(S, fq(q))) if fq(qn) > 0 else np.zeros(len(Y), bool)
                info["inputs"]["%s|q%s_n%s" % (S, q, qn)] = {"n_selected_2cm": int(len(ii)), "n_source": int(len(sel)), "n_from_N_only": int(nm.sum()),
                                                            "by_class_2cm": {n: int((lab[ii] == i).sum()) for i, n in enumerate(CLASS_NAMES)}}
        shutil.copy("%s/refs/%s.npz" % (R68D, S), "%s/refs/%s.npz" % (OUT, S)); shutil.copy("%s/refs/omega_%s.npy" % (R68D, S), "%s/refs/omega_%s.npy" % (OUT, S))
    for n in R1REST:
        shutil.copy("%s/inputs/R1_%s.ply" % (R68D, n), "%s/inputs/R1_%s.ply" % (OUT, n))
    z = np.load(C + "/craslab_ifc_dense5m_n.npz"); Q = z["points"].astype(np.float64); idx = np.where(X.inbox(Q, X.box("R2")))[0]
    info["dense_ref_candidates"] = int(len(idx)); idx = np.sort(np.random.default_rng(0).choice(idx, min(200000, len(idx)), replace=False))
    np.savez_compressed("%s/refs/R2d.npz" % OUT, points=Q[idx], labels=z["labels"][idx], normals=z["normals"][idx].astype(np.float64))
    info["dense_ref"] = {"n": int(len(idx)), "by_class": {n: int((z["labels"][idx] == i).sum()) for i, n in enumerate(CLASS_NAMES)}}
    shutil.copy("%s/refs/omega_R2.npy" % R68D, "%s/refs/omega_R2d.npy" % OUT)
    for n in DENSE:
        shutil.copy("%s/inputs/R2_%s.ply" % (R68D, n), "%s/inputs/R2d_%s.ply" % (OUT, n))
    shutil.copy(R68D + "/P.npy", OUT + "/P.npy")
    same = {}
    for S, a, b in CHECK:
        A = o3d.io.read_point_cloud("%s/inputs/%s_%s.ply" % (OUT, S, a)); B = o3d.io.read_point_cloud("%s/inputs/%s_%s.ply" % (R68D, S, b))
        same["%s|%s=%s" % (S, a, b)] = bool(np.array_equal(np.asarray(A.points), np.asarray(B.points)) and np.array_equal(np.asarray(A.colors), np.asarray(B.colors)))
    info["input_equal_r68"] = same
    json.dump(info, open(OUT + "/prep.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "inputs"}, indent=1))
    for k, v in info["inputs"].items():
        print(k, v["n_selected_2cm"], v["n_source"], v["n_from_N_only"])


def run(which, npar):
    from failure_decomposition import provenance
    X.OUT = OUT
    if which == "check":
        sets = [(S, a) for S, a, _ in CHECK]
    elif which == "grid":
        sets = [(S, "q%s_n%s" % (q, qn)) for S in X.REFS for q in QS for qn in QN]
    elif which == "r1rest":
        sets = [("R1", n) for n in R1REST]
    else:
        sets = [("R2d", n) for n in DENSE]
    have, todo = {}, []
    for S, n in sets:
        p = "%s/results/%s_%s.json" % (OUT, S, n); have[(S, n)] = json.load(open(p)) if os.path.exists(p) else {"provenance": provenance(), "rows": {}}
        todo += [(S, n, k) for k in range(10) if str(k) not in have[(S, n)]["rows"]]
    print("todo", len(todo), flush=True); t0 = time.time()
    with Pool(npar) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(X.job, todo, chunksize=1)):
            S, n, k = a; have[(S, n)]["rows"][str(k)] = r; json.dump(have[(S, n)], open("%s/results/%s_%s.json" % (OUT, S, n), "w"))
            print("done", i + 1, len(todo), a, "%.0fs" % r["time_s"], "eO %.3f eR %.1f" % (r["run_eO"], r["run_eR"]), "elapsed %.0fs" % (time.time() - t0), flush=True)
    if which == "check":
        res = {}
        for S, a, b in CHECK:
            A = json.load(open("%s/results/%s_%s.json" % (OUT, S, a)))["rows"]; B = json.load(open("%s/results/%s_%s.json" % (R68D, S, b)))["rows"]
            d = [float(np.abs(np.asarray(A[k]["T_est"]) - np.asarray(B[k]["T_est"])).max()) for k in map(str, range(10))]
            res["%s|%s vs R68 %s" % (S, a, b)] = {"n_within_1e-6": sum(x <= 1e-6 for x in d), "n_bit_equal": sum(x == 0 for x in d), "max_diff": max(d)}
        json.dump(res, open(OUT + "/check_r68.json", "w"), indent=1); print(json.dumps(res, indent=1))
        print("S3", "STOP" if any(v["n_within_1e-6"] < 10 for v in res.values()) else "ok")


if __name__ == "__main__":
    {"prep": prep, "run": lambda: run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)}[sys.argv[1]]()
