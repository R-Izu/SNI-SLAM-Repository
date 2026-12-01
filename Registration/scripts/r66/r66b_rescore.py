"""R66 §7-3：足した観測の場所での分解と、採点のやり直し（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。位置合わせは回さない。**

組（§7-3 で固定）：A＝m3_cor_c の最後の 6 割（少ない方、`r66_tail_f0p6`）と最後の 8 割（多い方、`r66_tail_f0p8`）、
B＝m3_cor_a の先頭の 6 割（`r52_f0p6`）と先頭の 8 割（`r52_f0p8`）。参照 E2・E3、k 0〜9。試行の記録は R66 の `results/tail_f<f>/`、R52 の `results/f<f>/`
(1) 足した点（回す前に固定した実装）
- 入力の「標本化の前の点」＝各メッシュ（`final_mesh_semantic_projected.ply`）の頂点。G1 で BIM の座標に置き、多い方の頂点のうち少ない方のどの頂点からも 0.3 m より離れた頂点を「足した点」
- 場所：§3-1 (c) と同じ 0.25 m の格子の床の外形。参照（E2：`cells_E2` の床、E3：`cells_E3` の床）の内側／（E2 のときだけ）410（E3 の床の格子にあり E2 に無い）／それ以外
- 出すもの：組 × 参照ごとに、足した点の数（場所 × クラス。クラスは頂点の色から）と、上から見た図
(2) 採点のやり直し
- 点群は**メッシュとして組み立てる**：少ない方のメッシュに、多い方のメッシュの面のうち 3 頂点とも足した点である面（場所は面の 3 頂点の重心で決める）を加える。
  位置合わせと同じ読み込み（`slam_mesh`、200,000 点・seed 0、`load_source_cloud`）と前処理（`preprocess.prepare`）を通す
  1：少ない方だけ（元のメッシュのまま）、2：＋足した面すべて、3：＋参照の内側の足した面、4：＋410 の内側の足した面（E2 のみ）、5：＋それ以外の足した面
- 候補：少ない方（L）と多い方（M）の試行の after_icp の 4 候補（変換は固定）。採点は `metrics.class_inlier_ratio(src_p, dst_p, T, cfg["semantic_icp"]["max_corr_dist"])`
  （`proposed.py` の通常の ICP の後の採点と同じ関数・閾値）。src は transform_cloud(点群, P_k)、参照・Ω は固定
- 出すもの（組 × 参照 × 点群 × 候補の出どころ、10 摂動）：選ばれた候補（採点の 1 位）が基準内の数、Δρ（1 位 − 2 位）、基準内の最高点 − 基準外の最高点、
  選ばれた候補の e_Ω と l（e_Ω − 4 候補の最小の e_Ω）。照合：点群 2 × 候補 M で、採点の 1 位が多い方の試行の記録の 1 位と同じ数。点群 1 × 候補 L で、記録の採点との差の最大
出力：`~/rizu/r66_data/rescore/`（組み立てたメッシュ、`added_<組>_<参照>.json`、`rescore.json`）、図 `Registration/output/diag/r66/added_<組>_<参照>.png`
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r49_run as RR                                            # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r66_data/rescore"; DIAG = "Registration/output/diag/r66"; CELL = 0.25
PAIRS = {"A": ("m3_cor_c", "r66_tail_f0p6", "r66_tail_f0p8", H + "/r66_data/results/tail_f0p6/%s.json", H + "/r66_data/results/tail_f0p8/%s.json"),
         "B": ("m3_cor_a", "r52_f0p6", "r52_f0p8", H + "/r52_data/results/f0p6/%s.json", H + "/r52_data/results/f0p8/%s.json")}


def mesh_path(scan, tag):
    return "output/RealData/_TSDF/%s/%s/mesh/final_mesh_semantic_projected.ply" % (scan, tag)


def grid(E):
    d = json.load(open(H + "/r66_data/cells_%s.json" % E))
    return np.unique(np.floor(np.array([c["rep"][:2] for c in d["cells"] if c["cls"] == "floor"]) / CELL).astype(np.int64) @ np.array([1, 1000000]))


def key(xy):
    return np.floor(xy / CELL).astype(np.int64) @ np.array([1, 1000000])


def place(G, X):
    return X @ G[:3, :3].T + G[:3, 3]


def build(pair, E):
    import open3d as o3d
    from r49_score import truth
    from regbim.labels import color_to_label, CLASS_NAMES
    scan, lt, mt = PAIRS[pair][:3]; G = truth("real", scan + "__E2")[0]["1"]
    ml, mm = o3d.io.read_triangle_mesh(mesh_path(scan, lt)), o3d.io.read_triangle_mesh(mesh_path(scan, mt))
    Vl, Vm = np.asarray(ml.vertices), np.asarray(mm.vertices); Fm = np.asarray(mm.triangles); Cm = np.asarray(mm.vertex_colors)
    Yl, Ym = place(G, Vl), place(G, Vm)
    added = cKDTree(Yl).query(Ym, k=1)[0] > 0.3
    g2, g3 = grid("E2"), grid("E3")
    def loc_of(xy):
        k = key(xy)
        if E == "E2":
            return np.where(np.isin(k, g2), 0, np.where(np.isin(k, g3), 1, 2))
        return np.where(np.isin(k, g3), 0, 2)
    locv = loc_of(Ym[:, :2]); labv = color_to_label(Cm)
    names = {0: "ref", 1: "410", 2: "other"}
    cnt = {names[l]: {CLASS_NAMES[c]: int(((locv == l) & added & (labv == c)).sum()) for c in range(len(CLASS_NAMES))} for l in (0, 1, 2) if E == "E2" or l != 1}
    fa = added[Fm].all(1); locf = loc_of(Ym[Fm].mean(1)[:, :2])
    res = {"pair": pair, "ref": E, "scan": scan, "less": lt, "more": mt, "n_vertices_less": int(len(Vl)), "n_vertices_more": int(len(Vm)),
           "n_added_vertices": int(added.sum()), "added_by_location_class": cnt, "n_faces_more": int(len(Fm)), "n_added_faces": int(fa.sum()),
           "added_faces_by_location": {names[l]: int((fa & (locf == l)).sum()) for l in (0, 1, 2) if E == "E2" or l != 1}}
    os.makedirs(OUT, exist_ok=True); paths = {"1": mesh_path(scan, lt)}
    sel = {"2": fa, "3": fa & (locf == 0), "5": fa & (locf == 2)}
    if E == "E2":
        sel["4"] = fa & (locf == 1)
    for cid, fs in sel.items():
        F = Fm[fs]; used = np.unique(F); remap = -np.ones(len(Vm), np.int64); remap[used] = np.arange(len(used)) + len(Vl)
        V = np.vstack([Vl, Vm[used]]); Cc = np.vstack([np.asarray(ml.vertex_colors), Cm[used]]); Ff = np.vstack([np.asarray(ml.triangles), remap[F]])
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(Ff)); m.vertex_colors = o3d.utility.Vector3dVector(Cc)
        p = "%s/%s_%s_cloud%s.ply" % (OUT, pair, E, cid); o3d.io.write_triangle_mesh(p, m); paths[cid] = p
        res["cloud%s_faces_added" % cid] = int(fs.sum())
    res["paths"] = paths
    json.dump(res, open("%s/added_%s_%s.json" % (OUT, pair, E), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0); fig, ax = plt.subplots(figsize=(9, 9))
    i = rng.choice(len(Yl), min(len(Yl), 60000), replace=False); ax.scatter(Yl[i, 0], Yl[i, 1], s=0.2, c="#999999", label="less (%s)" % lt)
    for l, col in ((0, "#D55E00"), (1, "#0072B2"), (2, "#009E73")):
        j = np.where(added & (locv == l))[0]
        if len(j):
            j = rng.choice(j, min(len(j), 60000), replace=False); ax.scatter(Ym[j, 0], Ym[j, 1], s=0.3, c=col, label="added: %s (%d)" % (names[l], int((added & (locv == l)).sum())))
    gx = np.array([c["rep"][:2] for c in json.load(open(H + "/r66_data/cells_%s.json" % E))["cells"] if c["cls"] == "floor"])
    ax.scatter(gx[:, 0], gx[:, 1], s=1, c="k", marker="s", alpha=0.15, label="reference floor cells")
    ax.set_aspect("equal"); ax.legend(markerscale=10, fontsize=7); ax.set_title("pair %s, %s: added points by location" % (pair, E), fontsize=9)
    os.makedirs(DIAG, exist_ok=True); fig.tight_layout(); fig.savefig("%s/added_%s_%s.png" % (DIAG, pair, E), dpi=110); plt.close(fig)
    print(pair, E, {k: v for k, v in res.items() if k not in ("added_by_location_class", "paths")}, flush=True)
    return res


def score_job(a):
    pair, E, cid = a
    from regbim import io_utils, metrics, preprocess
    from r49_score import truth
    from r41_rescore import per_trial
    scan = PAIRS[pair][0]; t = scan + "__" + E
    info = json.load(open("%s/added_%s_%s.json" % (OUT, pair, E)))
    cfg = RR.config("real", t, "full"); cfg["source"] = dict(cfg["source"], mesh_path=info["paths"][cid])
    src = io_utils.load_source_cloud(cfg); dst = io_utils.load_reference_cloud(cfg); dp = preprocess.prepare(dst, cfg)
    th = float(cfg["semantic_icp"]["max_corr_dist"]); Gs, om, _ = truth("real", t); G = Gs["1"]
    recL = json.load(open(PAIRS[pair][3] % t))["rows"]; recM = json.load(open(PAIRS[pair][4] % t))["rows"]
    out = []
    for k in range(10):
        P = np.asarray(recL[str(k)]["P"]); assert np.array_equal(P, np.asarray(recM[str(k)]["P"]))
        sp = preprocess.prepare(metrics.transform_cloud(src, P), cfg)
        for cs, rec in (("L", recL[str(k)]), ("M", recM[str(k)])):
            Ts = rec["diag"]["after_icp"]; sc = np.array([float(metrics.class_inlier_ratio(sp, dp, np.asarray(T), th)) for T in Ts])
            es = [per_trial(np.asarray(T), P, G, om, None) for T in Ts]; ok = [bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0) for e in es]
            eo = [float(e["eO"]) if e["v"] else float("inf") for e in es]; o = np.argsort(-sc, kind="stable"); top = int(o[0])
            okm = [sc[i] for i in range(4) if ok[i]]; ngm = [sc[i] for i in range(4) if not ok[i]]
            out.append({"pair": pair, "ref": E, "cloud": cid, "cands": cs, "k": k, "scores": sc.tolist(), "scores_record": rec["diag"]["scores"],
                        "top": top, "top_record": int(np.argmax(rec["diag"]["scores"])), "ok": ok, "top_ok": ok[top], "drho": float(sc[o[0]] - sc[o[1]]),
                        "ok_minus_notok": (float(max(okm) - max(ngm)) if okm and ngm else None), "eO_top": eo[top], "l": eo[top] - min(eo),
                        "n_src": int(len(src.points))})
    print("scored", a, flush=True)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    infos = [build(p, E) for p in PAIRS for E in ("E2", "E3")]
    jobs = [(i["pair"], i["ref"], c) for i in infos for c in sorted(i["paths"])]
    with Pool(8) as pool:
        rows = [r for part in pool.map(score_job, jobs, chunksize=1) for r in part]
    json.dump({"rows": rows}, open(OUT + "/rescore.json", "w"), indent=1)
    import statistics
    def mq(v):
        v = [x for x in v if x is not None and np.isfinite(x)]
        return "—" if not v else "%.4f〔%.4f, %.4f〕" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75))
    for p in PAIRS:
        for E in ("E2", "E3"):
            for c in ("1", "2", "3", "4", "5"):
                for cs in ("L", "M"):
                    x = [r for r in rows if r["pair"] == p and r["ref"] == E and r["cloud"] == c and r["cands"] == cs]
                    if not x:
                        continue
                    print(p, E, c, cs, "top_ok %d/10" % sum(r["top_ok"] for r in x), "drho", mq([r["drho"] for r in x]), "okm", mq([r["ok_minus_notok"] for r in x]),
                          "eO_top", mq([r["eO_top"] for r in x]), "l", mq([r["l"] for r in x]),
                          "top==record %d" % sum(r["top"] == r["top_record"] for r in x), "max|score-rec| %.2e" % max(max(abs(a - b) for a, b in zip(r["scores"], r["scores_record"])) for r in x))


if __name__ == "__main__":
    main()
