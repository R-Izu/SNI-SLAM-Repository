"""R66 §8-2：組 A の重なる部分の変化を分ける（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。位置合わせは回さない。**

組 A（m3_cor_c、少ない方 `r66_tail_f0p6`・多い方 `r66_tail_f0p8`）、E2・E3、k 0〜9。4 候補（L・M）は固定。足した点の定義・場所は §7-3（`r66b_rescore.py`）と同じ
(1) 点群（§7-3 と同じ組み立て・読み込み・前処理）
- 6：多い方のメッシュから、3 頂点とも足した点の面を除いたもの（頂点はそのまま残す。標本化は面からなので、使われない頂点は点群に入らない）
- 7：多い方のメッシュそのまま（元のファイル）
(2) 重なる部分の違い：少ない方の各頂点について、多い方の最も近い頂点（G1 で置いた座標で 0.05 m 以内）を探し、
  (a) 距離の中央値・90%（0.05 m 以内に見つかった頂点について）、(b) ラベル（頂点の色）が違う頂点の割合。少ない方のクラス別・場所別（参照の内側／それ以外）。
  0.05 m 以内に無い頂点の数も
(3) 採点：`r66b_rescore.score_job` と同じ（点群 6・7 × 候補 L・M）。照合：点群 7 × 候補 M で、採点の 1 位が多い方の記録の 1 位と同じ数
出力：`~/rizu/r66_data/rescore/added_Ac_<E>.json`（点群 6・7 の場所）、`overlap_A_<E>.json`、`rescore_c.json`
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r66"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r66b_rescore as R                                        # noqa: E402

R.PAIRS["Ac"] = R.PAIRS["A"]


def build(E):
    import open3d as o3d
    from r49_score import truth
    from regbim.labels import color_to_label, CLASS_NAMES
    scan, lt, mt = R.PAIRS["A"][:3]; G = truth("real", scan + "__E2")[0]["1"]
    ml, mm = o3d.io.read_triangle_mesh(R.mesh_path(scan, lt)), o3d.io.read_triangle_mesh(R.mesh_path(scan, mt))
    Vl, Vm = np.asarray(ml.vertices), np.asarray(mm.vertices); Fm = np.asarray(mm.triangles)
    Yl, Ym = R.place(G, Vl), R.place(G, Vm)
    added = cKDTree(Yl).query(Ym, k=1)[0] > 0.3; fa = added[Fm].all(1)
    m6 = o3d.geometry.TriangleMesh(mm.vertices, o3d.utility.Vector3iVector(Fm[~fa])); m6.vertex_colors = mm.vertex_colors
    p6 = "%s/A_%s_cloud6.ply" % (R.OUT, E); o3d.io.write_triangle_mesh(p6, m6)
    json.dump({"paths": {"6": p6, "7": R.mesh_path(scan, mt)}, "cloud6_faces": int((~fa).sum()), "cloud7_faces": int(len(Fm))},
              open("%s/added_Ac_%s.json" % (R.OUT, E), "w"), indent=1)
    d, j = cKDTree(Ym).query(Yl, k=1); near = d <= 0.05
    ll = color_to_label(np.asarray(ml.vertex_colors)); lm = color_to_label(np.asarray(mm.vertex_colors))[j]
    g = R.grid(E); inside = np.isin(R.key(Yl[:, :2]), g)
    def stat(sel):
        s = sel & near
        return {"n": int(sel.sum()), "n_far": int((sel & ~near).sum()), "dist_median": float(np.median(d[s])) if s.any() else None,
                "dist_p90": float(np.percentile(d[s], 90)) if s.any() else None, "label_diff_frac": float((ll[s] != lm[s]).mean()) if s.any() else None}
    res = {"E": E, "n_less": int(len(Vl)), "all": stat(np.ones(len(Vl), bool)), "by_location": {"ref": stat(inside), "other": stat(~inside)},
           "by_class": {CLASS_NAMES[c]: stat(ll == c) for c in range(len(CLASS_NAMES))},
           "by_location_class": {loc: {CLASS_NAMES[c]: stat(msk & (ll == c)) for c in range(len(CLASS_NAMES))} for loc, msk in (("ref", inside), ("other", ~inside))},
           "cloud6_faces": int((~fa).sum()), "cloud7_faces": int(len(Fm))}
    json.dump(res, open("%s/overlap_A_%s.json" % (R.OUT, E), "w"), indent=1)
    print(E, json.dumps({k: res[k] for k in ("n_less", "all", "by_location", "cloud6_faces", "cloud7_faces")}), flush=True)


def main():
    for E in ("E2", "E3"):
        build(E)
    jobs = [("Ac", E, c) for E in ("E2", "E3") for c in ("6", "7")]
    with Pool(4) as pool:
        rows = [r for part in pool.map(R.score_job, jobs, chunksize=1) for r in part]
    json.dump({"rows": rows}, open(R.OUT + "/rescore_c.json", "w"), indent=1)
    def mq(v):
        v = [x for x in v if x is not None and np.isfinite(x)]
        return "—" if not v else "%.4f〔%.4f, %.4f〕" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75))
    for E in ("E2", "E3"):
        for c in ("6", "7"):
            for cs in ("L", "M"):
                x = [r for r in rows if r["ref"] == E and r["cloud"] == c and r["cands"] == cs]
                print("A", E, c, cs, "top_ok %d/10" % sum(r["top_ok"] for r in x), "drho", mq([r["drho"] for r in x]), "okm", mq([r["ok_minus_notok"] for r in x]),
                      "eO_top", mq([r["eO_top"] for r in x]), "l", mq([r["l"] for r in x]), "top==record %d" % sum(r["top"] == r["top_record"] for r in x),
                      "max|score-rec| %.2e" % max(max(abs(a - b) for a, b in zip(r["scores"], r["scores_record"])) for r in x))


if __name__ == "__main__":
    main()
