"""R73：ラベルだけを入れ替えた採点のやり直し（sni-slam の環境、ブランチ `exp/r73`）。**回す前に commit する。位置合わせは回さない。採点の規則・前処理・候補は変えない。**

組 A（m3_cor_c、少ない方 `r66_tail_f0p6`・多い方 `r66_tail_f0p8`）、E2・E3、k 0〜9。候補 L・M は R66b と同じ（各試行の記録の after_icp の 4 候補）。
採点は `r66b_rescore.score_job` そのもの（`load_source_cloud`（slam_mesh、200,000 点、seed 0）→ `transform_cloud(点群, P_k)` → `preprocess.prepare` → `class_inlier_ratio`（0.3 m））
点群（メッシュとして組み立てる。頂点の位置と面は変えず、頂点の色＝ラベルだけを変える）
- 条件 1：少ない方のメッシュそのまま（R66b の点群 1）
- 条件 2：R66b の点群 2（`~/rizu/r66_data/rescore/A_<E>_cloud2.ply`：少ない方＋足した面。頂点の先頭 n_less 個が少ない方の頂点）
- 条件 3：条件 1 の頂点の色を入れ替えたもの、条件 4：条件 2 の先頭 n_less 個の頂点の色を同じく入れ替えたもの
入れ替え（R66c と同じ対応）：少ない方の各頂点を G1 で置き、多い方の頂点（G1 で置いたもの）で最も近いものが 0.05 m 以内なら、その頂点の色にする。0.05 m 以内に無ければそのまま
確かめ：4 条件で、標本化した点の位置（と法線）が同じ（条件 1 と 3、2 と 4 で np.array_equal）。条件 1・2 の採点と選ばれた候補を R66b の `rescore.json`（点群 1・2）と照合（§5 S3）
場所：R66b と同じ 0.25 m の格子の床の外形（参照の内側／それ以外）
出力：`~/rizu/r66_data/rescore/rescore_r73.json`、`swap_A_<E>.json`、組み立てたメッシュ `A_<E>_r73_cond<3|4>.ply`
使い方：python r73.py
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

PAIR = "A"; R.PAIRS["r73"] = R.PAIRS["A"]


def build(E):
    import open3d as o3d
    from r49_score import truth
    from regbim.labels import color_to_label, CLASS_NAMES
    scan, lt, mt = R.PAIRS["A"][:3]; G = truth("real", scan + "__E2")[0]["1"]
    ml, mm = o3d.io.read_triangle_mesh(R.mesh_path(scan, lt)), o3d.io.read_triangle_mesh(R.mesh_path(scan, mt))
    Vl = np.asarray(ml.vertices); Cl = np.asarray(ml.vertex_colors); Cm = np.asarray(mm.vertex_colors)
    Yl, Ym = R.place(G, Vl), R.place(G, np.asarray(mm.vertices))
    d, j = cKDTree(Ym).query(Yl, k=1); near = d <= 0.05
    Cnew = Cl.copy(); Cnew[near] = Cm[j[near]]
    ll, ln = color_to_label(Cl), color_to_label(Cnew); changed = ll != ln
    inside = np.isin(R.key(Yl[:, :2]), R.grid(E))
    cnt = {loc: {CLASS_NAMES[c]: {"n": int((msk & (ll == c)).sum()), "swapped": int((msk & (ll == c) & near).sum()), "label_changed": int((msk & (ll == c) & changed).sum()),
                                  "changed_to": {CLASS_NAMES[c2]: int((msk & (ll == c) & changed & (ln == c2)).sum()) for c2 in range(len(CLASS_NAMES)) if c2 != c}}
                 for c in range(len(CLASS_NAMES))} for loc, msk in (("ref", inside), ("other", ~inside))}
    paths = {"1": R.mesh_path(scan, lt), "2": "%s/A_%s_cloud2.ply" % (R.OUT, E)}
    m3 = o3d.geometry.TriangleMesh(ml); m3.vertex_colors = o3d.utility.Vector3dVector(Cnew)   # 写し（法線などはそのまま）、色だけ変える
    paths["3"] = "%s/A_%s_r73_cond3.ply" % (R.OUT, E); o3d.io.write_triangle_mesh(paths["3"], m3)
    m2 = o3d.io.read_triangle_mesh(paths["2"]); C2 = np.asarray(m2.vertex_colors).copy()
    assert np.array_equal(np.asarray(m2.vertices)[:len(Vl)], Vl) and np.array_equal(C2[:len(Vl)], Cl)
    C2[:len(Vl)] = Cnew; m4 = o3d.geometry.TriangleMesh(m2); m4.vertex_colors = o3d.utility.Vector3dVector(C2)
    paths["4"] = "%s/A_%s_r73_cond4.ply" % (R.OUT, E); o3d.io.write_triangle_mesh(paths["4"], m4)
    res = {"E": E, "n_less": int(len(Vl)), "n_swapped": int(near.sum()), "n_label_changed": int(changed.sum()),
           "n_swapped_by_location": {"ref": int((near & inside).sum()), "other": int((near & ~inside).sum())},
           "n_label_changed_by_location": {"ref": int((changed & inside).sum()), "other": int((changed & ~inside).sum())},
           "by_location_class": cnt, "n_vertices_cloud2": int(len(m2.vertices)), "n_added_vertices_cloud2": int(len(m2.vertices) - len(Vl)), "paths": paths}
    json.dump(res, open("%s/swap_A_%s.json" % (R.OUT, E), "w"), indent=1)
    json.dump({"paths": paths}, open("%s/added_r73_%s.json" % (R.OUT, E), "w"), indent=1)   # r66b_rescore.score_job が読む形
    print(E, {k: v for k, v in res.items() if k not in ("by_location_class", "paths")}, flush=True)
    return res


def same_points(E):
    from regbim import io_utils
    import r49_run as RR
    t = R.PAIRS["A"][0] + "__" + E; P = json.load(open("%s/added_r73_%s.json" % (R.OUT, E)))["paths"]; out = {}
    clouds = {}
    for c in ("1", "2", "3", "4"):
        cfg = RR.config("real", t, "full"); cfg["source"] = dict(cfg["source"], mesh_path=P[c]); clouds[c] = io_utils.load_source_cloud(cfg)
    for a, b in (("1", "3"), ("2", "4")):
        out["%s=%s" % (a, b)] = {"points_equal": bool(np.array_equal(clouds[a].points, clouds[b].points)),
                                 "normals_equal": bool(np.array_equal(clouds[a].normals, clouds[b].normals)) if clouds[a].normals is not None else None,
                                 "n_label_diff": int((clouds[a].labels != clouds[b].labels).sum()), "n": int(len(clouds[a].points))}
    print(E, out, flush=True)
    return out


def main():
    sw = {E: build(E) for E in ("E2", "E3")}
    sp = {E: same_points(E) for E in ("E2", "E3")}
    if not all(v["points_equal"] for E in sp for v in sp[E].values()):
        json.dump({"swap": sw, "same_points": sp}, open(R.OUT + "/rescore_r73.json", "w"), indent=1); print("STOP: points differ"); return
    jobs = [("r73", E, c) for E in ("E2", "E3") for c in ("1", "2", "3", "4")]
    with Pool(8) as pool:
        rows = [r for part in pool.map(R.score_job, jobs, chunksize=1) for r in part]
    old = {(r["ref"], r["cloud"], r["cands"], r["k"]): r for r in json.load(open(R.OUT + "/rescore.json"))["rows"] if r["pair"] == "A"}
    chk = {}
    for r in rows:
        r["condition"] = r.pop("cloud"); r["pair"] = "A"
        if r["condition"] in ("1", "2"):
            o = old[(r["ref"], r["condition"], r["cands"], r["k"])]
            r["r66b_score_maxdiff"] = float(max(abs(a - b) for a, b in zip(r["scores"], o["scores"]))); r["r66b_top_same"] = r["top"] == o["top"]
        r["ok_scores"] = [s for s, ok in zip(r["scores"], r["ok"]) if ok]
        ng = [s for s, ok in zip(r["scores"], r["ok"]) if not ok]; r["best_notok_score"] = max(ng) if ng else None
    for c in ("1", "2"):
        x = [r for r in rows if r["condition"] == c]
        chk[c] = {"n": len(x), "top_same": sum(r["r66b_top_same"] for r in x), "score_maxdiff": max(r["r66b_score_maxdiff"] for r in x)}
    json.dump({"swap": sw, "same_points": sp, "check_r66b": chk, "rows": rows}, open(R.OUT + "/rescore_r73.json", "w"), indent=1)
    print("check_r66b", chk, "S3", "STOP" if any(v["top_same"] < v["n"] for v in chk.values()) else "ok")

    def mq(v):
        v = [x for x in v if x is not None and np.isfinite(x)]
        return "—" if not v else "%.4f〔%.4f, %.4f〕" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75))
    md = ["| 参照 | 条件 | 候補 | 選ばれた候補が基準内 | Δρ | 基準内の最高 − 基準外の最高 | 1 位が記録の 1 位と同じ |", "|---|---|---|---|---|---|---|"]
    for E in ("E2", "E3"):
        for c in ("1", "2", "3", "4"):
            for cs in ("L", "M"):
                x = sorted([r for r in rows if r["ref"] == E and r["condition"] == c and r["cands"] == cs], key=lambda r: r["k"])
                md.append("| %s | %s | %s | %d / 10 | %s | %s | %d / 10 |" % (E, c, cs, sum(r["top_ok"] for r in x), mq([r["drho"] for r in x]),
                                                                       mq([r["ok_minus_notok"] for r in x]), sum(r["top"] == r["top_record"] for r in x)))
    md += ["", "| 参照 | 条件 | 候補 | k | 4 候補の点（基準内に *） | 基準内の点 | 基準外の最高点 | 選ばれた候補 |", "|---|---|---|---|---|---|---|---|"]
    for E in ("E2", "E3"):
        for cs in ("L", "M"):
            for c in ("1", "2", "3", "4"):
                for r in sorted([r for r in rows if r["ref"] == E and r["condition"] == c and r["cands"] == cs], key=lambda r: r["k"]):
                    md.append("| %s | %s | %s | %d | %s | %s | %s | %d%s |" % (E, c, cs, r["k"], " ".join("%.5f%s" % (s, "*" if ok else "") for s, ok in zip(r["scores"], r["ok"])),
                                                                         " ".join("%.5f" % s for s in r["ok_scores"]) or "—",
                                                                         "—" if r["best_notok_score"] is None else "%.5f" % r["best_notok_score"], r["top"] + 1, "*" if r["top_ok"] else ""))
    os.makedirs("Registration/output/diag/r73", exist_ok=True); open("Registration/output/diag/r73/tables.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md[:36]))


if __name__ == "__main__":
    main()
