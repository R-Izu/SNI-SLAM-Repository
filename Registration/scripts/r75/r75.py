"""R75：自己一致による予測と、重なる部分の新しい面（sni-slam の環境、ブランチ `exp/r75`）。**回す前に commit する。位置合わせは回さない。**

§2（R72b の 200 試行、`~/rizu/r72_data/trials.json` と `results/`）
- 失敗の試行（記録の分類が success でない）に、R71 と同じ量（`r71.decompose`：縮尺・傾き・yaw・d、中心は `r71.cr_centers` の S の中心）と種類（`r71.kind`）
- その場の取り違え：最終の置かれた部屋（R72b の記録の `placed_final`、R69 §1-1 の規則）が S、かつ |d| < 2.0 m、かつ |yaw| ≥ 15°。
  n_180：|yaw| > 165°、n_90：||yaw| − 90°| < 15°
- 組 2・3 で共有した試行（S のみ・S＋異）は組ごとの行には両方に載せ、n_180・n_90 は 1 回だけ数える。R3 の q を決めた試行（q 0.9・1.0 の S のみ）も S = R3 の試行に入れる
- 判定（指示書 §2-3、固定）：S が R2 と R3 の試行を合わせて n_180 > n_90「予測の向き」、= 「向きなし」、< 「逆の向き」
§3（M3 組 A、`r66b_rescore` と同じ置き方・場所・採点）
- 足した点・足した面は R66b のまま（G1 で置いた多い方の頂点のうち少ない方のどの頂点からも 0.3 m より離れたもの、3 頂点ともそうである面）
- 新しい面：多い方の面のうち足した面でなく、3 頂点のどれかが少ない方の頂点（G1 で置いた座標）から 0.005 m より離れているもの
- 場所：面の 3 頂点の重心の xy が参照の床の外形（R66b の 0.25 m の格子、E2 は `cells_E2`、E3 は `cells_E3`）の内側か。クラス：3 頂点のラベルの多数（3 つとも違えば 1 つ目の頂点のラベル）
- 点群 8・9・10：R66b の点群 2（`A_<E>_cloud2.ply`）に新しい面（参照の内側／外／すべて）を足す。新しい面の頂点は、少ない方の頂点から 0.005 m 以内なら最も近い少ない方の頂点
  （点群 2 の先頭 n_less 個、位置も色も少ない方のもの）、そうでなければ多い方の頂点を新しく足す（位置・色は多い方）
- 採点：`r66b_rescore.score_job`（seed 0、候補 L・M。表は M）。点群 10 と点群 7（R66c `rescore_c.json`）の候補 M の採点の差の最大
出力：`~/rizu/r75_data/self.json`、`~/rizu/r66_data/rescore/rescore_r75.json`・`newfaces_A_<E>.json`、表 `Registration/output/diag/r75/tables.md`
使い方：python r75.py self ／ faces
"""
import json, os, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r66", "Registration/scripts/r67", "Registration/scripts/r68",
          "Registration/scripts/r71"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)

H = os.path.expanduser("~/rizu"); OUT = H + "/r75_data"; DIAG = "Registration/output/diag/r75"; R72D = H + "/r72_data"
KJ = {"tilt": "傾き", "trans": "平行移動", "180_here": "180°・その場", "180_shift": "180°・ずれあり", "90": "90°", "other": "その他"}
IJ = {"Sonly": "S のみ", "B0": "S＋B0", "B0A": "S＋B0＋A′", "B0B": "S＋B0＋B", "dif": "S＋異", "r3q": "S のみ（R3 の q を決めた試行）"}


def selfsim():
    import r68 as X
    import r71 as R71
    os.makedirs(OUT, exist_ok=True); os.makedirs(DIAG, exist_ok=True)
    T = json.load(open(R72D + "/trials.json"))["rows"]; CC = R71.cr_centers(); G = X.GC(); rows = []
    for r in T:
        if r["class"] == "success":
            continue
        rec = json.load(open("%s/results/%s_%s.json" % (R72D, r["ref"], r["input"])))["rows"][str(r["k"])]
        Tm, P = np.asarray(rec["T_est"]), np.asarray(rec["P"]); E = Tm @ np.linalg.inv(G @ np.linalg.inv(P)); s, tilt, yaw, d = R71.decompose(E, CC[r["ref"]])
        dn = float(np.hypot(*d)); here = (r["placed_final"] == r["ref"]) and dn < 2.0 and abs(yaw) >= 15
        rows.append({"ref": r["ref"], "input": r["input"], "k": r["k"], "uses": r["uses"], "class": r["class"], "placed_final": r["placed_final"], "scale": s, "tilt": tilt,
                     "yaw": yaw, "dx": float(d[0]), "dy": float(d[1]), "d": dn, "kind": R71.kind(tilt, yaw, dn), "in_place": bool(here),
                     "n180": bool(here and abs(yaw) > 165), "n90": bool(here and abs(abs(yaw) - 90) < 15)})
    cnt = {}
    for S in ("R2", "R3", "R1"):
        x = [r for r in rows if r["ref"] == S]; cnt[S] = {"n_fail": len(x), "n_in_place": sum(r["in_place"] for r in x), "n180": sum(r["n180"] for r in x), "n90": sum(r["n90"] for r in x)}
    a = cnt["R2"]["n180"] + cnt["R3"]["n180"]; b = cnt["R2"]["n90"] + cnt["R3"]["n90"]
    word = "予測の向き" if a > b else ("向きなし" if a == b else "逆の向き")
    json.dump({"rows": rows, "counts": cnt, "R2R3": {"n180": a, "n90": b, "word": word}, "n_trials": len(T)}, open(OUT + "/self.json", "w"), indent=1, default=float)
    md = ["#### 失敗の試行の種類（組 × 入力。共有した試行は両方の組の行に載る）", "", "| 組 | S | 入力 | 入力の名前 | 失敗 | " + " | ".join(KJ.values()) + " | その場の取り違え |", "|---" * 11 + "|"]
    keys = []
    for r in T:
        for u in r["uses"]:
            if (u["pair"], u["input"], r["ref"], r["input"]) not in keys:
                keys.append((u["pair"], u["input"], r["ref"], r["input"]))
    for pr, inp, S, nm in sorted(keys, key=lambda t: (t[0] if t[0] else 9, ["Sonly", "B0", "B0A", "B0B", "dif", "r3q"].index(t[1]), t[3])):
        x = [r for r in rows if r["ref"] == S and r["input"] == nm]; c = Counter(r["kind"] for r in x)
        md.append("| %s | %s | %s | %s | %d | %s | %d |" % (pr if pr else "—", S, IJ[inp], nm, len(x), " | ".join(str(c.get(k, 0)) for k in KJ), sum(r["in_place"] for r in x)))
    md += ["", "#### その場の取り違え（試行ごと、各試行 1 回）", "", "| S | 入力の名前 | k | 分類 | yaw [°] | \\|d\\| [m] | 傾き [°] | 縮尺 | 置かれた部屋 | 180° ±15° | 90° ±15° |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted([r for r in rows if r["in_place"]], key=lambda r: (r["ref"], r["input"], r["k"])):
        md.append("| %s | %s | %d | %s | %.1f | %.2f | %.2f | %.3f | %s | %s | %s |" % (r["ref"], r["input"], r["k"], r["class"], r["yaw"], r["d"], r["tilt"], r["scale"], r["placed_final"],
                                                                         "○" if r["n180"] else "", "○" if r["n90"] else ""))
    md += ["", "#### n_180・n_90（各試行 1 回）", "", "| S | 失敗の試行 | その場の取り違え | n_180 | n_90 |", "|---|---|---|---|---|"]
    for S in ("R2", "R3", "R1"):
        c = cnt[S]; md.append("| %s | %d | %d | %d | %d |" % (S, c["n_fail"], c["n_in_place"], c["n180"], c["n90"]))
    md += ["| R2 と R3 の合計 | %d | %d | %d | %d |" % (cnt["R2"]["n_fail"] + cnt["R3"]["n_fail"], cnt["R2"]["n_in_place"] + cnt["R3"]["n_in_place"], a, b), "",
           "§2-3 の規則による言葉（R2 と R3 の合計）：**%s**" % word, "",
           "R2・R3 それぞれ：R2 は n_180 %d・n_90 %d、R3 は n_180 %d・n_90 %d。R1（数だけ）：n_180 %d・n_90 %d" % (cnt["R2"]["n180"], cnt["R2"]["n90"], cnt["R3"]["n180"], cnt["R3"]["n90"], cnt["R1"]["n180"], cnt["R1"]["n90"])]
    md += ["", "#### 失敗の試行の種類（S ごと、各試行 1 回）", "", "| S | 失敗 | " + " | ".join(KJ.values()) + " |", "|---" * 8 + "|"]
    for S in ("R2", "R3", "R1"):
        x = [r for r in rows if r["ref"] == S]; c = Counter(r["kind"] for r in x); md.append("| %s | %d | %s |" % (S, len(x), " | ".join(str(c.get(k, 0)) for k in KJ)))
    open(DIAG + "/tables_self.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


def faces():
    import open3d as o3d
    import r66b_rescore as R
    from r49_score import truth
    from regbim.labels import color_to_label, CLASS_NAMES
    R.PAIRS["r75"] = R.PAIRS["A"]; scan, lt, mt = R.PAIRS["A"][:3]; G = truth("real", scan + "__E2")[0]["1"]
    ml, mm = o3d.io.read_triangle_mesh(R.mesh_path(scan, lt)), o3d.io.read_triangle_mesh(R.mesh_path(scan, mt))
    Vl, Vm, Fm, Fl = np.asarray(ml.vertices), np.asarray(mm.vertices), np.asarray(mm.triangles), np.asarray(ml.triangles); Cm = np.asarray(mm.vertex_colors)
    Yl, Ym = R.place(G, Vl), R.place(G, Vm); dmin, jl = cKDTree(Yl).query(Ym, k=1)
    added = dmin > 0.3; fa = added[Fm].all(1); near = dmin <= 0.005; new = ~fa & ~near[Fm].all(1)
    lab = color_to_label(Cm)[Fm]
    fcls = np.where((lab[:, 1] == lab[:, 2]) & (lab[:, 1] != lab[:, 0]), lab[:, 1], lab[:, 0])
    info = {"n_faces_less": int(len(Fl)), "n_faces_more": int(len(Fm)), "n_added_faces": int(fa.sum()), "n_new_faces": int(new.sum()),
            "cloud6_minus_less_faces": int((~fa).sum() - len(Fl)), "n_more_faces_all3_within_0.005": int((~fa & near[Fm].all(1)).sum())}
    jobs = []
    for E in ("E2", "E3"):
        inside = np.isin(R.key(Ym[Fm].mean(1)[:, :2]), R.grid(E))
        info[E] = {loc: {CLASS_NAMES[c]: int((new & (inside if loc == "ref" else ~inside) & (fcls == c)).sum()) for c in range(len(CLASS_NAMES))} for loc in ("ref", "other")}
        m2 = o3d.io.read_triangle_mesh("%s/A_%s_cloud2.ply" % (R.OUT, E)); V2, C2, F2 = np.asarray(m2.vertices), np.asarray(m2.vertex_colors), np.asarray(m2.triangles)
        assert np.array_equal(V2[:len(Vl)], Vl)
        paths = {"7": R.mesh_path(scan, mt)}
        for cid, sel in (("8", new & inside), ("9", new & ~inside), ("10", new)):
            F = Fm[sel]; used = np.unique(F); far_v = used[~near[used]]
            idx = -np.ones(len(Vm), np.int64); idx[used[near[used]]] = jl[used[near[used]]]; idx[far_v] = len(V2) + np.arange(len(far_v))
            V = np.vstack([V2, Vm[far_v]]); C = np.vstack([C2, Cm[far_v]]); Ff = np.vstack([F2, idx[F]])
            m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(Ff)); m.vertex_colors = o3d.utility.Vector3dVector(C)
            p = "%s/A_%s_cloud%s.ply" % (R.OUT, E, cid); o3d.io.write_triangle_mesh(p, m); paths[cid] = p
            info[E]["cloud%s" % cid] = {"faces_added_to_cloud2": int(sel.sum()), "new_vertices": int(len(far_v)), "reused_less_vertices": int(near[used].sum())}
        paths["2"] = "%s/A_%s_cloud2.ply" % (R.OUT, E)
        json.dump({"paths": paths}, open("%s/added_r75_%s.json" % (R.OUT, E), "w"), indent=1)
        jobs += [("r75", E, c) for c in ("2", "8", "9", "10")]
    json.dump(info, open(R.OUT + "/newfaces_A.json", "w"), indent=1); print(json.dumps({k: v for k, v in info.items() if k not in ("E2", "E3")}), flush=True)
    with Pool(8) as pool:
        rows = [r for part in pool.map(R.score_job, jobs, chunksize=1) for r in part]
    c7 = {(r["ref"], r["k"]): r for r in json.load(open(R.OUT + "/rescore_c.json"))["rows"] if r["cloud"] == "7" and r["cands"] == "M"}
    c2 = {(r["ref"], r["k"], r["cands"]): r for r in json.load(open(R.OUT + "/rescore.json"))["rows"] if r["pair"] == "A" and r["cloud"] == "2"}
    d10 = max(max(abs(a - b) for a, b in zip(r["scores"], c7[(r["ref"], r["k"])]["scores"])) for r in rows if r["cloud"] == "10" and r["cands"] == "M")
    d2 = max(max(abs(a - b) for a, b in zip(r["scores"], c2[(r["ref"], r["k"], r["cands"])]["scores"])) for r in rows if r["cloud"] == "2")
    json.dump({"rows": rows, "info": info, "max_diff_cloud10_vs_cloud7_M": d10, "max_diff_cloud2_vs_r66b": d2}, open(R.OUT + "/rescore_r75.json", "w"), indent=1)

    def mq(v):
        v = [x for x in v if x is not None and np.isfinite(x)]
        return "—" if not v else "%.4f〔%.4f, %.4f〕" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75))
    J = {"background": "背景", "wall": "壁", "door": "扉", "floor": "床", "window": "窓", "ceiling": "天井"}
    md = ["#### 新しい面の数（場所 × クラス）", "", "多い方の面 %d、少ない方の面 %d、足した面 %d、新しい面 %d、3 頂点とも少ない方の頂点から 0.005 m 以内の面（足した面を除く）%d。点群 6 の面 − 少ない方の面 = %d" % (
        info["n_faces_more"], info["n_faces_less"], info["n_added_faces"], info["n_new_faces"], info["n_more_faces_all3_within_0.005"], info["cloud6_minus_less_faces"]), "",
          "| 参照 | 場所 | " + " | ".join(J.values()) + " | 計 |", "|---" * 9 + "|"]
    for E in ("E2", "E3"):
        for loc, lj in (("ref", "参照の内側"), ("other", "それ以外")):
            v = info[E][loc]; md.append("| %s | %s | %s | %d |" % (E, lj, " | ".join(str(v[k]) for k in J), sum(v.values())))
    md += ["", "#### 採点（候補 M、seed 0）", "", "| 参照 | 点群 | 選ばれた候補が基準内 | Δρ | 基準内の最高 − 基準外の最高 | 1 位が記録の 1 位と同じ |", "|---|---|---|---|---|---|"]
    for E in ("E2", "E3"):
        for c in ("2", "8", "9", "10"):
            x = [r for r in rows if r["ref"] == E and r["cloud"] == c and r["cands"] == "M"]
            md.append("| %s | %s | %d / 10 | %s | %s | %d / 10 |" % (E, c, sum(r["top_ok"] for r in x), mq([r["drho"] for r in x]), mq([r["ok_minus_notok"] for r in x]), sum(r["top"] == r["top_record"] for r in x)))
    md += ["", "点群 10 と点群 7（R66c）の候補 M の採点の差の最大：%.6f。点群 2 と R66b の点群 2 の採点の差の最大：%.6f" % (d10, d2)]
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables_faces.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    {"self": selfsim, "faces": faces}[sys.argv[1]]()
