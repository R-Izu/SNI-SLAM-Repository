"""R76：縮尺の自由度と、参照の外の点の割合（sni-slam の環境、ブランチ `exp/r76`）。**回す前に commit する。方式・入力・§3 の予測と規則は変えない。**

§2 条件 A（回す前に固定した実装）
- 方式：`proposed_fixed_scale`、config は条件 B と同じもの（CRASLAB は `r67_trial.cfg()` の source を差し替え、M3 は `r66_run.config(target, "0p8")`）に
  `proposed.translation_init = plan_correlate`、`proposed.plan_correlate = {scale_lo: 1, scale_hi: 1, scale_n: 1}`（R55 の `r55_run.config` と同じ）
- 摂動 P_A：M3 は R55 の `r55_common.cond_A(P)`（P_A = A RG、RG は SLAM の y 上 → z 上、A は RG P RGᵀ のヨーと水平の並進）。
  CRASLAB は点群の元の座標が z 上（G_C の傾き 0.0125°）なので RG = I とし、同じ式で P_A = A（P のヨーと水平の並進）。P は R37 と同じ 10 個（k 0〜9）
- 入力・参照・Ω・正解・評価（`per_trial(T, P_A, G, Ω, None)`、基準内 e_R < 45° かつ e_Ω < 1.0 m）・記録は条件 B と同じ。記録の段階は gen・short・after_icp・scores
  （`last_stage_diag` があれば selected_pre_icp も）
- §2-1 の確かめ（全 120 試行で、回す前）：P_A の縮尺、P_A RG⁻¹ の傾き、A の z の並進、入力 → 参照の正解 G P_A⁻¹ の傾きと縮尺
- 種類：R71 の `decompose`・`kind`（E = T (G P⁻¹)⁻¹、P は条件 A では P_A）、中心は R71 と同じ。置かれた部屋は R69 §1-1 の規則（CRASLAB だけ）。
  その場の 90°：置かれた部屋が S、|d| < 2.0 m、||yaw| − 90°| < 15°（R75 §2-2）
- 条件 B の値は今までの記録（R72b・R69・R66 の results）から同じ規則で計算し直す
§4 参照の外の点の割合 r_out（探索）
- source の点（方式に渡す点：M3 は slam_mesh の 200,000 点・seed 0、CRASLAB は入力の PLY の点）を正解（G1・G_C）で置き、xy が範囲の外にある点の割合。
  範囲：CRASLAB は参照の部屋の箱（0.35 m 広げたもの、R2d は R2）。M3 は参照の床の区画（R66 の `cells_E2`・`cells_E3` の床、0.25 m）の和から 0.35 m 以内（0.01 m の格子の距離変換）
- 対象：M3 の R52（先頭の窓、f 0.2〜0.8 と R49 の f 1.0）・R66（最後の窓、f 0.2〜0.8）、CRASLAB の R68（R69 と重なる組は R69）・R69・R72b の入力。
  M3 組 A の採点のやり直しの点群 1・2・6〜10（候補 M の選ばれた候補が基準内の数を並べる）
使い方：python r76.py check ／ run ／ score ／ rout
出力：`~/rizu/r76_data/`、表 `Registration/output/diag/r76/`
"""
import json, os, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52", "Registration/scripts/r55", "Registration/scripts/r60",
          "Registration/scripts/r66", "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r71"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r76_data"; DIAG = "Registration/output/diag/r76"
TG = [(1, "cr", "R2", "q0p75_Sonly", "r72_data"), (2, "cr", "R2", "q0p75_dif", "r72_data"), (3, "cr", "R3", "q0p75_p1_B0B2", "r72_data"),
      (4, "cr", "R3", "q0p75_dif", "r72_data"), (5, "cr", "R1", "q0p9_p4_B0", "r72_data"), (6, "cr", "R1", "SC", "r69_data"),
      (7, "cr", "R2", "q0p75_n1p0", "r69_data"), (8, "cr", "R1", "q0p75_n1p0", "r69_data"), (9, "cr", "R2", "q0p75_n0", "r69_data"),
      (10, "cr", "R3", "q0p75_Sonly", "r72_data"), (11, "m3", "E2", "m3_cor_c__E2", "0p8"), (12, "m3", "E3", "m3_cor_c__E3", "0p8")]
TGD = {t[0]: t for t in TG}


def tilt_of(R):
    from r36_rotation_diag import tilt_yaw
    return tilt_yaw(R, np.eye(3))


def P_A_of(tid, k):
    from regbim import metrics
    import r49_run as RR
    _, kind, S, n, src = TGD[tid]
    if kind == "m3":
        import r55_common as C55
        P = np.asarray(RR.perturbations("real", n)[k]); PA, A, psi = C55.cond_A(P); return P, PA, A, C55.RG
    P = np.load("%s/%s/P.npy" % (H, src))[k]; R, t, s = metrics.decompose_sim3(P); psi = tilt_of(R)["yaw_deg"]
    c, sn = np.cos(np.radians(psi)), np.sin(np.radians(psi)); A = np.eye(4); A[:3, :3] = [[c, -sn, 0], [sn, c, 0], [0, 0, 1]]; A[:2, 3] = t[:2]
    return P, A, A, np.eye(4)


def truth_of(tid):
    _, kind, S, n, src = TGD[tid]
    if kind == "m3":
        from r49_score import truth
        Gs, om, _ = truth("real", n); return np.asarray(Gs["1"]), om
    return X.GC(), np.load("%s/%s/refs/omega_%s.npy" % (H, src, S))


def cfg_and_clouds(tid):
    from regbim import io_utils
    from regbim.labels import LabeledCloud
    import r67_trial as TR
    _, kind, S, n, src = TGD[tid]
    if kind == "m3":
        import r66_run as R66
        cfg = R66.config(n, src); s, d = io_utils.load_source_cloud(cfg), io_utils.load_reference_cloud(cfg)
    else:
        cfg = TR.cfg(); cfg["source"] = {"type": "points_ply", "mesh_path": "%s/%s/inputs/%s_%s.ply" % (H, src, S, n)}
        z = np.load("%s/%s/refs/%s.npz" % (H, src, S)); d = LabeledCloud(points=z["points"], labels=z["labels"], normals=z["normals"], meta={}); s = io_utils.load_source_cloud(cfg)
    p = cfg.setdefault("proposed", {}); p["translation_init"] = "plan_correlate"; p["plan_correlate"] = {"scale_lo": 1.0, "scale_hi": 1.0, "scale_n": 1}
    return cfg, s, d


def check():
    from regbim import metrics
    os.makedirs(OUT, exist_ok=True); rows = []
    for tid in TGD:
        G, _ = truth_of(tid)
        for k in range(10):
            P, PA, A, RG = P_A_of(tid, k); _, _, s = metrics.decompose_sim3(PA); Rr, _, _ = metrics.decompose_sim3(PA @ np.linalg.inv(RG))
            Gi = G @ np.linalg.inv(PA); Rg, _, sg = metrics.decompose_sim3(Gi)
            rows.append({"id": tid, "k": k, "PA_scale": float(s), "PA_tilt_wo_RG": tilt_of(Rr)["tilt_deg"], "A_tz": float(A[2, 3]), "GPAinv_tilt": tilt_of(Rg)["tilt_deg"], "GPAinv_scale": float(sg)})
    q = lambda key, sel: (min(r[key] for r in sel), float(np.median([r[key] for r in sel])), max(r[key] for r in sel))
    res = {"rows": rows, "summary": {g: {key: q(key, [r for r in rows if (TGD[r["id"]][1] == g)]) for key in ("PA_scale", "PA_tilt_wo_RG", "A_tz", "GPAinv_tilt", "GPAinv_scale")} for g in ("cr", "m3")}}
    ok = all(abs(r["PA_scale"] - 1) < 1e-9 and r["PA_tilt_wo_RG"] < 1e-6 and abs(r["A_tz"]) < 1e-12 and abs(r["GPAinv_scale"] - 1) < 1e-6 for r in rows)
    res["ok"] = ok; json.dump(res, open(OUT + "/check.json", "w"), indent=1); print(json.dumps(res["summary"], indent=1), "S2", "ok" if ok else "STOP")


_C = {}


def job(a):
    from regbim import metrics
    from regbim.methods import get_method
    from r41_rescore import per_trial
    tid, k = a
    if tid not in _C:
        _C.clear(); _C[tid] = cfg_and_clouds(tid)
    cfg, src, dst = _C[tid]; P, PA, A, RG = P_A_of(tid, k); G, om = truth_of(tid)
    meth = get_method("proposed_fixed_scale"); t0 = time.perf_counter()
    T = np.asarray(meth.register(metrics.transform_cloud(src, PA), dst, cfg), dtype=np.float64); dt = time.perf_counter() - t0
    pd, yd, sd = meth.last_plan_diag, meth.last_yaw_diag, getattr(meth, "last_stage_diag", None)
    diag = {"gen": [x["T_gen"] for x in pd["stage_candidates"]], "short": [x["T_short"] for x in pd["stage_candidates"]],
            "score_short": [float(x["score_short"]) for x in pd["stage_candidates"]], "after_icp": yd["candidate_T"], "scores": yd["candidate_scores"]}
    if sd and "seeds" in sd:
        diag["selected_pre_icp"] = sd["seeds"]
    e = per_trial(T, PA, G, om, None)
    return a, {"T_est": T.tolist(), "P": PA.tolist(), "P_orig": np.asarray(P).tolist(), "time_s": dt, "diag": diag, "run_eO": float(e["eO"]), "run_eR": float(e["eR"]), "run_v": bool(e["v"])}


def run(npar=10):
    os.makedirs(OUT, exist_ok=True); p = OUT + "/results_A.json"; done = json.load(open(p)) if os.path.exists(p) else {}
    todo = [(tid, k) for tid in TGD for k in range(10) if "%d|%d" % (tid, k) not in done]; print("todo", len(todo), flush=True); t0 = time.time()
    with Pool(npar) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(job, todo, chunksize=1)):
            done["%d|%d" % a] = r; json.dump(done, open(p, "w"))
            print("done", i + 1, len(todo), a, "%.0fs" % r["time_s"], "eO %.3f eR %.1f" % (r["run_eO"], r["run_eR"]), "elapsed %.0fs" % (time.time() - t0), flush=True)


def analyse(tid, rec, G, om, c, S):
    from regbim import metrics
    from r60_rescore import stages_row, ev
    import r71 as R71
    d = rec["diag"]; P = np.asarray(rec["P"]); okv = lambda e: bool(e["v"] and e["eR"] < 45 and e["EO"] < 1.0)
    st = {"gen": d["gen"], "short": d["short"], "after": d["after_icp"]}
    row = stages_row(st, rec["T_est"], P, G, om, None)
    fl = [any(okv(ev(np.asarray(T), P, G, om, None)) for T in d[s]) for s in ("gen", "short", "after_icp")] + [okv(row["final"])]
    cls = "success" if fl[3] else (["make", "short", "narrow"][fl.index(False)] if False in fl[:3] else "select")
    Tm = np.asarray(rec["T_est"]); E = Tm @ np.linalg.inv(G @ np.linalg.inv(P)); s, tilt, yaw, dd = R71.decompose(E, c); dn = float(np.hypot(*dd))
    placed = None
    if S is not None:
        xy = metrics.apply_sim3(Tm @ P, om).mean(0)[:2]; placed = next((n for n, (x0, x1, y0, y1) in X.ROOMS.items() if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1), "other")
    here90 = bool(S is not None and placed == S and dn < 2.0 and abs(abs(yaw) - 90) < 15)
    return {"class": cls, "gsaf": fl, "success": fl[3], "kind": None if fl[3] else R71.kind(tilt, yaw, dn), "yaw": yaw, "tilt": tilt, "d": dn, "E_scale": s,
            "placed": placed, "in_place_90": here90 and not fl[3], "eO": row["final"]["EO"]}


def score():
    import r71 as R71
    A = json.load(open(OUT + "/results_A.json")); CC = R71.cr_centers(); CM = R71.m3_centers(); rows = []
    for tid, kind, S, n, src in TG:
        G, om = truth_of(tid); c = CM[S] if kind == "m3" else CC[S]; Sr = None if kind == "m3" else S
        recB = json.load(open("%s/r66_data/results/tail_f%s/%s.json" % (H, src, n) if kind == "m3" else "%s/%s/results/%s_%s.json" % (H, src, S, n)))["rows"]
        for k in range(10):
            for cond, rec in (("A", A["%d|%d" % (tid, k)]), ("B", recB[str(k)])):
                rows.append(dict(analyse(tid, rec, G, om, c, Sr), id=tid, cond=cond, k=k))
    json.dump({"rows": rows}, open(OUT + "/trials.json", "w"), indent=1, default=float)
    KJ = {"tilt": "傾き", "trans": "平行移動", "180_here": "180°・その場", "180_shift": "180°・ずれあり", "90": "90°", "other": "その他"}
    q3 = lambda v: "—" if not v else "%.3f〔%.3f, %.3f〕" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75))
    md = ["#### 入力 × 条件", "", "| # | 入力 | 条件 | 成功 | 分類（成功/作成/短い ICP/絞り込み/選択） | N_fail / N_a | 失敗の種類（R71） | その場の 90° | E の縮尺（推定 ÷ 正解、全試行） |", "|---|---|---|---|---|---|---|---|---|"]
    for tid, kind, S, n, src in TG:
        for cond in ("B", "A"):
            x = [r for r in rows if r["id"] == tid and r["cond"] == cond]; c = Counter(r["class"] for r in x); na = [r for r in x if r["gsaf"][2]]; kd = Counter(r["kind"] for r in x if r["kind"])
            md.append("| %d | %s・%s | %s | %d / 10 | %s | %d / %d | %s | %d | %s |" % (tid, S, n, cond, c.get("success", 0), " / ".join(str(c.get(k, 0)) for k in ("success", "make", "short", "narrow", "select")),
                                                                         sum(not r["success"] for r in na), len(na), "・".join("%s %d" % (KJ[k], v) for k, v in kd.items()) or "—",
                                                                         sum(r["in_place_90"] for r in x), q3([r["E_scale"] for r in x])))
    nB = sum(r["in_place_90"] for r in rows if r["id"] <= 6 and r["cond"] == "B"); nA = sum(r["in_place_90"] for r in rows if r["id"] <= 6 and r["cond"] == "A")
    w1 = "予測の向き" if nA < nB else ("向きなし" if nA == nB else "逆の向き")
    tB = sum(r["kind"] == "trans" for r in rows if r["id"] in (7, 8) and r["cond"] == "B"); tA = sum(r["kind"] == "trans" for r in rows if r["id"] in (7, 8) and r["cond"] == "A")
    w2 = "予測の向き" if tA >= tB else ("向きなし" if tB - tA == 1 else "逆の向き")
    per = {tid: {cond: {"in_place_90": sum(r["in_place_90"] for r in rows if r["id"] == tid and r["cond"] == cond), "trans": sum(r["kind"] == "trans" for r in rows if r["id"] == tid and r["cond"] == cond)}
                 for cond in ("A", "B")} for tid in TGD}
    md += ["", "#### 予測 1（入力 1〜6、その場の 90°）", "", "| # | n_B | n_A |", "|---|---|---|"] + ["| %d | %d | %d |" % (t, per[t]["B"]["in_place_90"], per[t]["A"]["in_place_90"]) for t in range(1, 7)]
    md += ["| 計 | %d | %d |" % (nB, nA), "", "規則による言葉：**%s**（n_B は今までの記録から同じ規則で数え直した値。指示書の値は 35）" % w1, "",
           "#### 予測 2（入力 7・8、平行移動の取り違え）", "", "| # | 条件 B | 条件 A |", "|---|---|---|"] + ["| %d | %d | %d |" % (t, per[t]["B"]["trans"], per[t]["A"]["trans"]) for t in (7, 8)]
    md += ["| 計 | %d | %d |" % (tB, tA), "", "規則による言葉：**%s**" % w2]
    json.dump({"pred1": {"n_B": nB, "n_A": nA, "word": w1}, "pred2": {"B": tB, "A": tA, "word": w2}, "per": per}, open(OUT + "/predictions.json", "w"), indent=1)
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables_A.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


# ---------------- §4 r_out ----------------
def m3_range(E):
    from scipy import ndimage as ndi
    cl = np.array(sorted({tuple(np.floor(np.asarray(c["rep"][:2]) / 0.25).astype(int)) for c in json.load(open(H + "/r66_data/cells_%s.json" % E))["cells"] if c["cls"] == "floor"}))
    lo = cl.min(0) * 0.25 - 1.0; shp = np.ceil(((cl.max(0) + 1) * 0.25 + 1.0 - lo) / 0.01).astype(int) + 1; m = np.zeros(shp, bool); n = int(round(0.25 / 0.01))
    for i, j in cl:
        a = np.floor((np.array([i, j]) * 0.25 - lo) / 0.01 + 1e-9).astype(int); m[a[0]:a[0] + n, a[1]:a[1] + n] = True
    dist = ndi.distance_transform_edt(~m) * 0.01

    def inside(xy):
        ij = np.floor((xy - lo) / 0.01).astype(int); ok = (ij >= 0).all(1) & (ij[:, 0] < shp[0]) & (ij[:, 1] < shp[1]); o = np.zeros(len(xy), bool); o[ok] = dist[ij[ok, 0], ij[ok, 1]] <= 0.35
        return o
    return inside


def rout_job(a):
    from regbim import io_utils, metrics
    from regbim.labels import CLASS_NAMES
    data, key, path_or_cfg, S = a
    if data.startswith("M3"):
        import r49_run as RR, r52_run as R52, r66_run as R66
        from r49_score import truth
        f, t = key[0], key[1]
        if data == "M3 R52":
            cfg = RR.config("real", t, "full") if f == "1p0" else R52.config(t, f)
        elif data == "M3 R66":
            cfg = R66.config(t, f)
        else:
            cfg = RR.config("real", t, "full"); cfg["source"] = dict(cfg["source"], mesh_path=path_or_cfg)
        src = io_utils.load_source_cloud(cfg); G = np.asarray(truth("real", t)[0]["1"]); Y = metrics.apply_sim3(G, src.points); ins = m3_range(t.split("__")[1])(Y[:, :2])
    else:
        src = io_utils.load_source_cloud({"source": {"type": "points_ply", "mesh_path": path_or_cfg}}); Y = metrics.apply_sim3(X.GC(), src.points); ins = X.inbox(Y, X.box("R2" if S == "R2d" else S))
    lab = np.asarray(src.labels)
    return {"data": data, "key": list(key), "n": int(len(Y)), "r_out": float((~ins).mean()),
            "r_out_by_class": {CLASS_NAMES[c]: (float((~ins[lab == c]).mean()) if (lab == c).any() else None) for c in range(len(CLASS_NAMES))},
            "n_by_class": {CLASS_NAMES[c]: int((lab == c).sum()) for c in range(len(CLASS_NAMES))}}


def rout():
    jobs, outc = [], {}
    r54 = {(r["f"], r["target"], r["k"]): r["main"]["class"] for r in json.load(open(H + "/r54_data/trials.json"))["rows"] if r["method"] == "full" and r["data"] == "real"}
    tail = json.load(open(H + "/r66_data/trials_tail.json"))["rows"]
    tg = ["%s__%s" % (s, e) for s in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d") for e in ("E2", "E3")]
    for t in tg:
        for f in ("0p2", "0p4", "0p6", "0p8", "1p0"):
            jobs.append(("M3 R52", (f, t), None, None)); outc[("M3 R52", f, t)] = Counter(r54[(f, t, k)] for k in range(10))
        for f in ("0p2", "0p4", "0p6", "0p8"):
            jobs.append(("M3 R66", (f, t), None, None)); outc[("M3 R66", f, t)] = Counter(r["class"] for r in tail if r["f"] == f and r["target"] == t)
    def add_cr(data, d, rows, skip=()):
        for (S, n) in sorted({(r["ref"], r["input"]) for r in rows}):
            if (S, n) in skip:
                continue
            jobs.append((data, (S, n), "%s/%s/inputs/%s_%s.ply" % (H, d, S, n), S)); outc[(data, S, n)] = Counter(r["class"] for r in rows if r["ref"] == S and r["input"] == n)
    add_cr("CRASLAB R68", "r68_data", json.load(open(H + "/r68_data/trials.json"))["rows"], skip={("R2", "q0p75_none"), ("R2", "q0p75_sim"), ("R2", "q1p0_none"), ("R2", "q1p0_sim")})
    add_cr("CRASLAB R69", "r69_data", json.load(open(H + "/r69_data/trials.json"))["rows"])
    add_cr("CRASLAB R72b", "r72_data", json.load(open(H + "/r72_data/trials.json"))["rows"])
    RS = H + "/r66_data/rescore"; resc = {}
    for fn in ("rescore.json", "rescore_c.json", "rescore_r75.json"):
        for r in json.load(open(RS + "/" + fn))["rows"]:
            if r["pair"] in ("A", "Ac", "r75") and r["cands"] == "M":
                resc.setdefault((r["ref"], r["cloud"]), []).append(r["top_ok"])
    for E in ("E2", "E3"):
        P = {"1": json.load(open("%s/added_A_%s.json" % (RS, E)))["paths"]["1"], "2": "%s/A_%s_cloud2.ply" % (RS, E)}
        P.update(json.load(open("%s/added_Ac_%s.json" % (RS, E)))["paths"]); P.update({c: "%s/A_%s_cloud%s.ply" % (RS, E, c) for c in ("8", "9", "10")})
        for c in ("1", "2", "6", "7", "8", "9", "10"):
            jobs.append(("M3 rescore A", ("cloud" + c, "m3_cor_c__" + E), P[c], None))
    print("rout jobs", len(jobs), flush=True)
    with Pool(10) as pool:
        res = pool.map(rout_job, jobs, chunksize=1)
    for r in res:
        if r["data"] == "M3 rescore A":
            v = resc.get((r["key"][1].split("__")[1], r["key"][0][5:]), []); r["n_trials"] = len(v); r["top_ok_M"] = int(sum(v))
        else:
            c = outc[(r["data"], *r["key"])]; r["n_trials"] = sum(c.values()); r["class"] = dict(c)
    json.dump({"rows": res}, open(OUT + "/rout.json", "w"), indent=1)
    md = ["#### 入力ごとの r_out と成功・段階の分類", "", "| データ | 入力 | 点 | r_out | 壁 | 床 | 天井 | 試行 | 成功 | 作成で失った | 選択で失った | 絞り込みで失った |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f3 = lambda v: "—" if v is None else "%.3f" % v
    for r in res:
        if r["data"] == "M3 rescore A":
            continue
        c = r["class"]; b = r["r_out_by_class"]
        md.append("| %s | %s | %d | %.3f | %s | %s | %s | %d | %d | %d | %d | %d |" % (r["data"], "・".join(r["key"]), r["n"], r["r_out"], f3(b["wall"]), f3(b["floor"]), f3(b["ceiling"]), r["n_trials"],
                                                                        c.get("success", 0), c.get("make", 0), c.get("select", 0), c.get("narrow", 0)))
    md += ["", "#### M3 組 A の採点のやり直しの点群", "", "| 参照 | 点群 | 点 | r_out | 壁 | 床 | 天井 | 候補 M で選ばれた候補が基準内 |", "|---|---|---|---|---|---|---|---|"]
    for r in res:
        if r["data"] == "M3 rescore A":
            b = r["r_out_by_class"]; md.append("| %s | %s | %d | %.3f | %s | %s | %s | %d / %d |" % (r["key"][1].split("__")[1], r["key"][0][5:], r["n"], r["r_out"], f3(b["wall"]), f3(b["floor"]), f3(b["ceiling"]), r["top_ok_M"], r["n_trials"]))
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables_rout.md", "w").write("\n".join(md) + "\n")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"M3 R52": "#0072B2", "M3 R66": "#56B4E9", "CRASLAB R68": "#D55E00", "CRASLAB R69": "#E69F00", "CRASLAB R72b": "#009E73"}
    for what, key in (("select", "lost at selection"), ("make", "lost at generation (make)")):
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for d, cc in col.items():
            x = [r for r in res if r["data"] == d and r["n_trials"]]
            ax.scatter([r["r_out"] for r in x], [r["class"].get(what, 0) / r["n_trials"] for r in x], s=22, c=cc, alpha=0.75, label="%s (%d inputs)" % (d, len(x)))
        ax.set_xlabel("r_out (fraction of source points outside the reference range, placed by ground truth)"); ax.set_ylabel("fraction of trials %s" % key)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=8); ax.set_title("r_out vs fraction %s (exploratory)" % key, fontsize=10)
        fig.tight_layout(); fig.savefig("%s/rout_%s.png" % (DIAG, what), dpi=120); plt.close(fig)
    print("\n".join(md[:12]))


if __name__ == "__main__":
    {"check": check, "run": run, "score": score, "rout": rout}[sys.argv[1]]()
