"""R74：標本化の乱数の種（seed）による揺れ（sni-slam の環境、ブランチ `exp/r74`）。**回す前に commit する。seed のほかは何も変えない。**

seed の渡し方（コードの変更なし）
- M3：source は `load_source_cloud`（slam_mesh、200,000 点）。config の `source.seed` を s にする（`io_utils._load_slam_mesh` が `sample_points_uniformly(..., seed=spec["seed"])` に渡す。R49 の config は 0）
- CRASLAB：入力の PLY を作り直す。R68・R69 の `prep` と同じ点の選び方（R1・S＋C は `r68.inputs_of` の SC、R2・q 0.75・q_N 1.0 は `r69.grid_mask`）で、
  200,000 点を選ぶ `default_rng` の種だけを s にする。参照・Ω_R・P は R69 の置き場所のもの（R68 から写したもの）。今までの記録はどちらも R69 の `results/`
§2 の確かめ：seed 0 で作り直した CRASLAB の PLY が R68・R69 の PLY と同じ（点・色）。seed 0 で回した T_est が今までの記録とビットで同じ（M3：cor_c `tail_f0p6`・E2 の k 0〜9、
  CRASLAB：R1・S＋C の k 0〜9。今までの記録は R69 の `results/R1_SC.json`）。採点のやり直しの seed 0 が R66b・R66c の採点と同じ
§3-1 採点のやり直し：`r66b_rescore.score_job` と同じ手順（点群の読み込みの seed だけを s に）。組 A は点群 1・2（R66b）・6・7（R66c）× 候補 L・M、
  組 B は点群 1〜5（R66b、4 は E2 だけ）× 候補 L。E2・E3 × k 0〜9 × seed 0〜9
§3-2 位置合わせ：M3 は `r66_run.job_run` と同じ（`r66_run.config` の source.seed だけ s）、CRASLAB は `r68.job` と同じ（入力の PLY だけ seed s のもの）。seed 1〜4。
  段階の分類・最後の 4 候補に基準内があるか・R71 の種類（`r71.decompose`・`r71.kind`、中心は R71 と同じ）
出力：`~/rizu/r74_data/`（`rescore.json`・`check.json`・`results/`・`trials.json`）、表 `Registration/output/diag/r74/tables.md`
使い方：python r74.py check ／ rescore ／ run ／ score
"""
import copy, json, os, sys, time
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r60", "Registration/scripts/r66", "Registration/scripts/r67",
          "Registration/scripts/r68", "Registration/scripts/r69", "Registration/scripts/r71"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r74_data"; DIAG = "Registration/output/diag/r74"; SEEDS_RUN = [1, 2, 3, 4]
M3T = [("0p6", "m3_cor_c__E2"), ("0p6", "m3_cor_c__E3"), ("0p8", "m3_cor_c__E2"), ("0p8", "m3_cor_c__E3")]
CRT = [("R1", "SC", H + "/r69_data"), ("R2", "q0p75_n1p0", H + "/r69_data")]   # R1・S＋C は R69 の「R1 の残り」で回した（入力は R68 の PLY を写したもの）


# ---------------- CRASLAB の入力 ----------------
def cr_inputs(seeds):
    import open3d as o3d
    import r69 as R9
    from regbim.labels import LABEL_COLORS, NAME_TO_ID
    from r67_align import read_ply
    import r67_trial as TR
    os.makedirs(OUT + "/inputs", exist_ok=True); os.makedirs(OUT + "/refs", exist_ok=True)
    P, L = read_ply(); G = X.GC(); Y = P @ G[:3, :3].T + G[:3, 3]
    lab = np.array([NAME_TO_ID[TR.MAP[x]] if x in TR.MAP else NAME_TO_ID["background"] for x in range(64)])[L]
    masks = {("R1", "SC"): X.inputs_of("R1", Y)["SC"], ("R2", "q0p75_n1p0"): R9.grid_mask("R2", "0p75", "1p0", Y)}
    same = {}
    for S, n, src in CRT:
        import shutil
        for f in ("refs/%s.npz" % S, "refs/omega_%s.npy" % S):
            shutil.copy("%s/%s" % (src, f), "%s/%s" % (OUT, f))
        shutil.copy(src + "/P.npy", OUT + "/P.npy")
        ii = np.where(masks[(S, n)])[0]
        for s in seeds:
            sel = np.sort(np.random.default_rng(s).choice(ii, min(200000, len(ii)), replace=False))
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[sel])); pc.colors = o3d.utility.Vector3dVector(LABEL_COLORS[lab[sel]] / 255.0)
            o3d.io.write_point_cloud("%s/inputs/%s_%s_s%d.ply" % (OUT, S, n, s), pc)
        A = o3d.io.read_point_cloud("%s/inputs/%s_%s_s0.ply" % (OUT, S, n)); B = o3d.io.read_point_cloud("%s/inputs/%s_%s.ply" % (src, S, n))
        same["%s|%s" % (S, n)] = bool(np.array_equal(np.asarray(A.points), np.asarray(B.points)) and np.array_equal(np.asarray(A.colors), np.asarray(B.colors)))
    assert np.array_equal(np.load(H + "/r68_data/P.npy"), np.load(H + "/r69_data/P.npy"))
    return same


# ---------------- 位置合わせ ----------------
_C = {}


def job_m3(a):
    import r66_run as R66
    from regbim import io_utils
    from regbim.methods import get_method
    import r49_run as RR
    f, t, k, s = a
    if (f, t, s) not in _C:
        cfg = R66.config(t, f); cfg["source"] = dict(cfg["source"], seed=s); _C.clear(); _C[(f, t, s)] = (io_utils.load_source_cloud(cfg), io_utils.load_reference_cloud(cfg), cfg)
    src, dst, cfg = _C[(f, t, s)]; P = RR.perturbations("real", t)[k]
    t0 = time.perf_counter(); T, d = R66.register(get_method("proposed"), src, dst, cfg, P); dt = time.perf_counter() - t0
    return a, {"T_est": T.tolist(), "P": P.tolist(), "time_s": dt, "diag": d, "seed": s}


def job_cr(a):
    S, n, k, s = a; X.OUT = OUT
    b, r = X.job((S, "%s_s%d" % (n, s), k)); r["seed"] = s; return a, r


def dispatch(a):
    return job_m3(a) if a[0] in ("0p6", "0p8") else job_cr(a)


def run_jobs(jobs, npar=10):
    os.makedirs(OUT + "/results", exist_ok=True); done = {}
    p = OUT + "/results/runs.json"
    if os.path.exists(p):
        done = json.load(open(p))
    todo = [a for a in jobs if "|".join(map(str, a)) not in done]; print("todo", len(todo), flush=True); t0 = time.time()
    with Pool(npar) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(dispatch, todo, chunksize=1)):
            done["|".join(map(str, a))] = r; json.dump(done, open(p, "w"))
            print("done", i + 1, len(todo), a, "%.0fs" % r["time_s"], "elapsed %.0fs" % (time.time() - t0), flush=True)
    return done


def check():
    """§2：CRASLAB の seed 0 の PLY の一致、seed 0 の位置合わせ 20 試行のビット一致"""
    same = cr_inputs(range(0, 5))
    jobs = [("0p6", "m3_cor_c__E2", k, 0) for k in range(10)] + [("R1", "SC", k, 0) for k in range(10)]
    done = run_jobs(jobs)
    res = {"ply_equal_seed0": same, "trials": []}
    for a in jobs:
        r = done["|".join(map(str, a))]
        old = (json.load(open(H + "/r66_data/results/tail_f%s/%s.json" % (a[0], a[1])))["rows"][str(a[2])] if a[0] in ("0p6", "0p8")
               else json.load(open(H + "/r69_data/results/%s_%s.json" % (a[0], a[1])))["rows"][str(a[2])])
        d = float(np.abs(np.asarray(r["T_est"]) - np.asarray(old["T_est"])).max())
        res["trials"].append({"job": list(a), "bit_equal": bool(np.array_equal(np.asarray(r["T_est"]), np.asarray(old["T_est"]))), "max_diff": d,
                              "P_equal": bool(np.array_equal(np.asarray(r["P"]), np.asarray(old["P"])))})
    res["n_bit_equal"] = sum(t["bit_equal"] for t in res["trials"]); json.dump(res, open(OUT + "/check.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "trials"}), "S2", "STOP" if res["n_bit_equal"] < 20 or not all(same.values()) else "ok")


def run():
    jobs = [(f, t, k, s) for s in SEEDS_RUN for f, t in M3T for k in range(10)] + [(S, n, k, s) for s in SEEDS_RUN for S, n, _ in CRT for k in range(10)]
    run_jobs(jobs)


# ---------------- 採点のやり直し ----------------
def score_job(a):
    """r66b_rescore.score_job と同じ（点群の読み込みの seed だけ s）"""
    import r66b_rescore as R
    import r49_run as RR
    from regbim import io_utils, metrics, preprocess
    from r49_score import truth
    from r41_rescore import per_trial
    pair, E, cid, s = a
    scan = R.PAIRS[pair][0]; t = scan + "__" + E
    info = json.load(open("%s/added_%s_%s.json" % (R.OUT, "Ac" if cid in ("6", "7") else pair, E)))
    cfg = RR.config("real", t, "full"); cfg["source"] = dict(cfg["source"], mesh_path=info["paths"][cid], seed=s)
    src = io_utils.load_source_cloud(cfg); dst = io_utils.load_reference_cloud(cfg); dp = preprocess.prepare(dst, cfg)
    th = float(cfg["semantic_icp"]["max_corr_dist"]); Gs, om, _ = truth("real", t); G = Gs["1"]
    recL = json.load(open(R.PAIRS[pair][3] % t))["rows"]; recM = json.load(open(R.PAIRS[pair][4] % t))["rows"]
    out = []
    for k in range(10):
        P = np.asarray(recL[str(k)]["P"]); sp = preprocess.prepare(metrics.transform_cloud(src, P), cfg)
        for cs, rec in (("L", recL[str(k)]), ("M", recM[str(k)])):
            if pair == "B" and cs == "M":
                continue
            Ts = rec["diag"]["after_icp"]; sc = np.array([float(metrics.class_inlier_ratio(sp, dp, np.asarray(T), th)) for T in Ts])
            es = [per_trial(np.asarray(T), P, G, om, None) for T in Ts]; ok = [bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0) for e in es]
            o = np.argsort(-sc, kind="stable"); top = int(o[0]); okm = [sc[i] for i in range(4) if ok[i]]; ngm = [sc[i] for i in range(4) if not ok[i]]
            out.append({"pair": pair, "ref": E, "cloud": cid, "cands": cs, "k": k, "seed": s, "scores": sc.tolist(), "ok": ok, "top": top, "top_ok": ok[top],
                        "drho": float(sc[o[0]] - sc[o[1]]), "ok_minus_notok": (float(max(okm) - max(ngm)) if okm and ngm else None)})
    return out


def rescore():
    jobs = []
    for s in range(10):
        for E in ("E2", "E3"):
            jobs += [("A", E, c, s) for c in ("1", "2", "6", "7")]
            jobs += [("B", E, c, s) for c in (("1", "2", "3", "4", "5") if E == "E2" else ("1", "2", "3", "5"))]
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    with Pool(10) as pool:
        rows = [r for part in pool.imap_unordered(score_job, jobs, chunksize=1) for r in part]
    old = {}
    for fn in ("rescore.json", "rescore_c.json"):
        for r in json.load(open(H + "/r66_data/rescore/" + fn))["rows"]:
            old[("A" if r["pair"] in ("A", "Ac") else r["pair"], r["ref"], r["cloud"], r["cands"], r["k"])] = r
    chk = {"n": 0, "score_equal": 0, "top_equal": 0, "max_diff": 0.0}
    for r in rows:
        if r["seed"] == 0:
            o = old[(r["pair"], r["ref"], r["cloud"], r["cands"], r["k"])]; d = max(abs(a - b) for a, b in zip(r["scores"], o["scores"]))
            chk["n"] += 1; chk["score_equal"] += int(d == 0); chk["top_equal"] += int(r["top"] == o["top"]); chk["max_diff"] = max(chk["max_diff"], d)
    json.dump({"rows": rows, "check_seed0": chk}, open(OUT + "/rescore.json", "w"), indent=1)
    print("rescore", len(rows), "%.0fs" % (time.time() - t0), "seed0 check", chk, "S2", "STOP" if chk["top_equal"] < chk["n"] or chk["score_equal"] < chk["n"] else "ok")


# ---------------- 集計 ----------------
def q3(v, f="%.4f"):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return "—" if not v else (f + "〔" + f + ", " + f + "〕") % (np.median(v), np.percentile(v, 25), np.percentile(v, 75))


def score():
    from collections import Counter
    from r60_rescore import stages_row, ev
    from r49_score import truth
    import r71 as R71
    md = []
    R = json.load(open(OUT + "/rescore.json")); rows = R["rows"]
    md += ["#### §3-1 採点のやり直し：選ばれた候補が基準内の数（seed ごと、10 試行あたり）と、100（10 seed × 10 k）あたり", "",
           "| 組 | 参照 | 点群 | 候補 | seed 0〜9 | 計 / 100 | 基準内の最高 − 基準外の最高（seed をまたいだ中央値〔25%, 75%〕） | Δρ |", "|---|---|---|---|---|---|---|---|"]
    for pair, clouds, cands in (("A", ("1", "2", "6", "7"), ("L", "M")), ("B", ("1", "2", "3", "4", "5"), ("L",))):
        for E in ("E2", "E3"):
            for c in clouds:
                for cs in cands:
                    x = [r for r in rows if r["pair"] == pair and r["ref"] == E and r["cloud"] == c and r["cands"] == cs]
                    if not x:
                        continue
                    per = [sum(r["top_ok"] for r in x if r["seed"] == s) for s in range(10)]
                    md.append("| %s | %s | %s | %s | %s | %d | %s | %s |" % (pair, E, c, cs, " ".join(map(str, per)), sum(per), q3([r["ok_minus_notok"] for r in x]), q3([r["drho"] for r in x])))
    md += ["", "seed 0 と R66b・R66c の照合：%s" % json.dumps(R["check_seed0"]), ""]
    # §3-2
    runs = json.load(open(OUT + "/results/runs.json")); C = R71.m3_centers(); CC = R71.cr_centers(); GC = X.GC(); trows = []

    def okv(e):
        return bool(e["v"] and e["eR"] < 45 and e["EO"] < 1.0)

    def one(tgt, s, k, r, G, om, c):
        d = r["diag"]; P = np.asarray(r["P"])
        row = stages_row({"gen": d["gen"], "short": d["short"], "pre": d["selected_pre_icp"], "after": d["after_icp"]}, r["T_est"], P, G, om, None)
        fl = [any(okv(ev(np.asarray(T), P, G, om, None)) for T in d[st]) for st in ("gen", "short", "after_icp")] + [okv(row["final"])]
        cls = "success" if fl[3] else (["make", "short", "narrow"][fl.index(False)] if False in fl[:3] else "select")
        E = np.asarray(r["T_est"]) @ np.linalg.inv(G @ np.linalg.inv(P)); sc_, tilt, yaw, dd = R71.decompose(E, c)
        return {"target": tgt, "seed": s, "k": k, "class": cls, "gsaf": fl, "after_has_ok": fl[2], "success": fl[3], "eO": row["final"]["EO"],
                "kind": None if fl[3] else R71.kind(tilt, yaw, float(np.hypot(*dd))), "yaw": yaw, "tilt": tilt, "d": float(np.hypot(*dd))}
    for f, t in M3T:
        Gs, om, _ = truth("real", t); G = np.asarray(Gs["1"]); c = C[t.split("__")[1]]; tgt = "M3|%s|%s" % (f, t)
        rec0 = json.load(open(H + "/r66_data/results/tail_f%s/%s.json" % (f, t)))["rows"]
        for k in range(10):
            trows.append(one(tgt, 0, k, rec0[str(k)], G, om, c))
            for s in SEEDS_RUN:
                trows.append(one(tgt, s, k, runs["%s|%s|%d|%d" % (f, t, k, s)], G, om, c))
    for S, n, src in CRT:
        om = np.load("%s/refs/omega_%s.npy" % (OUT, S)); c = CC[S]; tgt = "CRASLAB|%s|%s" % (S, n); rec0 = json.load(open("%s/results/%s_%s.json" % (src, S, n)))["rows"]
        for k in range(10):
            trows.append(one(tgt, 0, k, rec0[str(k)], GC, om, c))
            for s in SEEDS_RUN:
                trows.append(one(tgt, s, k, runs["%s|%s|%d|%d" % (S, n, k, s)], GC, om, c))
    json.dump({"rows": trows}, open(OUT + "/trials.json", "w"), indent=1, default=float)
    KJ = {"tilt": "傾き", "trans": "平行移動", "180_here": "180°・その場", "180_shift": "180°・ずれあり", "90": "90°", "other": "その他"}
    md += ["#### §3-2 位置合わせの回し直し（seed 0 は今までの記録）", "",
           "| 対象 | seed | 成功 | 分類（成功/作成/短い ICP/絞り込み/選択） | N_fail / N_a | 失敗の種類（R71） |", "|---|---|---|---|---|---|"]
    tg = []
    for r in trows:
        if r["target"] not in tg:
            tg.append(r["target"])
    for t in tg:
        for s in [0] + SEEDS_RUN:
            x = [r for r in trows if r["target"] == t and r["seed"] == s]; c = Counter(r["class"] for r in x); na = [r for r in x if r["after_has_ok"]]
            kd = Counter(r["kind"] for r in x if r["kind"])
            md.append("| %s | %d | %d / 10 | %s | %d / %d | %s |" % (t.replace("|", "・"), s, c.get("success", 0), " / ".join(str(c.get(k, 0)) for k in ("success", "make", "short", "narrow", "select")),
                                                              sum(not r["success"] for r in na), len(na), "・".join("%s %d" % (KJ[k], v) for k, v in kd.items()) or "—"))
    md += ["", "#### §3-2 k ごとの成否（T = 成功）と、seed 0〜4 の間で成否が変わった k の数", "", "| 対象 | k 0〜9 の成否（seed 0 / 1 / 2 / 3 / 4） | 成否が変わった k | 最後の 4 候補の基準内の有無が変わった k |", "|---|---|---|---|"]
    for t in tg:
        cols = []; nchg = 0; nchg_a = 0
        for k in range(10):
            v = [next(r for r in trows if r["target"] == t and r["seed"] == s and r["k"] == k) for s in [0] + SEEDS_RUN]
            cols.append("k%d %s" % (k, "".join("T" if r["success"] else "F" for r in v))); nchg += len({r["success"] for r in v}) > 1; nchg_a += len({r["after_has_ok"] for r in v}) > 1
        md.append("| %s | %s | %d | %d |" % (t.replace("|", "・"), " ".join(cols), nchg, nchg_a))
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    {"check": check, "rescore": rescore, "run": run, "score": score}[sys.argv[1]]()
