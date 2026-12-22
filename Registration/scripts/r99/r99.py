"""R99：S3 を絞り込み（向きごとの種の選択）と最後の選択に入れて最後まで回す（sni-slam の環境、ブランチ `exp/r99`、`exp/r98` から）。**回す前に commit する。**

条件（指示書 §2、回す前に固定）
  A：絞り込み S0・選択 S0（記録）。B：絞り込み S0・選択 S3（R98 §2 の記録、回し直さない）。C：絞り込み S3・選択 S3（ここで回す）
S3：R98 §2-1・`r98.py` の `ref_range`・`scores_of` と同じ定義（`s3_score` は `scores_of` の S1 と p_out の部分だけを写した）。範囲は参照（前処理の前）だけから作る。
  G は得点の計算に渡さない（`s3_score` の引数は source・参照・T・閾値だけ。範囲 `RANGE` は `r98.ref_range(dst)` で参照だけから作る）
差し替え（既定の動作は変えない。外側から差し替える）
  絞り込み：`proposed._plan_correlate_seeds` を `seeds_fn` に差し替える。中身は元の関数を写したもの（候補の生成 K = 4・短い ICP の設定・向きごとに得点の最大〔同点は前〕）で、
    向きごとの選択に使う得点だけを `SCORER["prune"]`（S0 ＝ `metrics.class_inlier_ratio`、または S3）にした。記録の `score_short` は従来どおり S0 で残す
  選択：`proposed.class_inlier_ratio`（register の中で通常の ICP の後に呼ばれる、`proposed.py` の select）を `SCORER["select"]` に差し替える。
    plan_correlate の経路でこの名前を呼ぶのは最後の選択だけ（ほかは plane_match の経路と `_plan_correlate_seeds` の中で、どちらも通らない／差し替え済み）。`score > best_score` なので同点は前
作成（相関）・短い ICP・通常の ICP・前処理・入力・P・seed は記録と同じ（`r79.setup`）
使い方：python r99.py check（S0 を口に入れて 2 条件、記録の T_est と照合）／ one（C を 1 条件 10 試行）／ run [並列数]（C を全 1,570 試行）／ timing [並列数]（A と C を試行 0 で 137 本）
出力：`~/rizu/r99_data/`、Vault `Reports/assets/r99/`
"""
import copy, json, os, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.join(os.path.expanduser("~/rizu/SNI-SLAM"), "Registration/scripts/r98"))
import r98 as R98                                               # noqa: E402  （r79_key・score_targets・ref_range、sys.path の設定も共通）

H = R98.H; OUT = H + "/r99_data"; OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r99"
SCORER = {"prune": "S0", "select": "S0"}
RANGE = {"r": None}
T_S3 = {"t": 0.0, "n": 0}


def s3_score(src, dst, T, thresh):
    """S3 ＝ S1 − p_out（`r98.scores_of` と同じ）。src は P で動かし前処理した source、dst は前処理した参照"""
    import r79
    from regbim import metrics
    t0 = time.perf_counter()
    inside_xy, z0, z1, _ = RANGE["r"]
    T = np.asarray(T, dtype=np.float64)
    moved = metrics.apply_sim3(T, src.points)
    ixy = inside_xy(moved[:, :2]); ins = ixy & (moved[:, 2] >= z0) & (moved[:, 2] <= z1)
    s1 = float(metrics.class_inlier_ratio(r79.subset(src, ins), dst, T, thresh)) if ins.any() else 0.0
    s3 = s1 - float((~ixy).mean())
    T_S3["t"] += time.perf_counter() - t0; T_S3["n"] += 1
    return s3


def scorer(name):
    from regbim import metrics
    return s3_score if name == "S3" else metrics.class_inlier_ratio


def seeds_fn(src_p, dst_p, rotations, cfg, pcfg):
    """`proposed._plan_correlate_seeds` を写し、向きごとの選択の得点だけを SCORER["prune"] にしたもの"""
    from regbim import plan_correlate as _plan_corr
    from regbim.labels import NAME_TO_ID
    from regbim.metrics import class_inlier_ratio
    from regbim.semantic_icp import semantic_icp as _sicp
    cands, diag = _plan_corr.generate_candidates(src_p.points, src_p.labels, src_p.normals, dst_p.points, dst_p.labels, dst_p.normals,
                                                 rotations, NAME_TO_ID, pcfg.get("plan_correlate") or {})
    thresh = float(cfg["semantic_icp"]["max_corr_dist"]); refined = []; sel = scorer(SCORER["prune"])
    for c in cands:
        T = np.asarray(c["T"], dtype=np.float64)
        for d in (1.0, 0.5):
            c2 = {**cfg, "semantic_icp": {**cfg["semantic_icp"], "max_corr_dist": d, "tukey_c": d, "max_iter": 10}}
            T = _sicp(src_p, dst_p, T, c2, rotation_fixed=True)
        _ss = float(class_inlier_ratio(src_p, dst_p, T, thresh))
        _sp = _ss if SCORER["prune"] == "S0" else float(sel(src_p, dst_p, T, thresh))
        refined.append({**c, "T_short": T, "score_short": _ss, "score_prune": _sp})
    best_per_yaw = {}
    for r in refined:
        k = r["yaw_index"]
        if k not in best_per_yaw or r["score_prune"] > best_per_yaw[k]["score_prune"]:
            best_per_yaw[k] = r
    picked = [best_per_yaw[k] for k in sorted(best_per_yaw)]
    diag["n_after_short"] = len(refined); diag["n_to_normal"] = len(picked)
    diag["stage_candidates"] = [{"cand_id": r["cand_id"], "yaw_index": r["yaw_index"], "scale": r["scale"], "shift_xy": r["shift_xy"], "dz": r["dz"],
                                 "score_h": r["score_h"], "score_short": r["score_short"], "score_prune": r["score_prune"],
                                 "T_gen": np.asarray(r["T"], dtype=np.float64).tolist(), "T_short": np.asarray(r["T_short"], dtype=np.float64).tolist()} for r in refined]
    diag["picked_cand_id"] = [r["cand_id"] for r in picked]
    seeds = [(r["T_short"], np.asarray(r["T"], dtype=np.float64)[:3, :3] / r["scale"]) for r in picked]
    return seeds, diag


def install(prune, select):
    import regbim.methods.proposed as PR
    if "_orig" not in RANGE:
        RANGE["_orig"] = (PR._plan_correlate_seeds, PR.class_inlier_ratio)
    if prune is None:      # 元に戻す（A の時間を測るため）
        PR._plan_correlate_seeds, PR.class_inlier_ratio = RANGE["_orig"]; return
    SCORER["prune"], SCORER["select"] = prune, select
    PR._plan_correlate_seeds = seeds_fn
    PR.class_inlier_ratio = scorer(select)


def run_trial(cfg, src, dst, P):
    from regbim import metrics
    from regbim.methods import get_method
    c2 = copy.deepcopy(cfg); c2.setdefault("diagnostics", {}); c2["diagnostics"].update({"record_yaw": True, "record_stages": True})
    meth = get_method("proposed"); T_S3["t"] = 0.0; T_S3["n"] = 0; t0 = time.perf_counter(); err = None
    try:
        T = np.asarray(meth.register(metrics.transform_cloud(src, P), dst, c2), dtype=np.float64)
    except Exception as e:                                     # noqa: BLE001  失敗として数える
        return {"error": "%s: %s" % (type(e).__name__, e), "time_s": time.perf_counter() - t0}
    dt = time.perf_counter() - t0
    pd, yd, sd = meth.last_plan_diag, meth.last_yaw_diag, meth.last_stage_diag
    return {"T_est": T.tolist(), "time_s": dt, "t_s3": T_S3["t"], "n_s3": T_S3["n"],
            "gen": [x["T_gen"] for x in pd["stage_candidates"]], "short": [x["T_short"] for x in pd["stage_candidates"]],
            "score_short": [x["score_short"] for x in pd["stage_candidates"]], "score_prune": [x.get("score_prune") for x in pd["stage_candidates"]],
            "yaw": [x["yaw_index"] for x in pd["stage_candidates"]], "picked_cand_id": pd.get("picked_cand_id"),
            "selected_pre_icp": sd["seeds"], "after_icp": yd["candidate_T"], "scores": yd["candidate_scores"]}


def cond_job(a):
    import r79
    d79, key, tag, mode = a
    out_p = "%s/%s/%s_%s.json" % (OUT, mode, d79.replace(" ", "_"), "_".join(key))
    if os.path.exists(out_p):
        return out_p
    cfg, src, dst, recs, G, om, inside, c = r79.setup(d79, key)
    RANGE["r"] = R98.ref_range(dst)
    ks = range(10)
    if mode == "check":
        install("S0", "S0")
    elif mode == "C":
        install("S3", "S3")
    rows = {}
    for k in ks:
        r = recs[str(k)]; P = np.asarray(r["P"])
        if mode == "timing":
            install(None, None); a_ = run_trial(cfg, src, dst, P)
            install("S3", "S3"); c_ = run_trial(cfg, src, dst, P)
            rows[str(k)] = {"A_time_s": a_["time_s"], "C_time_s": c_["time_s"], "C_t_s3": c_.get("t_s3"), "C_n_s3": c_.get("n_s3"),
                            "A_T_eq_record": bool("T_est" in a_ and np.array_equal(np.asarray(a_["T_est"]), np.asarray(r["T_est"])))}
            break
        res = run_trial(cfg, src, dst, P); rd = r["diag"]
        if "T_est" in res:
            res["check"] = {"T_maxdiff_vs_record": float(np.abs(np.asarray(res["T_est"]) - np.asarray(r["T_est"])).max()),
                            "gen_maxdiff": float(np.abs(np.asarray(res["gen"]) - np.asarray(rd["gen"])).max()),
                            "short_maxdiff": float(np.abs(np.asarray(res["short"]) - np.asarray(rd["short"])).max())}
        rows[str(k)] = res
        print("done", mode, d79, key, k, res.get("check"), "%.0fs" % res["time_s"], flush=True)
        if mode == "check" and k >= 1:
            break
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    json.dump({"tag": tag, "mode": mode, "range": RANGE["r"][3], "rows": rows}, open(out_p, "w"))
    return out_p


def targets():
    return R98.score_targets()       # 表 4 の 137 条件と R72b の 20 条件（R98 §2 と同じ並び）


if __name__ == "__main__":
    cmd = sys.argv[1]; npar = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    T_ = targets()
    if cmd == "check":      # S0 を口に入れて 2 条件（Building A・CRASLAB 各 1）、各 2 試行
        bA = next(t for t in T_ if t[0] == "M3 R52" and t[1][0] != "1p0"); cR = next(t for t in T_ if t[0] == "CRASLAB R69")
        for t in (bA, cR):
            print(cond_job(t + ("check",)))
    elif cmd == "one":
        print(cond_job(T_[0] + ("C",)))
    elif cmd in ("run", "timing"):
        jobs = [t + ("C" if cmd == "run" else "timing",) for t in T_ if cmd == "run" or t[2] == "table4"]
        t0 = time.time()
        with Pool(npar) as pool:
            for i, p in enumerate(pool.imap_unordered(cond_job, jobs, chunksize=1)):
                print("cond", i + 1, len(jobs), p, "%.0fs" % (time.time() - t0), flush=True)
