"""R98：(1) 候補の上限（C1）、(2) 評価用の配置を使わない採点（C2）（sni-slam の環境、ブランチ `exp/r98`、`exp/r97` から）。**回す前に commit する。**

(1) 1-0 の確かめ：上限 4 で切る前の候補の順位・変換は記録に無い（記録の diag は向きごとに先頭 4 の 16 候補の gen・short だけ）。
  → 作成の段階を上限 K = 8・16・32（`plan_correlate.per_yaw_coarse`）で回し直す。入力・摂動・ほかの設定は表 4 の記録と同じ。短い ICP を回す。
  絞り込み（向きごとに短い ICP の得点が最高の 1 つ）・通常の ICP・選択は今のまま（`proposed.register` のまま）。
  計算の仕方（同じ結果になる短縮）：向きごとの候補は「重複を除いて並べた列の先頭 K 個」（`plan_correlate.generate_candidates` の `per_yaw[:K]`）で、並べ方と重複除去は K に依らない。
  短い ICP は候補ごとに独立。そこで試行ごとに K = 32 で一度だけ候補を作って全候補に短い ICP をかけ、K ごとに向きごとの先頭 K 個に切り詰めて
  `proposed._plan_correlate_seeds` と同じ規則（向きごとに score_short の最大、同点は前）で種を選び、`register` の残り（通常の ICP・選択）は本物を回す。
  `_plan_correlate_seeds` の中身（候補の生成・短い ICP の設定・種の選び方）は `regbim/methods/proposed.py` を写した。
  確かめ：K = 4 で、記録の T_est・diag（gen・short・after_icp・scores）とビット一致すること（全 1,370 試行）。
  1 試行の時間：K ごとに 相関の時間 + 先頭 K 個の短い ICP の時間の和 + register の残りの時間（K ごとに測る）。
使い方：python r98.py budget [並列数] ／ budget_tables
出力：`~/rizu/r98_data/budget/<data>_<src>_<a1>_<a2>.json`、Vault `Reports/assets/r98/`
"""
import json, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52", "Registration/scripts/r60", "Registration/scripts/r66",
          "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r71", "Registration/scripts/r72", "Registration/scripts/r76",
          "Registration/scripts/r79", "Registration/scripts/r85"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402
import r85                                                      # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r98_data"; OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r98"
KMAX = int(os.environ.get("R98_KMAX", "32"))           # 2026-12-21：上限 32 は全試行で約 38 時間の見込み（1 条件の試しから）。指示書 §1 に従い 16 で回す（R98_KMAX=16）
KS = tuple(k for k in (4, 8, 16, 32) if k <= KMAX)
BOUNDS = {"main": (45.0, 1.0), "strict": (10.0, 0.3)}


def r79_key(data, w, x1, x2):
    """r85.files() の組 → r79.setup の (data, key)"""
    if data == "M3":
        return ("M3 R52" if w == "head" else "M3 R66"), (x1, x2)
    return ("CRASLAB R69" if w == "r69" else "CRASLAB R68"), (x1, x2)


# ---------------- 上限 K の種（`proposed._plan_correlate_seeds` を写し、K = 32 の結果を切り詰める） ----------------
_CACHE = {}


def build_kmax(src_p, dst_p, rotations, cfg, pcfg):
    from regbim import plan_correlate as _plan_corr
    from regbim.labels import NAME_TO_ID
    from regbim.metrics import class_inlier_ratio
    from regbim.semantic_icp import semantic_icp as _sicp
    t0 = time.perf_counter()
    pc = dict(pcfg.get("plan_correlate") or {}, per_yaw_coarse=KMAX)
    cands, diag = _plan_corr.generate_candidates(src_p.points, src_p.labels, src_p.normals, dst_p.points, dst_p.labels, dst_p.normals, rotations, NAME_TO_ID, pc)
    t_corr = time.perf_counter() - t0
    thresh = float(cfg["semantic_icp"]["max_corr_dist"]); refined = []
    for c in cands:
        t1 = time.perf_counter(); T = np.asarray(c["T"], dtype=np.float64)
        for d in (1.0, 0.5):
            c2 = {**cfg, "semantic_icp": {**cfg["semantic_icp"], "max_corr_dist": d, "tukey_c": d, "max_iter": 10}}
            T = _sicp(src_p, dst_p, T, c2, rotation_fixed=True)
        _ss = float(class_inlier_ratio(src_p, dst_p, T, thresh))
        refined.append({**c, "T_short": T, "score_short": _ss, "t_short": time.perf_counter() - t1})
    # 向きごとの順位（generate_candidates は向きごとに順位の順で並べる）
    rank = Counter();
    for r in refined:
        r["rank_in_yaw"] = rank[r["yaw_index"]]; rank[r["yaw_index"]] += 1
    return {"refined": refined, "diag": diag, "t_corr": t_corr}


def seeds_for_k(state, K):
    refined = [r for r in state["refined"] if r["rank_in_yaw"] < K]
    best = {}
    for r in refined:
        k = r["yaw_index"]
        if k not in best or r["score_short"] > best[k]["score_short"]:
            best[k] = r
    picked = [best[k] for k in sorted(best)]
    diag = {k: v for k, v in state["diag"].items() if k not in ("per_yaw", "n_candidates")}
    diag["per_yaw"] = [dict(d, n_kept=min(d["n_after_dedup"], K)) for d in state["diag"]["per_yaw"]]
    diag["n_candidates"] = len(refined); diag["n_after_short"] = len(refined); diag["n_to_normal"] = len(picked)
    diag["stage_candidates"] = [{"cand_id": r["cand_id"], "yaw_index": r["yaw_index"], "rank_in_yaw": r["rank_in_yaw"], "scale": r["scale"], "shift_xy": r["shift_xy"], "dz": r["dz"],
                                 "score_h": r["score_h"], "score_short": r["score_short"], "T_gen": np.asarray(r["T"], dtype=np.float64).tolist(),
                                 "T_short": np.asarray(r["T_short"], dtype=np.float64).tolist()} for r in refined]
    diag["t_short_sum"] = float(sum(r["t_short"] for r in refined))
    seeds = [(r["T_short"], np.asarray(r["T"], dtype=np.float64)[:3, :3] / r["scale"]) for r in picked]
    return seeds, diag


def patched_seeds(src_p, dst_p, rotations, cfg, pcfg):
    K = int((pcfg.get("plan_correlate") or {}).get("per_yaw_coarse", 4))
    key = _CACHE["key"]
    if _CACHE.get("built") != key:
        _CACHE["state"] = build_kmax(src_p, dst_p, rotations, cfg, pcfg); _CACHE["built"] = key
    return seeds_for_k(_CACHE["state"], K)


def budget_job(a):
    import copy
    import r79
    from regbim import metrics
    from regbim.methods import get_method
    import regbim.methods.proposed as PR
    PR._plan_correlate_seeds = patched_seeds
    data, w, x1, x2, path = a
    out_p = "%s/budget/%s_%s_%s_%s.json" % (OUT, data, w, x1, x2)
    if os.path.exists(out_p):
        return out_p
    d79, key = r79_key(data, w, x1, x2)
    cfg, src, dst, recs, G, om, inside, c = r79.setup(d79, key)
    rows = {}
    for k in range(10):
        r = recs[str(k)]; P = np.asarray(r["P"]); _CACHE["key"] = (a, k); res = {}
        for K in KS:
            c2 = copy.deepcopy(cfg); c2.setdefault("diagnostics", {}); c2["diagnostics"].update({"record_yaw": True, "record_stages": True})
            c2.setdefault("proposed", {}).setdefault("plan_correlate", {})["per_yaw_coarse"] = K
            meth = get_method("proposed"); t0 = time.perf_counter()
            T = np.asarray(meth.register(metrics.transform_cloud(src, P), dst, c2), dtype=np.float64); dt = time.perf_counter() - t0
            pd, yd, sd = meth.last_plan_diag, meth.last_yaw_diag, meth.last_stage_diag
            res[str(K)] = {"T_est": T.tolist(), "gen": [x["T_gen"] for x in pd["stage_candidates"]], "short": [x["T_short"] for x in pd["stage_candidates"]],
                           "score_short": [x["score_short"] for x in pd["stage_candidates"]], "yaw": [x["yaw_index"] for x in pd["stage_candidates"]],
                           "rank": [x["rank_in_yaw"] for x in pd["stage_candidates"]], "selected_pre_icp": sd["seeds"], "after_icp": yd["candidate_T"],
                           "scores": yd["candidate_scores"], "t_register": dt, "t_short_sum": pd["t_short_sum"], "n_after_dedup": [x["n_after_dedup"] for x in pd["per_yaw"]]}
        res["t_corr"] = _CACHE["state"]["t_corr"]
        # K = 4 と記録の照合
        r4 = res["4"]; rd = r["diag"]
        res["check4"] = {"T_bit": bool(np.array_equal(np.asarray(r4["T_est"]), np.asarray(r["T_est"]))),
                         "gen_bit": bool(np.array_equal(np.asarray(r4["gen"]), np.asarray(rd["gen"]))),
                         "short_bit": bool(np.array_equal(np.asarray(r4["short"]), np.asarray(rd["short"]))),
                         "after_bit": bool(np.array_equal(np.asarray(r4["after_icp"]), np.asarray(rd["after_icp"]))),
                         "scores_bit": bool(np.array_equal(np.asarray(r4["scores"]), np.asarray(rd["scores"]))),
                         "T_maxdiff": float(np.abs(np.asarray(r4["T_est"]) - np.asarray(r["T_est"])).max())}
        rows[str(k)] = res
        print("done", a[:4], k, res["check4"]["T_bit"], "%.0fs" % sum(res[str(K)]["t_register"] for K in KS), flush=True)
    json.dump({"rows": rows}, open(out_p, "w"))
    return out_p


def budget(npar):
    os.makedirs(OUT + "/budget", exist_ok=True); t0 = time.time()
    jobs = list(r85.files())
    with Pool(npar) as pool:
        for i, p in enumerate(pool.imap_unordered(budget_job, jobs, chunksize=1)):
            print("cond", i + 1, len(jobs), p, "%.0fs" % (time.time() - t0), flush=True)


# ---------------- (2) 評価用の配置を使わない採点 S1〜S3 ----------------
"""(2)（回す前に固定した定義）
候補は記録のまま（最後の 4 ＝ `diag.after_icp`、絞り込みの前の 16 ＝ `diag.short`）。source は記録と同じ（`r79.setup`）を P で動かし `preprocess.prepare`、参照も `preprocess.prepare`（R79 と同じ）。
範囲（参照だけから作る。G は使わない）：参照（前処理の前）の床のラベルの点の xy を 0.25 m の区画にし、区画の和から 0.30 m 以内（0.01 m の格子の距離変換）。
  高さは参照の床の点の z の中央値 − 0.30 m から天井の点の z の中央値 + 0.30 m（床・天井の面の点がばらつきで落ちないための余裕。回す前に固定）
S0：記録の得点（式 (18)、`class_inlier_ratio`、0.3 m）。記録の `diag.scores`・`score_short` と照合する
S1：候補 T で置いた source の点のうち範囲の内側の点だけで式 (18)。内側の点が 0 なら 0
S2：a ＝ S0（観測 → 参照）、b ＝ 範囲の内側の参照の点のうち、同じクラスの T で置いた source の点が 0.3 m 以内にあるものの割合（参照 → 観測）。2ab/(a+b)、a+b = 0 なら 0
S3：S1 − p_out。p_out ＝ T で置いた source の点のうち、床の区画から水平に 0.30 m を越えて離れた点（範囲の水平の外）の割合。
  指示書の「参照の壁の内側にある観測点のうち、壁から 0.30 m 以上離れて外側に出る点」を、記録に視点（センサの位置）が無いため視線での判定はできず、この水平の距離で置き換えた
首位：得点の最大。同点は記録の順で前（`np.argsort(-s, kind="stable")`、R79 と同じ）
絞り込み：向きごとに 4 つの短い ICP の後の候補から得点の最大（同点は前）を選ぶ。選んだ候補（通常の ICP の前）が基準内かを見る
基準内：`per_trial(T, P, G, Ω, None)` で主の境界（e_R < 45°・e_Ω < 1.0 m）。G・Ω は判定だけに使う
対象：表 4 の 1,370 試行と R72b の 200 試行（遠い壁の系列）。全試行を採点し、記録の 3 段階（R87）で分けて数える
"""
SCORES = ("S0", "S1", "S2", "S3")


def ref_range(dst):
    from scipy import ndimage as ndi
    from regbim.labels import NAME_TO_ID
    fl = dst.points[dst.labels == NAME_TO_ID["floor"]]; ce = dst.points[dst.labels == NAME_TO_ID["ceiling"]]
    cl = np.unique(np.floor(fl[:, :2] / 0.25).astype(int), axis=0)
    lo = cl.min(0) * 0.25 - 1.0; shp = np.ceil(((cl.max(0) + 1) * 0.25 + 1.0 - lo) / 0.01).astype(int) + 1; m = np.zeros(shp, bool); n = 25
    for i, j in cl:
        a = np.floor((np.array([i, j]) * 0.25 - lo) / 0.01 + 1e-9).astype(int); m[a[0]:a[0] + n, a[1]:a[1] + n] = True
    dist = ndi.distance_transform_edt(~m) * 0.01
    z0 = float(np.median(fl[:, 2])) - 0.30; z1 = float(np.median(ce[:, 2])) + 0.30

    def inside_xy(xy):
        ij = np.floor((xy - lo) / 0.01).astype(int); ok = (ij >= 0).all(1) & (ij[:, 0] < shp[0]) & (ij[:, 1] < shp[1]); o = np.zeros(len(xy), bool)
        o[ok] = dist[ij[ok, 0], ij[ok, 1]] <= 0.30
        return o
    return inside_xy, z0, z1, {"n_floor_cells": int(len(cl)), "z0": z0, "z1": z1}


def scores_of(sp, dp, T, th, rng_):
    from scipy.spatial import cKDTree
    import r79
    from regbim import metrics
    inside_xy, z0, z1, _ = rng_
    T = np.asarray(T, dtype=np.float64)
    moved = metrics.apply_sim3(T, sp.points)
    ixy = inside_xy(moved[:, :2]); ins = ixy & (moved[:, 2] >= z0) & (moved[:, 2] <= z1)
    s0 = float(metrics.class_inlier_ratio(sp, dp, T, th))
    s1 = float(metrics.class_inlier_ratio(r79.subset(sp, ins), dp, T, th)) if ins.any() else 0.0
    din = inside_xy(dp.points[:, :2]) & (dp.points[:, 2] >= z0) & (dp.points[:, 2] <= z1); hit = 0; tot = 0
    for c in set(np.unique(dp.labels[din])) & set(np.unique(sp.labels)):
        dm = din & (dp.labels == c); sm = sp.labels == c
        d, _ = cKDTree(moved[sm]).query(dp.points[dm], k=1); hit += int((d < th).sum()); tot += int(dm.sum())
    b = hit / max(tot, 1); s2 = 2 * s0 * b / (s0 + b) if s0 + b > 0 else 0.0
    p_out = float((~ixy).mean())
    return {"S0": s0, "S1": s1, "S2": float(s2), "S3": s1 - p_out, "n_inside": int(ins.sum()), "b": float(b), "p_out": p_out}


def cls3(t):
    g, s, a, f = t
    return "success" if f else "generation" if not s else "pruning" if not a else "selection"


def score_job(a):
    import r79
    from regbim import preprocess, metrics
    from r41_rescore import per_trial
    d79, key, tag = a
    out_p = "%s/score/%s_%s.json" % (OUT, d79.replace(" ", "_"), "_".join(key))
    if os.path.exists(out_p):
        return out_p
    cfg, src, dst, recs, G, om, inside, c = r79.setup(d79, key); th = float(cfg["semantic_icp"]["max_corr_dist"])
    dp = preprocess.prepare(dst, cfg); rng_ = ref_range(dst); rows = {}
    ok = lambda T, P: (lambda e: bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0))(per_trial(np.asarray(T), P, G, om, None))   # noqa: E731
    for k in range(10):
        r = recs[str(k)]; P = np.asarray(r["P"]); d = r["diag"]
        sp = preprocess.prepare(metrics.transform_cloud(src, P), cfg)
        flags = (any(ok(T, P) for T in d["gen"]), any(ok(T, P) for T in d["short"]), any(ok(T, P) for T in d["after_icp"]), ok(r["T_est"], P))
        row = {"class": cls3(flags), "gsaf": flags, "ok_after": [ok(T, P) for T in d["after_icp"]], "ok_short": [ok(T, P) for T in d["short"]],
               "after": [scores_of(sp, dp, T, th, rng_) for T in d["after_icp"]], "short": [scores_of(sp, dp, T, th, rng_) for T in d["short"]],
               "rec_scores": d["scores"], "rec_score_short": d.get("score_short"), "T_est_is_after_top": bool(np.array_equal(np.asarray(r["T_est"]), np.asarray(d["after_icp"][int(np.argsort(-np.asarray(d["scores"]), kind="stable")[0])])))}
        if d.get("selected_pre_icp"):
            row["pre"] = [int(np.argmin([np.abs(np.asarray(S) - np.asarray(T)).max() for S in d["short"]])) for T in d["selected_pre_icp"]]
        rows[str(k)] = row
    json.dump({"tag": tag, "range": rng_[3], "rows": rows}, open(out_p, "w"))
    print("done", d79, key, flush=True)
    return out_p


def score_targets():
    jobs = []
    for data, w, x1, x2, _ in r85.files():
        d79, key = r79_key(data, w, x1, x2); jobs.append((d79, key, "table4"))
    for S, n in sorted({(r["ref"], r["input"]) for r in json.load(open(H + "/r72_data/trials.json"))["rows"]}):
        jobs.append(("CRASLAB R72b", (S, n), "r72b"))
    return jobs


def score(npar):
    os.makedirs(OUT + "/score", exist_ok=True)
    with Pool(npar) as pool:
        for i, p in enumerate(pool.imap_unordered(score_job, score_targets(), chunksize=1)):
            print("cond", i + 1, p, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "score":
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif cmd == "budget":
        budget(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    elif cmd == "one":       # 1 条件だけ（時間の見積もり）
        jobs = list(r85.files()); print(budget_job(jobs[int(sys.argv[2])]))
