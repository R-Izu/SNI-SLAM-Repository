"""R66 §3-2：撮影の後半を使った入力での案A（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。**

- 方式：R52 と同じ（`r49_run.config("real", target, "full")` の source の mesh_path だけ差し替え。手法のコードは変えない）
- 記録：R52 の `diag`（gen・short・score_short・after_icp・scores）に、**絞り込みで 4 候補を選んだ直後・通常の ICP の前の 4 つの変換** `selected_pre_icp` を足す。
  方式は `diagnostics.record_stages`（R49 の config で on）のとき `last_stage_diag["seeds"]`（`proposed.py` の `stage_seeds`）にこの 4 つを持っているので、それを書き出すだけ
- bitcheck：GT-A 8 シーン × trial 0〜4（40 試行）を 10 並列で回し、R49 の完全（`~/rizu/r49_data/results/synth/full/`）の T_est と比べる（ビット一致の数と差の最大、成否は G の誤差で）
- run：4 スキャン × 後半の f 0.2・0.4・0.6・0.8 × E2・E3 × k 0〜9 = 320 試行、10 並列。source は
  `output/RealData/_TSDF/<scene>/r66_tail_f<f>/mesh/final_mesh_semantic_projected.ply`（`r66_tail_inputs.sh` で作る）。標本化 200,000 点・seed 0
出力：`~/rizu/r66_data/results/tail_f<f>/<target>.json`、bitcheck は `~/rizu/r66_data/bitcheck.json`
使い方：python r66_run.py bitcheck [並列数] ／ run [並列数]
"""
import copy, json, os, sys, time
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
from regbim import io_utils, metrics                           # noqa: E402
from regbim.methods import get_method                          # noqa: E402
from failure_decomposition import provenance                   # noqa: E402
import r49_run as RR                                           # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r66_data"
FRACS = ["0p2", "0p4", "0p6", "0p8"]


def config(target, f):
    cfg = copy.deepcopy(RR.config("real", target, "full"))
    scene = target.split("__")[0]
    cfg["source"] = dict(cfg["source"], mesh_path="output/RealData/_TSDF/%s/r66_tail_f%s/mesh/final_mesh_semantic_projected.ply" % (scene, f))
    return cfg


def register(meth, src, dst, cfg, P):
    T = meth.register(metrics.transform_cloud(src, P), dst, cfg)
    pd, yd, sd = meth.last_plan_diag, meth.last_yaw_diag, meth.last_stage_diag
    diag = {"gen": [c["T_gen"] for c in pd["stage_candidates"]], "short": [c["T_short"] for c in pd["stage_candidates"]],
            "score_short": [float(c["score_short"]) for c in pd["stage_candidates"]],
            "selected_pre_icp": sd["seeds"], "after_icp": yd["candidate_T"], "scores": yd["candidate_scores"]}
    return np.asarray(T, dtype=np.float64), diag


def job_bit(a):
    from r49_score import truth
    from r41_rescore import per_trial
    scene, k = a
    cfg = RR.config("synth", scene, "full")
    r49 = json.load(open(RR.path("synth", "full", scene)))["rows"][str(k)]
    src = io_utils.load_source_cloud(cfg); dst = io_utils.load_reference_cloud(cfg); P = np.asarray(r49["P"])
    T, d = register(get_method("proposed"), src, dst, cfg, P)
    Gs, om, _ = truth("synth", scene); G = Gs["1"]
    ok = lambda X: (lambda e: bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0))(per_trial(np.asarray(X), P, G, om, None))
    return {"scene": scene, "trial": k, "bit_equal": bool(np.array_equal(T, np.asarray(r49["T_est"]))),
            "max_abs_diff": float(np.abs(T - np.asarray(r49["T_est"])).max()), "ok_new": ok(T), "ok_r49": ok(r49["T_est"]),
            "n_selected_pre_icp": len(d["selected_pre_icp"])}


_CACHE = {}


def job_run(a):
    f, target, k = a
    key = (f, target)
    if key not in _CACHE:
        cfg = config(target, f); _CACHE.clear(); _CACHE[key] = (io_utils.load_source_cloud(cfg), io_utils.load_reference_cloud(cfg))
    src, dst = _CACHE[key]; cfg = config(target, f); P = RR.perturbations("real", target)[k]
    t0 = time.perf_counter(); T, d = register(get_method("proposed"), src, dst, cfg, P); dt = time.perf_counter() - t0
    return a, {"T_est": T.tolist(), "P": P.tolist(), "time_s": dt, "diag": d}


def main():
    mode = sys.argv[1]; npar = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    os.makedirs(OUT, exist_ok=True)
    if mode == "bitcheck":
        jobs = [(s, k) for s in RR.SYNTH for k in range(5)]
        with Pool(npar) as pool:
            res = pool.map(job_bit, jobs, chunksize=1)
        json.dump({"provenance": provenance(), "rows": res}, open(OUT + "/bitcheck.json", "w"), indent=1)
        print("bit_equal", sum(r["bit_equal"] for r in res), "/", len(res), "max diff %.3e" % max(r["max_abs_diff"] for r in res),
              "ok changed", sum(r["ok_new"] != r["ok_r49"] for r in res), "n_selected", set(r["n_selected_pre_icp"] for r in res))
        return
    have, todo = {}, []
    for f in FRACS:
        for t in RR.REAL:
            p = "%s/results/tail_f%s/%s.json" % (OUT, f, t)
            have[(f, t)] = json.load(open(p)) if os.path.exists(p) else {"provenance": provenance(), "rows": {}}
            todo += [(f, t, k) for k in range(10) if str(k) not in have[(f, t)]["rows"]]
    print("todo", len(todo), flush=True); t0 = time.time()
    with Pool(npar) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(job_run, todo, chunksize=1)):
            f, t, k = a; have[(f, t)]["rows"][str(k)] = r
            os.makedirs("%s/results/tail_f%s" % (OUT, f), exist_ok=True); json.dump(have[(f, t)], open("%s/results/tail_f%s/%s.json" % (OUT, f, t), "w"))
            print("done", i + 1, len(todo), a, "%.0fs" % r["time_s"], "elapsed %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
