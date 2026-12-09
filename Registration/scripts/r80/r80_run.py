"""R80 §8：R48 の案A の 40 試行（apartment_2_n1 の r 3 m と切らない × k 0〜19）を、段階の候補を保存して回し直す（sni-slam の環境、ブランチ `exp/r80`）。**回す前に commit する。**

- ブランチ `exp/r80` は、この 2 入力の R48 の記録を書いた commit（`fix/translation-init` の ec35d85、provenance で確かめた）から分けた。方式のコードは変えていない
- 1 試行は `r48_run_sni.job` と同じ（config `gt_a_plan_a/room_0.yaml`、source `inputs_sni/<ref>__<cut>.npz`、参照 `refs/<ref>.npz`、摂動 `r48_common.perturbations()[k]`、
  入力 = P · source、`get_method("proposed").register`）。変えたのは保存だけ：
  `last_plan_diag["stage_candidates"]` の T_gen・T_short・score_short、`last_yaw_diag` の candidate_T・candidate_scores、`last_stage_diag["seeds"]`（あれば）。
  そのために config に `diagnostics.record_yaw`・`record_stages` を true で足す（この版のコードはこの 2 つが有効なときだけ記録する。方式のパラメータではない）
出力：`~/rizu/r80_data/results/apartment_2_n1__<cut>.json`（"k" → T_est・P・time_s・diag）
使い方：python r80_run.py [並列数]
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
import yaml

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
sys.path.insert(0, os.path.join(REPO, "Registration")); sys.path.insert(0, os.path.join(REPO, "Registration", "scripts"))
sys.path.insert(0, os.path.join(REPO, "Registration", "scripts", "r48"))
os.chdir(REPO)
from regbim import metrics                                    # noqa: E402
from regbim.methods import get_method                         # noqa: E402
from failure_decomposition import provenance                  # noqa: E402
import r48_common as C                                        # noqa: E402
import r48_run_sni as R48                                     # noqa: E402

REF = "apartment_2_n1"; CUTS = ["3", "inf"]; OUT = os.path.expanduser("~/rizu/r80_data/results")


def job(a):
    cut, k = a
    cfg = yaml.safe_load(open(R48.CFG["planA"]))
    cfg["diagnostics"] = dict(cfg.get("diagnostics") or {}, record_yaw=True, record_stages=True)   # 記録の切り替えだけ（R48 の config には無い。結果が変わらないことは再現の確かめで見る）
    src = R48.cloud(os.path.join(C.D, "inputs_sni", "%s__%s.npz" % (REF, cut))); dst = R48.cloud(os.path.join(C.D, "refs", REF + ".npz"))
    P = C.perturbations()[k]; meth = get_method("proposed"); t0 = time.time()
    T = meth.register(metrics.transform_cloud(src, P), dst, cfg); dt = time.time() - t0
    pd, yd, sd = getattr(meth, "last_plan_diag", None), getattr(meth, "last_yaw_diag", None), getattr(meth, "last_stage_diag", None)
    diag = {"gen": [x["T_gen"] for x in pd["stage_candidates"]], "short": [x["T_short"] for x in pd["stage_candidates"]],
            "score_short": [float(x["score_short"]) for x in pd["stage_candidates"]], "after_icp": yd["candidate_T"], "scores": yd["candidate_scores"]}
    if sd and "seeds" in sd:
        diag["selected_pre_icp"] = sd["seeds"]
    return a, {"T_est": np.asarray(T, dtype=np.float64).tolist(), "P": np.asarray(P).tolist(), "time_s": dt, "diag": diag}


def main():
    npar = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    os.makedirs(OUT, exist_ok=True); have = {}
    for cut in CUTS:
        f = os.path.join(OUT, "%s__%s.json" % (REF, cut)); have[cut] = json.load(open(f)) if os.path.exists(f) else {"provenance": provenance(), "rows": {}}
    todo = [(cut, k) for cut in CUTS for k in range(C.N_TRIALS) if str(k) not in have[cut]["rows"]]; print("todo", len(todo), flush=True); t0 = time.time()
    with Pool(npar) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(job, todo, chunksize=1)):
            cut, k = a; have[cut]["rows"][str(k)] = r; json.dump(have[cut], open(os.path.join(OUT, "%s__%s.json" % (REF, cut)), "w"))
            print("done", i + 1, len(todo), a, "%.0fs" % r["time_s"], "elapsed %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
