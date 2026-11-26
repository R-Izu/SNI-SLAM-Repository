"""R66 §3-0：選択の失敗の数え直し（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。位置合わせは回さない。**

- 記録：実データ・完全な方式。f 1.0 は R49（`~/rizu/r49_data/results/real/full/<target>.json`）、f 0.2〜0.8 は R52（`~/rizu/r52_data/results/f<f>/<target>.json`）。
  8 条件（4 スキャン × E2・E3）× k 0〜9 = f ごとに 80 試行
- 正解 G1（`r49_score.truth("real", target)["1"]`）、Ω は `omega.npz`。`per_trial(T, P, G1, Ω, None)`。基準内 = v ∧ e_R < 45° ∧ e_Ω < 1.0 m（§2）
- 数える量：最後の 4 候補（`diag.after_icp`）に基準内の候補がある試行の数 N_a と、そのうち最終（`T_est`）が基準外の数 N_fail
- 一覧：N_fail の試行の f・スキャン・参照・k・R54 の分類（`r54_data/trials.json` の `main`）・g/s/a/f・Δρ（`diag.scores` の 1 位 − 2 位）・基準内の候補の採点の順位
- 照合：Codex の再構成（f0.4 5/48、f0.6 18/61、f0.8 8/72、f1.0 2/78。N_fail/N_a）
出力：`~/rizu/r66_data/select_recount.json`
"""
import json, os, sys
from collections import defaultdict
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r49_run as RR                                            # noqa: E402
from r49_score import truth                                     # noqa: E402
from r41_rescore import per_trial                               # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r66_data"
FS = ["0p2", "0p4", "0p6", "0p8", "1p0"]
CODEX = {"0p4": (5, 48), "0p6": (18, 61), "0p8": (8, 72), "1p0": (2, 78)}


def ok(T, P, G, om):
    e = per_trial(np.asarray(T), np.asarray(P), G, om, None)
    return bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0)


def main():
    os.makedirs(OUT, exist_ok=True)
    r54 = {(r["f"], r["target"], r["k"]): r["main"] for r in json.load(open(H + "/r54_data/trials.json"))["rows"]
           if r["method"] == "full" and r["data"] == "real"}
    rows = []
    for f in FS:
        for t in RR.REAL:
            Gs, om, _ = truth("real", t); G = Gs["1"]
            rec = json.load(open((H + "/r49_data/results/real/full/%s.json" % t) if f == "1p0" else (H + "/r52_data/results/f%s/%s.json" % (f, t))))["rows"]
            for k in range(10):
                r = rec[str(k)]; P = r["P"]; sc = np.asarray(r["diag"]["scores"]); order = list(np.argsort(-sc))
                oks = [ok(T, P, G, om) for T in r["diag"]["after_icp"]]; fin = ok(r["T_est"], P, G, om); m = r54[(f, t, k)]
                rows.append({"f": f, "target": t, "scan": t.split("__")[0], "ref": t.split("__")[1], "k": k, "after_has_ok": any(oks), "final_ok": fin,
                             "r54_class": m["class"], "gsaf": [m["g"], m["s"], m["a"], m["f"]], "drho": float(sc[order[0]] - sc[order[1]]),
                             "ok_ranks": [order.index(i) + 1 for i, o in enumerate(oks) if o], "scores": sc.tolist()})
    tab = {}
    for f in FS:
        for scope in ["all", "E2", "E3"] + ["m3_cor_%s" % s for s in "abcd"]:
            x = [r for r in rows if r["f"] == f and (scope == "all" or r["ref"] == scope or r["scan"] == scope)]
            na = [r for r in x if r["after_has_ok"]]; nf = [r for r in na if not r["final_ok"]]
            tab["%s|%s" % (f, scope)] = {"n": len(x), "N_a": len(na), "N_fail": len(nf), "final_ok": sum(r["final_ok"] for r in x)}
        for ref in ("E2", "E3"):
            for s in "abcd":
                x = [r for r in rows if r["f"] == f and r["ref"] == ref and r["scan"] == "m3_cor_" + s]
                na = [r for r in x if r["after_has_ok"]]
                tab["%s|m3_cor_%s__%s" % (f, s, ref)] = {"n": len(x), "N_a": len(na), "N_fail": sum(not r["final_ok"] for r in na)}
    fails = [r for r in rows if r["after_has_ok"] and not r["final_ok"]]
    comp = {f: {"codex": CODEX.get(f), "ours": (tab[f + "|all"]["N_fail"], tab[f + "|all"]["N_a"])} for f in FS}
    json.dump({"rows": rows, "table": tab, "fails": fails, "codex_compare": comp}, open(OUT + "/select_recount.json", "w"), indent=1)
    for f in FS:
        print(f, {s: (tab["%s|%s" % (f, s)]["N_fail"], tab["%s|%s" % (f, s)]["N_a"]) for s in ["all", "E2", "E3", "m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"]}, "codex", CODEX.get(f))
    for r in fails:
        print("fail", r["f"], r["target"], r["k"], r["r54_class"], r["gsaf"], "drho %.4f" % r["drho"], "ranks", r["ok_ranks"])


if __name__ == "__main__":
    main()
