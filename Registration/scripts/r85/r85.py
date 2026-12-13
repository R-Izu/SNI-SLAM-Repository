"""R85：段階ごとの基準内の候補の有無（g, s, a, f）を記録から数え直す（sni-slam の環境、ブランチ `exp/r85`、`exp/r79` から）。**回す前に commit する。位置合わせは回さない。**

母集団（R71 §1 と同じ）
- M3 720：R52 の先頭の窓（f 0.2〜0.8 は `~/rizu/r52_data/results/f<f>/<t>.json`、f 1.0 は R49 の `~/rizu/r49_data/results/real/full/<t>.json`）400、R66 の最後の窓（`~/rizu/r66_data/results/tail_f<f>/<t>.json`）320
- CRASLAB 650：R69 の 540（`~/rizu/r69_data/results/`）と、R68 の 150 から R69 と重なる 4 組（R2 の q0p75・q1p0 × none・sim）を除いた 110（`~/rizu/r68_data/results/`）
基準：主基準（`r41_rescore.per_trial(T, P, G, Ω, None)` で有効かつ e_R < 45° かつ e_Ω < 1.0 m）。G・Ω は R71 と同じ（M3：`r49_score.truth`、CRASLAB：G_C と各置き場所の Ω_R）
g, s, a, f：記録の `diag.gen`・`diag.short`・`diag.after_icp` に基準内の候補が 1 つ以上あるか、最終 `T_est` が基準内か（候補が空なら 0）
照合：R71 の `~/rizu/r71_data/errors.json`（失敗 614 行、class ＝ R71 §2 の段階）と、各記録の集計の gsaf（R54 `r54_data/trials.json` の main、R66 `trials_tail.json`、R68・R69 `trials.json`）
R79：`~/rizu/r79_data/rows.json` の 154 試行（選択 85・成功 69）について、ここで数えた a（R71 の母集団に無い R72b の 9 試行は `~/rizu/r72_data/results/` の記録から同じ数え方で数える）
出力：`~/rizu/r85_data/gsaf.json`、Vault `Reports/assets/r85/tables.md`・`gsaf.csv`・`check.json`
使い方：python r85.py
"""
import csv, json, os, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67", "Registration/scripts/r68"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r85_data"; OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r85"
FS = ["0p2", "0p4", "0p6", "0p8"]; SCANS = ["m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"]
OVER68 = {("R2", "q0p75_none"), ("R2", "q0p75_sim"), ("R2", "q1p0_none"), ("R2", "q1p0_sim")}


def okv(e):
    return bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0)


def files():
    jobs = []
    for t in ["%s__%s" % (s, e) for s in SCANS for e in ("E2", "E3")]:
        for f in FS:
            jobs.append(("M3", "head", f, t, H + "/r52_data/results/f%s/%s.json" % (f, t)))
        jobs.append(("M3", "head", "1p0", t, H + "/r49_data/results/real/full/%s.json" % t))
        for f in FS:
            jobs.append(("M3", "tail", f, t, H + "/r66_data/results/tail_f%s/%s.json" % (f, t)))
    for base in ("r69", "r68"):
        for (S, n) in sorted({(r["ref"], r["input"]) for r in json.load(open("%s/%s_data/trials.json" % (H, base)))["rows"]}):
            if base == "r68" and (S, n) in OVER68:
                continue
            jobs.append(("CRASLAB", base, S, n, "%s/%s_data/results/%s_%s.json" % (H, base, S, n)))
    return jobs


def job(a):
    from r41_rescore import per_trial
    data, w, x1, x2, path = a; rows = json.load(open(path))["rows"]; out = []
    if data == "M3":
        from r49_score import truth
        Gs, om, _ = truth("real", x2); G = np.asarray(Gs["1"])
    else:
        G = X.GC(); om = np.load("%s/%s_data/refs/omega_%s.npy" % (H, w, x1))
    for k in range(10):
        r = rows[str(k)]; P = np.asarray(r["P"]); d = r.get("diag") or {}
        has = lambda key: (any(okv(per_trial(np.asarray(T), P, G, om, None)) for T in d.get(key) or []) if d.get(key) is not None else None)
        g, s, af = has("gen"), has("short"), has("after_icp"); f = okv(per_trial(np.asarray(r["T_est"]), P, G, om, None))
        out.append({"data": data, "src": w, "a1": x1, "a2": x2, "k": k, "g": g, "s": s, "a": af, "f": f, "n_gen": len(d.get("gen") or []), "has_diag": bool(d)})
    return out


def first_zero(g, s, a, f):
    return "success" if f else (["make", "short", "narrow"][[g, s, a].index(False)] if False in (g, s, a) else "select")


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(OUTD, exist_ok=True)
    with Pool(10) as pool:
        rows = [r for part in pool.map(job, files(), chunksize=1) for r in part]
    json.dump({"rows": rows}, open(OUT + "/gsaf.json", "w"), indent=1)
    key = lambda r: (r["data"], r["src"], r["a1"], r["a2"], r["k"])
    # 照合用：記録の集計の gsaf と R71 の class
    stored = {}
    for r in json.load(open(H + "/r54_data/trials.json"))["rows"]:
        if r["method"] == "full" and r["data"] == "real":
            m = r["main"]; stored[("M3", "head", r["f"], r["target"], r["k"])] = (m["g"], m["s"], m["a"], m["f"])
    for r in json.load(open(H + "/r66_data/trials_tail.json"))["rows"]:
        stored[("M3", "tail", r["f"], r["target"], r["k"])] = tuple(r["gsaf"])
    for base in ("r69", "r68"):
        for r in json.load(open("%s/%s_data/trials.json" % (H, base)))["rows"]:
            stored[("CRASLAB", base, r["ref"], r["input"], r["k"])] = tuple(r["gsaf"])
    r71 = {}
    for e in json.load(open(H + "/r71_data/errors.json"))["rows"]:
        k71 = ("M3", e["window"], e["f"], e["target"], e["k"]) if e["data"] == "M3" else ("CRASLAB", e["src"], e["ref"], e["input"], e["k"])
        r71[k71] = e["class"]
    mism = [key(r) for r in rows if key(r) in stored and tuple(bool(v) for v in stored[key(r)]) != (bool(r["g"]), bool(r["s"]), bool(r["a"]), bool(r["f"]))]
    nostore = [key(r) for r in rows if key(r) not in stored]
    fails = [r for r in rows if not r["f"]]
    r71_missing = [key(r) for r in fails if key(r) not in r71]; r71_extra = [k for k in r71 if k not in {key(r) for r in fails}]
    groups = [("M3 全体", lambda r: r["data"] == "M3"), ("M3 先頭の窓", lambda r: r["data"] == "M3" and r["src"] == "head"), ("M3 最後の窓", lambda r: r["data"] == "M3" and r["src"] == "tail"),
              ("CRASLAB 全体", lambda r: r["data"] == "CRASLAB")] + [("CRASLAB 参照 %s" % S, (lambda S: lambda r: r["data"] == "CRASLAB" and r["a1"] == S)(S)) for S in sorted({r["a1"] for r in rows if r["data"] == "CRASLAB"})]
    pat = [(g, s, a) for g in (1, 0) for s in (1, 0) for a in (1, 0)]
    md = ["#### 母集団", "", "| 母集団 | 試行 | 失敗（f = 0） | 成功 | 記録に diag が無い | 作成の候補が空（diag.gen が空） |", "|---|---|---|---|---|---|"]
    for name, fn in groups:
        x = [r for r in rows if fn(r)]
        md.append("| %s | %d | %d | %d | %d | %d |" % (name, len(x), sum(not r["f"] for r in x), sum(bool(r["f"]) for r in x), sum(not r["has_diag"] for r in x), sum(r["has_diag"] and r["n_gen"] == 0 for r in x)))
    md += ["", "#### (a) 失敗した試行の (g, s, a) の並びごとの数", "", "| 母集団 | " + " | ".join("(%d,%d,%d)" % p for p in pat) + " | 計 |", "|---" * 10 + "|"]
    for name, fn in groups:
        x = [r for r in fails if fn(r)]; c = Counter((int(bool(r["g"])), int(bool(r["s"])), int(bool(r["a"]))) for r in x)
        md.append("| %s | %s | %d |" % (name, " | ".join(str(c.get(p, 0)) for p in pat), len(x)))
    md += ["", "#### (b) 失敗した試行のうち a = 1 と a = 0", "", "| 母集団 | 失敗 | a = 1 | a = 0 |", "|---|---|---|---|"]
    for name, fn in groups:
        x = [r for r in fails if fn(r)]; md.append("| %s | %d | %d | %d |" % (name, len(x), sum(bool(r["a"]) for r in x), sum(not r["a"] for r in x)))
    md += ["", "#### (c) R71 §2 の段階（最初に 0 になった段階）ごとの、a = 1 の数", "", "| 母集団 | R71 の段階 | 試行 | a = 1 | a = 0 |", "|---|---|---|---|---|"]
    sel_bad = []
    for name, fn in groups:
        x = [r for r in fails if fn(r) and key(r) in r71]
        for cl, cj in (("make", "作成"), ("short", "短い ICP"), ("narrow", "絞り込み"), ("select", "選択")):
            y = [r for r in x if r71[key(r)] == cl]
            if y:
                md.append("| %s | %s | %d | %d | %d |" % (name, cj, len(y), sum(bool(r["a"]) for r in y), sum(not r["a"] for r in y)))
            if cl == "select" and name in ("M3 全体", "CRASLAB 全体"):
                sel_bad += [key(r) for r in y if not r["a"]]
    md += ["", "#### (d) 成功した試行（f = 1）のうち g = 0", "", "| 母集団 | 成功 | g = 0 |", "|---|---|---|"]
    for name, fn in groups:
        x = [r for r in rows if fn(r) and r["f"]]; md.append("| %s | %d | %d |" % (name, len(x), sum(not r["g"] for r in x)))
    # 4：R79
    idx = {key(r): r for r in rows}; r79 = json.load(open(H + "/r79_data/rows.json"))["rows"]; r79r = []
    for t in r79:
        if t["data"] == "M3":
            f, tg = t["input"].split("|"); kk = ("M3", "head" if t["source"] == "M3 R52" else "tail", f, tg, t["k"])
        else:
            S, n = t["input"].split("|"); kk = ("CRASLAB", {"CRASLAB R68": "r68", "CRASLAB R69": "r69", "CRASLAB R72b": "r72b"}[t["source"]], S, n, t["k"])
        if kk in idx:
            a, where = idx[kk]["a"], "R85 の母集団"
        else:                                                   # R72b は R71 の母集団に無い：記録 `~/rizu/r72_data/results/` から同じ数え方で数える
            a, where = job(("CRASLAB", "r72", kk[2], kk[3], "%s/r72_data/results/%s_%s.json" % (H, kk[2], kk[3])))[t["k"]]["a"], "R72b の記録"
        r79r.append({"source": t["source"], "input": t["input"], "k": t["k"], "class": t["record_class"], "a_r85": a, "where": where, "a_r79": any(t["ok"])})
    md += ["", "#### 4. R79 の対象の a", "", "| R79 の試行の種類 | 出典 | 試行 | a = 1 | a = 0 | R79 の記録の 4 候補で基準内あり |", "|---|---|---|---|---|---|"]
    for cl, cj in (("select", "選択"), ("success", "成功")):
        for src in ("M3 R52", "M3 R66", "CRASLAB R68", "CRASLAB R69", "CRASLAB R72b", None):
            x = [r for r in r79r if r["class"] == cl and (src is None or r["source"] == src)]
            if x:
                md.append("| %s | %s | %d | %d | %d | %d |" % (cj, src or "計", len(x), sum(bool(r["a_r85"]) for r in x), sum(not r["a_r85"] for r in x), sum(r["a_r79"] for r in x)))
    json.dump(r79r, open(OUTD + "/r79_targets_a.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    chk = {"n": len(rows), "n_M3": sum(r["data"] == "M3" for r in rows), "n_CR": sum(r["data"] == "CRASLAB" for r in rows),
           "fail_M3": sum(r["data"] == "M3" and not r["f"] for r in rows), "fail_CR": sum(r["data"] == "CRASLAB" and not r["f"] for r in rows),
           "gsaf_mismatch_vs_stored": [list(k) for k in mism], "n_not_in_stored": len(nostore), "fails_not_in_r71": [list(k) for k in r71_missing], "r71_not_in_fails": [list(k) for k in r71_extra],
           "select_with_a0": [list(k) for k in sel_bad], "r79_select_a0": [r for r in r79r if r["class"] == "select" and not r["a_r85"]],
           "r79_a_vs_record_ok_mismatch": [r for r in r79r if bool(r["a_r85"]) != r["a_r79"]]}
    json.dump(chk, open(OUTD + "/check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    with open(OUTD + "/gsaf.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["data", "src", "key1", "key2", "k", "g", "s", "a", "f", "n_gen", "R71_class"])
        for r in rows:
            w.writerow([r["data"], r["src"], r["a1"], r["a2"], r["k"], int(bool(r["g"])), int(bool(r["s"])), int(bool(r["a"])), int(bool(r["f"])), r["n_gen"], r71.get(key(r), "")])
    open(OUTD + "/tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md)); print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in chk.items()}))


if __name__ == "__main__":
    main()
