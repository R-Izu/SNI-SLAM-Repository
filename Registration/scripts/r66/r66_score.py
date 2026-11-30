"""R66 §3-2 の採点（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。位置合わせは回さない。**

inputs：後半の 16 本の入力の記録（R52 §3 と同じ形：TSDF・投影のフレームの数、メッシュの頂点、標本の数、クラスの数、411・410 の床の外形の内側の点の数）
  → `~/rizu/r66_data/tail_inputs.json`。床の外形は R52 と同じ `r50_tilt.Outline`（`m3_ifc_<411|410>.npz` の室内の床の点）
trials：後半の 320 試行を R60 と同じ関数（`r60_rescore.stages_row`、Ω・Ω_411、G1）で採点。段階は gen・short・pre（`selected_pre_icp`）・after（after_icp）。
  l は after を最後の段階として R60 と同じ。段階の分類（R54 の主の線 e_R < 45°・e_Ω < 1.0 m）：g・s・a・f は gen・short・after_icp・最終に基準内の候補があるか、
  分類は最初に偽になった段階（作成・短い ICP・絞り込み）、g・s・a が真で f が偽なら選択、f が真なら成功（R54 と同じ）
  → `~/rizu/r66_data/trials_tail.json`（R60 の `trials.json` と同じ欄に window = tail、b_pre、class、gsaf、after_has_ok）
tables：表 1（段階の分類、f ごと、前半＝R54 と後半）、表 2（§3-0 の数え直し、後半）、表 3（b・l、スキャン × f × 参照 × 前半／後半）→ `Registration/output/diag/r66/tables_tail.md`
使い方：python r66_score.py inputs ／ trials ／ tables
"""
import json, os, sys
from collections import Counter
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r50", "Registration/scripts/r52",
          "Registration/scripts/r55", "Registration/scripts/r60", "Registration/scripts/r66"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r49_run as RR                                            # noqa: E402
from r49_score import truth                                     # noqa: E402
from r41_rescore import per_trial                               # noqa: E402
from regbim import io_utils, metrics                            # noqa: E402
from regbim.labels import NAME_TO_ID                            # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r66_data"; DIAG = "Registration/output/diag/r66"
FR = ["0p2", "0p4", "0p6", "0p8"]; SCANS = ["m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"]


def mesh_dir(scan, f):
    return "output/RealData/_TSDF/%s/r66_tail_f%s/mesh" % (scan, f)


def inputs():
    from r50_tilt import Outline
    import r66_run as R66
    outl = {}
    for sp in ("411", "410"):
        z = np.load("Registration/output/ifc/m3_ifc_%s.npz" % sp)
        outl[sp] = Outline(z["points"][(z["labels"] == NAME_TO_ID["floor"]) & z["is_inner"], :2])
    res = {}
    for scan in SCANS:
        G1 = truth("real", scan + "__E2")[0]["1"]
        for f in FR:
            d = mesh_dir(scan, f)
            tr = json.load(open(os.path.join(d, "final_mesh_semantic_tsdf_report.json"))); pr = json.load(open(os.path.join(d, "final_mesh_semantic_projected_report.json")))
            src = io_utils.load_source_cloud(R66.config(scan + "__E2", f)); Q = metrics.apply_sim3(G1, src.points)
            res["%s|%s" % (scan, f)] = {"tsdf_frames": tr["n_frames_used"], "proj_frames": pr["n_frames_used"], "frames_total": tr.get("n_frames_total"),
                                        "frame_start_frac": tr.get("frame_start_frac"), "mesh_vertices": tr["n_vertices"], "n_sampled": int(len(src.points)),
                                        "class_counts": {k: int((src.labels == v).sum()) for k, v in NAME_TO_ID.items()},
                                        "inside_411": int(outl["411"].inside(Q[:, :2]).sum()), "inside_410": int(outl["410"].inside(Q[:, :2]).sum())}
            print(scan, f, res["%s|%s" % (scan, f)], flush=True)
    json.dump(res, open(OUT + "/tail_inputs.json", "w"), indent=1)


def okv(e):
    return bool(e["v"] and e["eR"] < 45 and e["EO"] < 1.0)


def trials():
    from r60_rescore import stages_row, om411, ev
    inp = json.load(open(OUT + "/tail_inputs.json")); rows = []
    for f in FR:
        for t in RR.REAL:
            Gs, om, _ = truth("real", t); G = Gs["1"]; scan, ref = t.split("__"); o411 = om411(scan)
            rec = json.load(open("%s/results/tail_f%s/%s.json" % (OUT, f, t)))["rows"]
            for k in range(10):
                r = rec[str(k)]; d = r["diag"]; P = np.asarray(r["P"])
                st = {"gen": d["gen"], "short": d["short"], "pre": d["selected_pre_icp"], "after": d["after_icp"]}
                row = {"group": "obs_tail", "window": "tail", "method": "full", "data": "real", "f": f, "target": t, "scan": scan, "ref": ref, "k": k, "output": True}
                row.update(stages_row(st, r["T_est"], P, G, om, o411))
                fl = [any(okv(ev(T, P, G, om, o411)) for T in d[s]) for s in ("gen", "short", "after_icp")] + [okv(row["final"])]
                row["gsaf"] = fl; row["after_has_ok"] = fl[2]
                row["class"] = "success" if fl[3] else (["make", "short", "narrow"][fl.index(False)] if False in fl[:3] else "select")
                sc = np.asarray(d["scores"]); o = list(np.argsort(-sc)); row["drho"] = float(sc[o[0]] - sc[o[1]])
                row["ok_ranks"] = [o.index(i) + 1 for i, T in enumerate(d["after_icp"]) if okv(ev(T, P, G, om, o411))]
                ii = inp["%s|%s" % (scan, f)]; n = ii["n_sampled"]
                row["r"] = (ii["inside_411"] / n) if ref == "E2" else ((ii["inside_411"] + ii["inside_410"]) / n)
                rows.append(row)
            print(f, t, "done", flush=True)
    json.dump({"rows": rows}, open(OUT + "/trials_tail.json", "w"), indent=1, default=float)


def q(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return None if not v else {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))}


def mq(d):
    return "—" if not d else "%.2f〔%.2f, %.2f〕" % (d["median"], d["q25"], d["q75"])


def tables():
    tail = json.load(open(OUT + "/trials_tail.json"))["rows"]
    r54 = [r for r in json.load(open(H + "/r54_data/trials.json"))["rows"] if r["method"] == "full" and r["data"] == "real"]
    head = {(r["f"], r["target"], r["k"]): r for r in json.load(open(OUT + "/select_recount.json"))["rows"]}
    r60 = [r for r in json.load(open(H + "/r60_data/trials.json"))["rows"] if r["group"] == "obs" and r["method"] == "full"]
    md = ["#### 表 1 段階の分類（各 80 試行。成功 / 作成 / 短い ICP / 絞り込み / 選択）\n", "| f | 前半（R52・R54） | 後半（R66） |", "|---|---|---|"]
    S = {}
    for f in FR + ["1p0"]:
        ch = Counter(r["main"]["class"] for r in r54 if r["f"] == f); ct = Counter(r["class"] for r in tail if r["f"] == f)
        fmt = lambda c: " / ".join(str(c.get(x, 0)) for x in ("success", "make", "short", "narrow", "select"))
        md.append("| %s | %s | %s |" % (f.replace("p", "."), fmt(ch), fmt(ct) if f != "1p0" else "（全長は前半と同じ）"))
        S["table1|%s" % f] = {"head": dict(ch), "tail": dict(ct)}
    md += ["\n#### 表 2 最後の 4 候補に基準内の候補がある試行（N_a）と、そのうち最終が失敗した試行（N_fail）。N_fail / N_a\n",
           "| f | 窓 | 全体 | E2 | E3 | m3_cor_a | m3_cor_b | m3_cor_c | m3_cor_d |", "|---|---|---|---|---|---|---|---|---|"]
    for f in FR:
        for win, rows in (("前半", [dict(r, window="head") for r in head.values() if r["f"] == f]), ("後半", [r for r in tail if r["f"] == f])):
            cells = []
            for sc in ["all", "E2", "E3"] + SCANS:
                x = [r for r in rows if sc == "all" or r["ref"] == sc or r["scan"] == sc]
                na = [r for r in x if r["after_has_ok"]]; nf = [r for r in na if not (r["final_ok"] if "final_ok" in r else r["gsaf"][3])]
                cells.append("%d / %d" % (len(nf), len(na)))
            md.append("| %s | %s | %s |" % (f.replace("p", "."), win, " | ".join(cells)))
    md += ["\n後半の失敗の試行の一覧（f・試行・分類・gsaf・Δρ・基準内の候補の順位）\n"]
    for r in tail:
        if r["after_has_ok"] and not r["gsaf"][3]:
            md.append("- %s・%s・k %d・%s・%s・Δρ %.4f・順位 %s" % (r["f"].replace("p", "."), r["target"], r["k"], r["class"], "".join("T" if x else "F" for x in r["gsaf"]), r["drho"], r["ok_ranks"]))
    md += ["\n#### 表 3 段階ごとの b と最終の l（E_Ω、m。10 摂動の中央値〔25%, 75%〕）。後半は pre（絞り込みの直後・通常の ICP の前）も\n",
           "| スキャン | f | 参照 | 窓 | b gen | b short | b pre | b after | l | b after（Ω_411） | l（Ω_411） |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for scan in SCANS:
        for f in FR:
            for ref in ("E2", "E3"):
                t = scan + "__" + ref
                for win, x in (("前半", [r for r in r60 if r["f"] == f and r["target"] == t]), ("後半", [r for r in tail if r["f"] == f and r["target"] == t])):
                    g = lambda st, key="EO": q([r["b_" + st][key] for r in x]) if x and ("b_" + st) in x[0] else None
                    md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (scan, f.replace("p", "."), ref, win, mq(g("gen")), mq(g("short")), mq(g("pre")),
                                                                                       mq(g("after")), mq(q([r["l"]["O"] for r in x])), mq(g("after", "EO411")), mq(q([r["l"]["O411"] for r in x]))))
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables_tail.md", "w").write("\n".join(md) + "\n")
    json.dump(S, open(OUT + "/score_tail.json", "w"), indent=1); print("\n".join(md[:60]))


if __name__ == "__main__":
    {"inputs": inputs, "trials": trials, "tables": tables}[sys.argv[1]]()
