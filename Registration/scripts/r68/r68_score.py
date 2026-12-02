"""R68 の集計（sni-slam の環境、ブランチ `exp/r68`）。**回す前に commit する。位置合わせは回さない。**

- 区画（§4 の 2）：参照の部屋の切った参照（`r68_data/refs/<S>.npz`）から R66 と同じ規則（クラスごとに 0.25 m の voxel、代表点は重心、壁の向きは
  `canonical_axes(prepare(参照))` の ±x・±y に法線の多数決）。線分は R66 §3-1 (a) と同じ手順、角は R66 §7-2 の規則（`r66b_corner.py` と同じ）
- 被覆（§4 の 2）：入力の source（200,000 点）を G_C で置き、R66 と同じ量（C_wall・向きごと・床・天井・ラベルの一致・観測済みの角）。δ 0.1・0.2・0.3 m
- 試行（§4 の 3〜5）：R60 と同じ `r60_rescore.stages_row`（段階 gen・short・pre＝`selected_pre_icp`・after、Ω は Ω_R、G は G_C）。
  段階の分類（R54 の主の線）、最後の 4 候補に基準内がある試行と最終の失敗、Δρ、基準内の最高点 − 基準外の最高点
- 書き出し（§4 の 7）：選択で失った試行（最後の 4 候補に基準内があり最終が基準外）のうち Δρ 最小の 1 試行を、R59 と同じ 6 段階の形で（`r66_demo.py` と同じ手順）
出力：`~/rizu/r68_data/cells_<S>.json`・`cover.json`・`trials.json`・`score.json`、表 `Registration/output/diag/r68/tables.md`、図
使い方：python r68_score.py cells ／ cover ／ trials ／ tables ／ demo
"""
import csv, json, os, sys
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r55", "Registration/scripts/r60", "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r59"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

OUT = X.OUT; DIAG = X.DIAG; CELL = 0.25; ORI = ["+x", "-x", "+y", "-y"]; DELTAS = (0.1, 0.2, 0.3)
INPUTS = ["q%s_%s" % (q, a) for q in X.QS for a in X.ADDS] + ["SC", "all"]


def ref_cloud(S):
    from regbim.labels import LabeledCloud
    z = np.load("%s/refs/%s.npz" % (OUT, S)); return LabeledCloud(points=z["points"], labels=z["labels"], normals=z["normals"], meta={})


def cells():
    from regbim import preprocess
    from regbim.labels import NAME_TO_ID
    from regbim.methods.proposed import canonical_axes
    import r67_trial as TR
    for S in X.REFS:
        dst = ref_cloud(S); cfg = TR.cfg(); axes = canonical_axes(preprocess.prepare(dst, cfg), cfg); ex, ey = np.asarray(axes[0][1]), np.asarray(axes[1][1])
        P, L, N = dst.points, dst.labels, dst.normals; cl = []
        for name in ("wall", "floor", "ceiling"):
            m = np.where(L == NAME_TO_ID[name])[0]; _, inv = np.unique(np.floor(P[m] / CELL).astype(np.int64), axis=0, return_inverse=True)
            for g in range(inv.max() + 1):
                idx = m[inv == g]; c = {"cls": name, "rep": P[idx].mean(0).tolist(), "idx": idx.tolist()}
                if name == "wall":
                    a, b = N[idx] @ ex, N[idx] @ ey; o = np.argmax(np.stack([a, -a, b, -b], 1), 1); c["ori"] = ORI[Counter(o.tolist()).most_common(1)[0][0]]
                cl.append(c)
        walls = [c for c in cl if c["cls"] == "wall"]; segs = []
        for o in ORI:
            nax, tax = (ex, ey) if o in ("+x", "-x") else (ey, ex); wi = [i for i, c in enumerate(walls) if c["ori"] == o]
            if not wi:
                continue
            us = np.array([np.asarray(walls[i]["rep"]) @ nax for i in wi]); order = np.argsort(us); groups, cur = [], [order[0]]
            for i, j in zip(order[:-1], order[1:]):
                if us[j] - us[i] > 0.1:
                    groups.append(cur); cur = []
                cur.append(j)
            groups.append(cur)
            for gr in groups:
                vs = np.array([np.asarray(walls[wi[i]]["rep"]) @ tax for i in gr]); og = np.argsort(vs); part = [gr[og[0]]]
                for a_, b_ in zip(og[:-1], og[1:]):
                    if vs[b_] - vs[a_] > 0.5:
                        segs.append((o, [wi[i] for i in part])); part = []
                    part.append(gr[b_])
                segs.append((o, [wi[i] for i in part]))
        seg_info = []
        for o, part in segs:
            nax, tax = (ex, ey) if o in ("+x", "-x") else (ey, ex); pts = np.concatenate([P[walls[i]["idx"]] for i in part])
            seg_info.append({"ori": o, "u": float(np.median(pts @ nax)), "v0": float((pts @ tax).min()), "v1": float((pts @ tax).max()), "cells": part})
        fl = np.array([c["rep"][:2] for c in cl if c["cls"] == "floor"]); tf = cKDTree(fl); corners = []
        for s1 in [s for s in seg_info if s["ori"] in ("+x", "-x")]:
            for s2 in [s for s in seg_info if s["ori"] in ("+y", "-y")]:
                cu, cv = s1["u"], s2["u"]; e1 = min(abs(cv - s1["v0"]), abs(cv - s1["v1"])); e2 = min(abs(cu - s2["v0"]), abs(cu - s2["v1"]))
                xy = (cu * ex + cv * ey)[:2]
                if e1 > 1.0 or e2 > 1.0 or tf.query(xy, k=1)[0] > 0.5 or any(np.hypot(*(np.asarray(c["xy"]) - xy)) <= 0.2 for c in corners):
                    continue
                sy = int(np.sign((s1["v0"] + s1["v1"]) / 2 - cv)); sx = int(np.sign((s2["v0"] + s2["v1"]) / 2 - cu))
                nx = 1 if s1["ori"] == "+x" else -1; ny = 1 if s2["ori"] == "+y" else -1
                kind = "入隅" if (sx == nx and sy == ny) else ("出隅" if (sx == -nx and sy == -ny) else "その他")
                corners.append({"id": len(corners) + 1, "xy": xy.tolist(), "walls": [s1["ori"], s2["ori"]], "kind": kind, "cells": [s1["cells"], s2["cells"]], "end_dist": [e1, e2]})
        res = {"S": S, "axes": {"ex": ex.tolist(), "ey": ey.tolist()}, "n_cells": {k: sum(c["cls"] == k for c in cl) for k in ("wall", "floor", "ceiling")},
               "n_wall_by_ori": dict(Counter(c["ori"] for c in walls)), "segments": seg_info, "corners": corners, "cells": cl}
        json.dump(res, open("%s/cells_%s.json" % (OUT, S), "w"))
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        col = {"+x": "#D55E00", "-x": "#E69F00", "+y": "#0072B2", "-y": "#56B4E9"}; fig, ax = plt.subplots(figsize=(7, 8))
        ax.scatter(fl[:, 0], fl[:, 1], s=6, c="#dddddd", marker="s")
        for o in ORI:
            w = np.array([c["rep"] for c in walls if c["ori"] == o])
            if len(w):
                ax.scatter(w[:, 0], w[:, 1], s=8, c=col[o], label="wall %s (%d)" % (o, len(w)))
        for c in corners:
            ax.plot(*c["xy"], "k^" if c["kind"] == "出隅" else ("kv" if c["kind"] == "入隅" else "kx"), ms=7); ax.annotate(str(c["id"]), c["xy"], fontsize=8, xytext=(3, 3), textcoords="offset points")
        ax.set_aspect("equal"); ax.legend(fontsize=7); ax.set_title("CRASLAB reference %s: wall cells and corners" % S, fontsize=9)
        os.makedirs(DIAG, exist_ok=True); fig.tight_layout(); fig.savefig("%s/cells_%s.png" % (DIAG, S), dpi=110); plt.close(fig)
        print(S, res["n_cells"], res["n_wall_by_ori"], "segments", len(seg_info), "corners", [(c["id"], [round(v, 2) for v in c["xy"]], c["kind"]) for c in corners])


def cover():
    from regbim import io_utils, metrics
    from regbim.labels import NAME_TO_ID
    G = X.GC(); rows = []
    for S in X.REFS:
        cc = json.load(open("%s/cells_%s.json" % (OUT, S))); cells = cc["cells"]; reps = np.array([c["rep"] for c in cells]); isw = np.array([c["cls"] == "wall" for c in cells])
        wall_ids = [k for k in range(len(cells)) if isw[k]]
        for name in INPUTS:
            p = "%s/inputs/%s_%s.ply" % (OUT, S, name)
            if not os.path.exists(p):
                continue
            src = io_utils.load_source_cloud({"source": {"type": "points_ply", "mesh_path": p}}); Y = metrics.apply_sim3(G, src.points); tree = cKDTree(Y)
            dist = tree.query(reps, k=1)[0]
            for d in DELTAS:
                obs = dist <= d
                fr = lambda sel: (float(obs[np.asarray(sel)].mean()) if np.asarray(sel).any() else None)
                seen = [cn["id"] for cn in cc["corners"] if all(any(obs[wall_ids[i]] and np.hypot(*(reps[wall_ids[i]][:2] - np.asarray(cn["xy"]))) <= 1.0 for i in sc) for sc in cn["cells"])]
                wj = np.where(isw & obs)[0]; agree = 0
                for j in wj:
                    nb = tree.query_ball_point(reps[j], d); agree += int(np.mean(src.labels[nb] == NAME_TO_ID["wall"]) > 0.5) if nb else 0
                rows.append({"ref": S, "input": name, "delta": d, "C_wall": fr(isw), "C_wall_ori": {o: fr([c.get("ori") == o for c in cells]) for o in ORI},
                             "C_floor": fr([c["cls"] == "floor" for c in cells]), "C_ceiling": fr([c["cls"] == "ceiling" for c in cells]),
                             "label_agree": float(agree / len(wj)) if len(wj) else None, "corners_seen": seen, "n_corners": len(cc["corners"]), "n_points": int(len(Y))})
            print(S, name, "C_wall@0.3 %.3f" % rows[-1]["C_wall"], "corners", len(rows[-1]["corners_seen"]), "/", rows[-1]["n_corners"], flush=True)
    json.dump(rows, open(OUT + "/cover.json", "w"), indent=1)


def okv(e):
    return bool(e["v"] and e["eR"] < 45 and e["EO"] < 1.0)


def trials():
    from r60_rescore import stages_row, ev
    G = X.GC(); rows = []
    for S in X.REFS:
        om = np.load("%s/refs/omega_%s.npy" % (OUT, S))
        for name in INPUTS:
            p = "%s/results/%s_%s.json" % (OUT, S, name)
            if not os.path.exists(p):
                continue
            rec = json.load(open(p))["rows"]
            for k in sorted(rec, key=int):
                r = rec[k]; d = r["diag"]; P = np.asarray(r["P"])
                row = {"ref": S, "input": name, "k": int(k), "time_s": r["time_s"]}
                row.update(stages_row({"gen": d["gen"], "short": d["short"], "pre": d["selected_pre_icp"], "after": d["after_icp"]}, r["T_est"], P, G, om, None))
                okc = [okv(ev(np.asarray(T), P, G, om, None)) for T in d["after_icp"]]
                fl = [any(okv(ev(np.asarray(T), P, G, om, None)) for T in d[s]) for s in ("gen", "short")] + [any(okc), okv(row["final"])]
                row["gsaf"] = fl; row["after_has_ok"] = fl[2]; row["chk"] = abs(row["final"]["EO"] - r["run_eO"]) if row["final"]["v"] else None
                row["class"] = "success" if fl[3] else (["make", "short", "narrow"][fl.index(False)] if False in fl[:3] else "select")
                sc = np.asarray(d["scores"]); o = list(np.argsort(-sc)); row["drho"] = float(sc[o[0]] - sc[o[1]])
                okm = [sc[i] for i in range(4) if okc[i]]; ngm = [sc[i] for i in range(4) if not okc[i]]
                row["ok_minus_notok"] = float(max(okm) - max(ngm)) if okm and ngm else None; row["ok_ranks"] = [o.index(i) + 1 for i in range(4) if okc[i]]
                rows.append(row)
    json.dump({"rows": rows}, open(OUT + "/trials.json", "w"), indent=1, default=float)
    print("trials", len(rows), "chk max", max(r["chk"] or 0 for r in rows))


def q(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return None if not v else {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))}


def mq(d, f="%.2f"):
    return "—" if not d else (f + "〔" + f + ", " + f + "〕") % (d["median"], d["q25"], d["q75"])


def tables():
    T = json.load(open(OUT + "/trials.json"))["rows"]; C = json.load(open(OUT + "/cover.json")); md = []
    md += ["#### 表 1 段階の分類（成功 / 作成 / 短い ICP / 絞り込み / 選択）と、最後の 4 候補に基準内がある試行のうち最終が失敗した数（N_fail / N_a）\n",
           "| 参照 | 入力 | 試行 | 分類 | N_fail / N_a |", "|---|---|---|---|---|"]
    for S in X.REFS:
        for n in INPUTS:
            x = [r for r in T if r["ref"] == S and r["input"] == n]
            if not x:
                continue
            c = Counter(r["class"] for r in x); na = [r for r in x if r["after_has_ok"]]
            md.append("| %s | %s | %d | %s | %d / %d |" % (S, n, len(x), " / ".join(str(c.get(k, 0)) for k in ("success", "make", "short", "narrow", "select")),
                                                    sum(not r["gsaf"][3] for r in na), len(na)))
    md += ["\n#### 表 2 段階ごとの b と最終の l（E_Ω、Ω_R、m。10 摂動の中央値〔25%, 75%〕）、Δρ、基準内の最高 − 基準外の最高\n",
           "| 参照 | 入力 | b gen | b short | b pre | b after | l | Δρ | 基準内 − 基準外 |", "|---|---|---|---|---|---|---|---|---|"]
    for S in X.REFS:
        for n in INPUTS:
            x = [r for r in T if r["ref"] == S and r["input"] == n]
            if not x:
                continue
            md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (S, n, *[mq(q([r["b_" + st]["EO"] for r in x])) for st in ("gen", "short", "pre", "after")],
                                                                    mq(q([r["l"]["O"] for r in x])), mq(q([r["drho"] for r in x]), "%.4f"), mq(q([r["ok_minus_notok"] for r in x]), "%.4f")))
    for d in (0.3, 0.1, 0.2):
        md += ["\n#### 表 3 被覆（δ = %.1f m%s）\n" % (d, "、本文" if d == 0.3 else "、付録"),
               "| 参照 | 入力 | C_wall | +x | −x | +y | −y | 床 | 天井 | 角 | ラベルの一致 | 点 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        f3 = lambda v: "—" if v is None else "%.3f" % v
        for r in C:
            if abs(r["delta"] - d) < 1e-9:
                o = r["C_wall_ori"]
                md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %d / %d %s | %s | %d |" % (r["ref"], r["input"], f3(r["C_wall"]), f3(o["+x"]), f3(o["-x"]), f3(o["+y"]), f3(o["-y"]),
                                                                                         f3(r["C_floor"]), f3(r["C_ceiling"]), len(r["corners_seen"]), r["n_corners"], r["corners_seen"], f3(r["label_agree"]), r["n_points"]))
    md += ["\n#### 表 4 選択で失った試行（最後の 4 候補に基準内があり最終が基準外）\n"]
    for r in T:
        if r["after_has_ok"] and not r["gsaf"][3]:
            md.append("- %s・%s・k %d・%s・%s・Δρ %.4f・順位 %s・最終の e_Ω %.2f m" % (r["ref"], r["input"], r["k"], r["class"], "".join("T" if v else "F" for v in r["gsaf"]), r["drho"], r["ok_ranks"], r["final"]["EO"]))
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


def demo():
    import r59_fig41 as F
    import r60_fig41_voxel as V
    from regbim import io_utils, metrics, preprocess
    from r41_rescore import per_trial
    import r67_trial as TR
    T = json.load(open(OUT + "/trials.json"))["rows"]; fails = [r for r in T if r["after_has_ok"] and not r["gsaf"][3]]
    if not fails:
        print("no selection failure"); return
    sel = min(fails, key=lambda r: (r["drho"], r["ref"], r["input"], r["k"])); S, n, k = sel["ref"], sel["input"], sel["k"]
    rec = json.load(open("%s/results/%s_%s.json" % (OUT, S, n)))["rows"][str(k)]; P = np.asarray(rec["P"]); d = rec["diag"]; G = X.GC(); om = np.load("%s/refs/omega_%s.npy" % (OUT, S))
    cfg = TR.cfg(); src = io_utils.load_source_cloud({"source": {"type": "points_ply", "mesh_path": "%s/inputs/%s_%s.ply" % (OUT, S, n)}}); dst = ref_cloud(S)
    sp = preprocess.prepare(metrics.transform_cloud(src, P), cfg); dp = preprocess.prepare(dst, cfg); ref = np.asarray(dst.points)
    D = "Registration/output/fig/r68_demo"; os.makedirs(D, exist_ok=True); F.OUT = D
    def put(folder, name, pts, rgb):
        os.makedirs(os.path.join(D, folder), exist_ok=True); F.write_ply(os.path.join(D, folder, name), pts, rgb)
    put("1_gt", "bim_reference.ply", ref, F.BLUE); put("2_initial", "slam_initial.ply", sp.points, F.ORANGE)
    F.preview(os.path.join(D, "1_gt", "preview_top.png"), ref, [], "1_gt (CRASLAB reference %s)" % S); F.preview(os.path.join(D, "2_initial", "preview_top.png"), ref, [sp.points], "2_initial")
    order4 = list(np.argsort(-np.asarray(d["scores"], dtype=float), kind="stable")); top = int(order4[0])
    for folder, Ts in (("3_gen16", d["gen"]), ("4_icp16", d["short"]), ("5_prune4", d["after_icp"]), ("6_final", [rec["T_est"]])):
        rows, clouds = [], []
        for i, Tm in enumerate(Ts):
            Tm = np.asarray(Tm, dtype=np.float64); pts = metrics.apply_sim3(Tm, sp.points); clouds.append(pts)
            name = "slam_final.ply" if folder == "6_final" else "cand_%02d.ply" % i; put(folder, name, pts, F.ORANGE)
            e = per_trial(Tm, P, G, om, None); _, _, s = metrics.decompose_sim3(Tm)
            row = {"cand": i, "file": name, "yaw_index": (i // 4 if folder in ("3_gen16", "4_icp16") else (i if folder == "5_prune4" else top)),
                   "rank_in_record": (i % 4 + 1 if folder in ("3_gen16", "4_icp16") else (order4.index(i) + 1 if folder == "5_prune4" else 1)),
                   **{"T%d%d" % (a, b): float(Tm[a, b]) for a in range(4) for b in range(4)}, "scale": float(s), "eR_deg": float(e["eR"]), "eO_m": float(e["eO"]),
                   "correct_main": int(bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0))}
            if folder == "4_icp16":
                row["score_short_record"] = float(d["score_short"][i])
            if folder == "5_prune4":
                row["score_record"] = float(d["scores"][i]); row["selected"] = int(i == top)
            if folder == "6_final":
                row["score_record"] = float(d["scores"][top]); row["T_est_eq_after_icp_top"] = int(np.array_equal(Tm, np.asarray(d["after_icp"][top])))
            rows.append(row)
        with open(os.path.join(D, folder, "transforms.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        F.preview(os.path.join(D, folder, "preview_top.png"), ref, clouds, "%s (%d)" % (folder, len(Ts)))
    json.dump({"selected": {"ref": S, "input": n, "k": k, "drho": sel["drho"], "ok_ranks": sel["ok_ranks"], "final_EO": sel["final"]["EO"]}}, open(D + "/_info.json", "w"), indent=1)
    V.SRC = D; V.main(0.10); print("demo", S, n, k, sel["drho"])


if __name__ == "__main__":
    {"cells": cells, "cover": cover, "trials": trials, "tables": tables, "demo": demo}[sys.argv[1]]()
