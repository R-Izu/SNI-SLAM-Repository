"""R69 の集計（sni-slam の環境、ブランチ `exp/r70`〜。**回す前に commit する。位置合わせは回さない。**

R68 の集計（`r68_score.py`）の関数を、置き場所 `~/rizu/r69_data/` で使う。
- 試行（§4 の 1〜3・5・6）：`r68_score.trials` と同じ量（段階の分類、b gen・short・pre・after、l、Δρ、基準内 − 基準外、最後の 4 候補に基準内がある試行と最終の失敗）
- 被覆（§3-5）：S の区画（R68 の `cells_<S>.json`）と、隣の部屋 N の区画（R68 の `cells_<N>.json`、同じ規則で作ったもの）の C_wall（δ 0.3 m。0.1・0.2 m も）
- 置かれた場所（§3-4）：最終と最後の 4 候補それぞれの変換 T で、Ω_R の点を T · P で置いたときの重心が、どの部屋の範囲（指示書 R68 §2-1 の表、広げない）に入るか。
  どれにも入らなければ「それ以外」。表は「本物の部屋（S）」「隣の部屋（N）」「それ以外」
- 図：参照 R2・q 0.75・q_N 1.0・k 0 の最後の 4 候補の Ω_R の点（G_C の座標）を、IFC の壁の上に色分けして重ねた上から見た図
出力：`~/rizu/r69_data/trials.json`・`cover.json`、表 `Registration/output/diag/r69/tables.md`、図 `Registration/output/diag/r69/placement_R2_q0p75_n1p0_k0.png`
export（R70 の 4 本目のため、2026-12-03）：参照 R2・q 0.75・q_N 1.0・k 0 を R59 と同じ 6 段階の形で書き出す（`r68_score.demo` と同じ手順、試行を指定）。
  出力 `Registration/output/fig/r69_demo/`・`r69_demo_v0p10/`
使い方：python r69_score.py cover ／ trials ／ tables ／ figure ／ export
"""
import json, os, shutil, sys
from collections import Counter
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r55", "Registration/scripts/r60", "Registration/scripts/r67",
          "Registration/scripts/r68", "Registration/scripts/r69", "Registration/scripts/r59"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402
import r68_score as S68                                         # noqa: E402
import r69 as R9                                                # noqa: E402

OUT = R9.OUT; DIAG = "Registration/output/diag/r69"
GRID = ["q%s_n%s" % (q, qn) for q in R9.QS for qn in R9.QN]
SETS = {"R2": GRID, "R1": GRID + R9.R1REST, "R2d": R9.DENSE}


def room_of(xy):
    for n, (x0, x1, y0, y1) in X.ROOMS.items():
        if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1:
            return n
    return "other"


def setup():
    X.OUT = OUT; S68.OUT = OUT
    for S in ("R1", "R2"):
        if not os.path.exists("%s/cells_%s.json" % (OUT, S)):
            shutil.copy("%s/cells_%s.json" % (R9.R68D, S), "%s/cells_%s.json" % (OUT, S))
    if not os.path.exists(OUT + "/cells_R2d.json"):
        shutil.copy(OUT + "/cells_R2.json", OUT + "/cells_R2d.json")


def cover():
    setup()
    rows = []
    for S, names in SETS.items():
        X.REFS = [S]; S68.INPUTS = names; S68.cover(); rows += json.load(open(OUT + "/cover.json"))
    # 隣の部屋の C_wall(N)
    from regbim import io_utils, metrics
    from scipy.spatial import cKDTree
    G = X.GC(); extra = []
    for S, names in (("R2", GRID), ("R1", GRID)):
        Nn = X.NB[S]; cc = json.load(open("%s/cells_%s.json" % (OUT, Nn))); reps = np.array([c["rep"] for c in cc["cells"]]); isw = np.array([c["cls"] == "wall" for c in cc["cells"]])
        for name in names:
            src = io_utils.load_source_cloud({"source": {"type": "points_ply", "mesh_path": "%s/inputs/%s_%s.ply" % (OUT, S, name)}})
            d = cKDTree(metrics.apply_sim3(G, src.points)).query(reps[isw], k=1)[0]
            extra.append({"ref": S, "input": name, **{"C_wall_N_%.1f" % dd: float((d <= dd).mean()) for dd in (0.1, 0.2, 0.3)}})
    json.dump(rows, open(OUT + "/cover.json", "w"), indent=1); json.dump(extra, open(OUT + "/cover_N.json", "w"), indent=1)
    print("cover rows", len(rows), "N rows", len(extra))


def trials():
    setup()
    from regbim import metrics
    rows = []
    for S, names in SETS.items():
        X.REFS = [S]; S68.INPUTS = names; S68.trials(); rows += json.load(open(OUT + "/trials.json"))["rows"]
    for r in rows:
        S = r["ref"]; Sroom = "R2" if S == "R2d" else S; Nroom = X.NB[Sroom]
        rec = json.load(open("%s/results/%s_%s.json" % (OUT, S, r["input"])))["rows"][str(r["k"])]
        om = np.load("%s/refs/omega_%s.npy" % (OUT, S)); P = np.asarray(rec["P"])
        def place(T):
            c = metrics.apply_sim3(np.asarray(T) @ P, om).mean(0)[:2]; rm = room_of(c)
            return {"room": rm, "where": "S" if rm == Sroom else ("N" if rm == Nroom else "other"), "xy": c.tolist()}
        r["placed_final"] = place(rec["T_est"]); r["placed_after"] = [place(T) for T in rec["diag"]["after_icp"]]
        if r["input"].startswith("q") and "_n" in r["input"]:
            r["q"], r["q_N"] = r["input"].split("_n")[0][1:], r["input"].split("_n")[1]
    json.dump({"rows": rows}, open(OUT + "/trials.json", "w"), indent=1, default=float)
    print("trials", len(rows), "chk max", max(r["chk"] or 0 for r in rows))


def tables():
    T = json.load(open(OUT + "/trials.json"))["rows"]; C = {(r["ref"], r["input"], r["delta"]): r for r in json.load(open(OUT + "/cover.json"))}
    CN = {(r["ref"], r["input"]): r for r in json.load(open(OUT + "/cover_N.json"))}
    md = ["#### 表 1 q × q_N（参照 R2・R1）\n", "| 参照 | q | q_N | 成功 | 分類（成功/作成/短い ICP/絞り込み/選択） | N_fail / N_a | b gen | b short | b pre | b after | l | Δρ | C_wall(S) | C_wall(N) | 最終の置かれた場所（S / N / それ以外） |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for S in ("R2", "R1"):
        for q in R9.QS:
            for qn in R9.QN:
                n = "q%s_n%s" % (q, qn); x = [r for r in T if r["ref"] == S and r["input"] == n]
                if not x:
                    continue
                c = Counter(r["class"] for r in x); na = [r for r in x if r["after_has_ok"]]; pl = Counter(r["placed_final"]["where"] for r in x)
                md.append("| %s | %s | %s | %d | %s | %d / %d | %s | %s | %s | %s | %s | %s | %.3f | %.3f | %d / %d / %d |" % (
                    S, q.replace("p", "."), qn.replace("p", "."), c.get("success", 0), " / ".join(str(c.get(k, 0)) for k in ("success", "make", "short", "narrow", "select")),
                    sum(not r["gsaf"][3] for r in na), len(na), *[S68.mq(S68.q([r["b_" + s]["EO"] for r in x])) for s in ("gen", "short", "pre", "after")],
                    S68.mq(S68.q([r["l"]["O"] for r in x])), S68.mq(S68.q([r["drho"] for r in x]), "%.4f"), C[(S, n, 0.3)]["C_wall"], CN[(S, n)]["C_wall_N_0.3"],
                    pl.get("S", 0), pl.get("N", 0), pl.get("other", 0)))
    md += ["\n#### 表 2 R1 の残り（R68 の入力）と R2 の密な参照（R2d）\n", "| 参照 | 入力 | 成功 | 分類 | N_fail / N_a | b gen | b short | b pre | b after | l | Δρ | C_wall(S) | 最終の置かれた場所（S / N / それ以外） |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for S, names in (("R1", R9.R1REST), ("R2d", R9.DENSE)):
        for n in names:
            x = [r for r in T if r["ref"] == S and r["input"] == n]
            if not x:
                continue
            c = Counter(r["class"] for r in x); na = [r for r in x if r["after_has_ok"]]; pl = Counter(r["placed_final"]["where"] for r in x)
            md.append("| %s | %s | %d | %s | %d / %d | %s | %s | %s | %s | %s | %s | %.3f | %d / %d / %d |" % (
                S, n, c.get("success", 0), " / ".join(str(c.get(k, 0)) for k in ("success", "make", "short", "narrow", "select")), sum(not r["gsaf"][3] for r in na), len(na),
                *[S68.mq(S68.q([r["b_" + s]["EO"] for r in x])) for s in ("gen", "short", "pre", "after")], S68.mq(S68.q([r["l"]["O"] for r in x])),
                S68.mq(S68.q([r["drho"] for r in x]), "%.4f"), C[(S, n, 0.3)]["C_wall"], pl.get("S", 0), pl.get("N", 0), pl.get("other", 0)))
    md += ["\n#### 表 3 最後の 4 候補の置かれた場所（参照 × q × q_N、40 候補のうち S / N / それ以外）\n", "| 参照 | q | q_N | S | N | それ以外 |", "|---|---|---|---|---|---|"]
    for S in ("R2", "R1"):
        for q in R9.QS:
            for qn in R9.QN:
                x = [r for r in T if r["ref"] == S and r["input"] == "q%s_n%s" % (q, qn)]
                if x:
                    pc = Counter(p["where"] for r in x for p in r["placed_after"]); md.append("| %s | %s | %s | %d | %d | %d |" % (S, q.replace("p", "."), qn.replace("p", "."), pc.get("S", 0), pc.get("N", 0), pc.get("other", 0)))
    md += ["\n#### 表 4 選択で失った試行\n"]
    for r in T:
        if r["after_has_ok"] and not r["gsaf"][3]:
            md.append("- %s・%s・k %d・%s・%s・Δρ %.4f・順位 %s・最終の e_Ω %.2f m・最終の置かれた部屋 %s" % (r["ref"], r["input"], r["k"], r["class"], "".join("T" if v else "F" for v in r["gsaf"]),
                                                                                r["drho"], r["ok_ranks"], r["final"]["EO"], r["placed_final"]["room"]))
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables.md", "w").write("\n".join(md) + "\n"); print("\n".join(md[:60]))


def figure():
    from regbim import metrics
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rec = json.load(open(OUT + "/results/R2_q0p75_n1p0.json"))["rows"]["0"]; P = np.asarray(rec["P"]); om = np.load(OUT + "/refs/omega_R2.npy")
    z = np.load(X.C + "/craslab_ifc_dense5m_n.npz"); Q = z["points"]; i = np.where(z["labels"] == 1)[0]; i = np.random.default_rng(0).choice(i, 200000, replace=False)
    fig, ax = plt.subplots(figsize=(9, 11)); ax.scatter(Q[i, 0], Q[i, 1], s=0.2, c="#BBBBBB", label="IFC wall")
    cols = ["#D55E00", "#0072B2", "#009E73", "#CC79A7"]; sc = rec["diag"]["scores"]
    for j, T in enumerate(rec["diag"]["after_icp"]):
        Y = metrics.apply_sim3(np.asarray(T) @ P, om); s = np.random.default_rng(0).choice(len(Y), 4000, replace=False)
        ax.scatter(Y[s, 0], Y[s, 1], s=0.6, c=cols[j], label="candidate %d (score %.4f)%s" % (j + 1, sc[j], " = final" if np.array_equal(np.asarray(T), np.asarray(rec["T_est"])) else ""))
    for n, (x0, x1, y0, y1) in X.ROOMS.items():
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", lw=0.6); ax.annotate(n, ((x0 + x1) / 2, y1 - 0.8), ha="center", fontsize=10)
    ax.set_aspect("equal"); ax.legend(markerscale=10, fontsize=8, loc="lower left"); ax.set_title("R2, q 0.75, q_N 1.0, k 0: the last 4 candidates (Omega_R points)", fontsize=9)
    os.makedirs(DIAG, exist_ok=True); fig.tight_layout(); fig.savefig(DIAG + "/placement_R2_q0p75_n1p0_k0.png", dpi=110); plt.close(fig)


def export(S="R2", n="q0p75_n1p0", k=0):
    import csv
    import r59_fig41 as F
    import r60_fig41_voxel as V
    import r67_trial as TR
    from regbim import io_utils, metrics, preprocess
    from r41_rescore import per_trial
    setup()
    rec = json.load(open("%s/results/%s_%s.json" % (OUT, S, n)))["rows"][str(k)]; P = np.asarray(rec["P"]); d = rec["diag"]; G = X.GC(); om = np.load("%s/refs/omega_%s.npy" % (OUT, S))
    cfg = TR.cfg(); src = io_utils.load_source_cloud({"source": {"type": "points_ply", "mesh_path": "%s/inputs/%s_%s.ply" % (OUT, S, n)}}); dst = S68.ref_cloud(S)
    sp = preprocess.prepare(metrics.transform_cloud(src, P), cfg); ref = np.asarray(dst.points)
    D = "Registration/output/fig/r69_demo"; os.makedirs(D, exist_ok=True); F.OUT = D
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
            e = per_trial(Tm, P, G, om, None); _, _, s_ = metrics.decompose_sim3(Tm)
            row = {"cand": i, "file": name, "yaw_index": (i // 4 if folder in ("3_gen16", "4_icp16") else (i if folder == "5_prune4" else top)),
                   "rank_in_record": (i % 4 + 1 if folder in ("3_gen16", "4_icp16") else (order4.index(i) + 1 if folder == "5_prune4" else 1)),
                   **{"T%d%d" % (a, b): float(Tm[a, b]) for a in range(4) for b in range(4)}, "scale": float(s_), "eR_deg": float(e["eR"]), "eO_m": float(e["eO"]),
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
    json.dump({"selected": {"ref": S, "input": n, "k": k}}, open(D + "/_info.json", "w"), indent=1)
    V.SRC = D; V.main(0.10); print("export", S, n, k)


if __name__ == "__main__":
    {"cover": cover, "trials": trials, "tables": tables, "figure": figure, "export": export}[sys.argv[1]]()
