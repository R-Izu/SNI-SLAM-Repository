"""R100：(1) 評価用の正解変換を G1〜G8 に替えた採点し直し（位置合わせは回さない）、(2) S3 の比較に使っていない条件で A・C を回す
（sni-slam の環境、ブランチ `exp/r100`、`exp/r99` から）。**回す前に commit する。**

(1) 対象：表 4 の Building A 720 試行（`r85.files()` の M3）。A ＝ 記録、C ＝ R99（`~/rizu/r99_data/C/M3_*`）。入力・P・Ω・候補・最終の変換は固定し、G だけを
  `r41_rescore.real_criteria(scene)` の G1〜G8 に替える。Ω は `Registration/output/diag/omega.npz[scene]`（`r49_score.truth` と同じ）。
  基準：主 45°・1.00 m、厳しい 10°・0.30 m。3 段階は R87 の規則（g0 ＝ gen、s ＝ short、a ＝ after_icp、f ＝ T_est）
使い方：python r100.py gt ／ gt_tables
出力：`~/rizu/r100_data/gt_trials.json`、Vault `Reports/assets/r100/`
"""
import json, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.join(os.path.expanduser("~/rizu/SNI-SLAM"), "Registration/scripts/r98"))
import r98 as R98                                               # noqa: E402

H = R98.H; OUT = H + "/r100_data"; OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r100"
BOUNDS = {"main": (45.0, 1.0), "strict": (10.0, 0.3)}
CL = ("success", "generation", "pruning", "selection")
GS = [str(j) for j in range(1, 9)]


def gt_job(a):
    from r41_rescore import per_trial, real_criteria
    data, w, x1, x2, path = a
    scene = x2.split("__")[0]
    Gs = {str(j): np.asarray(G) for j, G in real_criteria(scene).items()}
    om = np.load("Registration/output/diag/omega.npz")[scene]
    d79 = "M3 R52" if w == "head" else "M3 R66"
    rec = json.load(open(path))["rows"]; C = json.load(open("%s/r99_data/C/%s_%s.json" % (H, d79.replace(" ", "_"), "_".join((x1, x2)))))["rows"]
    out = []
    for k in range(10):
        r = rec[str(k)]; c = C[str(k)]; P = np.asarray(r["P"])
        srcs = {"A": {"gen": r["diag"]["gen"], "short": r["diag"]["short"], "after_icp": r["diag"]["after_icp"], "final": [r["T_est"]]},
                "C": {"gen": c["gen"], "short": c["short"], "after_icp": c["after_icp"], "final": [c["T_est"]]}}
        row = {"w": w, "f": x1, "target": x2, "scan": scene, "ref": x2.split("__")[1], "k": k}
        for cn, st in srcs.items():
            for g in GS:
                ev = {s: [per_trial(np.asarray(T), P, Gs[g], om, None) for T in Ts] for s, Ts in st.items()}
                for bn, (bR, bO) in BOUNDS.items():
                    ok = lambda e: bool(e["v"] and e["eR"] < bR and e["eO"] < bO)   # noqa: E731
                    fl = tuple(any(ok(e) for e in ev[s]) for s in ("gen", "short", "after_icp", "final"))
                    row["%s_G%s_%s" % (cn, g, bn)] = R98.cls3(fl)
        out.append(row)
    return out


def gt():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    jobs = [a for a in R98.r85.files() if a[0] == "M3"]
    with Pool(10) as pool:
        rows = [r for part in pool.map(gt_job, jobs, chunksize=1) for r in part]
    json.dump({"rows": rows, "time_s": time.time() - t0}, open(OUT + "/gt_trials.json", "w"))
    print("rows", len(rows), "%.0fs" % (time.time() - t0))


def gt_spread():
    """S5：スキャンごとに G1 と各 G の差（Ω 上の RMS、回転の角度）"""
    from r41_rescore import real_criteria
    from criterion_verdict import d_omega
    from regbim import metrics
    cs = json.load(open("Registration/output/diag/criterion_spread.json"))["scenes"]
    out = {}
    for sc in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
        Gs = {str(j): np.asarray(G) for j, G in real_criteria(sc).items()}; om = np.load("Registration/output/diag/omega.npz")[sc]
        R1, _, s1 = metrics.decompose_sim3(Gs["1"]); out[sc] = {}
        for g in GS:
            Rg, _, sg = metrics.decompose_sim3(Gs[g])
            out[sc][g] = {"eO_vs_G1": float(d_omega(Gs[g], Gs["1"], om)), "rot_vs_G1_deg": float(metrics.rotation_error_deg(Rg, R1)), "scale_ratio_vs_G1": float(sg / s1),
                          "centroid_disp_vs_G1_R97B3": cs[sc]["p0_disp_vs_1"].get(g)}
    return out


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def gt_tables():
    rows = json.load(open(OUT + "/gt_trials.json"))["rows"]; os.makedirs(OUTD, exist_ok=True); md = []; chk = {"n": len(rows)}
    BJ = {"main": "主（45°・1.00 m）", "strict": "厳しい（10°・0.30 m）"}
    # 照合：G1 で R99 §2 の件数
    chk["G1_counts"] = {"%s_%s" % (cn, bn): [Counter(r["%s_G1_%s" % (cn, bn)] for r in rows)[k] for k in CL] for cn in "AC" for bn in BOUNDS}
    for bn in BOUNDS:
        md += ["", "#### S1 G1〜G8 × A・C の 3 段階（%s、720 試行）" % BJ[bn], "", "G2〜G6 ＝ `criterion_spread.json` の作り方 2〜6、G7・G8 ＝ `r39_criteria.json`（G7 は壁だけの ICP、G8 は縮尺も動く）", ""]
        tab = []
        for g in GS:
            for cn in "AC":
                c = Counter(r["%s_G%s_%s" % (cn, g, bn)] for r in rows); tab.append(["G" + g, cn] + [c[k] for k in CL])
        md += md_table(["G", "条件", "成功", "作成", "絞り込み", "選択"], tab)
    for bn in BOUNDS:
        md += ["", "#### S2 スキャン別の成功（%s、各 180 試行）：A / C（C − A）" % BJ[bn], ""]
        tab = []
        for g in GS:
            cells = []
            for sc in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
                x = [r for r in rows if r["scan"] == sc]; a = sum(r["A_G%s_%s" % (g, bn)] == "success" for r in x); c = sum(r["C_G%s_%s" % (g, bn)] == "success" for r in x)
                cells.append("%d / %d（%+d）" % (a, c, c - a))
            tab.append(["G" + g] + cells)
        md += md_table(["G", "cor_a", "cor_b", "cor_c", "cor_d"], tab)
        md += ["", "スキャン別の 3 段階（成功 / 作成 / 絞り込み / 選択）は `assets/r100/gt_by_scan.csv`"]
    md += ["", "#### S3 A → C の回復数・喪失数（回復 ＝ A 失敗 → C 成功、喪失 ＝ A 成功 → C 失敗）", ""]
    tab = []
    for g in GS:
        tab.append(["G" + g] + ["%d / %d" % (sum(r["A_G%s_%s" % (g, bn)] != "success" and r["C_G%s_%s" % (g, bn)] == "success" for r in rows),
                                             sum(r["A_G%s_%s" % (g, bn)] == "success" and r["C_G%s_%s" % (g, bn)] != "success" for r in rows)) for bn in BOUNDS])
    md += md_table(["G", "主：回復 / 喪失", "厳しい：回復 / 喪失"], tab)
    md += ["", "#### S4 試行ごとの成否が G で一致するか（720 試行）", ""]
    tab = []
    for gset, gj in ((GS, "G1〜G8"), (GS[:6], "G1〜G6")):
        for cn in "AC":
            for bn in BOUNDS:
                v = [tuple(r["%s_G%s_%s" % (cn, g, bn)] == "success" for g in gset) for r in rows]
                tab.append([gj, cn, BJ[bn], sum(all(t) for t in v), sum(any(t) and not all(t) for t in v), sum(not any(t) for t in v)])
    md += md_table(["G の組", "条件", "境界", "全部で成功", "G によって変わる", "全部で失敗"], tab)
    sp = gt_spread()
    md += ["", "#### S5 スキャンごとの G1 と各 G の差（Ω 上の RMS e_Ω(G_i, G1)、回転の角度、縮尺の比、重心の変位〔R97 B3、`criterion_spread.json` の `p0_disp_vs_1`、G2〜G6 だけ〕）", ""]
    tab = []
    for sc, d in sp.items():
        for g in GS[1:]:
            x = d[g]; tab.append([sc, "G" + g, "%.4f" % x["eO_vs_G1"], "%.4f" % x["rot_vs_G1_deg"], "%.5f" % x["scale_ratio_vs_G1"],
                                  "%.4f" % x["centroid_disp_vs_G1_R97B3"] if x["centroid_disp_vs_G1_R97B3"] is not None else "記録なし"])
    md += md_table(["スキャン", "G", "e_Ω(G_i, G1)（m）", "回転の差（°）", "縮尺の比（G_i / G1）", "重心の変位（m）"], tab)
    import csv
    with open(OUTD + "/gt_by_scan.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh); wr.writerow(["G", "条件", "境界", "スキャン", "試行", "成功", "作成", "絞り込み", "選択"])
        for g in GS:
            for cn in "AC":
                for bn in BOUNDS:
                    for sc in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
                        x = [r for r in rows if r["scan"] == sc]; c = Counter(r["%s_G%s_%s" % (cn, g, bn)] for r in x)
                        wr.writerow(["G" + g, cn, bn, sc, len(x)] + [c[k] for k in CL])
    open(OUTD + "/gt_tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
    json.dump({"check": chk, "spread": sp}, open(OUTD + "/gt_check.json", "w"), indent=1); print(json.dumps(chk))


# ---------------- (2) S3 の比較に使っていない 14 条件で A・C ----------------
"""(2)（回す前に固定。指示書 §2-1）
P1：Building A の `m3_block_a`〜`d` × E2・E3、`m3_room_a`・`m3_room_b` × E3（全フレーム）。config は `r49_run.config("real", t, "full")`（R49 の f 1.0 と同じ。source は slam_mesh の 200,000 点・seed 0）
P2：CRASLAB の参照 R3（R72b の `r72_data/refs/R3.npz`、Ω は `refs/omega_R3.npy`）。入力（R68 の作り方：G_C で置いた座標で箱の和をとり、元の座標の点から `default_rng(0)` で 200,000 点、
  クラスは `r67_trial.MAP`、色で `points_ply`）：(i) `R3_SC` ＝ R3 の箱 ∪ C の箱、(ii) `R3_all` ＝ 点群全体、(iii) `R3_q1p0_R2` ＝ R3 の箱 ∪ R2 の箱、
  (iv) `R3_q0p75_R2` ＝ R3 の箱の y の小さい方から 0.75 ∪ R2 の箱（箱は R68 §2-1 の範囲を 0.35 m 広げたもの）
摂動：R37 §2 と同じ生成器（`default_rng(seed)` から `metrics.random_sim3(rng, cfg["eval"]["perturb"])` を 10 回）、seed ＝ 20261223 ＋ 番号
  （block_a 0、block_b 1、block_c 2、block_d 3、room_a 4、room_b 5、R3 6）。同じスキャンの E2・E3、R3 の 4 条件、A と C で同じ P。回す前に `~/rizu/r100_data/P_<番号>.npy` に保存
A・C：R99 と同じ（`r99.install(None, None)` ＝ 元の `register`、`r99.install("S3", "S3")`）。S3 の範囲は `r98.ref_range(参照)`。G は得点に渡さない
"""
P1 = [("m3_block_a", "E2"), ("m3_block_a", "E3"), ("m3_block_b", "E2"), ("m3_block_b", "E3"), ("m3_block_c", "E2"), ("m3_block_c", "E3"),
      ("m3_block_d", "E2"), ("m3_block_d", "E3"), ("m3_room_a", "E3"), ("m3_room_b", "E3")]
P2 = ["R3_SC", "R3_all", "R3_q1p0_R2", "R3_q0p75_R2"]
PIDX = {"m3_block_a": 0, "m3_block_b": 1, "m3_block_c": 2, "m3_block_d": 3, "m3_room_a": 4, "m3_room_b": 5, "R3": 6}
SEED0 = 20261223


def conditions():
    return [("P1", "%s__%s" % (s, e), PIDX[s]) for s, e in P1] + [("P2", n, PIDX["R3"]) for n in P2]


def setup2(grp, name):
    from regbim import io_utils
    from regbim.labels import LabeledCloud
    if grp == "P1":
        import r49_run as RR
        cfg = RR.config("real", name, "full"); return cfg, io_utils.load_source_cloud(cfg), io_utils.load_reference_cloud(cfg)
    import r67_trial as TR
    cfg = TR.cfg(); cfg["source"] = {"type": "points_ply", "mesh_path": "%s/inputs/%s.ply" % (OUT, name)}
    z = np.load(H + "/r72_data/refs/R3.npz")
    return cfg, io_utils.load_source_cloud(cfg), LabeledCloud(points=z["points"], labels=z["labels"], normals=z["normals"], meta={"r100_ref": "R3"})


def truth2(grp, name):
    if grp == "P1":
        from r41_rescore import real_criteria
        sc = name.split("__")[0]
        return {str(j): np.asarray(G) for j, G in real_criteria(sc).items()}, np.load("Registration/output/diag/omega.npz")[sc]
    return {"1": R98.X.GC()}, np.load(H + "/r72_data/refs/omega_R3.npy")


def prep2():
    """P2 の入力、摂動の保存、監査の量（範囲の外の点の割合 r_out、対象室の C_wall）"""
    import open3d as o3d
    from scipy.spatial import cKDTree
    from regbim import metrics
    from regbim.labels import LABEL_COLORS, NAME_TO_ID
    import r67_trial as TR, r49_run as RR, r76 as R76
    from r67_align import read_ply
    X = R98.X; os.makedirs(OUT + "/inputs", exist_ok=True); info = {"inputs": {}, "audit": {}}
    P, L = read_ply(); G = X.GC(); Y = P @ G[:3, :3].T + G[:3, 3]
    lab = np.array([NAME_TO_ID[TR.MAP[x]] if x in TR.MAP else NAME_TO_ID["background"] for x in range(64)])[L]
    masks = {"R3_SC": X.inbox(Y, X.box("R3")) | X.inbox(Y, X.box("C")), "R3_all": np.ones(len(Y), bool),
             "R3_q1p0_R2": X.inbox(Y, X.box("R3")) | X.inbox(Y, X.box("R2")), "R3_q0p75_R2": X.inbox(Y, X.box("R3", 0.75)) | X.inbox(Y, X.box("R2"))}
    for n, m in masks.items():
        ii = np.where(m)[0]; sel = np.sort(np.random.default_rng(0).choice(ii, min(200000, len(ii)), replace=False))
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[sel])); pc.colors = o3d.utility.Vector3dVector(LABEL_COLORS[lab[sel]] / 255.0)
        o3d.io.write_point_cloud("%s/inputs/%s.ply" % (OUT, n), pc); info["inputs"][n] = {"n_selected_2cm": int(len(ii)), "n_source": int(len(sel))}
    # 摂動（回す前に保存）
    pert = RR.config("real", "m3_block_a__E2", "full")["eval"]["perturb"]; pert_c = TR.cfg()["eval"]["perturb"]
    info["perturb_equal_P1_P2"] = pert == pert_c; info["perturb"] = pert
    for s, i in PIDX.items():
        rng = np.random.default_rng(SEED0 + i); np.save("%s/P_%d.npy" % (OUT, i), np.array([metrics.random_sim3(rng, pert) for _ in range(10)]))
    # 監査：範囲の外の点の割合（正解の配置で置いた source の点）と、対象室の壁の区画の被覆 C_wall（δ 0.3 m）
    for grp, name, _ in conditions():
        cfg, src, dst = setup2(grp, name); Gs, om = truth2(grp, name); Ysrc = metrics.apply_sim3(Gs["1"], src.points)
        if grp == "P1":
            E = name.split("__")[1]; inside = R76.m3_range(E)(Ysrc[:, :2]); cells = json.load(open(H + "/r66_data/cells_E2.json"))["cells"]
        else:
            inside = X.inbox(Ysrc, X.box("R3")); cells = json.load(open(H + "/r72_data/cells_R3.json"))["cells"]
        reps = np.array([c["rep"] for c in cells if c["cls"] == "wall"]); d = cKDTree(Ysrc).query(reps, k=1)[0]
        info["audit"]["%s|%s" % (grp, name)] = {"n_src": int(len(Ysrc)), "r_out": float((~inside).mean()), "C_wall_target_0p3": float((d <= 0.3).mean()),
                                                "n_wall_cells": int(len(reps)), "n_ref": int(len(dst.points)), "n_omega": int(len(om)), "G": sorted(Gs)}
        print(grp, name, info["audit"]["%s|%s" % (grp, name)], flush=True)
    json.dump(info, open(OUT + "/prep2.json", "w"), indent=1)


def cond2_job(a):
    sys.path.insert(0, os.path.join(os.path.expanduser("~/rizu/SNI-SLAM"), "Registration/scripts/r99"))
    import r99 as R99
    grp, name, pidx, mode, ks, Pfile, tag = a
    out_p = "%s/%s/%s_%s.json" % (OUT, tag, name, mode)
    if os.path.exists(out_p):
        return out_p
    cfg, src, dst = setup2(grp, name); R99.RANGE["r"] = R98.ref_range(dst); Ps = np.load(Pfile); rows = {}
    for k in ks:
        if mode == "A":
            R99.install(None, None)
        else:
            R99.install("S3", "S3")
        rows[str(k)] = R99.run_trial(cfg, src, dst, Ps[k]); rows[str(k)]["P"] = Ps[k].tolist()
        print("done", tag, name, mode, k, "%.0fs" % rows[str(k)]["time_s"], flush=True)
    os.makedirs(os.path.dirname(out_p), exist_ok=True); json.dump({"rows": rows}, open(out_p, "w"))
    return out_p


def run2(npar):
    jobs = [(g, n, i, m, range(10), "%s/P_%d.npy" % (OUT, i), "runs") for g, n, i in conditions() for m in ("A", "C")]
    with Pool(npar) as pool:
        for j, p in enumerate(pool.imap_unordered(cond2_job, jobs, chunksize=1)):
            print("cond", j + 1, len(jobs), p, flush=True)


def check2():
    """受入条件：R3 の q0p75_Sonly（R72b）を古い P で A・C とも 2 試行。記録（A：R72b、C：R99）と照合"""
    import r79
    sys.path.insert(0, os.path.join(os.path.expanduser("~/rizu/SNI-SLAM"), "Registration/scripts/r99"))
    import r99 as R99
    cfg, src, dst, recs, G, om, inside, c = r79.setup("CRASLAB R72b", ("R3", "q0p75_Sonly"))
    R99.RANGE["r"] = R98.ref_range(dst); Crec = json.load(open(H + "/r99_data/C/CRASLAB_R72b_R3_q0p75_Sonly.json"))["rows"]; res = {}
    for mode in ("A", "C"):
        for k in (0, 1):
            R99.install(None, None) if mode == "A" else R99.install("S3", "S3")
            r = R99.run_trial(cfg, src, dst, np.asarray(recs[str(k)]["P"])); ref = recs[str(k)]["T_est"] if mode == "A" else Crec[str(k)]["T_est"]
            res["%s_k%d" % (mode, k)] = float(np.abs(np.asarray(r["T_est"]) - np.asarray(ref)).max())
    print(res); os.makedirs(OUT, exist_ok=True); json.dump(res, open(OUT + "/check2.json", "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run2":
        run2(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    else:
        {"gt": gt, "gt_tables": gt_tables, "prep2": prep2, "check2": check2}[cmd]()
