"""R66 §3-4：デモ用の書き出し（選択で失った試行を 1 つ、R59 の図 4.1 と同じ形で）（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。位置合わせは回さない。**

- 試行の選び方（指示書 §3-4、固定）：§3-0 の数え直し（`~/rizu/r66_data/select_recount.json` の `fails`）のうち、f 0.6・m3_cor_c の試行で Δρ が最小のもの
- 記録：R52 の f 0.6（`~/rizu/r52_data/results/f0p6/<target>.json` の `rows[k]`）。config は `r52_run.config(target, "0p6")`
- 書き出しの手順は R59（`r59_fig41.py` の `main` と同じ：参照は `load_reference_cloud`、SLAM は `prepare(transform_cloud(src, P))`、
  3〜6 は記録の変換をその点にかけたもの、`transforms.csv` の欄も同じ）。違いは 2 つ：
  (1) 4_icp16 の採点は R52 の記録の `score_short` を `score_short_record` の欄に書く（R59 は再計算した値だけ）、(2) 参照は選んだ試行の参照（E2 か E3）
- 間引き：R60 と同じ `r60_fig41_voxel.main(0.10)`（元のフォルダを `SRC` に与える）
出力：`Registration/output/fig/r66_demo_select/` と `Registration/output/fig/r66_demo_select_v0p10/`
"""
import csv, json, os, sys
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52", "Registration/scripts/r59", "Registration/scripts/r60"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
from regbim import io_utils, metrics, preprocess                # noqa: E402
from r41_rescore import per_trial, real_criteria                # noqa: E402
import r52_run as R52                                           # noqa: E402
import r59_fig41 as F                                           # noqa: E402

OUT = "Registration/output/fig/r66_demo_select"
BLUE, ORANGE = F.BLUE, F.ORANGE


def main():
    fails = json.load(open(os.path.expanduser("~/rizu/r66_data/select_recount.json")))["fails"]
    cand = [r for r in fails if r["f"] == "0p6" and r["scan"] == "m3_cor_c"]
    sel = min(cand, key=lambda r: (r["drho"], r["target"], r["k"]))
    target, k, scan, ref_name = sel["target"], sel["k"], sel["scan"], sel["ref"]
    cfg = R52.config(target, "0p6")
    rec = json.load(open(os.path.expanduser("~/rizu/r52_data/results/f0p6/%s.json" % target)))["rows"][str(k)]
    P = np.asarray(rec["P"], dtype=np.float64); d = rec["diag"]
    G = np.asarray(real_criteria(scan)[1]); om = np.load("Registration/output/diag/omega.npz")[scan]
    omb = np.load("Registration/output/diag/r39_omega_bim.npz")[target]
    pf = per_trial(rec["T_est"], P, G, om, omb)
    info = {"selected": {"target": target, "scan": scan, "ref": ref_name, "k": k, "f": "0p6", "drho": sel["drho"], "r54_class": sel["r54_class"],
                         "ok_ranks": sel["ok_ranks"]}, "candidates_considered": [(r["target"], r["k"], r["drho"]) for r in cand],
            "final": {x: float(pf[x]) for x in ("eR", "eO", "eOB", "q")}}
    print(json.dumps(info))
    src = io_utils.load_source_cloud(cfg); dst = io_utils.load_reference_cloud(cfg)
    sp = preprocess.prepare(metrics.transform_cloud(src, P), cfg); dp = preprocess.prepare(dst, cfg)
    ref = np.asarray(dst.points); os.makedirs(OUT, exist_ok=True); files = {}

    def put(folder, name, pts, rgb):
        os.makedirs(os.path.join(OUT, folder), exist_ok=True)
        F.write_ply(os.path.join(OUT, folder, name), pts, rgb); files["%s/%s" % (folder, name)] = int(len(pts))
    put("1_gt", "bim_reference.ply", ref, BLUE)
    put("2_initial", "slam_initial.ply", sp.points, ORANGE)
    F.preview(os.path.join(OUT, "2_initial", "preview_top.png"), ref, [sp.points], "2_initial (input, before registration)")
    F.preview(os.path.join(OUT, "1_gt", "preview_top.png"), ref, [], "1_gt (BIM reference %s)" % ref_name)
    order4 = list(np.argsort(-np.asarray(d["scores"], dtype=float), kind="stable")); top = int(order4[0])
    stages = [("3_gen16", d["gen"]), ("4_icp16", d["short"]), ("5_prune4", d["after_icp"]), ("6_final", [rec["T_est"]])]
    for folder, Ts in stages:
        rows, clouds = [], []
        for i, T in enumerate(Ts):
            T = np.asarray(T, dtype=np.float64); pts = metrics.apply_sim3(T, sp.points); clouds.append(pts)
            name = "slam_final.ply" if folder == "6_final" else "cand_%02d.ply" % i
            put(folder, name, pts, ORANGE)
            e = per_trial(T, P, G, om, omb); _, _, s = metrics.decompose_sim3(T)
            row = {"cand": i, "file": name,
                   "yaw_index": (i // 4 if folder in ("3_gen16", "4_icp16") else (i if folder == "5_prune4" else top)),
                   "rank_in_record": (i % 4 + 1 if folder in ("3_gen16", "4_icp16") else (order4.index(i) + 1 if folder == "5_prune4" else 1)),
                   **{"T%d%d" % (a, b): float(T[a, b]) for a in range(4) for b in range(4)}, "scale": float(s),
                   "eR_deg": float(e["eR"]), "eO_m": float(e["eO"]), "eOB_m": float(e["eOB"]),
                   "correct_main": int(bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0))}
            if folder == "4_icp16":
                row["score_short_record"] = float(d["score_short"][i])
                row["score_short_recomputed"] = float(metrics.class_inlier_ratio(sp, dp, T, 0.3))
            if folder == "5_prune4":
                row["score_record"] = float(d["scores"][i]); row["selected"] = int(i == top)
            if folder == "6_final":
                row["score_record"] = float(d["scores"][top]); row["selected_after_icp_index"] = top
                row["T_est_eq_after_icp_top"] = int(np.array_equal(T, np.asarray(d["after_icp"][top])))
            rows.append(row)
        with open(os.path.join(OUT, folder, "transforms.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        F.preview(os.path.join(OUT, folder, "preview_top.png"), ref, clouds, "%s (%d candidates)" % (folder, len(Ts)))
    sizes = {fo: sum(os.path.getsize(os.path.join(OUT, fo, x)) for x in os.listdir(os.path.join(OUT, fo))) for fo in sorted(os.listdir(OUT)) if os.path.isdir(os.path.join(OUT, fo))}
    info.update(files=files, folder_bytes=sizes, total_bytes=sum(sizes.values()), n_ref_points=int(len(ref)), n_slam_points=int(len(sp.points)))
    json.dump(info, open(os.path.join(OUT, "_info.json"), "w"), indent=1)
    import r60_fig41_voxel as V
    V.SRC = OUT; V.main(0.10)
    print("total MB", sum(sizes.values()) / 1e6)


if __name__ == "__main__":
    main()
