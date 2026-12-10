"""R82：r69_demo・r59_fig41 の正解の変換 T_true = G · P⁻¹ を書き出す（sni-slam の環境、ブランチ `exp/r82`）。**回す前に commit する。位置合わせは回さない。**

- G と P は R70 の `r70_demo.truth(n)` と同じ（n 4 = r69_demo：G_C と R69 の R2・q0p75_n1p0・k 0 の記録の P、n 1 = r59_fig41：G1 と R49 の記録の P）。R70 の場面 1 で使ったもの
- 確かめ：Vault の `2_initial/slam_initial.ply` の点 q に T_true と `6_final/transforms.csv` の T を掛けたときの重心の差（m）。あわせて点ごとの差の平均
出力：Vault `Reports/assets/<r69_demo|r59_fig41>/_gt_T.json`
"""
import csv, json, os, sys
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r70", "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r59"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r70_demo as D                                            # noqa: E402

V = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets"


def main():
    import open3d as o3d
    res = {}
    for n, folder, rec_eO in ((4, "r69_demo", 8.217), (1, "r59_fig41", 0.2046)):
        G, P, info = D.truth(n); T_true = np.asarray(G) @ np.linalg.inv(np.asarray(P))
        q = np.asarray(o3d.io.read_point_cloud("%s/%s/2_initial/slam_initial.ply" % (V, folder)).points)
        row = next(csv.DictReader(open("%s/%s/6_final/transforms.csv" % (V, folder))))
        T_fin = np.array([[float(row["T%d%d" % (a, b)]) for b in range(4)] for a in range(4)])
        ap = lambda T: q @ T[:3, :3].T + T[:3, 3]
        dc = float(np.linalg.norm(ap(T_true).mean(0) - ap(T_fin).mean(0))); dm = float(np.linalg.norm(ap(T_true) - ap(T_fin), axis=1).mean())
        how = ("T_true = G · P⁻¹。G・P は R70 の r70_demo.truth(%d) と同じ（%s）。2_initial/slam_initial.ply の点（P をかけた入力を前処理した点）に掛けると正解の位置（参照の座標）に来る。SNI-SLAM exp/r82 の r82.py" %
               (n, "G_C と R69 の R2・q0p75_n1p0・k 0 の記録の P" if n == 4 else "G1 と R49 の記録の P（R59 の書き出しの試行）"))
        json.dump({"T_true": T_true.tolist(), "how": how, "check": {"centroid_diff_vs_6_final_m": dc, "mean_point_diff_vs_6_final_m": dc and dm, "record_eO_m": rec_eO, "transforms_csv_eO_m": float(row["eO_m"])}},
                  open("%s/%s/_gt_T.json" % (V, folder), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        res[folder] = {"centroid_diff_m": dc, "mean_point_diff_m": dm, "transforms_csv_eO_m": float(row["eO_m"]), "n_points": int(len(q))}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
