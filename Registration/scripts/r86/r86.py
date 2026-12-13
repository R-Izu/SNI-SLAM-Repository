"""R86：鉛直軸の符号の決め方の分岐（天井あり・床だけ・天井だけ・両方なし）を、入力ごとの床・天井の点の数から数える（sni-slam の環境、ブランチ `exp/r86`、`exp/r85` から）。
**回す前に commit する。位置合わせは回さない。方式のコードは変えない。**

分岐（`regbim/rotation.py` の `estimate_gravity_axis`、`exp/r54` と `exp/r85` で同じ）：前処理 `preprocess.prepare` の後の点群で、
床 > 0 かつ天井 > 0 →「天井あり（床と天井の高さで符号）」、床 > 0・天井 = 0 →「床だけ（床の法線の平均で符号）」、
床 = 0・天井 > 0 →「天井だけ（符号を決める処理なし）」、両方 0 →「両方なし（ValueError）」
対象：
- R71 の母集団（R85 と同じ）：M3 720（先頭の窓 400：R52 f 0.2〜0.8・R49 f 1.0、最後の窓 320：R66）、CRASLAB 650（R69 540・R68 110）
- R54 の合成 800：R49 の synth・full（GT-A 8 シーン × 100 試行、config `gt_a_plan_a/<scene>.yaml`）
source と参照は各実行と同じ読み方（M3：`r52_run.config`・`r49_run.config("real", t, "full")`・`r66_run.config`、合成：`r49_run.config("synth", t, "full")`、
CRASLAB：`r67_trial.cfg()` に `inputs/<参照>_<入力>.ply`、参照は `refs/<参照>.npz`）。P は点の向きだけを変え、分岐（各クラスの点の数）は変えないので、入力ごとに 1 回数え、試行の数を掛ける
出力：`~/rizu/r86_data/branches.json`、Vault `Reports/assets/r86/branches.csv`・`tables.md`
使い方：python r86.py
"""
import csv, json, os, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52", "Registration/scripts/r66", "Registration/scripts/r67", "Registration/scripts/r68"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)

H = os.path.expanduser("~/rizu"); OUT = H + "/r86_data"; OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r86"
FS = ["0p2", "0p4", "0p6", "0p8"]; SCANS = ["m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"]
OVER68 = {("R2", "q0p75_none"), ("R2", "q0p75_sim"), ("R2", "q1p0_none"), ("R2", "q1p0_sim")}
SYNTH = ["office_0", "office_1", "office_2", "office_3", "office_4", "room_0", "room_1", "room_2"]
BR = ["天井あり", "床だけ", "天井だけ", "両方なし"]


def inputs():
    J = []
    for t in ["%s__%s" % (s, e) for s in SCANS for e in ("E2", "E3")]:
        for f in FS + ["1p0"]:
            J.append(("M3", "先頭の窓", f, t, 10))
        for f in FS:
            J.append(("M3", "最後の窓", f, t, 10))
    for base in ("r69", "r68"):
        c = Counter((r["ref"], r["input"]) for r in json.load(open("%s/%s_data/trials.json" % (H, base)))["rows"])
        for (S, n), m in sorted(c.items()):
            if base == "r68" and (S, n) in OVER68:
                continue
            J.append(("CRASLAB", base.upper(), S, n, m))
    for t in SYNTH:
        J.append(("合成", "R49 synth", "-", t, 100))
    return J


def branch(cloud):
    from regbim.labels import NAME_TO_ID
    nf, nc = int((cloud.labels == NAME_TO_ID["floor"]).sum()), int((cloud.labels == NAME_TO_ID["ceiling"]).sum())
    return nf, nc, BR[0] if (nf and nc) else BR[1] if nf else BR[2] if nc else BR[3]


def job(a):
    from regbim import io_utils, preprocess
    from regbim.labels import LabeledCloud
    data, src_name, x1, x2, ntr = a
    if data == "M3":
        import r49_run as RR, r52_run as R52, r66_run as R66
        cfg = (RR.config("real", x2, "full") if x1 == "1p0" else R52.config(x2, x1)) if src_name == "先頭の窓" else R66.config(x2, x1)
        src = io_utils.load_source_cloud(cfg); dst = io_utils.load_reference_cloud(cfg)
    elif data == "合成":
        import r49_run as RR
        cfg = RR.config("synth", x2, "full"); src = io_utils.load_source_cloud(cfg); dst = io_utils.load_reference_cloud(cfg)
    else:
        import r67_trial as TR
        d = src_name.lower() + "_data"; cfg = TR.cfg(); cfg["source"] = {"type": "points_ply", "mesh_path": "%s/%s/inputs/%s_%s.ply" % (H, d, x1, x2)}
        src = io_utils.load_source_cloud(cfg); z = np.load("%s/%s/refs/%s.npz" % (H, d, x1)); dst = LabeledCloud(points=z["points"], labels=z["labels"], normals=z["normals"], meta={})
    row = {"data": data, "src": src_name, "key1": x1, "key2": x2, "n_trials": ntr, "source_type": cfg["source"]["type"],
           "src_normals_loaded": src.normals is not None, "ref_normals_loaded": dst.normals is not None}
    nf0, nc0, _ = branch(src)
    sp, dp = preprocess.prepare(src, cfg), preprocess.prepare(dst, cfg)
    row.update(src_floor_raw=nf0, src_ceiling_raw=nc0)
    row["src_floor"], row["src_ceiling"], row["src_branch"] = branch(sp)
    row["ref_floor"], row["ref_ceiling"], row["ref_branch"] = branch(dp)
    return row


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(OUTD, exist_ok=True)
    with Pool(8) as pool:
        rows = pool.map(job, inputs(), chunksize=1)
    json.dump({"rows": rows}, open(OUT + "/branches.json", "w"), indent=1, ensure_ascii=False)
    with open(OUTD + "/branches.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    groups = [("M3 全体", lambda r: r["data"] == "M3"), ("M3 先頭の窓", lambda r: r["data"] == "M3" and r["src"] == "先頭の窓"), ("M3 最後の窓", lambda r: r["data"] == "M3" and r["src"] == "最後の窓"),
              ("CRASLAB 全体", lambda r: r["data"] == "CRASLAB")] + \
             [("CRASLAB 参照 %s" % S, (lambda S: lambda r: r["data"] == "CRASLAB" and r["key1"] == S)(S)) for S in sorted({r["key1"] for r in rows if r["data"] == "CRASLAB"})] + \
             [("合成 800（R54）", lambda r: r["data"] == "合成")]
    md = []
    for side, kb in (("source", "src_branch"), ("参照", "ref_branch")):
        md += ["#### %s の分岐（試行の数。かっこ内は入力の数）" % side, "", "| 母集団 | 試行 | " + " | ".join(BR) + " |", "|---" * (2 + len(BR)) + "|"]
        for name, fn in groups:
            x = [r for r in rows if fn(r)]
            md.append("| %s | %d（%d） | %s |" % (name, sum(r["n_trials"] for r in x), len(x),
                                               " | ".join("%d（%d）" % (sum(r["n_trials"] for r in x if r[kb] == b), sum(r[kb] == b for r in x)) for b in BR)))
        md.append("")
    md += ["#### 読み込んだ時点で法線を持っていたか（入力の数）", "", "| 母集団 | 入力 | source の型 | source に法線あり | 参照に法線あり |", "|---|---|---|---|---|"]
    for name, fn in groups:
        x = [r for r in rows if fn(r)]
        md.append("| %s | %d | %s | %d | %d |" % (name, len(x), "・".join(sorted({r["source_type"] for r in x})), sum(r["src_normals_loaded"] for r in x), sum(r["ref_normals_loaded"] for r in x)))
    md += ["", "#### 前処理の前後での分岐の違い（source）", "", "| 入力 | 前処理の前と後で床・天井の有無が違う |", "|---|---|",
           "| 全 %d | %d |" % (len(rows), sum((r["src_floor_raw"] > 0) != (r["src_floor"] > 0) or (r["src_ceiling_raw"] > 0) != (r["src_ceiling"] > 0) for r in rows))]
    open(OUTD + "/tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); print("\n".join(md))
    print(json.dumps({"n_trials": sum(r["n_trials"] for r in rows), "M3": sum(r["n_trials"] for r in rows if r["data"] == "M3"),
                      "CR": sum(r["n_trials"] for r in rows if r["data"] == "CRASLAB"), "synth": sum(r["n_trials"] for r in rows if r["data"] == "合成")}))


if __name__ == "__main__":
    main()
