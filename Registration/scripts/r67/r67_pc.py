"""R67 §3-2：CRASLAB の点群の中身（sni-slam の環境、ブランチ `exp/r67`）。**回す前に commit する。位置合わせは回さない。**

- 入力：`~/rizu/craslab/CRASLAB_annotated.asc`（ZIP の中の唯一のファイル）。1 行目は欄の名前（`//X Y Z R G B Intensity Classification`、タブ区切り）、2 行目は点の数、3 行目から点
- 全点を一度にメモリに載せない：pandas で 1,000 万行ずつ読む
- 量：最初の 5 行（そのまま）、クラスごとの点の数（Classification を整数に丸めた値）、x・y・z の最小・最大
- 2 cm の voxel（floor(p / 0.02)）：voxel 内の点の重心・色の平均、クラスは voxel 内で点の数が最多のもの（同数は番号の小さい方）。点の数とクラスごとの voxel の数
- 床・天井の高さ：間引いた点のうち床（2）・天井（1）の voxel の z の中央値と、その差
- ラベルの対応表の出典：Zenodo の記録 7948116 の説明文（同梱の文書は無い。ZIP の中はこのファイル 1 つ）
- 図：間引いた点の上から見た図（壁 3・床 2・天井 1・扉 4・窓 5・それ以外で色分け。天井は図の見やすさのため描かない版も）
出力：`~/rizu/craslab/r67_pc.json`、`~/rizu/craslab/craslab_v2cm.ply`（x・y・z・RGB・label）、図 `Registration/output/diag/r67/pc_top.png`
"""
import json, os, sys, time
import numpy as np
import pandas as pd

REPO = os.path.expanduser("~/rizu/SNI-SLAM"); os.chdir(REPO)
C = os.path.expanduser("~/rizu/craslab"); SRC = C + "/CRASLAB_annotated.asc"; DIAG = "Registration/output/diag/r67"
V = 0.02; OFF = 1 << 20; CH = 10_000_000
NAMES = {0: "unassigned", 1: "ceiling", 2: "floor", 3: "wall", 4: "door", 5: "window", 6: "desk", 7: "chair", 8: "cabinet", 9: "mobile cabinet", 10: "shelf",
         11: "vents", 12: "water tank", 13: "bin", 14: "box", 15: "board", 16: "computer", 17: "screen", 18: "printer", 19: "vest", 20: "switch",
         21: "paper dispenser", 22: "alcohol dispenser", 23: "cable", 24: "phone", 25: "robot", 26: "water kettle", 27: "stairs", 28: "ladder",
         29: "oil heater", 30: "divider", 31: "hanger", 32: "fan", 33: "water dispenser"}


def key_of(xyz):
    i = np.floor(xyz / V).astype(np.int64) + OFF
    return (i[:, 0] << 42) | (i[:, 1] << 21) | i[:, 2]


def main():
    os.makedirs(DIAG, exist_ok=True)
    with open(SRC) as f:
        first = [next(f).rstrip("\n") for _ in range(7)]
    res = {"first_lines_raw": first[:7], "header_count_line": first[1]}
    counts = np.zeros(64, np.int64); lo = np.full(3, np.inf); hi = np.full(3, -np.inf); n = 0; nonint = 0
    parts_v, parts_c = [], []; t0 = time.time()
    rd = pd.read_csv(SRC, sep="\t", header=None, skiprows=2, names=["x", "y", "z", "r", "g", "b", "i", "c"],
                     dtype={"x": np.float64, "y": np.float64, "z": np.float64, "r": np.float32, "g": np.float32, "b": np.float32, "i": np.float32, "c": np.float32},
                     chunksize=CH, engine="c")
    for ci, df in enumerate(rd):
        xyz = df[["x", "y", "z"]].to_numpy(); lab = np.rint(df["c"].to_numpy()).astype(np.int64)
        nonint += int((np.abs(df["c"].to_numpy() - lab) > 1e-6).sum())
        counts += np.bincount(lab, minlength=64)[:64]; lo = np.minimum(lo, xyz.min(0)); hi = np.maximum(hi, xyz.max(0)); n += len(df)
        k = key_of(xyz)
        g = pd.DataFrame({"k": k, "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "r": df["r"].to_numpy(np.float64), "g": df["g"].to_numpy(np.float64),
                          "b": df["b"].to_numpy(np.float64), "n": 1}).groupby("k").sum()
        parts_v.append(g)
        parts_c.append(pd.DataFrame({"k": k, "c": lab}).groupby(["k", "c"]).size())
        if len(parts_v) >= 8:
            parts_v = [pd.concat(parts_v).groupby(level=0).sum()]; parts_c = [pd.concat(parts_c).groupby(level=[0, 1]).sum()]
        print("chunk", ci + 1, "rows", n, "voxels~", sum(len(p) for p in parts_v), "%.0fs" % (time.time() - t0), flush=True)
    vox = pd.concat(parts_v).groupby(level=0).sum(); cc = pd.concat(parts_c).groupby(level=[0, 1]).sum()
    ck = cc.index.get_level_values(0).to_numpy(); cl = cc.index.get_level_values(1).to_numpy(); cn = cc.to_numpy()
    order = np.lexsort((cl, -cn, ck)); ck, cl = ck[order], cl[order]
    first_idx = np.r_[0, np.where(np.diff(ck) != 0)[0] + 1]
    maj = pd.Series(cl[first_idx], index=ck[first_idx]).reindex(vox.index).to_numpy()
    P = vox[["x", "y", "z"]].to_numpy() / vox["n"].to_numpy()[:, None]; RGB = vox[["r", "g", "b"]].to_numpy() / vox["n"].to_numpy()[:, None]
    rec = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("label", "u1")])
    rec["x"], rec["y"], rec["z"] = P[:, 0], P[:, 1], P[:, 2]
    rec["red"], rec["green"], rec["blue"] = np.clip(np.rint(RGB), 0, 255).T.astype(np.uint8); rec["label"] = maj.astype(np.uint8)
    with open(C + "/craslab_v2cm.ply", "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar label\nend_header\n" % len(P)).encode()); f.write(rec.tobytes())
    zf = P[maj == 2, 2]; zc = P[maj == 1, 2]
    res.update(n_points=int(n), header_n=first[1], n_nonint_labels=nonint, counts={"%d %s" % (i, NAMES.get(i, "?")): int(counts[i]) for i in range(64) if counts[i]},
               bbox_min=lo.tolist(), bbox_max=hi.tolist(), n_voxels=int(len(P)),
               voxel_counts={"%d %s" % (i, NAMES.get(i, "?")): int((maj == i).sum()) for i in np.unique(maj)},
               floor_z={"median": float(np.median(zf)), "p5": float(np.percentile(zf, 5)), "p95": float(np.percentile(zf, 95))} if len(zf) else None,
               ceiling_z={"median": float(np.median(zc)), "p5": float(np.percentile(zc, 5)), "p95": float(np.percentile(zc, 95))} if len(zc) else None,
               label_source="Zenodo record 7948116 description", elapsed_s=time.time() - t0)
    if len(zf) and len(zc):
        res["ceiling_minus_floor_median"] = res["ceiling_z"]["median"] - res["floor_z"]["median"]
    json.dump(res, open(C + "/r67_pc.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {3: ("#D55E00", "wall"), 2: ("#BBBBBB", "floor"), 1: ("#CC79A7", "ceiling"), 4: ("#E69F00", "door"), 5: ("#56B4E9", "window")}
    rng = np.random.default_rng(0)
    for name, skip_ceiling in (("pc_top.png", False), ("pc_top_noceiling.png", True)):
        fig, ax = plt.subplots(figsize=(10, 10))
        oth = np.where(~np.isin(maj, list(col)))[0]; s = rng.choice(oth, min(len(oth), 300000), replace=False) if len(oth) else oth
        ax.scatter(P[s, 0], P[s, 1], s=0.2, c="#009E73", label="other classes")
        for c, (cc_, lb) in col.items():
            if skip_ceiling and c == 1:
                continue
            idx = np.where(maj == c)[0]; idx = rng.choice(idx, min(len(idx), 300000), replace=False) if len(idx) else idx
            ax.scatter(P[idx, 0], P[idx, 1], s=0.2, c=cc_, label=lb)
        ax.set_aspect("equal"); ax.legend(markerscale=20, fontsize=8); ax.set_title("CRASLAB point cloud, 2 cm voxels, top view%s" % (" (ceiling hidden)" if skip_ceiling else ""))
        fig.tight_layout(); fig.savefig(DIAG + "/" + name, dpi=110); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k != "first_lines_raw"}, indent=1))


if __name__ == "__main__":
    main()
