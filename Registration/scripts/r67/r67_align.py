"""R67 §3-3 の 5・§3-4：IFC の上から見た図と、点群と IFC の座標の一致（sni-slam の環境、ブランチ `exp/r67`）。**回す前に commit する。位置合わせは回さない。**

- 点群：§3-2 の 2 cm の間引き（`~/rizu/craslab/craslab_v2cm.ply`、label は CRASLAB の番号：1 天井・2 床・3 壁・4 扉・5 窓）
- IFC：§3-4 の 1 の標本化（`~/rizu/craslab/craslab_ifc_dense5m_n.npz`、label は本研究の番号：1 壁・2 扉・3 床・4 窓・5 天井）
- 距離（変換をかけない）：(1) 点群の壁・床・天井の点 → IFC の点の最近点の距離。(2) IFC の点 → 点群（全クラスの点）の最近点の距離。ただし点群の xyz の外接箱の内側の IFC の点に限る。
  中央値・90%・99%。クラスごとにも
- §4 S3：(1)・(2) のどちらかの中央値が 0.2 m を越えたら、§3-5 に進まない（ここでは数を書くだけ）
- 図：IFC の上から見た図（壁・扉・窓、`IfcSpace` の名前を占有セルの重心に）、点群と IFC を重ねた図
出力：`~/rizu/craslab/r67_align.json`、図 `Registration/output/diag/r67/ifc_top.png`・`overlay_top.png`
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM"); os.chdir(REPO)
C = os.path.expanduser("~/rizu/craslab"); DIAG = "Registration/output/diag/r67"
PC = {1: "ceiling", 2: "floor", 3: "wall", 4: "door", 5: "window"}; IF = {1: "wall", 2: "door", 3: "floor", 4: "window", 5: "ceiling"}


def read_ply():
    with open(C + "/craslab_v2cm.ply", "rb") as f:
        h = b""
        while not h.endswith(b"end_header\n"):
            h += f.readline()
        n = int([l for l in h.split(b"\n") if l.startswith(b"element vertex")][0].split()[-1])
        rec = np.frombuffer(f.read(), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1"), ("label", "u1")], count=n)
    return np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float64), rec["label"].astype(int)


def q(d):
    d = np.asarray(d)
    return None if not len(d) else {"n": int(len(d)), "median": float(np.median(d)), "p90": float(np.percentile(d, 90)), "p99": float(np.percentile(d, 99))}


def main():
    os.makedirs(DIAG, exist_ok=True)
    P, L = read_ply(); z = np.load(C + "/craslab_ifc_dense5m_n.npz"); Q = z["points"].astype(np.float64); M = z["labels"].astype(int)
    info = json.load(open(C + "/ifc_info.json"))
    res = {"n_pc": int(len(P)), "n_ifc": int(len(Q))}
    tq = cKDTree(Q); m = np.isin(L, [1, 2, 3]); d1 = tq.query(P[m], k=1)[0]
    res["pc_to_ifc"] = {"all_wall_floor_ceiling": q(d1), **{PC[c]: q(d1[L[m] == c]) for c in (1, 2, 3)}}
    lo, hi = P.min(0), P.max(0); inb = np.all((Q >= lo) & (Q <= hi), 1)
    tp = cKDTree(P); d2 = tp.query(Q[inb], k=1)[0]
    res["ifc_to_pc"] = {"n_inside_pc_bbox": int(inb.sum()), "all": q(d2), **{IF[c]: q(d2[M[inb] == c]) for c in IF}}
    res["pc_bbox"] = [lo.tolist(), hi.tolist()]; res["ifc_bbox"] = [Q.min(0).tolist(), Q.max(0).tolist()]
    res["S3_stop"] = bool(res["pc_to_ifc"]["all_wall_floor_ceiling"]["median"] > 0.2 or res["ifc_to_pc"]["all"]["median"] > 0.2)
    json.dump(res, open(C + "/r67_align.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    def sub(idx, k):
        return rng.choice(idx, min(len(idx), k), replace=False) if len(idx) else idx
    fig, ax = plt.subplots(figsize=(10, 10))
    for c, colr in ((1, "#D55E00"), (2, "#E69F00"), (4, "#56B4E9")):
        i = sub(np.where(M == c)[0], 200000); ax.scatter(Q[i, 0], Q[i, 1], s=0.2, c=colr, label="IFC " + IF[c])
    for s in info.get("spaces", []):
        if s.get("centroid_xy"):
            ax.annotate(str(s.get("LongName") or s.get("Name")), s["centroid_xy"], fontsize=7, ha="center")
    ax.set_aspect("equal"); ax.legend(markerscale=20, fontsize=8); ax.set_title("CRASLAB IFC: walls, doors, windows (top view), IfcSpace names")
    fig.tight_layout(); fig.savefig(DIAG + "/ifc_top.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 10))
    i = sub(np.where(L == 3)[0], 300000); ax.scatter(P[i, 0], P[i, 1], s=0.2, c="#0072B2", label="point cloud wall")
    i = sub(np.where(M == 1)[0], 200000); ax.scatter(Q[i, 0], Q[i, 1], s=0.2, c="#D55E00", label="IFC wall")
    ax.set_aspect("equal"); ax.legend(markerscale=20, fontsize=8); ax.set_title("overlay without any transform: point cloud walls (blue) and IFC walls (vermillion)")
    fig.tight_layout(); fig.savefig(DIAG + "/overlay_top.png", dpi=110); plt.close(fig)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
