"""R66 §7-2：角の定義のし直し（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。位置合わせは回さない。**

- 入力：§3-1 (a) の `~/rizu/r66_data/cells_<E2|E3>.json`（区画・線分は変えない）
- 角（§7-2 で固定）：向きの違う 2 本の線分（±x の面と ±y の面）の直線の交点のうち、
  (i) 両方の線分の最も近い端が交点から 1.0 m 以内、(ii) 交点が参照の床の区画の代表点から 0.5 m 以内（水平の距離）にあるもの。0.2 m 以内に重なる角は 1 つにする
- 種類：線分が交点から伸びる向き s（線分の中点が交点のどちら側か）と、相手の面の法線の向きで、§3-1 (a) と同じく入隅・出隅・その他
- 角の観測（§3-1 (b)・(c) で使う）は §3-1 (b) と同じ：角をなす 2 本の線分の両方で、角から 1.0 m 以内に観測済みの区画がある
出力：`~/rizu/r66_data/cells2_<E2|E3>.json`（cells_<E>.json の corners を置き換えたもの）、図 `Registration/output/diag/r66/cells2_<E>.png`
"""
import json, os, sys
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree

H = os.path.expanduser("~/rizu"); OUT = H + "/r66_data"; DIAG = os.path.expanduser("~/rizu/SNI-SLAM/Registration/output/diag/r66")
ORI = ["+x", "-x", "+y", "-y"]


def main():
    for E in ("E2", "E3"):
        d = json.load(open("%s/cells_%s.json" % (OUT, E))); ex, ey = np.asarray(d["axes"]["ex"]), np.asarray(d["axes"]["ey"])
        cells = d["cells"]; segs = d["segments"]
        fl = np.array([c["rep"][:2] for c in cells if c["cls"] == "floor"]); tf = cKDTree(fl)
        corners = []
        for s1 in [s for s in segs if s["ori"] in ("+x", "-x")]:
            for s2 in [s for s in segs if s["ori"] in ("+y", "-y")]:
                cu, cv = s1["u"], s2["u"]
                e1 = min(abs(cv - s1["v0"]), abs(cv - s1["v1"])); e2 = min(abs(cu - s2["v0"]), abs(cu - s2["v1"]))
                xy = (cu * ex + cv * ey)[:2]
                if e1 > 1.0 or e2 > 1.0 or tf.query(xy, k=1)[0] > 0.5:
                    continue
                if any(np.hypot(*(np.asarray(c["xy"]) - xy)) <= 0.2 for c in corners):
                    continue
                sy = int(np.sign((s1["v0"] + s1["v1"]) / 2 - cv)); sx = int(np.sign((s2["v0"] + s2["v1"]) / 2 - cu))
                nx = 1 if s1["ori"] == "+x" else -1; ny = 1 if s2["ori"] == "+y" else -1
                kind = "入隅" if (sx == nx and sy == ny) else ("出隅" if (sx == -nx and sy == -ny) else "その他")
                corners.append({"xy": xy.tolist(), "walls": [s1["ori"], s2["ori"]], "kind": kind, "cells": [s1["cells"], s2["cells"]],
                                "end_dist": [float(e1), float(e2)]})
        for i, c in enumerate(corners):
            c["id"] = i + 1
        d["corners"] = corners; d["corner_rule"] = "R66 §7-2"
        json.dump(d, open("%s/cells2_%s.json" % (OUT, E), "w"))
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        col = {"+x": "#D55E00", "-x": "#E69F00", "+y": "#0072B2", "-y": "#56B4E9"}
        fig, ax = plt.subplots(figsize=(9, 9))
        ax.scatter(fl[:, 0], fl[:, 1], s=6, c="#dddddd", marker="s", label="floor cells")
        for o in ORI:
            w = np.array([c["rep"] for c in cells if c.get("ori") == o])
            if len(w):
                ax.scatter(w[:, 0], w[:, 1], s=8, c=col[o], label="wall %s (%d)" % (o, len(w)))
        for c in corners:
            ax.plot(*c["xy"], "k^" if c["kind"] == "出隅" else ("kv" if c["kind"] == "入隅" else "kx"), ms=7)
            ax.annotate(str(c["id"]), c["xy"], fontsize=8, xytext=(3, 3), textcoords="offset points")
        ax.set_aspect("equal"); ax.legend(fontsize=7, loc="best")
        ax.set_title("reference %s: corners by R66 sec.7-2 (^ convex, v concave, x other)" % E, fontsize=9)
        fig.tight_layout(); fig.savefig("%s/cells2_%s.png" % (DIAG, E), dpi=110); plt.close(fig)
        print(E, len(corners), Counter(c["kind"] for c in corners))
        for c in corners:
            print("  ", c["id"], [round(x, 2) for x in c["xy"]], c["walls"], c["kind"], [round(x, 2) for x in c["end_dist"]])


if __name__ == "__main__":
    main()
