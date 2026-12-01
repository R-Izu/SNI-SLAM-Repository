"""R66 §3-1 (a)・(b)：参照の区画と、既存の入力の被覆（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。位置合わせは回さない。**
被覆の計算には正解 G1 を使う（評価のためだけ。方式には渡さない）。

cells（§3-1 (a)）：参照 E2（`r49_run.config("real", "m3_cor_a__E2", "full")`）・E3（`m3_cor_a__E3`）の `io_utils.load_reference_cloud(cfg)`（間引きの前）
- 壁・床・天井の点を、クラスごとに 0.25 m の voxel（BIM の座標で floor(p / 0.25)）に分け、点のある voxel を区画、区画の代表点を voxel 内の点の重心とする
- 壁の区画の向き：基準の軸は `proposed.canonical_axes(preprocess.prepare(dst, cfg), cfg)` の x・y（方式と同じ）。各点の法線 n について (n·e_x, n·e_y) から ±x・±y のうち
  内積が最大のものを選び、区画の中の多数決で区画の向きとする
- 角（回す前に固定した手順）：
  1. 向きごとに、壁の区画を、法線の軸の座標 u（±x なら代表点の e_x 成分、±y なら e_y 成分）で並べ、隣との差が 0.1 m を越えるところで分けて面にする
  2. 面ごとに、区画の代表点を面に沿う座標 v で並べ、隣との差が 0.5 m を越えるところで分けて線分にする。線分の端は、その線分の区画に入る点の v の最小・最大
  3. ±x の線分と ±y の線分の組で、2 本の直線の交点から両方の線分までの距離がともに 0.1 m 以内なら角とする。0.2 m 以内に重なる角は 1 つにする
  4. 種類：交点が線分の端（0.1 m 以内）なら、線分が交点から伸びる向き s を取る。±x の面の線分の s_y と ±y の面の線分の s_x が、それぞれの相手の面の法線の向きと
     同じ（s_x = n_x かつ s_y = n_y）なら入隅、逆（s_x = −n_x かつ s_y = −n_y）なら出隅、それ以外（片方が線分の途中など）は「その他」
- 図：上から見た図（壁の区画を向きで色分け、床の区画は薄い灰、角に番号）。`Registration/output/diag/r66/cells_<E2|E3>.png`
cover（§3-1 (b)）：4 スキャン × f 0.2〜1.0 × E2・E3 × δ 0.1・0.2・0.3 m
- 入力：f 1.0 は R49 の config、f 0.2〜0.8 は `r52_run.config(target, f)`（R52 の mesh、200,000 点・seed 0）。`load_source_cloud` の後の点を G1 で BIM の座標に置く
- 区画の観測済み：代表点から δ 以内に置いた観測の点がある
- 量：C_wall、向きごとの壁の被覆、床・天井の被覆、観測済みの角（角をなす 2 本の線分の両方で、角から 1.0 m 以内に観測済みの区画がある）、
  ラベルの一致（観測済みの壁の区画のうち、δ 以内の観測の点の過半が壁のラベルの区画の割合）、R60 の r・点の数・フレームの数（`r52_inputs.json`）、
  R60 の `trials.json`（group obs・method full）の b（gen・short・after）・l の 10 摂動の中央値〔25%, 75%〕
出力：`~/rizu/r66_data/cells_<E2|E3>.json`・`cover.json`、図
cover_tail（§3-2 の 4、2026-12-02 追加）：同じ量を、後半の 16 本（`r66_run.config(target, f)`）について。b・l は `~/rizu/r66_data/trials_tail.json`。出力 `cover_tail.json`
環境変数 R66_CELLS=cells2（§7-2、2026-12-02）：区画と角を `cells2_<E>.json`（角のし直し）から読み、出力の名前に `_c2` を付ける（`cover_c2.json`・`cover_tail_c2.json`）
使い方：python r66_cov.py cells ／ cover ／ cover_tail
"""
import json, os, sys
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r49_run as RR                                            # noqa: E402
from regbim import io_utils, preprocess, metrics                # noqa: E402
from regbim.labels import NAME_TO_ID                            # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r66_data"; DIAG = "Registration/output/diag/r66"
CELL = 0.25; DELTAS = (0.1, 0.2, 0.3); FS = ["0p2", "0p4", "0p6", "0p8", "1p0"]
CLS = {"wall": NAME_TO_ID["wall"], "floor": NAME_TO_ID["floor"], "ceiling": NAME_TO_ID["ceiling"]}
ORI = ["+x", "-x", "+y", "-y"]


def ref_cfg(E):
    return RR.config("real", "m3_cor_a__" + E, "full")


def make_cells(E):
    from regbim.methods.proposed import canonical_axes
    cfg = ref_cfg(E); dst = io_utils.load_reference_cloud(cfg)
    axes = canonical_axes(preprocess.prepare(dst, cfg), cfg); ex, ey = np.asarray(axes[0][1]), np.asarray(axes[1][1])
    P, L, N = dst.points, dst.labels, dst.normals
    cells = []
    for name, cid in CLS.items():
        m = np.where(L == cid)[0]; key = np.floor(P[m] / CELL).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        for g in range(inv.max() + 1):
            idx = m[inv == g]; c = {"cls": name, "rep": P[idx].mean(0).tolist(), "n": int(len(idx)), "idx": idx.tolist()}
            if name == "wall":
                a, b = N[idx] @ ex, N[idx] @ ey; o = np.argmax(np.stack([a, -a, b, -b], 1), 1)
                c["ori"] = ORI[Counter(o.tolist()).most_common(1)[0][0]]
            cells.append(c)
    walls = [c for c in cells if c["cls"] == "wall"]
    # 角
    segs = []
    for o in ORI:
        nax, tax = (ex, ey) if o in ("+x", "-x") else (ey, ex)
        ws = [c for c in walls if c["ori"] == o]
        if not ws:
            continue
        us = np.array([np.asarray(c["rep"]) @ nax for c in ws]); order = np.argsort(us)
        groups, cur = [], [order[0]]
        for i, j in zip(order[:-1], order[1:]):
            if us[j] - us[i] > 0.1:
                groups.append(cur); cur = []
            cur.append(j)
        groups.append(cur)
        for g in groups:
            vs = np.array([np.asarray(ws[i]["rep"]) @ tax for i in g]); og = np.argsort(vs); part = [g[og[0]]]
            for a_, b_ in zip(og[:-1], og[1:]):
                if vs[b_] - vs[a_] > 0.5:
                    segs.append((o, part)); part = []
                part.append(g[b_])
            segs.append((o, part))
    seg_info = []
    for o, part in segs:
        nax, tax = (ex, ey) if o in ("+x", "-x") else (ey, ex)
        cs = [walls_index for walls_index in part]
        ws = [c for c in walls if c["ori"] == o]
        pts = np.concatenate([P[ws[i]["idx"]] for i in cs])
        seg_info.append({"ori": o, "u": float(np.median(pts @ nax)), "v0": float((pts @ tax).min()), "v1": float((pts @ tax).max()),
                         "cells": [walls.index(ws[i]) for i in cs]})
    corners = []
    for s1 in [s for s in seg_info if s["ori"] in ("+x", "-x")]:
        for s2 in [s for s in seg_info if s["ori"] in ("+y", "-y")]:
            cu, cv = s1["u"], s2["u"]           # 交点：e_x 成分 = s1.u、e_y 成分 = s2.u
            d1 = max(s1["v0"] - cv, 0, cv - s1["v1"]); d2 = max(s2["v0"] - cu, 0, cu - s2["v1"])
            if d1 <= 0.1 and d2 <= 0.1:
                def side(s, c):
                    if abs(c - s["v0"]) <= 0.1 and s["v1"] - c > 0.1:
                        return 1
                    if abs(c - s["v1"]) <= 0.1 and c - s["v0"] > 0.1:
                        return -1
                    return 0
                sy, sx = side(s1, cv), side(s2, cu)
                nx = 1 if s1["ori"] == "+x" else -1; ny = 1 if s2["ori"] == "+y" else -1
                kind = "入隅" if (sx == nx and sy == ny) else ("出隅" if (sx == -nx and sy == -ny) else "その他")
                xy = (cu * ex + cv * ey)[:2]
                if any(np.hypot(*(np.asarray(c["xy"]) - xy)) <= 0.2 for c in corners):
                    continue
                corners.append({"xy": xy.tolist(), "walls": [s1["ori"], s2["ori"]], "kind": kind, "cells": [s1["cells"], s2["cells"]]})
    for i, c in enumerate(corners):
        c["id"] = i + 1
    res = {"E": E, "axes": {"ex": ex.tolist(), "ey": ey.tolist()}, "n_points": int(len(P)),
           "n_cells": {k: sum(c["cls"] == k for c in cells) for k in CLS}, "n_wall_by_ori": dict(Counter(c["ori"] for c in walls)),
           "n_segments": len(seg_info), "segments": seg_info, "corners": corners, "cells": cells}
    json.dump(res, open("%s/cells_%s.json" % (OUT, E), "w"))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"+x": "#D55E00", "-x": "#E69F00", "+y": "#0072B2", "-y": "#56B4E9"}
    fig, ax = plt.subplots(figsize=(9, 9))
    fl = np.array([c["rep"] for c in cells if c["cls"] == "floor"])
    if len(fl):
        ax.scatter(fl[:, 0], fl[:, 1], s=6, c="#dddddd", marker="s", label="floor cells")
    for o in ORI:
        w = np.array([c["rep"] for c in walls if c["ori"] == o])
        if len(w):
            ax.scatter(w[:, 0], w[:, 1], s=8, c=col[o], label="wall %s (%d)" % (o, len(w)))
    for c in corners:
        ax.plot(*c["xy"], "k^" if c["kind"] == "出隅" else ("kv" if c["kind"] == "入隅" else "kx"), ms=7)
        ax.annotate(str(c["id"]), c["xy"], fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal"); ax.legend(fontsize=7, loc="best"); ax.set_title("reference %s: wall cells by orientation, corners (^ convex, v concave, x other)" % E, fontsize=9)
    os.makedirs(DIAG, exist_ok=True); fig.tight_layout(); fig.savefig("%s/cells_%s.png" % (DIAG, E), dpi=110); plt.close(fig)
    print(E, res["n_cells"], res["n_wall_by_ori"], "segments", len(seg_info), "corners", len(corners), Counter(c["kind"] for c in corners))
    return res


def cells():
    os.makedirs(OUT, exist_ok=True)
    for E in ("E2", "E3"):
        make_cells(E)


def q(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return None if not v else {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))}


def cover(window="head"):
    from r49_score import truth
    import r52_run as R52
    sys.path.insert(0, os.path.join(REPO, "Registration/scripts/r66"))
    import r66_run as R66
    CN = os.environ.get("R66_CELLS", "cells"); SFX = "_c2" if CN == "cells2" else ""
    C = {E: json.load(open("%s/%s_%s.json" % (OUT, CN, E))) for E in ("E2", "E3")}
    inp = json.load(open("Registration/output/diag/r52/r52_inputs.json"))
    r60 = ([r for r in json.load(open(H + "/r60_data/trials.json"))["rows"] if r["group"] == "obs" and r["method"] == "full"] if window == "head"
           else json.load(open(OUT + "/trials_tail.json"))["rows"])
    if window == "tail":
        inp = json.load(open(OUT + "/tail_inputs.json"))
    rows = []
    for scan in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
        G = truth("real", scan + "__E2")[0]["1"]
        for f in (FS if window == "head" else FS[:4]):
            cfg = (RR.config("real", scan + "__E2", "full") if f == "1p0" else R52.config(scan + "__E2", f)) if window == "head" else R66.config(scan + "__E2", f)
            src = io_utils.load_source_cloud(cfg); Y = metrics.apply_sim3(G, src.points); tree = cKDTree(Y); lab = src.labels
            for E in ("E2", "E3"):
                c = C[E]; cells = c["cells"]; reps = np.array([x["rep"] for x in cells]); t = scan + "__" + E
                dist = tree.query(reps, k=1)[0]
                tr = [r for r in r60 if r["f"] == f and r["target"] == t]
                for d in DELTAS:
                    obs = dist <= d
                    def frac(sel):
                        sel = np.asarray(sel); return float(obs[sel].mean()) if sel.any() else None
                    isw = np.array([x["cls"] == "wall" for x in cells])
                    row = {"scan": scan, "f": f, "ref": E, "delta": d, "window": window, "C_wall": frac(isw),
                           "C_wall_ori": {o: frac([x.get("ori") == o for x in cells]) for o in ORI},
                           "C_floor": frac([x["cls"] == "floor" for x in cells]), "C_ceiling": frac([x["cls"] == "ceiling" for x in cells])}
                    seen = []
                    for cn in c["corners"]:
                        wall_ids = [k for k in range(len(cells)) if isw[k]]
                        both = True
                        for seg_cells in cn["cells"]:
                            js = [wall_ids[i] for i in seg_cells]
                            if not any(obs[j] and np.hypot(*(reps[j][:2] - np.asarray(cn["xy"]))) <= 1.0 for j in js):
                                both = False
                        if both:
                            seen.append(cn["id"])
                    row["corners_seen"] = seen; row["n_corners_seen"] = len(seen); row["n_corners"] = len(c["corners"])
                    wj = np.where(isw & obs)[0]; agree = 0
                    for j in wj:
                        nb = tree.query_ball_point(reps[j], d)
                        agree += int(np.mean(lab[nb] == CLS["wall"]) > 0.5) if nb else 0
                    row["label_agree"] = float(agree / len(wj)) if len(wj) else None
                    row["r"] = tr[0].get("r") if tr else None
                    ii = inp.get("%s|%s" % (scan, f)) or {}
                    row.update(n_points=int(len(Y)), mesh_vertices=ii.get("mesh_vertices"), tsdf_frames=ii.get("tsdf_frames"), proj_frames=ii.get("proj_frames"))
                    row["b"] = {st: q([r["b_" + st]["EO"] for r in tr]) for st in ("gen", "short", "after")}; row["l"] = q([r["l"]["O"] for r in tr])
                    row["b411"] = {st: q([r["b_" + st]["EO411"] for r in tr]) for st in ("gen", "short", "after")}; row["l411"] = q([r["l"]["O411"] for r in tr])
                    rows.append(row)
                print(scan, f, E, "C_wall@0.3 %.3f" % rows[-1]["C_wall"], "corners", rows[-1]["n_corners_seen"], "/", rows[-1]["n_corners"], flush=True)
    json.dump(rows, open(OUT + ("/cover%s.json" % SFX if window == "head" else "/cover_tail%s.json" % SFX), "w"), indent=1)


if __name__ == "__main__":
    {"cells": cells, "cover": cover, "cover_tail": lambda: cover("tail")}[sys.argv[1]]()
