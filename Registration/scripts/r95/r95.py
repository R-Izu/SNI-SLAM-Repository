"""R95：Fig. 2（R91 の fig2_plans）の (b) CRASLAB を大きくする。R91 の r91_r90.py を写し、図の配置（軸の位置と大きさ、凡例の位置）と出力先だけを変えた。
点・線・色・文字の内容は R91 と同じ。配置は mm で決める：(a1)(a2) は幅 105 mm、(b) は (a1) の上端から (a2) の下端までの高さいっぱい（縦横比は保つ）。凡例は下に Building A・CRASLAB の 2 段（各 3 列）。
全幅 190 mm（300 dpi で 2244 px）を保つため、保存で余白を切らない。
出力：Vault `Reports/assets/r95/fig2_plans.png`・`.pdf`
使い方：python r95.py fig2

元の説明：
R91：図の中の文字を本文の記号と呼び名に合わせる（W19）。r90.py を写し、次の置き換えと出力先（Reports/assets/r91/）だけを変えた。値・試行・色・描き方は元と同じ。
- `label="Room 2 crop, q = 0.50 (50% depth)"` → `label=r"Room 2 crop, $\rho$ = 0.50 (50% depth)"`
- `label="Room 2 crop, q = 0.75 (75% depth)"` → `label=r"Room 2 crop, $\rho$ = 0.75 (75% depth)"`

元の説明：
R90：内部査読への対応（sni-slam の環境、ブランチ `exp/r90`、`exp/r89` から）。**回す前に commit する。新しい位置合わせは回さない。記録の集計と図の直しだけ。**

- §1-1 Fig. 2：R88 の平面図 2 枚（Building A・CRASLAB）を 1 枚にし、パネル記号を (a1) Building A pattern A・(a2) pattern B・(b) CRASLAB にする。
  部屋の名前を本文の名前にそろえる（CRASLAB：Room 2 = target room、Room 1 = similar adjacent room、Room 3、表 5・表 A.2 の Room 1〜3 は R1〜R3。
  Building A：Room 411 = target room、Room 410 = adjacent room。E2 = 411 の BIM、E3 = 410＋411 の BIM）。点・線・色・範囲は R88 と同じ
- §1-2 Fig. 5(c)：`r90_fig5c.py`（R89 を写して題だけ変えた）。§1-3 Fig. 1：`r90_fig1.py`（R88b を写して凡例の文字だけ変えた）
- §2 の数：
  N5：R52・R54 の実データの摂動 P（R37 の P 系列、`r49_run.perturbations("real", t)`）の縮尺と傾き、R55 の条件 A の P_eff の縮尺と傾き
  N7：Building A の 4 スキャン × E2 × f の、先頭・最後の成功の数・C_wall（δ 0.3）・b_gen の中央値（R60・R66 の記録）
  N8：表 4 の母集団（R71・R85 と同じ 1,370 試行）の g, s, a, f を厳しい境界（e_R < 10°・e_Ω < 0.3 m）で記録の候補から数え直し、3 段階（R87 の規則）で分ける
出力：Vault `Reports/assets/r90/`（`fig2_plans.png`・`.pdf`、`numbers.json`、`n8_strict.csv`）
使い方：python r90.py
"""
import csv, json, math, os, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67", "Registration/scripts/r68", "Registration/scripts/r85", "Registration/scripts/r88"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r95"
BLUE, ORANGE, VERM, PURPLE = "#0072B2", "#E69F00", "#D55E00", "#CC79A7"; MM = 1 / 25.4
OUT = {}


def fig2():
    import r88 as R
    from regbim import metrics
    from regbim.labels import NAME_TO_ID
    from r49_score import truth
    from scipy.spatial import cKDTree
    from matplotlib.lines import Line2D
    plt = R.plt_setup(); rg = np.random.default_rng(0)
    # R95：配置を mm で決める（図の上端からの距離）。Building A の軸は x 50 m × y 15.5 m、CRASLAB は x 20.5 m × y 27 m（どちらも縦横比 1）
    FW = 190.0; wA = 105.0; hAm = wA * 15.5 / 50.0; L = 11.0; T1 = 5.0; T2 = T1 + hAm + 14.0; LEG1 = T2 + hAm + 11.0; LEG2 = LEG1 + 21.0; FH = LEG2 + 18.0
    hB = T2 + hAm - T1; wB = hB * 20.5 / 27.0; LB = FW - 2.0 - wB
    box = lambda left, top, w, h: [left / FW, 1 - (top + h) / FH, w / FW, h / FH]
    LAYOUT = {"a1": box(L, T1, wA, hAm), "a2": box(L, T2, wA, hAm), "b": box(LB, T1, wB, hB)}
    fig = plt.figure(figsize=(FW * MM, FH * MM))
    # Building A（R88 の plan_A と同じ点・線）
    Z = {sp: np.load("Registration/output/ifc/m3_ifc_%s.npz" % sp) for sp in ("411", "410")}
    sel = lambda sp, c: Z[sp]["points"][Z[sp]["labels"] == NAME_TO_ID[c]]
    W411, W410 = sel("411", "wall"), sel("410", "wall"); F411, F410 = sel("411", "floor"), sel("410", "floor")
    DW = np.vstack([sel(sp, c) for sp in ("411", "410") for c in ("door", "window") if (Z[sp]["labels"] == NAME_TO_ID[c]).any()])
    d_, _ = cKDTree(W411[:, :2]).query(W410[:, :2]); sh = d_ < 0.3
    sub = lambda A, n: A[rg.choice(len(A), min(len(A), n), replace=False)]
    for row, (lab, scan) in enumerate((("A", "m3_cor_c"), ("B", "m3_cor_d"))):
        nfr = int(json.load(open("%s/r66_data/curve_%s.json" % (H, scan)))["n_frames"])
        rows = [ln.split() for ln in open("data/realdata/%s/traj.txt" % scan) if ln.strip()]; c2w = np.asarray([[float(v) for v in r] for r in rows]).reshape(-1, 4, 4)[:nfr]
        G = np.asarray(truth("real", scan + "__E2")[0]["1"]); xy = metrics.apply_sim3(G, c2w[:, :3, 3])[:, :2]
        ax = fig.add_axes(LAYOUT["a%d" % (row + 1)])
        f4, f0 = sub(F411, 30000), sub(F410, 15000)
        ax.scatter(f0[:, 0], f0[:, 1], s=0.3, c="#D9EAF7", rasterized=True, zorder=0); ax.scatter(f4[:, 0], f4[:, 1], s=0.3, c="#9CC5E6", rasterized=True, zorder=0)
        w4, w0, ws, d = sub(W411, 30000), sub(W410[~sh], 15000), sub(W410[sh], 10000), sub(DW, 8000)
        ax.scatter(w4[:, 0], w4[:, 1], s=0.3, c=BLUE, rasterized=True, zorder=2); ax.scatter(w0[:, 0], w0[:, 1], s=0.3, c=PURPLE, rasterized=True, zorder=2)
        ax.scatter(ws[:, 0], ws[:, 1], s=0.6, c="k", rasterized=True, zorder=3); ax.scatter(d[:, 0], d[:, 1], s=0.3, c="0.5", rasterized=True, zorder=2)
        ax.plot(xy[:, 0], xy[:, 1], "-", c=ORANGE, lw=0.9, zorder=4)
        for f in (0.15, 0.35, 0.55, 0.75, 0.9):
            i = int(f * (len(xy) - 1)); j = min(len(xy) - 1, i + 15)
            ax.annotate("", xy=xy[j], xytext=xy[i], arrowprops=dict(arrowstyle="-|>", color=VERM, lw=1.2), zorder=5)
        ax.plot(*xy[0], "o", c="k", ms=5, zorder=6); ax.plot(*xy[-1], "s", c="k", ms=5, zorder=6)
        so, eo = ((6, -4), (6, -10)) if lab == "A" else ((8, 4), (8, -12))
        for t_, p_, o_ in (("start", xy[0], so), ("end", xy[-1], eo)):
            ax.annotate(t_, p_, xytext=o_, textcoords="offset points", fontsize=7.5, zorder=7, bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85))
        for txt, (x, y) in (("Room 411 (target room)", (-1.5, -2.0)), ("corridor (outside the BIM extent)", (18.0, 9.0))):
            ax.text(x, y, txt, fontsize=7.5, ha="center", va="center", zorder=7, bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
        ax.annotate("Room 410 (adjacent room)", xy=(-12.9, 4.6), xytext=(-14.6, 9.0), fontsize=7.5, ha="left", va="center", zorder=7,   # 部屋の中は start・end の印があるので、外から矢印で指す
                    arrowprops=dict(arrowstyle="-", color="k", lw=0.7), bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))
        ax.set_aspect("equal"); ax.set_xlim(-15, 35); ax.set_ylim(-5.5, 10.0); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.set_title("(a%d) Building A, capture pattern %s: %s" % (row + 1, lab, "starts in Room 410 and ends in Room 411" if lab == "A" else "starts and ends in Room 411"), fontsize=8, loc="left")
    hA = [Line2D([], [], marker="s", ls="", mfc="#9CC5E6", mec="#9CC5E6", ms=7, label="BIM extent of reference E2 (Room 411)"),
          Line2D([], [], marker="s", ls="", mfc="#D9EAF7", mec="#D9EAF7", ms=7, label="added in reference E3 (Room 410)"),
          Line2D([], [], c=BLUE, lw=2, label="BIM walls, Room 411"), Line2D([], [], c=PURPLE, lw=2, label="BIM walls, Room 410"),
          Line2D([], [], c="k", lw=2, label="walls shared by Rooms 410 and 411"), Line2D([], [], c="0.5", lw=2, label="BIM doors and windows"),
          Line2D([], [], c=ORANGE, lw=1.2, label="camera path"), Line2D([], [], marker=r"$\rightarrow$", ls="", c=VERM, ms=9, label="walking direction"),
          Line2D([], [], marker="o", ls="", c="k", ms=5, label="start"), Line2D([], [], marker="s", ls="", c="k", ms=5, label="end")]
    # CRASLAB（R88 の plan_C と同じ点・線）
    z = np.load(H + "/craslab/craslab_ifc_dense5m_n.npz")
    Wc = z["points"][z["labels"] == NAME_TO_ID["wall"]]; Wc = Wc[rg.choice(len(Wc), 200000, replace=False)]
    DWc = z["points"][np.isin(z["labels"], [NAME_TO_ID["door"], NAME_TO_ID["window"]])]; DWc = DWc[rg.choice(len(DWc), min(len(DWc), 30000), replace=False)]
    i2, i1 = X.inbox(Wc, X.box("R2")), X.inbox(Wc, X.box("R1")); shc = i2 & i1
    ax = fig.add_axes(LAYOUT["b"])
    ax.scatter(Wc[~(i1 | i2), 0], Wc[~(i1 | i2), 1], s=0.05, c="0.75", rasterized=True)
    ax.scatter(Wc[i2 & ~shc, 0], Wc[i2 & ~shc, 1], s=0.08, c=BLUE, rasterized=True); ax.scatter(Wc[i1 & ~shc, 0], Wc[i1 & ~shc, 1], s=0.08, c=PURPLE, rasterized=True)
    ax.scatter(Wc[shc, 0], Wc[shc, 1], s=0.1, c="k", rasterized=True); ax.scatter(DWc[:, 0], DWc[:, 1], s=0.05, c="0.5", rasterized=True)
    for S, ls in (("R2", "-"), ("R1", "--")):
        b = X.box(S); ax.plot([b[0], b[1], b[1], b[0], b[0]], [b[2], b[2], b[3], b[3], b[2]], ls, c="k", lw=1.0)
    for q, ls in ((0.5, ":"), (0.75, "-.")):
        b = X.box("R2", q); ax.plot([b[0], b[1]], [b[3], b[3]], ls, c=VERM, lw=1.3)
    names = {"R2": "Room 2\n(target room)", "R1": "Room 1\n(similar\nadjacent room)", "C": "corridor", "L": "left room", "R3": "Room 3"}
    for nn, (x0, x1, y0, y1) in X.ROOMS.items():
        yy = (y0 + y1) / 2 if nn != "R2" else y0 + 0.30 * (y1 - y0)
        ax.text((x0 + x1) / 2, yy, names[nn], ha="center", va="center", fontsize=7.5, rotation=90 if nn == "C" else 0,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_aspect("equal"); ax.set_xlim(-11, 9.5); ax.set_ylim(-6, 21); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("(b) CRASLAB dataset", fontsize=8, loc="left")
    hC = [Line2D([], [], c=BLUE, lw=2, label="IFC walls, Room 2"), Line2D([], [], c=PURPLE, lw=2, label="IFC walls, Room 1"),
          Line2D([], [], c="k", lw=2, label="wall shared by Rooms 1 and 2"), Line2D([], [], c="0.75", lw=2, label="other IFC walls"), Line2D([], [], c="0.5", lw=2, label="IFC doors and windows"),
          Line2D([], [], c="k", lw=1.0, ls="-", label="BIM extent, reference of Room 2"), Line2D([], [], c="k", lw=1.0, ls="--", label="BIM extent, reference of Room 1"),
          Line2D([], [], c=VERM, lw=1.3, ls=":", label=r"Room 2 crop, $\rho$ = 0.50 (50% depth)"), Line2D([], [], c=VERM, lw=1.3, ls="-.", label=r"Room 2 crop, $\rho$ = 0.75 (75% depth)")]
    fig.legend(handles=hA, loc="upper left", bbox_to_anchor=(0.0, 1 - LEG1 / FH), ncol=3, frameon=False, fontsize=7, title="(a1)(a2) Building A", title_fontsize=7.5)
    fig.legend(handles=hC, loc="upper left", bbox_to_anchor=(0.0, 1 - LEG2 / FH), ncol=3, frameon=False, fontsize=7, title="(b) CRASLAB", title_fontsize=7.5)
    os.makedirs(OUTD, exist_ok=True); fig.savefig(OUTD + "/fig2_plans.pdf"); fig.savefig(OUTD + "/fig2_plans.png", dpi=300); plt.close(fig)


def n5():
    import r49_run as RR
    from regbim import metrics
    def st(P):
        P = np.asarray(P); s = float(np.cbrt(np.linalg.det(P[:3, :3]))); Rm = P[:3, :3] / s
        return s, float(np.degrees(np.arccos(np.clip(Rm[2, 2], -1, 1))))
    res = {}
    for t in ["%s__E2" % s for s in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d")]:
        v = [st(P) for P in RR.perturbations("real", t)]; res[t] = {"scale_min": min(a for a, _ in v), "scale_max": max(a for a, _ in v), "tilt_min_deg": min(b for _, b in v), "tilt_max_deg": max(b for _, b in v)}
    R55 = [r for r in json.load(open(H + "/r55_data/trials.json"))["rows"] if r["method"] == "prop" and r["ref"] == "E2" and r["f"] == "0p6"]
    for cond in ("A", "B"):
        v = [st(r["P_eff"]) for r in R55 if r["cond"] == cond and r.get("P_eff") is not None]
        ok = lambda x: bool(x.get("refined") and x["refined"]["v"] and x["refined"]["eR"] < 45 and x["refined"]["eO"] < 1.0)
        okr = lambda x: bool(x.get("raw") and x["raw"]["v"] and x["raw"]["eR"] < 45 and x["raw"]["eO"] < 1.0)
        rr = [r for r in R55 if r["cond"] == cond]
        res["R55_cond_%s_prop_E2_f0p6" % cond] = {"n": len(rr), "success_refined": sum(ok(r) for r in rr), "success_raw": sum(okr(r) for r in rr),
                                                  "scale_min": min(a for a, _ in v) if v else None, "scale_max": max(a for a, _ in v) if v else None,
                                                  "tilt_max_deg": max(b for _, b in v) if v else None}
    OUT["N5"] = res


def n7():
    r60 = [r for r in json.load(open(H + "/r60_data/trials.json"))["rows"] if r["group"] == "obs" and r["method"] == "full"]
    tail = json.load(open(H + "/r66_data/trials_tail.json"))["rows"]
    covh = {(c["scan"], c["f"], c["ref"]): c["C_wall"] for c in json.load(open(H + "/r66_data/cover.json")) if abs(c["delta"] - 0.3) < 1e-9}
    covt = {(c["scan"], c["f"], c["ref"]): c["C_wall"] for c in json.load(open(H + "/r66_data/cover_tail.json")) if abs(c["delta"] - 0.3) < 1e-9}
    rows = []
    for sc in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
        for f in ("0p2", "0p4", "0p6", "0p8"):
            h = [r for r in r60 if r["target"] == sc + "__E2" and r["f"] == f]; t = [r for r in tail if r["target"] == sc + "__E2" and r["f"] == f]
            rows.append({"scan": sc, "f": f, "head_success": sum(r["r54_class"] == "success" for r in h), "tail_success": sum(r["class"] == "success" for r in t),
                         "head_C_wall": covh.get((sc, f, "E2")), "tail_C_wall": covt.get((sc, f, "E2")),
                         "head_bgen_median": float(np.median([r["b_gen"]["EO"] for r in h])), "tail_bgen_median": float(np.median([r["b_gen"]["EO"] for r in t]))})
    OUT["N7"] = rows


def okv(e, eR, eO):
    return bool(e["v"] and e["eR"] < eR and e["eO"] < eO)


def job_strict(a):
    import r85
    from r41_rescore import per_trial
    data, w, x1, x2, path = a; rows = json.load(open(path))["rows"]; out = []
    if data == "M3":
        from r49_score import truth
        Gs, om, _ = truth("real", x2); G = np.asarray(Gs["1"])
    else:
        G = X.GC(); om = np.load("%s/%s_data/refs/omega_%s.npy" % (H, w, x1))
    for k in range(10):
        r = rows[str(k)]; P = np.asarray(r["P"]); d = r.get("diag") or {}
        res = {}
        for nm, (eR, eO) in (("main", (45, 1.0)), ("strict", (10, 0.3))):
            has = lambda key: any(okv(per_trial(np.asarray(T), P, G, om, None), eR, eO) for T in d.get(key) or [])
            res[nm] = (has("gen"), has("short"), has("after_icp"), okv(per_trial(np.asarray(r["T_est"]), P, G, om, None), eR, eO))
        out.append({"data": data, "src": w, "a1": x1, "a2": x2, "k": k, **res})
    return out


def cls3(t):
    g, s, a, f = t
    return "success" if f else "generation" if not s else "pruning" if not a else "selection"


def n8():
    import r85
    with Pool(10) as pool:
        rows = [r for part in pool.map(job_strict, r85.files(), chunksize=1) for r in part]
    # 照合：主の境界の (g,s,a,f) が R85 の gsaf.json と同じか。先頭の窓の厳しい境界が R54 の sens と同じか
    r85r = {(r["data"], r["src"], r["a1"], r["a2"], r["k"]): (bool(r["g"]), bool(r["s"]), bool(r["a"]), bool(r["f"])) for r in json.load(open(H + "/r85_data/gsaf.json"))["rows"]}
    mism85 = sum(r85r[(r["data"], r["src"], r["a1"], r["a2"], r["k"])] != tuple(r["main"]) for r in rows)
    sens = {(r["f"], r["target"], r["k"]): (r["sens"]["g"], r["sens"]["s"], r["sens"]["a"], r["sens"]["f"]) for r in json.load(open(H + "/r54_data/trials.json"))["rows"] if r["method"] == "full" and r["data"] == "real"}
    mism54 = sum(tuple(bool(v) for v in sens[(r["a1"], r["a2"], r["k"])]) != tuple(r["strict"]) for r in rows if r["data"] == "M3" and r["src"] == "head")
    groups = [("Building A beginning subsets and full recordings", lambda r: r["data"] == "M3" and r["src"] == "head"), ("Building A ending subsets", lambda r: r["data"] == "M3" and r["src"] == "tail"),
              ("Building A total", lambda r: r["data"] == "M3"), ("CRASLAB adjacent-room series (R69)", lambda r: r["data"] == "CRASLAB" and r["src"] == "r69"),
              ("CRASLAB target crops excluding overlap (R68)", lambda r: r["data"] == "CRASLAB" and r["src"] == "r68"), ("CRASLAB total", lambda r: r["data"] == "CRASLAB")]
    tab = []
    for name, fn in groups:
        x = [r for r in rows if fn(r)]
        for nm in ("main", "strict"):
            c = Counter(cls3(r[nm]) for r in x)
            tab.append({"series": name, "bounds": nm, "trials": len(x), "success": c["success"], "failures": len(x) - c["success"], "generation": c["generation"], "pruning": c["pruning"], "selection": c["selection"],
                        "s0a1": sum((not r[nm][3]) and (not r[nm][1]) and r[nm][2] for r in x)})
    with open(OUTD + "/n8_strict.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tab[0].keys())); w.writeheader(); w.writerows(tab)
    OUT["N8"] = {"table": tab, "main_vs_r85_mismatch": mism85, "head_strict_vs_r54_sens_mismatch": mism54, "n": len(rows)}


def main():
    os.makedirs(OUTD, exist_ok=True)
    todo = sys.argv[1:] or ["fig2", "n5", "n7", "n8"]   # 引数で一部だけ回せる
    for f in [globals()[n] for n in todo]:
        f(); print("done", f.__name__, flush=True)
    p = OUTD + "/numbers.json"; old = json.load(open(p)) if os.path.exists(p) else {}; old.update(OUT)
    json.dump(old, open(p, "w"), indent=1, default=float); print(json.dumps(OUT, default=float)[:6000])


if __name__ == "__main__":
    main()
