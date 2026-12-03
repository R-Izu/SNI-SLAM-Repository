"""R71：間違いの種類（sni-slam の環境、ブランチ `exp/r71`）。**回す前に commit する。位置合わせの計算はやり直さない（保存した T_est と P だけを使う）。**

対象（最終が基準外の試行だけ。基準外は記録の段階の分類が success でないもの。per_trial で計算し直した e_R・e_Ω とも照合する）
- M3：R52 の先頭の窓（f 0.2〜0.8 は `~/rizu/r52_data/results/f<f>/<t>.json`、f 1.0 は `~/rizu/r49_data/results/real/full/<t>.json`）と
  R66 の最後の窓（`~/rizu/r66_data/results/tail_f<f>/<t>.json`）。正解 G1（`r49_score.truth("real", t)`）。
  段階の分類：先頭は R54 の `r54_data/trials.json` の `main.class`、最後は `r66_data/trials_tail.json` の `class`。Δρ：先頭は `r52_data/trials.json`、最後は `trials_tail.json`
- CRASLAB：R69 の 540 試行（`~/rizu/r69_data/`）と R68 の 150 試行（`~/rizu/r68_data/`）。R68 のうち R69 と重なる 4 組（R2 の q0p75・q1p0 × none・sim）は除く。正解 G_C
量（指示書 §3）：E = T_est · (G · P⁻¹)⁻¹。縮尺 s = det(E の 3 × 3)^(1/3)。回転 R = E の 3 × 3 / s を SVD で直交化したもの。
  傾き = R で z を回したときの z との角度。yaw = R の z 軸まわりの twist（swing-twist 分解：四元数 (w, x, y, z) の twist の角度 2 atan2(z, w)、−180〜180 に）。
  d = E(c) − c の (x, y)
部屋の中心 c（回す前に固定）
- CRASLAB：参照の部屋 S（R2d は R2）の R68 §2-1 の範囲（広げない）の xy の中心。z は R67 の 2 cm の点群を G_C で置き、その範囲の内側の床のクラスの点の z の中央値
- M3：`m3_ifc_<411|410>.npz` の室内（is_inner）の床の点の xy の外接箱の中心（E2 は 411、E3 は 410 と 411 を合わせた点）。z はその床の点の z の中央値
置かれた部屋（CRASLAB）：R69 の試行は R69 の `placed_final` をそのまま。R68 だけの試行は R69 §1-1 と同じ規則（Ω_R に T · P をかけた点の重心の xy が入る範囲）で数える
種類（指示書 §4、上から順）：傾き（≥ 10°）／平行移動（|yaw| < 15°）／180°・その場（|yaw| > 165° かつ |d| < 2 m）／180°・ずれあり（|yaw| > 165° かつ |d| ≥ 2 m）／
  90°（||yaw| − 90°| < 15°）／その他
出力：`~/rizu/r71_data/errors.json`、表 `Registration/output/diag/r71/tables.md`、図 `Registration/output/diag/r71/yaw_d_<M3|CRASLAB>.png`
使い方：python r71.py
"""
import json, os, sys
from collections import Counter
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r67", "Registration/scripts/r68"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
from regbim import metrics                                      # noqa: E402
from regbim.labels import NAME_TO_ID                            # noqa: E402
from r41_rescore import per_trial                               # noqa: E402
from r49_score import truth                                     # noqa: E402
import r68 as X                                                 # noqa: E402

H = os.path.expanduser("~/rizu"); OUT = H + "/r71_data"; DIAG = "Registration/output/diag/r71"
FS = ["0p2", "0p4", "0p6", "0p8"]; SCANS = ["m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"]
CLS = ["make", "short", "narrow", "select"]; CLJ = {"make": "作成", "short": "短い ICP", "narrow": "絞り込み", "select": "選択"}
KINDS = ["tilt", "trans", "180_here", "180_shift", "90", "other"]
KJ = {"tilt": "傾き", "trans": "平行移動", "180_here": "180°・その場", "180_shift": "180°・ずれあり", "90": "90°", "other": "その他"}
OVER68 = {("R2", "q0p75_none"), ("R2", "q0p75_sim"), ("R2", "q1p0_none"), ("R2", "q1p0_sim")}


def decompose(E, c):
    A = E[:3, :3]; s = float(np.cbrt(np.linalg.det(A))); U, _, Vt = np.linalg.svd(A / s); R = U @ Vt
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    yaw = float(np.degrees(2.0 * np.arctan2(z, w))); yaw = (yaw + 180.0) % 360.0 - 180.0
    d = (A @ c + E[:3, 3] - c)[:2]
    return s, tilt, yaw, d


def kind(tilt, yaw, dn):
    a = abs(yaw)
    if tilt >= 10:
        return "tilt"
    if a < 15:
        return "trans"
    if a > 165:
        return "180_here" if dn < 2.0 else "180_shift"
    if abs(a - 90) < 15:
        return "90"
    return "other"


def row(data, base, T, P, G, c, om):
    T = np.asarray(T, dtype=np.float64); P = np.asarray(P, dtype=np.float64)
    E = T @ np.linalg.inv(G @ np.linalg.inv(P)); s, tilt, yaw, d = decompose(E, c); e = per_trial(T, P, G, om, None)
    ok = bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0)
    return dict(base, data=data, scale=s, tilt=tilt, yaw=yaw, dx=float(d[0]), dy=float(d[1]), d=float(np.hypot(*d)), c=c.tolist(),
                eR=float(e["eR"]), eO=float(e["eO"]), ok_recomputed=ok, kind=kind(tilt, yaw, float(np.hypot(*d))))


def m3_centers():
    F = NAME_TO_ID["floor"]; pts = {}
    for sp in ("411", "410"):
        z = np.load("Registration/output/ifc/m3_ifc_%s.npz" % sp); m = (z["labels"] == F) & z["is_inner"].astype(bool); pts[sp] = z["points"][m].astype(np.float64)
    out = {}
    for ref, Q in (("E2", pts["411"]), ("E3", np.vstack([pts["410"], pts["411"]]))):
        out[ref] = np.array([(Q[:, 0].min() + Q[:, 0].max()) / 2, (Q[:, 1].min() + Q[:, 1].max()) / 2, float(np.median(Q[:, 2]))])
    for sp in ("411", "410"):
        Q = pts[sp]; out[sp] = np.array([(Q[:, 0].min() + Q[:, 0].max()) / 2, (Q[:, 1].min() + Q[:, 1].max()) / 2, float(np.median(Q[:, 2]))])
    return out


def cr_centers():
    from r67_align import read_ply
    import r67_trial as TR
    P, L = read_ply(); G = X.GC(); Y = P @ G[:3, :3].T + G[:3, 3]
    lab = np.array([NAME_TO_ID[TR.MAP[x]] if x in TR.MAP else NAME_TO_ID["background"] for x in range(64)])[L]; fl = lab == NAME_TO_ID["floor"]
    out = {}
    for n, (x0, x1, y0, y1) in X.ROOMS.items():
        m = fl & (Y[:, 0] >= x0) & (Y[:, 0] <= x1) & (Y[:, 1] >= y0) & (Y[:, 1] <= y1)
        out[n] = np.array([(x0 + x1) / 2, (y0 + y1) / 2, float(np.median(Y[m, 2])) if m.any() else float("nan")]); out[n + "_nfloor"] = int(m.sum())
    return out


def room_of(xy):
    for n, (x0, x1, y0, y1) in X.ROOMS.items():
        if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1:
            return n
    return "other"


def group(inp):
    if "_n" in inp and inp.startswith("q"):
        qn = inp.split("_n")[1]
        return "n0" if qn == "0" else ("n1" if qn == "1p0" else "npart")
    if inp.endswith("_none"):
        return "n0"
    if inp.endswith("_sim"):
        return "n1"
    if inp.endswith("_dif"):
        return "dif"
    return "SC_all"


def collect():
    rows, missing = [], []
    r54 = {(r["f"], r["target"], r["k"]): r["main"]["class"] for r in json.load(open(H + "/r54_data/trials.json"))["rows"] if r["method"] == "full" and r["data"] == "real"}
    r52 = json.load(open(H + "/r52_data/trials.json")); r52 = {(r["f"], r["target"], r["trial"]): r["drho"] for r in (r52["rows"] if isinstance(r52, dict) else r52)}
    tail = {(r["f"], r["target"], r["k"]): r for r in json.load(open(H + "/r66_data/trials_tail.json"))["rows"]}
    C = m3_centers()
    for t in ["%s__%s" % (s, e) for s in SCANS for e in ("E2", "E3")]:
        Gs, om, _ = truth("real", t); G = np.asarray(Gs["1"]); ref = t.split("__")[1]
        for win, f, path in [("head", f, H + "/r52_data/results/f%s/%s.json" % (f, t)) for f in FS] + [("head", "1p0", H + "/r49_data/results/real/full/%s.json" % t)] + \
                            [("tail", f, H + "/r66_data/results/tail_f%s/%s.json" % (f, t)) for f in FS]:
            rec = json.load(open(path))["rows"]
            for k in range(10):
                r = rec.get(str(k))
                if r is None or r.get("T_est") is None or r.get("P") is None:
                    missing.append({"data": "M3", "window": win, "f": f, "target": t, "k": k}); continue
                cl = r54[(f, t, k)] if win == "head" else tail[(f, t, k)]["class"]
                dr = r52.get((f, t, k)) if win == "head" else tail[(f, t, k)]["drho"]
                rows.append(row("M3", {"window": win, "f": f, "target": t, "ref": ref, "k": k, "class": cl, "drho": dr}, r["T_est"], r["P"], G, C[ref], om))
    CC = cr_centers(); G = X.GC()
    for base, src in (("r69", H + "/r69_data"), ("r68", H + "/r68_data")):
        for tr in json.load(open(src + "/trials.json"))["rows"]:
            S, n, k = tr["ref"], tr["input"], tr["k"]
            if base == "r68" and (S, n) in OVER68:
                continue
            r = json.load(open("%s/results/%s_%s.json" % (src, S, n)))["rows"].get(str(k))
            if r is None or r.get("T_est") is None or r.get("P") is None:
                missing.append({"data": "CRASLAB", "src": base, "ref": S, "input": n, "k": k}); continue
            om = np.load("%s/refs/omega_%s.npy" % (src, S)); Sroom = "R2" if S == "R2d" else S
            if "placed_final" in tr:
                pl = tr["placed_final"]["room"]
            else:
                pl = room_of(metrics.apply_sim3(np.asarray(r["T_est"]) @ np.asarray(r["P"]), om).mean(0)[:2])
            rows.append(row("CRASLAB", {"src": base, "ref": S, "input": n, "k": k, "group": group(n), "class": tr["class"], "drho": tr["drho"], "placed": pl},
                            r["T_est"], r["P"], G, CC[Sroom], om))
    return rows, missing, C, CC


def q(v):
    v = [x for x in v if x is not None]
    return "—" if not v else "%.2f〔%.2f, %.2f〕" % tuple(np.percentile(v, [50, 25, 75]))


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(DIAG, exist_ok=True)
    rows, missing, C, CC = collect()
    chk = Counter((r["data"], r["class"] == "success", r["ok_recomputed"]) for r in rows)
    fails = [r for r in rows if r["class"] != "success"]
    ref_d = {"CRASLAB": {"R1-R2": float(np.linalg.norm(CC["R1"][:2] - CC["R2"][:2])), "R2-R3": float(np.linalg.norm(CC["R2"][:2] - CC["R3"][:2])),
                         "centers": {n: CC[n].tolist() for n in X.ROOMS}, "n_floor": {n: CC[n + "_nfloor"] for n in X.ROOMS}},
             "M3": {"410-411": float(np.linalg.norm(C["410"][:2] - C["411"][:2])), "centers": {k: v.tolist() for k, v in C.items()}}}
    json.dump({"rows": fails, "n_all": len(rows), "check_class_vs_recomputed": {"%s|class_success=%s|recomputed_ok=%s" % k: v for k, v in chk.items()},
               "missing": missing, "reference": ref_d}, open(OUT + "/errors.json", "w"), indent=1)
    md = ["# R71 の表", "", "対象の試行：M3 %d（うち失敗 %d）、CRASLAB %d（うち失敗 %d）。記録に T_est・P の無い試行 %d" %
          (sum(r["data"] == "M3" for r in rows), sum(r["data"] == "M3" for r in fails), sum(r["data"] == "CRASLAB" for r in rows), sum(r["data"] == "CRASLAB" for r in fails), len(missing)), "",
          "分類（記録）と計算し直した基準の照合（データ・記録の分類が success か・計算し直しで基準内か = 数）：" + "、".join("%s・%s・%s = %d" % (k + (v,)) for k, v in sorted(chk.items())), ""]

    def table(title, sel):
        md.extend(["#### " + title, "", "| 種類 | " + " | ".join(CLJ[c] for c in CLS) + " | 計 |", "|---" * (len(CLS) + 2) + "|"])
        for kd in KINDS:
            x = [r for r in sel if r["kind"] == kd]; md.append("| %s | %s | %d |" % (KJ[kd], " | ".join(str(sum(r["class"] == c for r in x)) for c in CLS), len(x)))
        md.append("| 計 | %s | %d |" % (" | ".join(str(sum(r["class"] == c for r in sel)) for c in CLS), len(sel))); md.append("")

    M = [r for r in fails if r["data"] == "M3"]; K = [r for r in fails if r["data"] == "CRASLAB"]
    md += ["## 1. 種類 × 段階の分類", ""]
    table("M3（全体）", M)
    for w in ("head", "tail"):
        table("M3・%s" % {"head": "先頭の窓", "tail": "最後の窓"}[w], [r for r in M if r["window"] == w])
    table("CRASLAB（全体）", K)
    for S in ("R2", "R1", "R2d"):
        table("CRASLAB・参照 %s" % S, [r for r in K if r["ref"] == S])
    GJ = {"n0": "隣を足さない（q_N 0・none）", "npart": "隣を一部足す（q_N 0.25〜0.75）", "n1": "隣を全部足す（q_N 1.0・sim）", "dif": "異", "SC_all": "S＋C・全"}
    for g in GJ:
        table("CRASLAB・%s" % GJ[g], [r for r in K if r["group"] == g])
    md += ["#### CRASLAB：参照 × 入力の群 × 種類（失敗の数）", "", "| 参照 | 入力の群 | " + " | ".join(KJ[k] for k in KINDS) + " | 計 |", "|---" * (len(KINDS) + 3) + "|"]
    for S in ("R2", "R1", "R2d"):
        for g in GJ:
            x = [r for r in K if r["ref"] == S and r["group"] == g]
            if x:
                md.append("| %s | %s | %s | %d |" % (S, GJ[g], " | ".join(str(sum(r["kind"] == k for r in x)) for k in KINDS), len(x)))
    md += ["", "## 3. 種類ごとの d（m）と縮尺の分布（中央値〔25%, 75%〕）", "", "| データ | 種類 | 数 | d_x | d_y | \\|d\\| | yaw [°] | 傾き [°] | 縮尺 s | d_y > 0 / d_y < 0 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, sel in (("M3", M), ("CRASLAB", K)):
        for kd in KINDS:
            x = [r for r in sel if r["kind"] == kd]
            if x:
                md.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %d / %d |" % (name, KJ[kd], len(x), q([r["dx"] for r in x]), q([r["dy"] for r in x]), q([r["d"] for r in x]),
                                                                                  q([r["yaw"] for r in x]), q([r["tilt"] for r in x]), q([r["scale"] for r in x]),
                                                                                  sum(r["dy"] > 0 for r in x), sum(r["dy"] < 0 for r in x)))
    md += ["", "#### CRASLAB の「平行移動」：参照 × 入力の群 × d の向き、置かれた部屋", "", "| 参照 | 入力の群 | 数 | d_y > 0 | d_y < 0 | \\|d\\| | 置かれた部屋 |", "|---|---|---|---|---|---|---|"]
    for S in ("R2", "R1", "R2d"):
        for g in GJ:
            x = [r for r in K if r["ref"] == S and r["group"] == g and r["kind"] == "trans"]
            if x:
                pc = Counter(r["placed"] for r in x)
                md.append("| %s | %s | %d | %d | %d | %s | %s |" % (S, GJ[g], len(x), sum(r["dy"] > 0 for r in x), sum(r["dy"] < 0 for r in x), q([r["d"] for r in x]),
                                                                   "・".join("%s %d" % (k, v) for k, v in sorted(pc.items()))))
    md += ["", "## 4. 参考の値", "", "- CRASLAB の部屋の中心（xy は範囲の中心、z は床の点の中央値）：" + "、".join("%s (%.2f, %.2f, %.2f)" % ((n,) + tuple(CC[n])) for n in X.ROOMS),
           "- CRASLAB の中心どうしの距離（xy）：R1–R2 %.3f m、R2–R3 %.3f m" % (ref_d["CRASLAB"]["R1-R2"], ref_d["CRASLAB"]["R2-R3"]),
           "- M3 の中心（xy は室内の床の点の外接箱の中心、z は中央値）：" + "、".join("%s (%.2f, %.2f, %.2f)" % ((k,) + tuple(v)) for k, v in C.items()),
           "- M3 の 410 と 411 の中心の距離（xy）：%.3f m" % ref_d["M3"]["410-411"], ""]
    if missing:
        md += ["## 記録に T_est・P の無い試行", ""] + ["- " + json.dumps(m, ensure_ascii=False) for m in missing]
    open(DIAG + "/tables.md", "w").write("\n".join(md) + "\n")
    figure(M, K)
    print("\n".join(md))


def figure(M, K):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"make": "#E69F00", "short": "#56B4E9", "narrow": "#009E73", "select": "#CC79A7"}
    for name, sel in (("M3", M), ("CRASLAB", K)):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for c in CLS:
            for tl, mk in ((False, "o"), (True, "x")):
                x = [r for r in sel if r["class"] == c and (r["tilt"] >= 10) == tl]
                if x:
                    ax.scatter([r["yaw"] for r in x], [r["d"] for r in x], s=14, marker=mk, c=col[c], alpha=0.7,
                               label="%s (n=%d)%s" % (c, len(x), ", tilt >= 10 deg" if tl else ""))
        for v in (-165, -105, -75, -15, 15, 75, 105, 165):
            ax.axvline(v, color="0.75", lw=0.8, ls="--")
        ax.axhline(2.0, color="0.75", lw=0.8, ls="--")
        ax.set_xlim(-180, 180); ax.set_xticks(range(-180, 181, 45)); ax.set_xlabel("yaw of E [deg]"); ax.set_ylabel("|d| (horizontal shift of room center) [m]")
        ax.set_title("%s: failed trials (n=%d), colour = stage class (R54)" % (name, len(sel))); ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout(); fig.savefig("%s/yaw_d_%s.png" % (DIAG, name), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
