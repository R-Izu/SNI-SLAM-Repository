"""R83：手法の比較の図 S8（sni-slam の環境、ブランチ `exp/r83`）。**回す前に commit する。位置合わせは回さない（共通の調整のかけ直しも不要：trials.json に T_refined がある）。**

- 記録：`~/rizu/r55_data/trials.json` の条件 A、共通の調整の後（`refined`・`T_refined`・`P_eff`）。STSL は method `stsl`（成功 100/160 で R55 の表の k = 1 と同じ数。`stsl_run1` と同じ数）
- 成否：refined の v かつ e_R < 45° かつ e_Ω < 1.0 m。推定なし：`valid` が False、または `no_candidate`・`prep_failed`（このとき refined は空）
- 選び方（指示書 §3）：参照 E2・f 0.6、scan（cor_a → cor_d）、k（0 → 9）の順。行 1：本手法が成功し STSL が推定なしの最初の試行。行 2：本手法が失敗した最初の試行
- 点：source（R52 の config・f 0.6、slam_mesh 200,000 点・seed 0、R55 と同じ `r55_common.cfg_of`）から `default_rng(0)` で 30,000 点。手法の枠は T_refined · P_eff で置き、
  「正解の位置」は G1 で置く
- 確かめ：T_refined・P_eff を `r41_rescore.per_trial`（G1・Ω・Ω_BIM は `r49_score.truth`）にかけた e_R・e_Ω と trials.json の refined の値の差（1e-6 を超えたら止める）
- 描き方（R81 の図 S7 と同じ）：建物の BIM（`m3_ifc_411.npz`・`m3_ifc_410.npz` の壁・扉・窓、天井は描かない）を灰、参照の部屋（E2 の参照の壁）を青。表示の範囲は x −16〜8 m・y −6〜10 m。
  置いた点の半分より多くが範囲の外なら、白地の箱（不透明度 0.85）に「範囲の外」と書く（2026-12-11 §追記）。回転の誤差は小数 1 桁
出力：Vault `Reports/assets/r83/figS8_comparison.png`・`.pdf`、`figS8_trials.csv`、`check.json`
使い方：python r83.py
"""
import csv, json, os, sys
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r49", "Registration/scripts/r52", "Registration/scripts/r55"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)

H = os.path.expanduser("~/rizu"); OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r83"
FONT = "/mnt/c/Windows/Fonts/NotoSansJP-VF.ttf"; BLUE, GREEN, VERM = "#0072B2", "#009E73", "#D55E00"
METH = [("prop", "本手法"), ("stsl", "STSL"), ("fpfh", "FPFH＋RANSAC"), ("fgr", "FGR")]
XL, YL = (-16.0, 8.0), (-6.0, 10.0)


def okv(x):
    return bool(x.get("refined") and x["refined"]["v"] and x["refined"]["eR"] < 45 and x["refined"]["eO"] < 1.0)


def none_est(x):
    return (not x.get("valid")) or bool(x.get("no_candidate")) or bool(x.get("prep_failed")) or x.get("refined") is None


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from regbim import io_utils, metrics
    from regbim.labels import NAME_TO_ID
    from r41_rescore import per_trial
    from r49_score import truth
    import r49_run as RR
    import r55_common as C55
    fm.fontManager.addfont(FONT); fn = fm.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"font.family": fn, "font.size": 14, "pdf.fonttype": 42, "axes.unicode_minus": False}); os.makedirs(OUTD, exist_ok=True)
    R = [r for r in json.load(open(H + "/r55_data/trials.json"))["rows"] if r["cond"] == "A" and r["ref"] == "E2" and r["f"] == "0p6"]
    get = lambda m, s, k: next(r for r in R if r["method"] == m and r["scan"] == s and r["k"] == k)
    order = [(s, k) for s in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d") for k in range(10)]
    row1 = [(s, k) for s, k in order if okv(get("prop", s, k)) and none_est(get("stsl", s, k))]
    row2 = [(s, k) for s, k in order if not okv(get("prop", s, k))]
    same_run1 = all((none_est(get("stsl", s, k)) == none_est(next(r for r in R if r["method"] == "stsl_run1" and r["scan"] == s and r["k"] == k))) for s, k in order)
    chosen = [("例 1", row1[0] if row1 else None), ("例 2", row2[0] if row2 else None)]
    Wb = []
    for sp in ("411", "410"):
        z = np.load("Registration/output/ifc/m3_ifc_%s.npz" % sp); m = np.isin(z["labels"], [NAME_TO_ID["wall"], NAME_TO_ID["door"], NAME_TO_ID["window"]]); Wb.append(z["points"][m])
    Wb = np.vstack(Wb); Wb = Wb[np.random.default_rng(0).choice(len(Wb), min(len(Wb), 120000), replace=False)]
    cfgE = RR.config("real", "m3_cor_a__E2", "full"); ref = io_utils.load_reference_cloud(cfgE); Wr = ref.points[ref.labels == NAME_TO_ID["wall"]]
    rows = [c for c in chosen if c[1]]
    fig, axs = plt.subplots(len(rows), 5, figsize=(17.5, 2.9 * len(rows) + 0.4), squeeze=False); out, chk = [], []
    for i, (lab, (s, k)) in enumerate(rows):
        t = s + "__E2"; src = io_utils.load_source_cloud(C55.cfg_of(t, "0p6")); pts = src.points[np.random.default_rng(0).choice(len(src.points), 30000, replace=False)]
        Gs, om, omb = truth("real", t); G = np.asarray(Gs["1"])
        cols = [(None, "正解の位置")] + METH
        for j, (m, title) in enumerate(cols):
            ax = axs[i, j]; ax.scatter(Wb[:, 0], Wb[:, 1], s=0.05, c="0.82", rasterized=True); ax.scatter(Wr[:, 0], Wr[:, 1], s=0.08, c=BLUE, rasterized=True)
            ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title({"FPFH＋RANSAC": "FPFH＋RANSAC"}.get(title, title))
            if j == 0:
                ax.set_ylabel(lab, fontsize=16)
            if m is None:
                Y = metrics.apply_sim3(G, pts); ax.scatter(Y[:, 0], Y[:, 1], s=0.15, c=GREEN, alpha=0.6, rasterized=True); line = "正解"
                out.append({"例": lab, "scan": s, "k": k, "手法": "正解", "e_R_deg": 0, "e_O_m": 0, "成否": "", "推定なし": ""}); ax.set_xlabel(line); continue
            x = get(m, s, k)
            if none_est(x):
                ax.text(0.5, 0.5, "推定なし", transform=ax.transAxes, ha="center", va="center", fontsize=18); ax.set_xlabel("推定なし")
                out.append({"例": lab, "scan": s, "k": k, "手法": title, "e_R_deg": "", "e_O_m": "", "成否": "失敗（推定なし）", "推定なし": 1}); continue
            T, P = np.asarray(x["T_refined"]), np.asarray(x["P_eff"]); e = per_trial(T, P, G, om, omb)
            chk.append({"例": lab, "手法": m, "eR_diff": abs(e["eR"] - x["refined"]["eR"]), "eO_diff": abs(e["eO"] - x["refined"]["eO"])})
            Y = metrics.apply_sim3(T @ P, pts); good = okv(x); inview = ((Y[:, 0] >= XL[0]) & (Y[:, 0] <= XL[1]) & (Y[:, 1] >= YL[0]) & (Y[:, 1] <= YL[1])).mean()
            ax.scatter(Y[:, 0], Y[:, 1], s=0.15, c=GREEN if good else VERM, alpha=0.6, rasterized=True)
            if inview < 0.5:
                ax.text(0.5, 0.5, "範囲の外", transform=ax.transAxes, ha="center", va="center", fontsize=14, zorder=10,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.85))
            ax.set_xlabel("%s：回転 %.1f°、位置 %.2f m" % ("成功" if good else "失敗", x["refined"]["eR"], x["refined"]["eO"]))
            out.append({"例": lab, "scan": s, "k": k, "手法": title, "e_R_deg": "%.4f" % x["refined"]["eR"], "e_O_m": "%.4f" % x["refined"]["eO"], "成否": "成功" if good else "失敗",
                        "推定なし": 0, "範囲内の点の割合": "%.3f" % inview})
    fig.tight_layout(); fig.savefig(OUTD + "/figS8_comparison.pdf", bbox_inches="tight"); fig.savefig(OUTD + "/figS8_comparison.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    with open(OUTD + "/figS8_trials.csv", "w", newline="", encoding="utf-8-sig") as f:
        keys = sorted({k for r in out for k in r}, key=lambda k: list(out[-1].keys()).index(k) if k in out[-1] else 99)
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
    res = {"n_row1_candidates": len(row1), "row1_candidates": row1, "n_row2_candidates": len(row2), "row2_candidates": row2, "chosen": chosen,
           "stsl_equals_stsl_run1_no_estimate": same_run1, "max_eR_diff": max((c["eR_diff"] for c in chk), default=0), "max_eO_diff": max((c["eO_diff"] for c in chk), default=0), "per_panel": chk}
    json.dump(res, open(OUTD + "/check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float); print(json.dumps({k: v for k, v in res.items() if k != "per_panel"}, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
