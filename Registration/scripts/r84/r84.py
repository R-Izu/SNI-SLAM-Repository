"""R84：合成データの失敗の図 S9（sni-slam の環境、ブランチ `exp/r84`、`exp/r80` から）。**回す前に commit する。位置合わせは回さない（R80b で保存した段階の候補を使う）。**

- 記録：`~/rizu/r80_data/results/apartment_2_n1__<3|inf>.json`（R80b の回し直し、"k" → T_est・P・diag.gen ほか）、Vault `Reports/assets/r80/stages.csv`
- 選び方（指示書 §3）：stages.csv の apartment_2_n1、範囲 r 3 m → 切らない、試行の番号の順。行 1：最終の誤りの形が「90°」の最初の失敗、行 2：「180°・ずれあり」の最初の失敗
- 正解・評価：R80b と同じ（G = `inputs_manifest.json` の G、Ω = `omega.npz` の apartment_2、`per_trial(T, P, G, Ω, None)`）。誤りの形は `r80_score.decompose`・`kind`（中心も R80b と同じ）
- (b)：作成の 16 候補（diag.gen）のうち e_Ω が最小の候補（無効な候補は除く）
- 点：入力 `inputs_sni/apartment_2_n1__<cut>.npz` から `default_rng(0)` で 30,000 点。(a) は G、(b)(c) は T · P で置く
- 描き方：建物（`ref/apartment_2.npz` の壁・扉・窓。床・天井は描かない）を灰、部分的な BIM（`refs/apartment_2_n1.npz` の壁）を青で太く。表示の範囲は建物の点の xy の外接箱 ± 0.5 m。
  置いた点の半分より多くが範囲の外なら、白地の箱（不透明度 0.85）に「点の一部は範囲の外」（2026-12-11 追記で文字を変えた）
出力：Vault `Reports/assets/r84/figS9_synth_failure.png`・`.pdf`、`figS9_trials.csv`、`check.json`
使い方：python r84.py
"""
import csv, json, os, sys
import numpy as np

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
for p in ("Registration", "Registration/scripts", "Registration/scripts/r48", "Registration/scripts/r80"):
    sys.path.insert(0, os.path.join(REPO, p))
os.chdir(REPO)
import r48_common as C                                         # noqa: E402
import r80_score as S                                          # noqa: E402

H = os.path.expanduser("~/rizu"); V = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets"; OUTD = V + "/r84"
FONT = "/mnt/c/Windows/Fonts/NotoSansJP-VF.ttf"; BLUE, GREEN, VERM = "#0072B2", "#009E73", "#D55E00"; CUTJ = {"r 3 m": "3", "切らない": "inf"}


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from r41_rescore import per_trial
    fm.fontManager.addfont(FONT); fn = fm.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"font.family": fn, "font.size": 14, "pdf.fonttype": 42, "axes.unicode_minus": False}); os.makedirs(OUTD, exist_ok=True)
    st = [r for r in csv.DictReader(open(V + "/r80/stages.csv", encoding="utf-8-sig")) if r["参照"] == "apartment_2_n1" and r["出典"] == "R80 の回し直し"]
    st.sort(key=lambda r: (["r 3 m", "切らない"].index(r["範囲"]), int(r["試行"])))
    pick = []
    for lab, kd in (("例 1", "90°"), ("例 2", "180°・ずれあり")):
        c = [r for r in st if r["記録の結果"] == "失敗" and r["最終の誤りの形"] == kd]; pick.append((lab, kd, c[0] if c else None, len(c)))
    man = json.load(open(os.path.join(C.D, "inputs_manifest.json"))); G = np.asarray(man["G"]); om = dict(np.load(os.path.join(C.D, "omega.npz")))["apartment_2"]
    zb = np.load(os.path.join(C.D, "ref", "apartment_2.npz")); Wb = zb["points"][np.isin(zb["labels"], [C.WALL, C.DOOR, C.WINDOW])]
    Wb = Wb[np.random.default_rng(0).choice(len(Wb), min(len(Wb), 150000), replace=False)]
    zr = np.load(os.path.join(C.D, "refs", "apartment_2_n1.npz")); Wr = zr["points"][zr["labels"] == C.WALL]; Wr = Wr[np.random.default_rng(1).choice(len(Wr), min(len(Wr), 60000), replace=False)]
    fl = zr["points"][zr["labels"] == C.FLOOR]; cen = np.array([(fl[:, 0].min() + fl[:, 0].max()) / 2, (fl[:, 1].min() + fl[:, 1].max()) / 2, float(np.median(fl[:, 2]))])
    XL = (Wb[:, 0].min() - 0.5, Wb[:, 0].max() + 0.5); YL = (Wb[:, 1].min() - 0.5, Wb[:, 1].max() + 0.5)
    rows = [p for p in pick if p[2]]; fig, axs = plt.subplots(len(rows), 3, figsize=(14.5, 5.2 * len(rows)), squeeze=False); out, chk = [], []
    okv = lambda e: bool(e["v"] and e["eR"] < 45 and e["eO"] < 1.0)
    for i, (lab, kd, r, n) in enumerate(rows):
        cut = CUTJ[r["範囲"]]; k = int(r["試行"]); rec = json.load(open("%s/r80_data/results/apartment_2_n1__%s.json" % (H, cut)))["rows"][str(k)]; P = np.asarray(rec["P"])
        src = np.load(os.path.join(C.D, "inputs_sni", "apartment_2_n1__%s.npz" % cut))["points"].astype(np.float64); pts = src[np.random.default_rng(0).choice(len(src), min(len(src), 30000), replace=False)]
        eg = [per_trial(T, P, G, om, None) for T in rec["diag"]["gen"]]; valid = [j for j, e in enumerate(eg) if e["v"]]
        jb = min(valid, key=lambda j: eg[j]["eO"]); Tb = np.asarray(rec["diag"]["gen"][jb]); Tc = np.asarray(rec["T_est"]); ec = per_trial(Tc, P, G, om, None)
        s_, tilt, yaw, d = S.decompose(Tc @ np.linalg.inv(G @ np.linalg.inv(P)), cen); kc = S.kind(tilt, yaw, float(np.hypot(*d)))
        chk.append({"例": lab, "c_kind": kc, "stages_kind": r["最終の誤りの形"], "c_fail": not okv(ec), "gen_any_ok": any(okv(e) for e in eg), "n_gen": len(eg), "n_gen_valid": len(valid)})
        panels = [("(a) 正解の位置", C.apply(G, pts), GREEN, "正解"),
                  ("(b) 作成の 16 候補で正解に最も近いもの", C.apply(Tb @ P, pts), VERM, "作成で最も近い候補：回転 %.1f°、位置 %.2f m" % (eg[jb]["eR"], eg[jb]["eO"])),
                  ("(c) 最終の結果", C.apply(Tc @ P, pts), VERM, "最終：回転 %.1f°、位置 %.2f m" % (ec["eR"], ec["eO"]))]
        for j, (title, Y, col, line) in enumerate(panels):
            ax = axs[i, j]; ax.scatter(Wb[:, 0], Wb[:, 1], s=0.05, c="0.82", rasterized=True); ax.scatter(Wr[:, 0], Wr[:, 1], s=1.2, c=BLUE, rasterized=True, zorder=3)
            ax.scatter(Y[:, 0], Y[:, 1], s=0.15, c=col, alpha=0.6, rasterized=True, zorder=2)
            inview = ((Y[:, 0] >= XL[0]) & (Y[:, 0] <= XL[1]) & (Y[:, 1] >= YL[0]) & (Y[:, 1] <= YL[1])).mean()
            if inview < 0.5:
                ax.text(0.5, 0.5, "点の一部は範囲の外", transform=ax.transAxes, ha="center", va="center", fontsize=14, zorder=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.85))
            ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(line)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(lab, fontsize=16)
            chk[-1]["inview_%d" % j] = float(inview)
        out.append({"例": lab, "範囲": r["範囲"], "試行": k, "条件に合う失敗の数": n, "(b)候補の番号": jb, "(b)e_R_deg": "%.4f" % eg[jb]["eR"], "(b)e_O_m": "%.4f" % eg[jb]["eO"],
                    "(c)e_R_deg": "%.4f" % ec["eR"], "(c)e_O_m": "%.4f" % ec["eO"], "(c)誤りの形": kc, "作成の16候補に正しい候補": int(any(okv(e) for e in eg))})
    fig.tight_layout(); fig.savefig(OUTD + "/figS9_synth_failure.pdf", bbox_inches="tight"); fig.savefig(OUTD + "/figS9_synth_failure.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    with open(OUTD + "/figS9_trials.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    res = {"picked": [(p[0], p[1], (p[2]["範囲"], p[2]["試行"]) if p[2] else None, p[3]) for p in pick], "check": chk, "view_x": XL, "view_y": YL}
    json.dump(res, open(OUTD + "/check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float); print(json.dumps(res, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
