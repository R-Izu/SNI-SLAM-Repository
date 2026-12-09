"""R80 §8：再現の確かめ、段階の内訳（§4-1）、採点のやり直し（§4-2、R79 と同じ）（sni-slam の環境、ブランチ `exp/r80`）。**回す前に commit する。位置合わせは回さない。**

- 正解・Ω・判定は R48 と同じ（`r48_score`）：G = `inputs_manifest.json` の G、Ω = `omega.npz` の apartment_2、`per_trial(T_est, P, G, Ω, None)`、
  失敗 = 無効・e_R ≥ 45°・e_Ω ≥ 1.0 m（正しい候補も同じ基準）
- 再現の確かめ：回し直した T_est と R48 の記録の T_est の、回転の差（縮尺を除いた回転の角度）・並進の差・縮尺の比と、成功・失敗の判定。1 試行でも判定が違えば §4 に進まない
- 段階（R54・R76 §2 と同じ規則）：作成の 16（gen）・短い ICP の 16（short）・最後の 4 候補（after_icp）・最終に正しい候補があるか。
  分類：成功／作成で失った（gen に無い）／短い ICP で失った／絞り込みで失った（after に無い）／選択で失った（after にあり最終が失敗）
  ほかの 1,500 試行は `r48_score.json` の記録の失敗の判定から数える（成功なら「最終」）
- 誤りの形：R71 の decompose・kind と同じ式（E = T (G P⁻¹)⁻¹、中心 c は参照の床の点の xy の外接箱の中心と z の中央値）
- 採点のやり直し（R79 §4 と同じ、R48 の config `gt_a_plan_a/room_0.yaml`）：source を P で動かし `preprocess.prepare`、参照も `preprocess.prepare`、
  `metrics.class_inlier_ratio(src_p, dst_p, T, cfg["semantic_icp"]["max_corr_dist"])`（0.3 m）
  (1) 元：`inputs_sni/<ref>__<cut>.npz` の点、(2) (1) を G で置いたとき参照の床の点（`refs/<ref>.npz` の床のラベル）から水平に 0.35 m 以内の点だけ、
  (3) (2) で除いた数を `default_rng(s)` で内外を問わず除く（s = 0〜4）。対象：選択で失った試行と、同じ 2 入力の成功の試行
- P4 の内訳：R79 §2-2 と同じ（前処理の後の点を G P⁻¹ で戻して内外を決め、分子を内外に分ける）
出力：`~/rizu/r80_data/`、Vault `Reports/assets/r80/`
使い方：python r80_score.py
"""
import csv, json, os, sys
from collections import Counter
import numpy as np
import yaml
from scipy.spatial import cKDTree

REPO = os.path.expanduser("~/rizu/SNI-SLAM")
sys.path.insert(0, os.path.join(REPO, "Registration")); sys.path.insert(0, os.path.join(REPO, "Registration", "scripts"))
sys.path.insert(0, os.path.join(REPO, "Registration", "scripts", "r48"))
os.chdir(REPO)
from regbim import metrics, preprocess                        # noqa: E402
from r41_rescore import per_trial                             # noqa: E402
import r48_common as C                                        # noqa: E402
import r48_run_sni as R48                                     # noqa: E402

REF = "apartment_2_n1"; SCENE = "apartment_2"; CUTS = ["3", "inf"]; H = os.path.expanduser("~/rizu"); OUT = H + "/r80_data"
OUTD = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports/assets/r80"
CJ = {"0p5": "r 0.5 m", "3": "r 3 m", "inf": "切らない"}


def okv(p):
    return bool(p["v"] and p["eR"] < 45.0 and p["eO"] < 1.0)


def decompose(E, c):
    from scipy.spatial.transform import Rotation
    A = E[:3, :3]; s = float(np.cbrt(np.linalg.det(A))); U, _, Vt = np.linalg.svd(A / s); R = U @ Vt
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))); x, y, z, w = Rotation.from_matrix(R).as_quat()
    yaw = (float(np.degrees(2.0 * np.arctan2(z, w))) + 180.0) % 360.0 - 180.0; d = (A @ c + E[:3, 3] - c)[:2]
    return s, tilt, yaw, d


def kind(tilt, yaw, dn):
    a = abs(yaw)
    if tilt >= 10:
        return "傾き"
    if a < 15:
        return "平行移動"
    if a > 165:
        return "180°・その場" if dn < 2.0 else "180°・ずれあり"
    if abs(a - 90) < 15:
        return "90°"
    return "その他"


def rot_diff(T1, T2):
    R1 = C.decompose_sim3(np.asarray(T1))[0]; R2 = C.decompose_sim3(np.asarray(T2))[0]
    return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1.0, 1.0))))


def wcsv(name, rows):
    with open("%s/%s.csv" % (OUTD, name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    os.makedirs(OUTD, exist_ok=True)
    man = json.load(open(os.path.join(C.D, "inputs_manifest.json"))); G = np.asarray(man["G"]); om = dict(np.load(os.path.join(C.D, "omega.npz")))[SCENE]
    cfg = yaml.safe_load(open(R48.CFG["planA"])); th = float(cfg["semantic_icp"]["max_corr_dist"])
    dst = R48.cloud(os.path.join(C.D, "refs", REF + ".npz")); dp = preprocess.prepare(dst, cfg)
    fl = dst.points[dst.labels == C.FLOOR]; ftree = cKDTree(fl[:, :2]); c = np.array([(fl[:, 0].min() + fl[:, 0].max()) / 2, (fl[:, 1].min() + fl[:, 1].max()) / 2, float(np.median(fl[:, 2]))])
    score = json.load(open("Registration/output/diag/r48/r48_score.json"))["refs"]
    # 再現の確かめ
    rep, new = [], {}
    for cut in CUTS:
        old = json.load(open(os.path.join(C.D, "results_sni", "%s__%s.json" % (REF, cut))))["rows"]; nw = json.load(open("%s/results/%s__%s.json" % (OUT, REF, cut)))["rows"]; new[cut] = nw
        for k in range(C.N_TRIALS):
            o, n = old["planA|%d" % k], nw[str(k)]; po, pn = per_trial(o["T_est"], o["P"], G, om, None), per_trial(n["T_est"], n["P"], G, om, None)
            rep.append({"範囲": CJ[cut], "試行": k, "回転の差_度": rot_diff(o["T_est"], n["T_est"]), "並進の差_m": float(np.linalg.norm(np.asarray(o["T_est"])[:3, 3] - np.asarray(n["T_est"])[:3, 3])),
                        "縮尺の比": C.decompose_sim3(np.asarray(n["T_est"]))[2] / C.decompose_sim3(np.asarray(o["T_est"]))[2],
                        "P_一致": bool(np.array_equal(np.asarray(o["P"]), np.asarray(n["P"]))), "記録の成功": okv(po), "回し直しの成功": okv(pn),
                        "記録_r48_score_の失敗": bool(score[REF]["cells"][cut]["fails"]["planA"][k])})
    same = all(r["記録の成功"] == r["回し直しの成功"] for r in rep) and all(r["記録の成功"] == (not r["記録_r48_score_の失敗"]) for r in rep)
    wcsv("reproduction", [{k: (("%.6g" % v) if isinstance(v, float) else v) for k, v in r.items()} for r in rep])
    chk = {"reproduction_all_same": same, "n": len(rep), "n_judgement_same": sum(r["記録の成功"] == r["回し直しの成功"] for r in rep),
           "rot_diff_max_deg": max(r["回転の差_度"] for r in rep), "trans_diff_max_m": max(r["並進の差_m"] for r in rep), "n_bit_equal": None}
    chk["n_bit_equal"] = sum(bool(np.array_equal(np.asarray(json.load(open(os.path.join(C.D, "results_sni", "%s__%s.json" % (REF, r["範囲"].replace("r 3 m", "3").replace("切らない", "inf")))))["rows"]["planA|%d" % r["試行"]]["T_est"]),
                                                   np.asarray(new[r["範囲"].replace("r 3 m", "3").replace("切らない", "inf")][str(r["試行"])]["T_est"]))) for r in rep)
    json.dump(chk, open(OUTD + "/check.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(chk, ensure_ascii=False))
    if not same:
        print("STOP: 判定が記録と違う試行がある"); return
    # 段階
    st_rows = []; rescore_targets = []
    for cut in CUTS:
        for k in range(C.N_TRIALS):
            r = new[cut][str(k)]; P = np.asarray(r["P"]); d = r["diag"]
            fl4 = [any(okv(per_trial(T, P, G, om, None)) for T in d[s]) for s in ("gen", "short", "after_icp")] + [okv(per_trial(r["T_est"], P, G, om, None))]
            cls = "成功" if fl4[3] else (["作成で失った", "短い ICP で失った", "絞り込みで失った"][fl4.index(False)] if False in fl4[:3] else "選択で失った")
            last = "最終" if fl4[3] else ("最後の 4 候補" if fl4[2] else ("短い ICP" if fl4[1] else ("作成" if fl4[0] else "なし")))
            E = np.asarray(r["T_est"]) @ np.linalg.inv(G @ np.linalg.inv(P)); s_, tilt, yaw, dd = decompose(E, c)
            st_rows.append({"参照": REF, "範囲": CJ[cut], "試行": k, "記録の結果": "成功" if fl4[3] else "失敗", "段階の分類": cls, "正しい候補が残った最後の段": last,
                            "最終の誤りの形": "" if fl4[3] else kind(tilt, yaw, float(np.hypot(*dd))), "出典": "R80 の回し直し"})
            if cls in ("選択で失った", "成功"):
                rescore_targets.append((cut, k, cls))
    for ref, v in score.items():
        for cut, cell in v["cells"].items():
            for k, f in enumerate(cell["fails"]["planA"]):
                if ref == REF and cut in CUTS:
                    continue
                st_rows.append({"参照": ref, "範囲": CJ.get(cut, cut), "試行": k, "記録の結果": "失敗" if f else "成功", "段階の分類": "（段階の記録なし）" if f else "成功",
                                "正しい候補が残った最後の段": "（段階の記録なし）" if f else "最終", "最終の誤りの形": "", "出典": "R48 の記録（r48_score.json）"})
    wcsv("stages", st_rows)
    # 採点のやり直し
    tr_rows, cand_rows = [], []
    for cut in CUTS:
        src = R48.cloud(os.path.join(C.D, "inputs_sni", "%s__%s.npz" % (REF, cut))); Y = C.apply(G, src.points)
        ins = ftree.query(Y[:, :2], k=1)[0] <= 0.35; nrem = int((~ins).sum())
        var = {"1": np.ones(len(ins), bool), "2": ins}
        for s in range(5):
            m = np.ones(len(ins), bool); m[np.random.default_rng(s).choice(len(ins), nrem, replace=False)] = False; var["3_s%d" % s] = m
        from regbim.labels import LabeledCloud
        sub = lambda m: LabeledCloud(src.points[m], src.labels[m], src.normals[m] if src.normals is not None else None)
        for (cc, k, cls) in [t for t in rescore_targets if t[0] == cut]:
            r = new[cut][str(k)]; P = np.asarray(r["P"]); Ts = [np.asarray(T) for T in r["diag"]["after_icp"]]
            ok = [okv(per_trial(T, P, G, om, None)) for T in Ts]; recs = np.asarray(r["diag"]["scores"], float); rtop = int(np.argsort(-recs, kind="stable")[0])
            vr = {}
            for vn, m in var.items():
                sp = preprocess.prepare(metrics.transform_cloud(src if vn == "1" else sub(m), P), cfg)
                sc = np.array([float(metrics.class_inlier_ratio(sp, dp, T, th)) for T in Ts]); top = int(np.argsort(-sc, kind="stable")[0])
                okm = [sc[i] for i in range(4) if ok[i]]; ngm = [sc[i] for i in range(4) if not ok[i]]
                vr[vn] = {"scores": sc, "top": top, "top_ok": ok[top], "best_ok": max(okm) if okm else None, "best_notok": max(ngm) if ngm else None}
                if vn == "1":
                    iq = ftree.query(C.apply(G @ np.linalg.inv(P), sp.points)[:, :2], k=1)[0] <= 0.35
                    for i, T in enumerate(Ts):
                        moved = C.apply(T, sp.points); ni = no = tot = 0
                        for cl in set(np.unique(sp.labels)) & set(np.unique(dp.labels)):
                            smk, dmk = sp.labels == cl, dp.labels == cl
                            dd_, _ = cKDTree(dp.points[dmk]).query(moved[smk], k=1); hit = dd_ < th; tot += int(smk.sum()); ni += int((hit & iq[smk]).sum()); no += int((hit & ~iq[smk]).sum())
                        cand_rows.append({"データ": "Replica", "入力": "%s|%s" % (REF, CJ[cut]), "試行": k, "記録の結果": cls, "候補": i, "正しい候補": ok[i], "記録で選ばれた": i == rtop,
                                          "(1)で1位": i == top, "得点": sc[i], "分母": tot, "分子_範囲の内側": ni, "分子_範囲の外": no, "_chk": abs((ni + no) / max(tot, 1) - sc[i])})
            E = Ts[vr["1"]["top"]] @ np.linalg.inv(G @ np.linalg.inv(P)); s_, tilt, yaw, dd = decompose(E, c)
            s3 = "".join(str(int(vr["3_s%d" % s]["top_ok"])) for s in range(5))
            tr_rows.append({"データ": "Replica", "入力": "%s|%s" % (REF, CJ[cut]), "試行": k, "記録の結果": cls, "(1)の再現": int(vr["1"]["top"] == rtop), "(1)で1位が正しい": int(vr["1"]["top_ok"]),
                            "(2)で1位が正しい": int(vr["2"]["top_ok"]), "(3)で1位が正しい_種0-4": s3, "(1)正しい候補の得点": vr["1"]["best_ok"], "(1)正しくない候補の最高点": vr["1"]["best_notok"],
                            "(2)正しい候補の得点": vr["2"]["best_ok"], "(2)正しくない候補の最高点": vr["2"]["best_notok"], "r_out": "%.4f" % (nrem / len(ins)), "除いた点の数": nrem,
                            "1位の候補の失敗の形_(1)": "" if vr["1"]["top_ok"] else kind(tilt, yaw, float(np.hypot(*dd))), "記録の得点との差の最大": "%.2e" % float(np.abs(vr["1"]["scores"] - recs).max())})
    chk["breakdown_maxdiff"] = max(r.pop("_chk") for r in cand_rows); wcsv("trials", tr_rows); wcsv("candidates", cand_rows)
    # 表
    md = ["#### 段階の内訳（全体、1,540 試行）", "", "| 段階の分類 | 試行 |", "|---|---|"]
    cnt = Counter(r["段階の分類"] for r in st_rows); md += ["| %s | %d |" % (k, v) for k, v in cnt.most_common()]
    md += ["", "#### 段階の内訳（apartment_2_n1、回し直した 40 試行）", "", "| 範囲 | 成功 | 作成で失った | 短い ICP で失った | 絞り込みで失った | 選択で失った | 失敗の形（最終） |", "|---|---|---|---|---|---|---|"]
    for cut in CUTS:
        x = [r for r in st_rows if r["出典"] == "R80 の回し直し" and r["範囲"] == CJ[cut]]; c2 = Counter(r["段階の分類"] for r in x); kd = Counter(r["最終の誤りの形"] for r in x if r["最終の誤りの形"])
        md.append("| %s | %s | %s |" % (CJ[cut], " | ".join(str(c2.get(k, 0)) for k in ("成功", "作成で失った", "短い ICP で失った", "絞り込みで失った", "選択で失った")), "・".join("%s %d" % kv for kv in kd.items()) or "—"))
    md += ["", "#### 段階の内訳（参照 × 範囲、記録から。失敗のあった組だけを詳しく、ほかは成功の数）", "", "| 参照 | 範囲 | 試行 | 成功 | 失敗 |", "|---|---|---|---|---|"]
    keys = []
    for r in st_rows:
        if (r["参照"], r["範囲"]) not in keys:
            keys.append((r["参照"], r["範囲"]))
    for ref, cut in keys:
        x = [r for r in st_rows if r["参照"] == ref and r["範囲"] == cut]; md.append("| %s | %s | %d | %d | %d |" % (ref, cut, len(x), sum(r["記録の結果"] == "成功" for r in x), sum(r["記録の結果"] == "失敗" for r in x)))
    md += ["", "#### 採点のやり直し（R79 §3 と同じ形）", "", "| データ | 試行の種類 | 試行の数 | (1) で再現 | (2) で正しい候補が 1 位 | (3) で正しい候補が 1 位（種 0〜4：中央値と範囲） |", "|---|---|---|---|---|---|"]
    for cls in ("選択で失った", "成功"):
        x = [r for r in tr_rows if r["記録の結果"] == cls]; rp = [r for r in x if r["(1)の再現"]]
        s3 = [sum(int(r["(3)で1位が正しい_種0-4"][s]) for r in rp) for s in range(5)] if rp else [0]
        md.append("| Replica（apartment_2_n1） | %s | %d | %d | %d | %d（%d〜%d） |" % (cls, len(x), len(rp), sum(r["(2)で1位が正しい"] for r in rp), int(np.median(s3)), min(s3), max(s3)))
    md += ["", "#### 入力ごと", "", "| 入力 | 試行の種類 | 試行の数 | (1) で再現 | (2) で正しい候補が 1 位 | (3)（中央値と範囲） | r_out |", "|---|---|---|---|---|---|---|"]
    for cut in CUTS:
        for cls in ("選択で失った", "成功"):
            x = [r for r in tr_rows if r["記録の結果"] == cls and r["入力"].endswith(CJ[cut])]; rp = [r for r in x if r["(1)の再現"]]
            if x:
                s3 = [sum(int(r["(3)で1位が正しい_種0-4"][s]) for r in rp) for s in range(5)] if rp else [0]
                md.append("| %s | %s | %d | %d | %d | %d（%d〜%d） | %s |" % (x[0]["入力"], cls, len(x), len(rp), sum(r["(2)で1位が正しい"] for r in rp), int(np.median(s3)), min(s3), max(s3), x[0]["r_out"]))
    # P4
    sel = [r for r in tr_rows if r["記録の結果"] == "選択で失った" and r["(1)の再現"]]; n4 = 0
    for r in sel:
        cs = [cc for cc in cand_rows if cc["入力"] == r["入力"] and cc["試行"] == r["試行"]]; s_ = next(cc for cc in cs if cc["記録で選ばれた"]); okc = [cc for cc in cs if cc["正しい候補"]]
        if okc:
            b = max(okc, key=lambda cc: cc["得点"]); n4 += int(b["分子_範囲の内側"] > s_["分子_範囲の内側"] and s_["分子_範囲の外"] > b["分子_範囲の外"])
    n_fail = sum(r["記録の結果"] == "失敗" for r in st_rows); n_sel = sum(r["段階の分類"] == "選択で失った" for r in st_rows)
    succ = [r for r in tr_rows if r["記録の結果"] == "成功" and r["(1)の再現"]]
    s3sel = [sum(int(r["(3)で1位が正しい_種0-4"][s]) for r in sel) for s in range(5)] if sel else [0]
    md += ["", "#### P0〜P4 の条件に入る数", "", "| # | 数 |", "|---|---|",
           "| P0 | 失敗 %d 試行のうち、選択で失った（最後の 4 候補に正しい候補がある）%d |" % (n_fail, n_sel),
           "| P1 | 選択で失い再現した %d 試行のうち、点群 (2) で正しい候補が 1 位 %d |" % (len(sel), sum(r["(2)で1位が正しい"] for r in sel)),
           "| P2 | 選択で失い再現した %d 試行のうち、点群 (3) で正しい候補が 1 位 %d（種 0〜4 の中央値、範囲 %d〜%d） |" % (len(sel), int(np.median(s3sel)), min(s3sel), max(s3sel)),
           "| P3 | 同じ 2 入力の成功で再現した %d 試行のうち、点群 (2) でも正しい候補が 1 位 %d |" % (len(succ), sum(r["(2)で1位が正しい"] for r in succ)),
           "| P4 | 選択で失い再現した %d 試行のうち、内側の一致の数は正しい候補が上で外側は選ばれた候補が上 %d |" % (len(sel), n4)]
    chk.update({"n_fail": n_fail, "n_select": n_sel, "P4": [len(sel), n4]})
    open(OUTD + "/tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n"); json.dump(chk, open(OUTD + "/check.json", "w"), indent=1, ensure_ascii=False, default=float)
    print("\n".join(md)); print(json.dumps(chk, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
