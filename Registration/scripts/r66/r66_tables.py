"""R66 の表を作る（sni-slam の環境、ブランチ `exp/r66`）。**回す前に commit する。位置合わせは回さない。**

cover：`~/rizu/r66_data/cover.json` から §3-1 (b) の表（δ 0.3 m を本文、0.1・0.2 m を付録）。角の欄は空ける（§4 S6）
curve：`~/rizu/r66_data/curve_<scan>.json` から、f 0.2・0.4・0.6・0.8・1.0 の C_wall（先頭から・最後から）と、(b) の TSDF の値の照合
出力：`Registration/output/diag/r66/tables_<cover|curve>.md`
cover_tail：同じ表を `cover_tail.json`（後半の 16 本）から → `tables_cover_tail.md`
cover_c2・cover_tail_c2（§7-2）：角のし直しの後の表（角の欄を埋める）
使い方：python r66_tables.py cover ／ cover_tail ／ cover_c2 ／ cover_tail_c2 ／ curve
"""
import json, os, sys

H = os.path.expanduser("~/rizu"); OUT = H + "/r66_data"; DIAG = os.path.expanduser("~/rizu/SNI-SLAM/Registration/output/diag/r66")
FS = ["0p2", "0p4", "0p6", "0p8", "1p0"]; ORI = ["+x", "-x", "+y", "-y"]


def f3(x):
    return "—" if x is None else "%.3f" % x


def mq(d):
    return "—" if not d else "%.2f〔%.2f, %.2f〕" % (d["median"], d["q25"], d["q75"])


def cover(name="cover"):
    rows = json.load(open(OUT + "/%s.json" % name)); md = []
    for d in (0.3, 0.1, 0.2):
        md.append("\n#### δ = %.1f m%s\n" % (d, "（本文）" if d == 0.3 else "（付録）"))
        md.append("| スキャン | f | 参照 | C_wall | +x | −x | +y | −y | 床 | 天井 | 角 | ラベルの一致 | r | 点 | TSDF のフレーム | b gen [m] | b short | b after | l |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            if abs(r["delta"] - d) > 1e-9:
                continue
            o = r["C_wall_ori"]
            corner = ("%d / %d %s" % (r["n_corners_seen"], r["n_corners"], r["corners_seen"])) if name.endswith("_c2") else "（空欄）"
            md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %d | %s | %s | %s | %s | %s |" % (
                r["scan"], r["f"].replace("p", "."), r["ref"], f3(r["C_wall"]), f3(o["+x"]), f3(o["-x"]), f3(o["+y"]), f3(o["-y"]),
                f3(r["C_floor"]), f3(r["C_ceiling"]), corner, f3(r["label_agree"]), f3(r["r"]), r["n_points"], r["tsdf_frames"] if r["tsdf_frames"] is not None else "—",
                mq(r["b"]["gen"]), mq(r["b"]["short"]), mq(r["b"]["after"]), mq(r["l"])))
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables_%s.md" % name, "w").write("\n".join(md) + "\n"); print("\n".join(md[:40]))


def curve():
    cov = {(r["scan"], r["f"], r["ref"]): r for r in json.load(open(OUT + "/cover.json")) if abs(r["delta"] - 0.3) < 1e-9}
    md = ["| スキャン | 参照 | f | C_wall 先頭から（深度） | C_wall（TSDF、(b)） | C_wall 最後から（深度） | 床の外の点（先頭から） | 床の外の点（最後から） | フレーム（先頭から / 最後から） |",
          "|---|---|---|---|---|---|---|---|---|"]
    for scan in ("m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"):
        d = json.load(open("%s/curve_%s.json" % (OUT, scan)))
        for E in ("E2", "E3"):
            hd, tl = d["curves"]["%s|head" % E], d["curves"]["%s|tail" % E]
            for f in FS:
                i = int(round(float(f.replace("p", ".")) * 100)) - 1; h, t = hd[i], tl[i]
                out_h = (h["outside_410"] + h["outside_other"]) if E == "E2" else h["outside"]
                out_t = (t["outside_410"] + t["outside_other"]) if E == "E2" else t["outside"]
                md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %d / %d |" % (scan, E, f.replace("p", "."), f3(h["C_wall"]), f3(cov[(scan, f, E)]["C_wall"]),
                                                                            f3(t["C_wall"]), "{:,}".format(out_h), "{:,}".format(out_t), h["n_frames_used"], t["n_frames_used"]))
    os.makedirs(DIAG, exist_ok=True); open(DIAG + "/tables_curve.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    {"cover": cover, "cover_tail": lambda: cover("cover_tail"), "cover_c2": lambda: cover("cover_c2"), "cover_tail_c2": lambda: cover("cover_tail_c2"), "curve": curve}[sys.argv[1]]()
