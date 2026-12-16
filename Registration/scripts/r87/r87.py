"""R87：段階を 3 つ（作成〔短い ICP を含む〕・絞り込み・選択）にして、原稿で使う段階の表を記録の g, s, a, f から数え直す
（sni-slam の環境、ブランチ `exp/r87`、`exp/r86` から）。**回す前に commit する。位置合わせは回さない。基準・規則・コードは変えない。**

新しい数え方（指示書 §1）：成功 f = 1、作成で失う f = 0 かつ s = 0、絞り込みで失う f = 0 かつ s = 1 かつ a = 0、選択で失う f = 0 かつ s = 1 かつ a = 1。
f = 0・s = 0・a = 1 は「作成で失う」に入れ、件数を別に数える（列「うち s0a1」）。g は使わない。
旧の数え方（R54 指示書 §3-2）：成功 f = 1、それ以外は g・s・a のうち最初に 0 の段（作成・短い ICP・絞り込み）、どれも 1 なら選択。
旧は記録の g, s, a, f から計算し直し、記録に残る分類（R54 の main/sens の class、R66・R68・R69・R72b・R76 の class）と照合する。

記録（g, s, a, f）：
- R54：`~/rizu/r54_data/trials.json`（method full・score_only・icp_only・geo × synth・real、main と sens の g・s・a・f）。主の線 e_R < 45°・e_Ω < 1.0 m、感度の線 10°・0.3 m
- M3 先頭の窓：R54 の full・real（f 0.2〜1.0）。M3 最後の窓：`~/rizu/r66_data/trials_tail.json` の gsaf
- CRASLAB：`~/rizu/r68_data/trials.json`・`r69_data/trials.json`・`r72_data/trials.json`（R72b）の gsaf。R76：`~/rizu/r76_data/trials.json`（条件 A・B）
- R71 の種類：`~/rizu/r71_data/errors.json`。R79 の対象：`~/rizu/r79_data/rows.json`
- 行の並び：R72b §5・R76 §3・§5-1 は、Vault の各報告の表の行（入力の名前）を読み、その順に数える
出力：Vault `Reports/assets/r87/tables.md`・`changed.csv`・`r79_vs_select.csv`・`check.json`
使い方：python r87.py
"""
import csv, json, os, re
from collections import Counter, defaultdict

H = os.path.expanduser("~/rizu"); V = "/mnt/d/rizu/Obsidian-vault/MasterThesis_of_BIM_Vault/00_Coordination/Reports"; OUTD = V + "/assets/r87"
OVER68 = {("R2", "q0p75_none"), ("R2", "q0p75_sim"), ("R2", "q1p0_none"), ("R2", "q1p0_sim")}
FJ = {"0p2": "0.2", "0p4": "0.4", "0p6": "0.6", "0p8": "0.8", "1p0": "1.0"}
CLS_OLD = {"success": "成功", "make": "作成", "short": "短い ICP", "narrow": "絞り込み", "select": "選択"}
CLS_NEW = {"success": "成功", "make": "作成", "narrow": "絞り込み", "select": "選択"}
MJ = {"full": "完全", "score_only": "採点だけクラスなし", "icp_only": "ICP だけクラスなし", "geo": "参照のクラスを幾何から"}
SCANS = ["m3_cor_a", "m3_cor_b", "m3_cor_c", "m3_cor_d"]


def old(t):
    g, s, a, f = t
    return "success" if f else "make" if not g else "short" if not s else "narrow" if not a else "select"


def new(t):
    g, s, a, f = t
    return "success" if f else "make" if not s else "narrow" if not a else "select"


def s0a1(t):
    return (not t[3]) and (not t[1]) and bool(t[2])


def cnt(ts, fn, order):
    c = Counter(fn(t) for t in ts); return " / ".join(str(c.get(k, 0)) for k in order)


O5 = ["success", "make", "short", "narrow", "select"]; N4 = ["success", "make", "narrow", "select"]


def cells(ts):
    """旧（成功/作成/短い ICP/絞り込み/選択）・新（成功/作成/絞り込み/選択）・うち s0a1"""
    return [cnt(ts, old, O5), cnt(ts, new, N4), str(sum(s0a1(t) for t in ts))]


def table(md, title, src, head, rows, note=None):
    md += ["", "#### " + title, "", "出典：" + src, ""] + ([note, ""] if note else [])
    md += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def md_rows(path, start_pat, ncols_key):
    """報告の md から、見出し start_pat の後の最初の表の行（列のリスト）を返す"""
    L = open(path, encoding="utf-8").read().split("\n"); i = next(j for j, l in enumerate(L) if re.search(start_pat, l))
    while not L[i].startswith("|"):
        i += 1
    out = []
    i += 2
    while i < len(L) and L[i].startswith("|"):
        out.append([c.strip() for c in L[i].strip().strip("|").split("|")]); i += 1
    return out


def main():
    os.makedirs(OUTD, exist_ok=True); chk = {}; md = []
    tup = lambda d: (bool(d["g"]), bool(d["s"]), bool(d["a"]), bool(d["f"]))
    # ---- 記録 ----
    R54 = json.load(open(H + "/r54_data/trials.json"))["rows"]
    chk["r54_old_vs_stored_class_mismatch"] = sum(old(tup(r[l])) != r[l]["class"] for r in R54 for l in ("main", "sens"))
    head = {(r["f"], r["target"], r["k"]): tup(r["main"]) for r in R54 if r["method"] == "full" and r["data"] == "real"}
    tail_rows = json.load(open(H + "/r66_data/trials_tail.json"))["rows"]
    tail = {(r["f"], r["target"], r["k"]): tuple(bool(x) for x in r["gsaf"]) for r in tail_rows}
    chk["r66_old_vs_stored_mismatch"] = sum(old(tail[(r["f"], r["target"], r["k"])]) != r["class"] for r in tail_rows)
    CR = {}
    for base in ("r68", "r69", "r72"):
        rows = json.load(open("%s/%s_data/trials.json" % (H, base)))["rows"]
        CR[base] = {(r["ref"], r["input"], r["k"]): tuple(bool(x) for x in r["gsaf"]) for r in rows}
        chk["%s_old_vs_stored_mismatch" % base] = sum(old(CR[base][(r["ref"], r["input"], r["k"])]) != r["class"] for r in rows)
    crt = lambda base, S, n: [CR[base][(S, n, k)] for k in range(10)]
    R76 = json.load(open(H + "/r76_data/trials.json"))["rows"]
    chk["r76_old_vs_stored_mismatch"] = sum(old(tuple(bool(x) for x in r["gsaf"])) != r["class"] for r in R76)
    r76 = defaultdict(list)
    for r in sorted(R76, key=lambda r: r["k"]):
        r76[(r["id"], r["cond"])].append(tuple(bool(x) for x in r["gsaf"]))

    # ---- R54 §3-1・3-2 ----
    for line, lj in (("main", "主の線（e_R < 45°・e_Ω < 1.0 m）"), ("sens", "感度の線（e_R < 10°・e_Ω < 0.3 m）")):
        sel = lambda m, d, f=None, ref=None: [tup(r[line]) for r in R54 if r["method"] == m and r["data"] == d and (f is None or r["f"] == f) and (ref is None or r["ref"] == ref)]
        rows = []
        for m in ("full", "score_only", "icp_only", "geo"):
            for f in (["0p2", "0p4", "0p6", "0p8", "1p0"] if m == "full" else ["1p0"]):
                for ref in ("E2", "E3"):
                    ts = sel(m, "real", f, ref); rows.append([MJ[m], "実", FJ[f], ref, len(ts)] + cells(ts))
            ts = sel(m, "synth"); rows.append([MJ[m], "合成", "—", "—", len(ts)] + cells(ts))
        table(md, "R54 §3-%s %s" % ("1" if line == "main" else "2", lj), "R54 `2026-11-05_r54_stage_accounting.md` §3-%s の表（方式 × データ × f × 参照）" % ("1" if line == "main" else "2"),
              ["方式", "データ", "f", "参照", "n", "旧 成功/作成/短い ICP/絞り込み/選択", "新 成功/作成/絞り込み/選択", "新の作成のうち s=0・a=1"], rows)
        rows = [[FJ[f], len(sel("full", "real", f))] + cells(sel("full", "real", f)) for f in ["0p2", "0p4", "0p6", "0p8", "1p0"]]
        table(md, "R54 §3-%s 参照を合わせた行（完全の実データ）、%s" % ("1" if line == "main" else "2", lj.split("（")[0]), "R54 §3-1 の「参照を合わせた行」（§3-2 には無い。同じ形で数えた）" if line == "sens" else "R54 §3-1 の「参照を合わせた行」",
              ["f", "n"] + ["旧 成功/作成/短い ICP/絞り込み/選択", "新 成功/作成/絞り込み/選択", "新の作成のうち s=0・a=1"], rows)
        rows = [[MJ[m], len(sel(m, "real", "1p0"))] + cells(sel(m, "real", "1p0")) for m in ("score_only", "icp_only", "geo")]
        table(md, "R54 §3-%s R50 の方式の実データ（参照を合わせた 80）、%s" % ("1" if line == "main" else "2", lj.split("（")[0]), "R54 §3-1 の「R50 の方式の実データ」" + ("（§3-2 には無い。同じ形で数えた）" if line == "sens" else ""),
              ["方式", "n"] + ["旧 成功/作成/短い ICP/絞り込み/選択", "新 成功/作成/絞り込み/選択", "新の作成のうち s=0・a=1"], rows)

    # ---- R55 §10 ----
    def pair_tab(pred):
        rows = []; tot = Counter(); tsc = defaultdict(Counter)
        for f in ("0p2", "0p4", "0p6"):
            row = [FJ[f]]; allc = Counter()
            for sc in SCANS:
                c = Counter()
                for k in range(10):
                    e2, e3 = pred(head[(f, sc + "__E2", k)]), pred(head[(f, sc + "__E3", k)])
                    c["b" if e2 and e3 else "2" if e2 else "3" if e3 else "n"] += 1
                allc.update(c); tsc[sc].update(c); row.append(c)
            tot.update(allc); rows.append([row[0], allc] + row[1:])
        rows.append(["0.2〜0.6 計", tot] + [tsc[sc] for sc in SCANS])
        return [[r[0]] + ["%d/%d/%d/%d" % (c["b"], c["2"], c["3"], c["n"]) for c in r[1:]] for r in rows]
    table(md, "R55 §10（新）：作成で失う（f = 0 かつ s = 0）の E2・E3 の対", "R55 `2026-11-06_r55_fair_comparison.md` §10 の表（主の線、完全の実データ。各セル 両方 / E2 だけ / E3 だけ / どちらも無い）",
          ["f", "全 4 スキャン"] + SCANS, pair_tab(lambda t: new(t) == "make"))
    table(md, "R55 §10（旧の定義で計算し直した値、照合用）：R54 の分類が作成で s = 0", "R55 §10 の定義", ["f", "全 4 スキャン"] + SCANS, pair_tab(lambda t: old(t) == "make" and not t[1]))

    # ---- R66 §4-4 ----
    rows = []
    for f in ["0p2", "0p4", "0p6", "0p8", "1p0"]:
        h = [head[(f, "%s__%s" % (sc, e), k)] for sc in SCANS for e in ("E2", "E3") for k in range(10)]
        t = [tail[(f, "%s__%s" % (sc, e), k)] for sc in SCANS for e in ("E2", "E3") for k in range(10)] if f != "1p0" else None
        rows.append([FJ[f]] + cells(h) + (cells(t) if t else ["（全長は前半と同じ）"] * 3))
    table(md, "R66 §4-4 表 1（各 80 試行）", "R66 `2026-12-02_r66_coverage_and_window.md` §4-4",
          ["f", "前半 旧 成功/作成/短い ICP/絞り込み/選択", "前半 新 成功/作成/絞り込み/選択", "前半 s=0・a=1", "後半 旧", "後半 新", "後半 s=0・a=1"], rows)

    # ---- R68 §5-1 ----
    LAB = {"足さない": "none", "似": "sim", "異": "dif"}
    def code68(lbl):
        if lbl == "S＋C":
            return "SC"
        if lbl == "全":
            return "all"
        q, w = lbl.split("・"); return "q%s_%s" % (q[1:].replace(".", "p"), LAB[w])
    rows = []
    for c in md_rows(V + "/2026-12-02_r68_craslab_partial.md", r"^### 5-1\.", 0):
        ts = crt("r68", c[0], code68(c[1])); rows.append([c[0], c[1], c[2]] + cells(ts)[:2] + [cells(ts)[2]])
    table(md, "R68 §5-1 段階の分類", "R68 `2026-12-02_r68_craslab_partial.md` §5-1（「報告の値」は報告の旧の分類 成功/作成/短い ICP/絞り込み/選択）",
          ["参照", "入力", "報告の値（旧）", "旧（記録から）", "新 成功/作成/絞り込み/選択", "s=0・a=1"], rows)

    # ---- R69 ----
    P69 = V + "/2026-12-03_r69_craslab_similar_room.md"
    qc = lambda x: x.replace(".", "p") if x not in ("0", "1.0") else {"0": "0", "1.0": "1p0"}[x]
    rows = []
    for c in md_rows(P69, r"^## 2\. §4 の 1", 0):
        n = "q%s_n%s" % (qc(c[1]), qc(c[2])); ts = crt("r69", c[0], n); rows.append([c[0], c[1], c[2], c[4]] + cells(ts))
    table(md, "R69 §2（q × q_N）", "R69 `2026-12-03_r69_craslab_similar_room.md` §2 の表の分類の列", ["参照", "q", "q_N", "報告の値（旧）", "旧（記録から）", "新 成功/作成/絞り込み/選択", "s=0・a=1"], rows)
    rows = []
    for c in md_rows(P69, r"^## 3\. §4 の 2", 0):
        ts = crt("r69", c[0], c[1]); rows.append([c[0], c[1], c[3]] + cells(ts))
    table(md, "R69 §3（R1 の残り）", "R69 §3 の表の分類の列", ["参照", "入力", "報告の値（旧）", "旧（記録から）", "新 成功/作成/絞り込み/選択", "s=0・a=1"], rows)
    rows = []
    for c in md_rows(P69, r"^### 4-2\.", 0):
        n = code68(c[0]); a2, ad = crt("r68", "R2", n), crt("r69", "R2d", n)
        rows.append([c[0], c[2], cells(a2)[0], cells(a2)[1], c[3], cells(ad)[0], cells(ad)[1]])
    table(md, "R69 §4-2（R68 の参照との並び）", "R69 §4-2（R2 は R68 の記録、R2d は R69 の記録）",
          ["入力", "R2 報告の値（旧）", "R2 旧（記録から）", "R2 新", "R2d 報告の値（旧）", "R2d 旧（記録から）", "R2d 新"], rows)
    rows = []
    for c in md_rows(P69, r"^### 4-3\.", 0):
        ts = crt("r69", c[0], c[1]); rows.append([c[0], c[1], c[3]] + cells(ts))
    table(md, "R69 §4-3（R2d の全欄）", "R69 §4-3 の表の分類の列", ["参照", "入力", "報告の値（旧）", "旧（記録から）", "新 成功/作成/絞り込み/選択", "s=0・a=1"], rows)

    # ---- R71 §2（R85 の母集団） ----
    E = json.load(open(H + "/r71_data/errors.json"))["rows"]
    KJ = [("tilt", "傾き"), ("trans", "平行移動"), ("180_here", "180°・その場"), ("180_shift", "180°・ずれあり"), ("90", "90°"), ("other", "その他")]
    chk["r71_kinds"] = dict(Counter(e["kind"] for e in E))
    def gs(e):
        if e["data"] == "M3":
            return head[(e["f"], e["target"], e["k"])] if e["window"] == "head" else tail[(e["f"], e["target"], e["k"])]
        return CR[e["src"]][(e["ref"], e["input"], e["k"])]
    for e in E:
        e["t"] = gs(e)
    chk["r71_class_vs_old_mismatch"] = sum(old(e["t"]) != e["class"] for e in E)
    GR = [("M3（全体）", lambda e: e["data"] == "M3"), ("M3・先頭の窓", lambda e: e["data"] == "M3" and e["window"] == "head"), ("M3・最後の窓", lambda e: e["data"] == "M3" and e["window"] == "tail"),
          ("CRASLAB（全体）", lambda e: e["data"] == "CRASLAB")] + [("CRASLAB・参照 %s" % S, (lambda S: lambda e: e["data"] == "CRASLAB" and e["ref"] == S)(S)) for S in ("R2", "R1", "R2d")] + \
         [("CRASLAB・%s" % lab, (lambda g: lambda e: e["data"] == "CRASLAB" and e["group"] in g)(g)) for lab, g in
          (("隣を足さない（q_N 0・none）", ("n0",)), ("隣を一部足す（q_N 0.25〜0.75）", ("npart",)), ("隣を全部足す（q_N 1.0・sim）", ("n1",)), ("異", ("dif",)), ("S＋C・全", ("SC_all",)))]
    chk["r71_groups"] = dict(Counter(e["group"] for e in E if e["data"] == "CRASLAB"))
    for name, fn in GR:
        x = [e for e in E if fn(e)]; rows = []
        for kd, kj in KJ + [(None, "計")]:
            y = [e for e in x if kd is None or e["kind"] == kd]; c = Counter(new(e["t"]) for e in y)
            rows.append([kj, c["make"], c["narrow"], c["select"], len(y), sum(s0a1(e["t"]) for e in y)])
        table(md, "R71 §2 %s（新）" % name, "R71 `2026-12-03_r71_error_type.md` §2 の「%s」の表（失敗の試行の数。旧の列「短い ICP」は無くなる）" % name, ["種類", "作成", "絞り込み", "選択", "計", "作成のうち s=0・a=1"], rows)

    # ---- R72b §5 ----
    rows = []
    for c in md_rows(V + "/2026-12-03_r72b_far_wall.md", r"^## 5\. §6 の 4", 0):
        ts = crt("r72", c[1], c[4]); rows.append([c[0], c[1], c[2], c[3], c[4], c[6]] + cells(ts))
    table(md, "R72b §5（組 × 入力）", "R72b `2026-12-03_r72b_far_wall.md` §5 の表の分類の列", ["組", "S", "N", "入力", "入力の名前", "報告の値（旧）", "旧（記録から）", "新 成功/作成/絞り込み/選択", "s=0・a=1"], rows)

    # ---- R76 §3（＝ R77 表 3）・§5-1 ----
    P76 = V + "/2026-12-05_r76_fixed_scale_and_outside_fraction.md"; rows = []
    for c in md_rows(P76, r"^## 3\. §5 の 2", 0):
        ts = r76[(int(c[0]), c[2])]; rows.append([c[0], c[1], c[2], c[4]] + cells(ts))
    table(md, "R76 §3（入力 × 条件）＝ R77 §5 表 3 の分類の列", "R76 `2026-12-05_r76_fixed_scale_and_outside_fraction.md` §3、R77 `2026-12-05_r77_paper_figures.md` §5 表 3（同じ R76 の trials.json）",
          ["#", "入力", "条件", "報告の値（旧）", "旧（記録から）", "新 成功/作成/絞り込み/選択", "s=0・a=1"], rows)
    def look76(data, inp):
        if data in ("M3 R52", "M3 R66"):
            f, t = inp.split("・"); return [(head if data == "M3 R52" else tail)[(f, t, k)] for k in range(10)]
        S, n = inp.split("・"); return crt({"CRASLAB R68": "r68", "CRASLAB R69": "r69", "CRASLAB R72b": "r72"}[data], S, n)
    rows = []; mism = 0
    for c in md_rows(P76, r"^### 5-1\.", 0):
        ts = look76(c[0], c[1]); co, cn = Counter(old(t) for t in ts), Counter(new(t) for t in ts)
        rep = "%s / %s / %s / %s" % (c[8], c[9], c[10], c[11]); mine = "%d / %d / %d / %d" % (co["success"], co["make"], co["select"], co["narrow"])
        mism += rep != mine
        rows.append([c[0], c[1], c[7], rep, "%d / %d / %d / %d" % (cn["success"], cn["make"], cn["select"], cn["narrow"]), sum(s0a1(t) for t in ts)])
    chk["r76_5_1_report_vs_old_mismatch_rows"] = mism
    table(md, "R76 §5-1（入力ごと）", "R76 §5-1 の表の「成功・作成で失った・選択で失った・絞り込みで失った」の列（この順）",
          ["データ", "入力", "試行", "報告の値（旧）", "新", "新の作成のうち s=0・a=1"], rows)

    # ---- R77 図 2(c) ----
    rows = []
    for p, S, n in (("(c1)", "R2", "q0p75_n1p0"), ("(c2)", "R1", "SC")):
        t = CR["r69"][(S, n, 0)]; rows.append([p, "%s・%s" % (S, n), 0, "".join("T" if x else "F" for x in t), CLS_OLD[old(t)], CLS_NEW[new(t)]])
    table(md, "R77 §3 図 2(c) の試行の分類", "R77 §3 の (c) の表の class の列（R69 の記録）", ["panel", "入力", "k", "g s a f", "旧", "新"], rows)

    # ---- R85 の母集団：新旧の対応・成功で s = 0 ----
    pop = []
    for (f, t, k), v in head.items():
        pop.append({"data": "M3", "src": "head", "key": "%s|%s" % (f, t), "k": k, "t": v, "ref": None})
    for (f, t, k), v in tail.items():
        pop.append({"data": "M3", "src": "tail", "key": "%s|%s" % (f, t), "k": k, "t": v, "ref": None})
    for base in ("r69", "r68"):
        for (S, n, k), v in CR[base].items():
            if base == "r68" and (S, n) in OVER68:
                continue
            pop.append({"data": "CRASLAB", "src": base, "key": "%s|%s" % (S, n), "k": k, "t": v, "ref": S})
    chk["pop_n"] = dict(Counter(p["data"] for p in pop)); chk["pop_fail"] = dict(Counter(p["data"] for p in pop if not p["t"][3]))
    G85 = [("M3 全体", lambda p: p["data"] == "M3"), ("M3 先頭の窓", lambda p: p["data"] == "M3" and p["src"] == "head"), ("M3 最後の窓", lambda p: p["data"] == "M3" and p["src"] == "tail"),
           ("CRASLAB 全体", lambda p: p["data"] == "CRASLAB")] + [("CRASLAB 参照 %s" % S, (lambda S: lambda p: p["data"] == "CRASLAB" and p["ref"] == S)(S)) for S in ("R1", "R2", "R2d")]
    rows = []
    for name, fn in G85:
        x = [p for p in pop if fn(p) and not p["t"][3]]; c = Counter((old(p["t"]), new(p["t"])) for p in x)
        for o in ("make", "short", "narrow", "select"):
            rows.append([name, CLS_OLD[o]] + [c.get((o, nn), 0) for nn in ("make", "narrow", "select")] + [sum(c.get((o, nn), 0) for nn in ("make", "narrow", "select"))])
    table(md, "R85 §3 (c) の代わり：旧の段階（R71 §2）× 新の段階（失敗の試行の数）", "R85 `2026-12-13_r85_stage_presence_recount.md` §3 (c)（R71 の母集団。(a)・(b) は g・s・a の並びと a の数なので新旧で変わらない）",
          ["母集団", "旧の段階", "新 作成", "新 絞り込み", "新 選択", "計"], rows)
    rows = []
    for name, fn in G85:
        x = [p for p in pop if fn(p) and p["t"][3]]; rows.append([name, len(x), sum(not p["t"][1] for p in x), sum(not p["t"][0] for p in x)])
    table(md, "成功した試行のうち s = 0（やること 4、R85 (d) の g = 0 の代わり）", "R85 §3 (d) の母集団と行", ["母集団", "成功", "s = 0", "（参考）g = 0（R85 (d)）"], rows)
    rows = []
    for name, fn in G85:
        x = [p for p in pop if fn(p)]; rows.append([name, len(x)] + cells([p["t"] for p in x])[1:])
    table(md, "R85 の母集団の新の段階（全試行）", "R71・R85 の母集団", ["母集団", "試行", "新 成功/作成/絞り込み/選択", "新の作成のうち s=0・a=1"], rows)

    # ---- やること 2：段階が変わった試行 ----
    ch = []
    for r in R54:
        for l in ("main", "sens"):
            t = tup(r[l])
            if old(t) != new(t):
                ch.append(["R54", "主" if l == "main" else "感度", MJ[r["method"]], r["data"], r["f"], r["target"], r["k"], "".join("T" if x else "F" for x in t), CLS_OLD[old(t)], CLS_NEW[new(t)]])
    for (f, t, k), v in tail.items():
        if old(v) != new(v):
            ch.append(["R66 最後の窓", "主", "完全", "real", f, t, k, "".join("T" if x else "F" for x in v), CLS_OLD[old(v)], CLS_NEW[new(v)]])
    for base, lab in (("r68", "R68"), ("r69", "R69"), ("r72", "R72b")):
        for (S, n, k), v in sorted(CR[base].items()):
            if old(v) != new(v):
                ch.append([lab, "主", "完全", "CRASLAB", S, n, k, "".join("T" if x else "F" for x in v), CLS_OLD[old(v)], CLS_NEW[new(v)]])
    for (i, cnd), ts in sorted(r76.items()):
        if cnd == "A":
            for k, v in enumerate(ts):
                if old(v) != new(v):
                    ch.append(["R76 条件 A", "主", "完全", "#%d" % i, "", "", k, "".join("T" if x else "F" for x in v), CLS_OLD[old(v)], CLS_NEW[new(v)]])
    with open(OUTD + "/changed.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["記録", "線", "方式", "データまたは参照", "f または入力", "target", "k", "g s a f", "旧", "新"]); w.writerows(ch)
    c = Counter((r[0], r[1], r[2], r[3] if r[0] == "R54" else "", r[8], r[9]) for r in ch)
    rows = [[a, b, m, d, o, n, v] for (a, b, m, d, o, n), v in sorted(c.items())]
    table(md, "やること 2：段階が変わった試行の数（旧 → 新）", "各記録の全試行（R54 は 4 方式 × 合成・実データ × 主・感度、R66 最後の窓 320、R68 150、R69 540、R72b 200、R76 条件 A 120。R76 条件 B は R68・R69・R72b・R66 の記録と同じ試行）",
          ["記録", "線", "方式", "データ", "旧", "新", "試行"], rows)
    lst = [r for r in ch if r[1] == "主"]
    table(md, "やること 2：段階が変わった試行の一覧（主の線）", "`changed.csv`（感度の線を含む全件）", ["記録", "方式", "データまたは参照", "f または入力", "target", "k", "g s a f", "旧", "新"],
          [[r[0], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]] for r in lst])
    # R71 の母集団での変化
    rows = []
    for name, fn in G85:
        x = [p for p in pop if fn(p)]; c = Counter((old(p["t"]), new(p["t"])) for p in x if old(p["t"]) != new(p["t"]))
        rows.append([name, len(x), sum(c.values()), "、".join("%s → %s %d" % (CLS_OLD[o], CLS_NEW[n], v) for (o, n), v in sorted(c.items())) or "—"])
    table(md, "やること 2：R71・R85 の母集団で段階が変わった試行の数", "R71・R85 の母集団（M3 720・CRASLAB 650）", ["母集団", "試行", "変わった", "内訳"], rows)

    # ---- やること 3：R79 の 85 試行と新の選択 ----
    r79 = json.load(open(H + "/r79_data/rows.json"))["rows"]
    def k79(t):
        if t["data"] == "M3":
            f, tg = t["input"].split("|"); return ("M3", "head" if t["source"] == "M3 R52" else "tail", "%s|%s" % (f, tg), t["k"])
        S, n = t["input"].split("|"); return ("CRASLAB", {"CRASLAB R68": "r68", "CRASLAB R69": "r69", "CRASLAB R72b": "r72"}[t["source"]], "%s|%s" % (S, n), t["k"])
    sel79 = {k79(t) for t in r79 if t["record_class"] == "select"}
    pop72 = pop + [{"data": "CRASLAB", "src": "r72", "key": "%s|%s" % (S, n), "k": k, "t": v, "ref": S} for (S, n, k), v in CR["r72"].items()]
    newsel = [p for p in pop72 if new(p["t"]) == "select"]
    inn = [p for p in newsel if (p["data"], p["src"], p["key"], p["k"]) in sel79]; out = [p for p in newsel if (p["data"], p["src"], p["key"], p["k"]) not in sel79]
    miss79 = [k for k in sel79 if k not in {(p["data"], p["src"], p["key"], p["k"]) for p in newsel}]
    SRCJ = {"head": "M3 R52（先頭の窓）", "tail": "M3 R66（最後の窓）", "r68": "CRASLAB R68", "r69": "CRASLAB R69", "r72": "CRASLAB R72b"}
    rows = []
    for s in ("head", "tail", "r68", "r69", "r72"):
        x = [p for p in newsel if p["src"] == s]; rows.append([SRCJ[s], len(x), sum((p["data"], p["src"], p["key"], p["k"]) in sel79 for p in x),
                                                             sum((p["data"], p["src"], p["key"], p["k"]) not in sel79 for p in x), sum(k[1] == s for k in sel79)])
    rows.append(["計", len(newsel), len(inn), len(out), len(sel79)])
    table(md, "やること 3：新の「選択で失う」と R79 の 85 試行", "R71・R85 の母集団（1,370）に R72b の 200 を足した 1,570 試行。R79 `~/rizu/r79_data/rows.json` の record_class = select の 85",
          ["出典", "新の選択", "R79 の対象に入っている", "入っていない", "R79 の選択の試行"], rows)
    table(md, "やること 3：新の選択のうち R79 の対象に入っていない試行", "同上", ["出典", "入力", "k", "g s a f", "旧"],
          [[SRCJ[p["src"]], p["key"], p["k"], "".join("T" if x else "F" for x in p["t"]), CLS_OLD[old(p["t"])]] for p in out])
    chk["r79_select_not_new_select"] = [list(k) for k in miss79]
    with open(OUTD + "/r79_vs_select.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["出典", "入力", "k", "g s a f", "旧", "新", "R79 の選択の対象"])
        for p in newsel:
            w.writerow([SRCJ[p["src"]], p["key"], p["k"], "".join("T" if x else "F" for x in p["t"]), CLS_OLD[old(p["t"])], CLS_NEW[new(p["t"])], int((p["data"], p["src"], p["key"], p["k"]) in sel79)])
    json.dump(chk, open(OUTD + "/check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    open(OUTD + "/tables.md", "w", encoding="utf-8").write("\n".join(md).lstrip("\n") + "\n"); print(json.dumps(chk, ensure_ascii=False)); print(len(ch))


if __name__ == "__main__":
    main()
