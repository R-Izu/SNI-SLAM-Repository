"""R95 のスクリプトを R91 の r91_r90.py から作る（Fig. 2 の配置だけを変える）"""
s = open("r91_r90.py", encoding="utf-8").read()
HEAD = ('"""R95：Fig. 2（R91 の fig2_plans）の (b) CRASLAB を大きくする。R91 の r91_r90.py を写し、図の配置（軸の位置と大きさ、凡例の位置）と出力先だけを変えた。\n'
        '点・線・色・文字の内容は R91 と同じ。配置は mm で決める：(a1)(a2) は幅 105 mm、(b) は (a1) の上端から (a2) の下端までの高さいっぱい（縦横比は保つ）。凡例は下に Building A・CRASLAB の 2 段（各 3 列）。\n'
        '全幅 190 mm（300 dpi で 2244 px）を保つため、保存で余白を切らない。\n出力：Vault `Reports/assets/r95/fig2_plans.png`・`.pdf`\n使い方：python r95.py fig2\n\n元の説明：\n')
s = HEAD + s[3:]
reps = [
    ('Reports/assets/r91"', 'Reports/assets/r95"'),
    ('    fig = plt.figure(figsize=(190 * MM, 128 * MM)); gs = fig.add_gridspec(2, 2, width_ratios=[2.55, 1.0], wspace=0.12, hspace=0.32)',
     '    # R95：配置を mm で決める（図の上端からの距離）。Building A の軸は x 50 m × y 15.5 m、CRASLAB は x 20.5 m × y 27 m（どちらも縦横比 1）\n'
     '    FW = 190.0; wA = 105.0; hAm = wA * 15.5 / 50.0; L = 11.0; T1 = 5.0; T2 = T1 + hAm + 14.0; LEG1 = T2 + hAm + 11.0; LEG2 = LEG1 + 27.0; FH = LEG2 + 23.0\n'
     '    hB = T2 + hAm - T1; wB = hB * 20.5 / 27.0; LB = FW - 2.0 - wB\n'
     '    box = lambda left, top, w, h: [left / FW, 1 - (top + h) / FH, w / FW, h / FH]\n'
     '    LAYOUT = {"a1": box(L, T1, wA, hAm), "a2": box(L, T2, wA, hAm), "b": box(LB, T1, wB, hB)}\n'
     '    fig = plt.figure(figsize=(FW * MM, FH * MM))'),
    ('        ax = fig.add_subplot(gs[row, 0])', '        ax = fig.add_axes(LAYOUT["a%d" % (row + 1)])'),
    ('    ax = fig.add_subplot(gs[:, 1])', '    ax = fig.add_axes(LAYOUT["b"])'),
    ('bbox_to_anchor=(0.02, 0.07), ncol=2', 'bbox_to_anchor=(0.0, 1 - LEG1 / FH), ncol=3'),
    ('bbox_to_anchor=(0.56, 0.07), ncol=2', 'bbox_to_anchor=(0.0, 1 - LEG2 / FH), ncol=3'),
    ('fig.savefig(OUTD + "/fig2_plans.pdf", bbox_inches="tight"); fig.savefig(OUTD + "/fig2_plans.png", dpi=300, bbox_inches="tight")',
     'fig.savefig(OUTD + "/fig2_plans.pdf"); fig.savefig(OUTD + "/fig2_plans.png", dpi=300)'),
]
for a, b in reps:
    assert a in s, a
    s = s.replace(a, b)
open("r95.py", "w", encoding="utf-8").write(s)
print("ok")
