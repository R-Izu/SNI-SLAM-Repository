"""R91 の図のスクリプトを、R88・R90 のスクリプトから文字の置き換えだけで作る（値・描き方は変えない）"""
HEAD = '"""R91：図の中の文字を本文の記号と呼び名に合わせる（W19）。{src} を写し、次の置き換えと出力先（Reports/assets/r91/）だけを変えた。値・試行・色・描き方は元と同じ。\n{rep}\n\n元の説明：\n'


def make(src, dst, reps, extra):
    s = open(src, encoding="utf-8").read()
    for a, b in reps + extra:
        assert a in s, (src, a)
        s = s.replace(a, b)
    rep_txt = "\n".join("- `%s` → `%s`" % (a, b) for a, b in reps)
    s = HEAD.format(src=src, rep=rep_txt) + s[3:]
    open(dst, "w", encoding="utf-8").write(s)


make("r88.py", "r91_r88.py",
     [('("prop", "Proposed")', '("prop", "Evaluated pipeline")'),
      ('"Example 1: proposed succeeded, STSL failed"', '"Example 1: evaluated pipeline succeeded, STSL failed"'),
      ('"Example 2: proposed failed, STSL succeeded"', '"Example 2: evaluated pipeline failed, STSL succeeded"'),
      ('(δ = 0.30 m)"', '($\\tau$ = 0.30 m)"')],
     [('Reports/assets/r88"', 'Reports/assets/r91"'),
      ('    for f in (fig2, fig3, fig4ab, fig4c, fig5, plan_A, plan_C):', '    for f in (fig2, fig3):   # R91：文字が変わる図だけ'),
      ('VALS["fig2"]["panels"] = out', 'VALS["fig2"]["panels"] = out')])
make("r90.py", "r91_r90.py",
     [('label="Room 2 crop, q = 0.50 (50% depth)"', 'label=r"Room 2 crop, $\\rho$ = 0.50 (50% depth)"'),
      ('label="Room 2 crop, q = 0.75 (75% depth)"', 'label=r"Room 2 crop, $\\rho$ = 0.75 (75% depth)"')],
     [('Reports/assets/r90"', 'Reports/assets/r91"')])
print("ok")
