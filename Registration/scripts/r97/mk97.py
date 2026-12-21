"""R97 B10：図の文字だけを置き換えたスクリプトを作る（値・描き方は変えない）。
Fig. 5 ＝ R91 版 `r91_r88.py` の fig3（縦軸の文字）、Fig. 6 ＝ R88 の fig4ab（`r91_r88.py` に同じ関数）と R90 の fig5c（`r90_fig5c.py`）の部屋名。
"""
import os

D = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(D, "..")
HEAD = '"""R97 B10：{src} を写し、次の置き換えと出力先（Reports/assets/r97/）だけを変えた。値・試行・色・描き方は元と同じ。\n{rep}\n\n元の説明：\n'


def make(src, dst, reps, extra):
    s = open(os.path.join(S, src), encoding="utf-8").read()
    for a, b in reps + extra:
        assert a in s, (src, a)
        s = s.replace(a, b)
    rep_txt = "\n".join("- `%s` → `%s`" % (a, b) for a, b in reps)
    s = HEAD.format(src=src, rep=rep_txt) + s[3:]
    open(os.path.join(D, dst), "w", encoding="utf-8").write(s)


ROLE_OLD = 'ROLE_CR = {"R2": "target room", "R1": "similar adjacent room", "C": "corridor", "L": "left room", "R3": "other room"}'
ROLE_NEW = 'ROLE_CR = {"R2": "Room 2", "R1": "Room 1", "C": "corridor", "L": "left room", "R3": "Room 3"}'
make("r91/r91_r88.py", "r97_r88.py",
     [('ax.set_ylabel("best displacement error\\nafter generation $b_{gen}$ [m]")', 'ax.set_ylabel("best displacement error\\nbefore short ICP $b_{gen}$ [m]")'),
      (ROLE_OLD, ROLE_NEW),
      ('F4 = [("Target room, 75% depth", "r69", "R2", "q0p75_n0"), ("Target room 75% + similar adjacent room", "r69", "R2", "q0p75_n1p0"),\n'
       '      ("Similar adjacent room alone", "r69", "R1", "q1p0_n0"), ("Similar adjacent room + corridor", "r69", "R1", "SC"),',
       'F4 = [("Target Room 2, 75% depth", "r69", "R2", "q0p75_n0"), ("Target Room 2, 75% + Room 1", "r69", "R2", "q0p75_n1p0"),\n'
       '      ("Target Room 1 alone", "r69", "R1", "q1p0_n0"), ("Target Room 1 + corridor", "r69", "R1", "SC"),'),
      ('F4S = ["Target\\n75%", "Target 75%\\n+ similar\\nadjacent", "Similar\\nadjacent\\nalone", "Similar\\nadjacent\\n+ corridor",',
       'F4S = ["Room 2\\n75%", "Room 2\\n75%\\n+ Room 1", "Room 1\\nalone", "Room 1\\n+ corridor",')],
     [('Reports/assets/r91"', 'Reports/assets/r97"'),
      ('    for f in (fig2, fig3):   # R91：文字が変わる図だけ', '    for f in (fig3, fig4ab):   # R97：Fig. 5 と Fig. 6(a)(b)')])
make("r90/r90_fig5c.py", "r97_fig5c.py",
     [('(("target room 75% + similar adjacent room", "R2", "q0p75_n1p0", "(c1)"), ("similar adjacent room + corridor", "R1", "SC", "(c2)"))',
       '(("target Room 2, 75% depth + Room 1", "R2", "q0p75_n1p0", "(c1)"), ("target Room 1 + corridor", "R1", "SC", "(c2)"))'),
      ('label="IFC walls of the reference room"', 'label="IFC walls of the target room (reference)"')],
     [('"Registration/scripts/r88"))\nimport r88 as R', '"Registration/scripts/r97"))\nimport r97_r88 as R'),
      ('Reports/assets/r90"', 'Reports/assets/r97"')])
print("ok")
