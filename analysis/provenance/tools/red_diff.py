"""For every red sentence of the revised paper that closely resembles a round-3 sentence, print the exact words that
differ (so near-identical red sentences can be checked by eye).
    python red_diff.py <old.docx> <new_red.docx> <out.md>"""
import difflib, re, sys
import docx
sys.path.insert(0, __import__("os").path.dirname(__file__))
from check_red import norm, runs_of, sentences, SPLIT        # same rules as the checker

old = docx.Document(sys.argv[1]); new = docx.Document(sys.argv[2])
OS = []
for p in old.paragraphs:
    OS += [s.strip() for s in SPLIT.split(p.text) if s.strip()]
ON = [norm(s) for s in OS]
rows = []
for i, p in enumerate(new.paragraphs):
    for s, nred, nblack, *_ in sentences(runs_of(p._p)):
        if not nred or len(s) < 25: continue
        ns = norm(s); best = max(range(len(ON)), key=lambda k: difflib.SequenceMatcher(None, ns, ON[k], autojunk=False).quick_ratio())
        r = difflib.SequenceMatcher(None, ns, ON[best], autojunk=False).ratio()
        if r < 0.80: continue
        a, b = ON[best].split(), ns.split(); ch = []
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op != "equal": ch.append(f"[{' '.join(a[i1:i2]) or '∅'} → {' '.join(b[j1:j2]) or '∅'}]")
        rows.append((r, i, s, ch))
rows.sort(key=lambda x: -x[0])
with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write(f"# Red sentences that resemble a round-3 sentence ({len(rows)})\n\nEach entry: similarity, paragraph, the changes (old → new).\n\n")
    for r, i, s, ch in rows: f.write(f"* {r:.2f} | para {i} | {'; '.join(ch)}\n  > {s[:300]}\n")
print(len(rows), "near-identical red sentences; written to", sys.argv[3])
for r, i, s, ch in rows[:60]: print(f"{r:.2f} p{i}: {'; '.join(ch)[:200]}")
