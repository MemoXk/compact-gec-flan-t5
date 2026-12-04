"""Independent check of the red font: compare the revised paper with the round-3 submission, sentence by sentence.

    python check_red.py <old.docx> <new_red.docx>

For every body paragraph (and table cell) of the new document, sentences are rebuilt from the runs and classified:
  FALSE RED    red sentence whose text occurs verbatim in the old document (unchanged text shown as changed)
  FALSE BLACK  black sentence whose text does not occur in the old document (a change not shown in red)
  MIXED        sentence that is partly red and partly black
Comparison ignores citation numbers [n], cross-reference numbers (Table n, Section n.n, Figure n, Eq. (n)) and
whitespace / non-breaking spaces, as the builder does; everything else must match exactly."""
import re, sys
import docx
from docx.oxml.ns import qn

def norm(s):
    s = s.replace(" ", " ").replace(" ", " ")
    s = re.sub(r"\[\d+(?:[,–\-]\s*\d+)*\]", "[]", s)
    s = re.sub(r"\b(Table|Tables|Section|Sections|Figure|Eq\.)\s+\(?\d+(?:\.\d+)?\)?", r"\1 #", s)
    s = re.sub(r"Figure\.\s*\d+", "Figure. #", s)
    return " ".join(s.split())

def runs_of(p_el):
    out = []
    for r in p_el.iter(qn("w:r")):
        t = "".join(x.text or "" for x in r.iter(qn("w:t")))
        if r.find(qn("w:br")) is not None: t += " "
        if not t: continue
        rp = r.find(qn("w:rPr")); c = rp.find(qn("w:color")) if rp is not None else None
        out.append((t, c is not None and c.get(qn("w:val")) == "FF0000"))
    return out

SPLIT = re.compile(r"(?<=[.!?;:])(?<!Eq\.)(?<!e\.g\.)(?<!i\.e\.)(?<!et al\.)(?<!Figure\.)(?<!JFLEG:)\s+(?=[^a-z\s])")
def sentences(rs):
    text = "".join(t for t, _ in rs); red = [r for t, r in rs for _ in t]
    out, start = [], 0
    for m in list(SPLIT.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        seg = text[start:end]; flags = red[start:end]
        if seg.strip():
            out.append((seg.strip(), sum(flags), sum(1 for ch, f in zip(seg, flags) if not f and not ch.isspace()),
                        "".join(ch for ch, f in zip(seg, flags) if not f)))
        start = m.end() if m else len(text)
    return out

old = docx.Document(sys.argv[1]); new = docx.Document(sys.argv[2])
OLD = norm(" ‖ ".join([p.text for p in old.paragraphs] + [c.text for t in old.tables for r in t.rows for c in r.cells]))
fr, fb, mx, ins, n = [], [], [], [], 0
def check(rs, where):
    global n
    for s, nred, nblack, black_only in sentences(rs):
        n += 1; found = norm(s) in OLD
        if nred and nblack and len(s) > 3 and nred <= 2 and norm(black_only) in OLD: ins.append((where, s))   # red insertion only
        elif nred and nblack and len(s) > 3: mx.append((where, s))
        elif nred and found and len(norm(s)) > 3: fr.append((where, s))
        elif not nred and not found: fb.append((where, s))
for i, p in enumerate(new.paragraphs): check(runs_of(p._p), f"para {i}")
for ti, t in enumerate(new.tables):
    seen = set()
    for ri, r in enumerate(t.rows):
        for ci, c in enumerate(r.cells):
            if id(c._tc) in seen: continue
            seen.add(id(c._tc)); rs = [x for p in c.paragraphs for x in runs_of(p._p)]
            txt = "".join(x for x, _ in rs).strip()
            if not txt: continue
            red = any(f for _, f in rs); allred = all(f for x, f in rs if x.strip())
            # cells: report only when a cell is red but its text is not new anywhere in the old table at all is fine;
            # the builder's rule is position-based, so here we only flag partly coloured cells
            if red and not allred: mx.append((f"table {ti + 1} r{ri} c{ci}", txt))
# table cells: match each new table to the old table whose header row overlaps most, then compare cell by cell
def grid(t):
    rows = []
    for r in t.rows:
        cells, seen = [], set()
        for c in r.cells:
            if id(c._tc) in seen: continue
            seen.add(id(c._tc)); rs = [x for p in c.paragraphs for x in runs_of(p._p)]
            cells.append((" ".join("".join(x for x, _ in rs).split()), any(f for x, f in rs if x.strip())))
        rows.append(cells)
    return rows
OT = [grid(t) for t in old.tables]
cfr, cfb, ncell = [], [], 0
for ti, t in enumerate(new.tables):
    g = grid(t); hdr = [c for c, _ in g[0]]
    best = max(OT, key=lambda o: len(set(hdr) & {c for c, _ in o[0]}) / len(set(hdr) | {c for c, _ in o[0]}))
    oh = [c for c, _ in best[0]]; j = len(set(hdr) & set(oh)) / len(set(hdr) | set(oh))
    omap = {(r[0][0], oh[k]): r[k][0] for r in best[1:] for k in range(min(len(r), len(oh)))} if j >= 0.5 else {}
    olabels = {r[0][0] for r in best[1:]} if j >= 0.5 else set()
    for ri, row in enumerate(g):
        for ci, (txt, red) in enumerate(row):
            ncell += 1
            if ri == 0: same = j >= 0.5 and txt in oh
            elif ci == 0: same = txt in olabels
            else: same = omap.get((row[0][0], hdr[ci] if ci < len(hdr) else None)) == txt
            if red and same: cfr.append((f"table {ti + 1} r{ri} c{ci}", txt))
            if not red and not same: cfb.append((f"table {ti + 1} r{ri} c{ci}", f"{txt}  [old: {omap.get((row[0][0], hdr[ci] if ci < len(hdr) else None))}]"))
print(f"checked {ncell} table cells | FALSE RED {len(cfr)} | FALSE BLACK {len(cfb)}")
for lab, L in (("CELL FALSE RED", cfr), ("CELL FALSE BLACK", cfb)):
    for w, s in L: print(f"{lab:16s} {w:16s} {s[:160]}")
print(f"checked {n} sentences | FALSE RED {len(fr)} | FALSE BLACK {len(fb)} | MIXED {len(mx)} | red insertion (ok) {len(ins)}")
for lab, L in (("FALSE RED", fr), ("FALSE BLACK", fb), ("MIXED", mx), ("INSERTION", ins)):
    for w, s in L: print(f"{lab:11s} {w:14s} {s[:230]}")
