"""Round-4 human evaluation (reviewer 2, comment 5): an independent rater and a matched comparator.

Systems: ours = primary system, seed 42 (outputs/bea_dev/E/final_e42.txt); comparator = gec-t5-small-clang8 (same size,
2.4M human-corrected training pairs; outputs/bea_dev/baselines/gec-t5-small-clang8.txt), both as scored in the paper.
Population: BEA-2019 development sentences edited by at least one of the two systems, excluding the 175 sentences of the
first human evaluation. Sample: 100 such sentences, simple random sample (seed 2027), so each system's items are a
simple random sample of its own edited sentences in that population, and sentences edited by both give matched pairs.
Every (sentence, system) pair whose output differs from the source becomes one item: original vs output in random
order, differing words highlighted, no system label; all items are shuffled together. Three raters (the two authors and
one external rater) receive identical workbooks. Output: human_eval_round4/ (3 workbooks, KEY, sampling manifest)."""
import csv, difflib, json, random
from collections import Counter
from pathlib import Path
from openpyxl import Workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

P = Path(r"<PROJECT>"); OUT = P / "human_eval_round4"; OUT.mkdir(exist_ok=True)
REL = P / "release/compact-gec-flan-t5"; D = REL / "data"
SYS = {"ours": REL / "outputs/bea_dev/E/final_e42.txt", "comparator": REL / "outputs/bea_dev/baselines/gec-t5-small-clang8.txt"}
src = [b.split("\n")[0][2:].strip() for b in (D / "wi+locness/m2/ABCN.dev.gold.bea19.m2").read_text(encoding="utf-8").strip().split("\n\n")]
hyp = {k: p.read_text(encoding="utf-8").split("\n")[:-1] for k, p in SYS.items()}
assert all(len(v) == len(src) == 4384 for v in hyp.values())
norm = lambda s: " ".join(s.split())
edited = {k: {i for i, (s, h) in enumerate(zip(src, v)) if norm(s) != norm(h)} for k, v in hyp.items()}
first = {int(r["bea_dev_index"]) for r in csv.DictReader(open(P / "human_eval_round3/KEY_do_not_open_until_both_annotators_finish.csv", encoding="utf-8"))}
union = sorted((edited["ours"] | edited["comparator"]) - first)
N_SRC = 100
sample = sorted(random.Random(2027).sample(union, N_SRC))
items = [(i, k) for i in sample for k in ("ours", "comparator") if i in edited[k]]
random.Random(17).shuffle(items)
order = [random.Random(31 + n).random() < 0.5 for n in range(len(items))]          # True: output shown as sentence 1

def rich(a, b):
    ta, tb = a.split(), b.split(); out = CellRichText()
    bold = InlineFont(b=True, color="9C0006", rFont="Arial", sz=11); plain = InlineFont(rFont="Arial", sz=11)
    for op, i1, i2, _, _ in difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).get_opcodes():
        if i2 > i1: out.append(TextBlock(plain if op == "equal" else bold, " ".join(ta[i1:i2]) + " "))
    return out
THIN = Side(style="thin", color="BFBFBF"); BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
YELLOW = PatternFill("solid", fgColor="FFF2CC"); HEAD = PatternFill("solid", fgColor="D9E1F2")
F = lambda **k: Font(**{"name": "Arial", "size": 11, **k})
HDR = ("item", "Sentence 1", "Sentence 2", "Which is better? (1 / 2 / same)", "Same meaning? (yes / no)", "Comment (optional)")
def workbook(label):
    wb = Workbook(); ins = wb.active; ins.title = "Instructions"
    lines = [("Human evaluation of grammatical error correction outputs (round 2)", F(bold=True, size=14)),
             (f"Rater: {label}   Name: ______________________", F(bold=True)), ("", F()), ("What to do", F(bold=True)),
             ("Each row on the 'Annotate' sheet shows two versions of one sentence written by an English learner. One is the "
              "original sentence and the other is an automatically corrected version; the order is random and is not shown. "
              "Some sentences appear twice, each time with a different correction. Words that differ between the two versions "
              "are printed in bold red in both.", F()),
             ("1. Column D, 'Which is better?': choose 1 if sentence 1 is better English, 2 if sentence 2 is better, or same if "
              "neither is better (both equally correct, or both equally wrong). Judge grammar, spelling, word choice and fluency.", F()),
             ("2. Column E, 'Same meaning?': choose yes if a reader would understand the same content from both versions, no if "
              "the change alters or loses meaning.", F()),
             ("3. Column F is optional, for a short comment on difficult cases.", F()),
             ("Spaces before punctuation (for example 'day .' or 'do n't') come from tokenisation. Ignore them.", F()),
             ("Work independently: do not discuss items with anyone, do not use AI tools or grammar checkers, and do not open "
              "any other file in this folder. Only the yellow cells (columns D, E and F) should be edited.", F(bold=True)),
             ("", F()), ("Example (invented sentence, not part of the items)", F(bold=True))]
    for r, (t, f) in enumerate(lines, 1):
        c = ins.cell(row=r, column=1, value=t); c.font = f; c.alignment = Alignment(wrap_text=True, vertical="top")
    ex = r + 1
    for j, h in enumerate(HDR, 1):
        c = ins.cell(row=ex, column=j, value=h); c.font = F(bold=True); c.fill = HEAD; c.border = BOX; c.alignment = Alignment(wrap_text=True)
    for j, v in enumerate(("example", rich("She go to school every days .", "She goes to school every day ."),
                           rich("She goes to school every day .", "She go to school every days ."), "2", "yes", ""), 1):
        c = ins.cell(row=ex + 1, column=j, value=v); c.border = BOX; c.alignment = Alignment(wrap_text=True, vertical="top")
        if j > 3: c.fill = YELLOW; c.font = F()
    ins.cell(row=ex + 3, column=1, value="Progress").font = F(bold=True)
    for k, (lab, colL) in enumerate((("Items with column D answered", "D"), ("Items with column E answered", "E"))):
        ins.cell(row=ex + 4 + k, column=1, value=lab).font = F()
        ins.cell(row=ex + 4 + k, column=2, value=f"=COUNTA(Annotate!{colL}2:{colL}{len(items) + 1})").font = F()
    ins.cell(row=ex + 6, column=1, value="Total items").font = F(); ins.cell(row=ex + 6, column=2, value=len(items)).font = F()
    for r_ in range(1, ex):
        ins.merge_cells(start_row=r_, start_column=1, end_row=r_, end_column=6)
        ins.row_dimensions[r_].height = 15 * max(1, len(str(ins.cell(row=r_, column=1).value)) // 120 + 1)
    for col, w in zip("ABCDEF", (30, 45, 45, 18, 16, 24)): ins.column_dimensions[col].width = w
    ws = wb.create_sheet("Annotate")
    for j, h in enumerate(HDR, 1):
        c = ws.cell(row=1, column=j, value=h); c.font = F(bold=True); c.fill = HEAD; c.border = BOX
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    for k, ((i, sy), first_) in enumerate(zip(items, order), 2):
        o = hyp[sy][i]; s1, s2 = (o, src[i]) if first_ else (src[i], o)
        for j, v in enumerate((k - 1, rich(s1, s2), rich(s2, s1), None, None, None), 1):
            c = ws.cell(row=k, column=j, value=v); c.border = BOX
            c.alignment = Alignment(wrap_text=True, vertical="top", horizontal="center" if j in (1, 4, 5) else "left")
            if j == 1: c.font = F()
            if j > 3: c.fill = YELLOW; c.font = F()
        ws.row_dimensions[k].height = 15 * max(1, max(len(s1), len(s2)) // 55 + 1)
    for col, w in zip("ABCDEF", (6, 62, 62, 18, 16, 28)): ws.column_dimensions[col].width = w
    ws.row_dimensions[1].height = 48; ws.freeze_panes = "B2"; last = len(items) + 1
    for rng_, opts in ((f"D2:D{last}", '"1,2,same"'), (f"E2:E{last}", '"yes,no"')):
        dv = DataValidation(type="list", formula1=opts, allow_blank=True, showErrorMessage=True, errorTitle="Invalid answer",
                            error="Please choose a value from the list."); ws.add_data_validation(dv); dv.add(rng_)
    wb.active = 1; return wb
for label in ("A", "B", "C"):
    workbook(label).save(OUT / f"HumanEval2_rater_{label}.xlsx")
with open(OUT / "KEY2_do_not_open_until_all_raters_finish.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["item", "bea_dev_index", "system", "output_is", "both_systems_edit"])
    for n, ((i, sy), f_) in enumerate(zip(items, order), 1):
        w.writerow([n, i, sy, "sentence_1" if f_ else "sentence_2", int(i in edited["ours"] and i in edited["comparator"])])
man = {"systems": {k: v.relative_to(REL).as_posix() for k, v in SYS.items()}, "comparator_model": "gotutiyan/gec-t5-small-clang8",
       "population": {"edited_by_ours": len(edited["ours"]), "edited_by_comparator": len(edited["comparator"]),
                      "union_excluding_round1_items": len(union), "excluded_round1_sentences": len(first & (edited["ours"] | edited["comparator"]))},
       "sample_sentences": N_SRC, "items": len(items), "items_by_system": dict(Counter(sy for _, sy in items)),
       "sentences_edited_by_both": sum(1 for i in sample if i in edited["ours"] and i in edited["comparator"]),
       "seeds": {"sentences": 2027, "shuffle": 17, "order": "31 + item"}, "raters": {"A": "author 1", "B": "author 2", "C": "external rater"}}
json.dump(man, open(OUT / "sampling_manifest.json", "w"), indent=1); print(json.dumps(man, indent=1))
