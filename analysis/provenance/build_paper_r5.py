"""Round-5 paper: build_paper_r4.py plus the final clarifications (overlap counts, correction record, matched threshold effects,
single rounding). Every new or changed sentence or table cell is RED relative to the round-4 submission.

Input : _bk_round3_start.docx               (masthead, styles, section layout, back matter, reference formatting)
        _bk_round5_start_inass_paper.docx   (the round-4 submission = baseline of the red-font comparison)
Output: inass_paper.docx (red changes) and inass_paper_clean.docx (same text, all black)
Every number is read from round2_results/*.json (E_analysis.json, F_analysis.json: locally re-scored with the round-4
tokenisation fix, Kaggle-reproducing), the corrected CodaBench score files and the human-evaluation results.
Markup: **bold**, *italic*, _{sub}, ^{sup}, [[highlight]] (text still pending), "\n" (line break in a cell).
Cross-references: <<T:key>>, <<F:key>>, <<E:key>>, <<S:key>>; citations [@a; @b] numbered by first appearance.
Red rule: a sentence is black only if it occurs verbatim in the round-4 paper (citation and cross-reference numbers
ignored); a table cell is black only if the same row and column of the matching round-3 table held the same text."""
import copy, csv, io, json, math, os, re, statistics as st, tempfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import docx, pypandoc
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from PIL import Image

P_ = Path(r"<PROJECT>"); R_ = P_ / "round2_results"
SRC, OLD = P_ / "_bk_round3_start.docx", P_ / "_bk_round5_start_inass_paper.docx"
RED = os.environ.get("RED", "1") == "1"
OUT = P_ / ("inass_paper.docx" if RED else "inass_paper_clean.docx")
N_EXACT = [0]
def exact(o):          # round 5: recompute every stored (already rounded) P, R, F0.5 from its TP / FP / FN, so that nothing is rounded twice
    if isinstance(o, list):
        for x in o: exact(x)
    elif isinstance(o, dict):
        for x in o.values(): exact(x)
        if {"TP", "FP", "FN", "F05"} <= set(o) and all(isinstance(o[k], (int, float)) for k in ("TP", "FP", "FN", "F05")) and o["TP"] > 0:
            tp, fp, fn = o["TP"], o["FP"], o["FN"]; new = {"P": tp / (tp + fp), "R": tp / (tp + fn), "F05": 1.25 * tp / (1.25 * tp + fp + 0.25 * fn)}
            k = 100 if o["F05"] > 1 or (o.get("P") or 0) > 1 else 1
            for q, v in new.items():
                if q in o:
                    assert abs(o[q] - k * v) <= (0.0051 if k == 100 else 0.000051), (q, o[q], k * v, tp, fp, fn); o[q] = k * v; N_EXACT[0] += 1
    return o
J = lambda f: exact(json.load(open(R_ / f, encoding="utf-8")))
A, AF = J("E_analysis.json"), J("F_analysis.json")
AEb, AFb = J("E_analysis_before_tokfix.json"), J("F_analysis_before_tokfix.json")
S = {**AF["scores"], **A["scores"]}                 # identical where both exist (checked by tools/inventory_r4.py)
for k in set(A["scores"]) & set(AF["scores"]):
    for b in A["scores"][k]:
        if b in AF["scores"][k]: assert A["scores"][k][b] == AF["scores"][k][b], (k, b)
RE = {k: J(f"E/session{k}/r2E_results.json") for k in (1, 2, 3)}
RF = {k: J(f"F/session{k}/r2F_results.json") for k in range(1, 7)}
T_OLD = J("E/bea19_test_codabench_E.json")
BT = J("F/codabench_tokfix/bea19_test_codabench_tokfix.json")
OV4 = J("overlap_audit_r4.json"); OV3 = J("overlap_audit.json"); DOV = J("D_holdout_essay_overlap.json")
R5 = J("r5_analysis.json"); REC = J("overlap_reconciliation_r5.json")       # round 5: 14 comparisons, matched threshold effects, overlap counts
RC, RN = J("C_final/r2C_results.json"), J("C_nogate/r2C_results.json")
RA, RAN = J("A_clean/r2A_results.json"), J("A_noisy/r2A_results.json")
MC, MN = J("A_clean/c4_meta_clean.json")["filter_stats"], J("A_noisy/c4_meta_noisy.json")["filter_stats"]
RB = J("B/r2B_results.json")
HE = json.load(open(P_ / "human_eval_round3/human_eval_results.json")); HEF = HE["tokfix_reanalysis"]; HEP = HEF["primary"]
HE_MAN = json.load(open(P_ / "human_eval_round3/sampling_manifest.json"))
HE2_MAN = json.load(open(P_ / "human_eval_round4/sampling_manifest.json"))
HE2_PATH = P_ / "human_eval_round4/human_eval2_results.json"
HE2 = json.load(open(HE2_PATH)) if HE2_PATH.exists() else None
SEEDS = (42, 1337, 2024); FIN = [f"E/final_e{s}" for s in SEEDS]; NOG = [f"E/nogate_e{s}" for s in SEEDS]
WI = RE[1]["wi_essay_split"]; KS = AF["kaggle_single_run"]

# ------------------------------------------------------------------------------------------------ formatting
MINUS = "\u2212"
def _r(x, nd=3): return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
def f3(x):
    v = _r(x); return f"{v:.3f}".replace("-", MINUS) if v != 0 else "0.000"
def sg(x, nd=3):
    v = _r(x, nd); return ("+" if v > 0 else MINUS if v < 0 else "") + f"{abs(v):.{nd}f}"     # 0.000 carries no sign
def short(x):
    v = _r(x); s = f"{abs(v):.3f}"; return (MINUS if v < 0 else "") + (s[1:] if s.startswith("0") else s)
def ci(r, k="ci95"): return f"{f3(r[k][0])} to {f3(r[k][1])}"
def pv(p): return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
def pv2(p): return "p < 0.001" if p < 0.001 else f"p = {_r(p, 3):.3f}"
def pct(x, nd=3): return str((Decimal(str(x)) / 100).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
def F(sys, b): v = S[sys][b]; return v["F05"] if "F05" in v else v["GLEU"]
def msd(names, b): v = [F(n, b) for n in names]; return st.mean(v), st.stdev(v)
def pm(names, b): m, s = msd(names, b); return f"{m:.3f} \u00b1 {s:.3f}"
def rows_named(A_, tab, name): return {r["benchmark"]: r for r in A_["tables"][tab] if r["name"] == name}
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj
B_ = 2000
def add_one(r): return r.get("p_two_sided_add_one", (r["p_two_sided"] * B_ + 2) / (B_ + 1))   # 2 (min tail + 1) / (B + 1)
MARGIN = A["notes"]["margin"]; assert MARGIN == AF["notes"]["margin"] == 0.01
def negligible(r): return -MARGIN < r["ci90"][0] and r["ci90"][1] < MARGIN
def flip(r):          # the same comparison with the arms swapped (delta, intervals and per-pair deltas negated)
    o = dict(r); o["delta"] = -r["delta"]; o["per_pair_delta"] = [-x for x in r["per_pair_delta"]]
    for k in ("ci95", "ci90"): o[k] = [-r[k][1], -r[k][0]]
    o["pairs"] = [[b, a] for a, b in r["pairs"]]; return o
def same_decisions(ps, pa):            # Holm decisions with the raw and with the add-one p values
    return [x < 0.05 for x in holm(ps)] == [x < 0.05 for x in holm(pa)]
ADD1_FLIPS = []                         # (family, label, Holm p, Holm p with the add-one estimate) for decisions that differ
def family(name, labelled):             # labelled: list of (label, row); returns the Holm-adjusted p by label
    h0 = holm([r["p_two_sided"] for _, r in labelled]); h1 = holm([add_one(r) for _, r in labelled])
    for (lab, _), x, y in zip(labelled, h0, h1):
        if (x < 0.05) != (y < 0.05): ADD1_FLIPS.append((name, lab, x, y))
    return {lab: x for (lab, _), x in zip(labelled, h0)}

# ------------------------------------------------------------------------------------------------ key numbers
_SCF = {s: J(f"F/codabench_tokfix/scores/bea19_test_scores_{s}.json") for s in
        [f"final_e{x}" for x in SEEDS] + [f"dedup_e{x}" for x in SEEDS]}
SC = {s: {**v[s], "error_types_f05": v["error_types_f05"]} for s, v in _SCF.items()}
TEST_F = [BT["systems"][f"final_e{s}"]["F05"] for s in SEEDS]; TEST_P = [BT["systems"][f"final_e{s}"]["P"] for s in SEEDS]
TEST_R = [BT["systems"][f"final_e{s}"]["R"] for s in SEEDS]
assert TEST_F == [SC[f"final_e{s}"]["ALL"]["F05"] for s in SEEDS]
TESTM, TESTSD = st.mean(TEST_F), st.stdev(TEST_F)
TEST_STR = f"{pct(TESTM)} \u00b1 {pct(TESTSD)}"
OLD_TEST = [T_OLD["submissions"][f"final_e{s}"]["F05"] for s in SEEDS]; OLD_TEST_STR = f"{pct(st.mean(OLD_TEST))}"
IDS = [BT["systems"][f"final_e{s}"]["submission_id"] for s in SEEDS]; IDS_OLD = [T_OLD["submissions"][f"final_e{s}"]["codabench_id"] for s in SEEDS]
DED_F = [BT["systems"][f"dedup_e{s}"]["F05"] for s in SEEDS]; DED_STR = f"{pct(st.mean(DED_F))} \u00b1 {pct(st.stdev(DED_F))}"
BTC = {k: v for k, v in BT["systems"].items() if not k.startswith(("final", "dedup"))}
def tst(name): return pct(BTC[name]["F05"])
PRIM = {b: msd(FIN, b) for b in ("c4", "bea_dev", "conll", "jfleg")}
SD_MAX = max(max(s for _, s in PRIM.values()), TESTSD / 100)
JF_DN = RA["jfleg_do_nothing"]["GLEU"]
CO = RE[1]["baseline|coedit-large"]; COEDIT_REV = CO["revision"]
QWEN = "baselines/qwen2.5-1.5b_fourshot"; G5S, G5B, CED = "baselines/gec-t5-small-clang8", "baselines/gec-t5-base-clang8", "baselines/coedit-large"
GEC = "baselines/gector-roberta-base-5k"; GK = KS["gector"]
CLANG8 = 2_372_119                                   # gec-t5 README: "cLang-8 (en, 2,372,119 sents)" (verified 2026-11-26)
HUMAN_RATIO = CLANG8 / WI["train_pairs"]
GECTOR_DATA = (8_865_347, 561_290, 34_304)           # gector README stages 1-3 (PIE synthetic; BEA19-train; W&I train)
PROF = AF["comparator_profile"]
def ed(sys_, b): return PROF[sys_][b]["edited_pct"]
ED_OURS = {b: st.mean(ed(n, b) for n in FIN) for b in ("bea_dev", "conll")}
# training diagnostics (every training run of the paper, Notebooks A, C, E and F)
S1 = RC["train|final_s1"]; S2 = RE[1]["train|final_e42"]
RATIOS = [v["train_eval_loss_ratio"] for k in (1, 2, 3) for kk, v in RE[k].items() if kk.startswith("train|")] + \
         [v["train_eval_loss_ratio"] for k in (1, 2) for kk, v in RF[k].items() if kk.startswith("train|")] + \
         [RC["train|final_s1"]["train_eval_loss_ratio"], RN["train|nogate_s1"]["train_eval_loss_ratio"]] + \
         [d[f"train|{t}"]["train_loss"] / d[f"train|{t}"]["best_eval_loss"] for d, t in ((RA, "clean_s1337"), (RAN, "noisy_s42"), (RAN, "noisy_s1337"))]
S2_SECONDS = [v["train_seconds"] for k in (1, 2, 3) for kk, v in RE[k].items() if kk.startswith("train|") and v["stage"] == 2 and v["train_rows"] == WI["train_pairs"]] + \
             [v["train_seconds"] for k in (1, 2) for kk, v in RF[k].items() if kk.startswith("train|") and v["stage"] == 2 and v["train_rows"] >= 31_000]
LAT = {r["system"]: r for r in RE[1]["latency"]["rows"] if "error" not in r}
DEP = KS["deployment_seed42"]
# every holdout threshold selection (Notebooks E and F)
TAU_SEL = {kk[4:]: d[kk]["tau"] for d in list(RE.values()) + list(RF.values()) for kk in d if kk.startswith("tau|")}
assert len(TAU_SEL) == 20 and set(TAU_SEL.values()) == {0.0}
# blind test by CEFR level and error type (corrected submissions, three seeds)
LEVELS = [("A (beginner)", "A", 1037), ("B (intermediate)", "B", 1290), ("C (advanced)", "C", 1069), ("N (native)", "N", 988)]
ETC = J("F/codabench_tokfix/error_type_counts_final.json")       # tools/codabench_type_counts.py on the scoring reports
OPS = ("M", "R", "U", "UNK")
for s in SEEDS:
    rows = ETC[f"final_e{s}"]; tot = SC[f"final_e{s}"]["ALL"]
    main = {k: v for k, v in rows.items() if ":" not in k or k.split(":")[0] not in ("M", "R", "U")}
    assert all(abs(v["F05"] - SC[f"final_e{s}"]["error_types_f05"][k]) < 0.01 for k, v in main.items() if k not in OPS)
    assert sum(main[o]["TP"] for o in ("M", "R", "U") if o in main) == tot["TP"]                  # operation rows = overall
ET_MIN_GOLD = 50
ETS = {}
for s in SEEDS:
    for k, v in ETC[f"final_e{s}"].items():
        if k not in OPS and not re.match(r"^[MRU]:", k): ETS.setdefault(k, []).append((v["F05"], v["TP"] + v["FN"]))
STABLE = {k: {"mean": st.mean(f for f, _ in v), "sd": st.stdev(f for f, _ in v)} for k, v in ETS.items()
          if len(v) == 3 and min(g for _, g in v) >= ET_MIN_GOLD and st.stdev(f for f, _ in v) <= 2.5}
# essay split, overlap audits
OVA = OV3["cleaning_ablation"]; UNCONT = A["cleaning_c4_uncontaminated"]
assert UNCONT["pairs_kept"] + UNCONT["pairs_dropped_in_noisy_train"] == 5000 == UNCONT["pairs_kept"] + OVA["c4_test_subset_5k_in_noisy_train"]
OS = OV4["sets"]; OD, OT = OS["bea2019_dev"], OS["bea2019_test"]
assert all(OS[k]["any"] == 0 for k in ("conll2014_test", "jfleg_test"))
CA = KS["c4_stage1_audit"]["results"]; assert all(v["exact"] == 0 and v["normalised_>=20"] == 0 for v in CA.values())
assert {k.split("|")[0] for k in CA} >= {"bea_dev_src", "bea_dev_ref", "bea_test_src", "conll_src", "jfleg_src"}
SAME_CORR = OD["bea_dev_by_correction"]["same correction (reference unchanged)"] + OD["bea_dev_by_correction"]["same correction"]
assert OV3["wi_train_vs_evaluation_sources"]["bea2019_dev"]["exact_matches"] == 80 and OV3["wi_train_vs_evaluation_sources"]["bea2019_test"]["exact_matches"] == 107
DEDUP = KS["dedup_split"]; assert DEDUP["train_pairs"] - DEDUP["dropped"] == DEDUP["kept"]
# cross-check: the released verifier (analysis/verify.py, re-run with the fix) reproduces every Notebook E comparison used here
VER = json.load(open(P_ / "release/compact-gec-flan-t5/results/verified/verified_scores.json"))["comparisons"]
N_VER = [0]
def _vs(key, rec, holm_val=None):      # the released verifier (v1.2.0) must reproduce every comparison of the paper exactly
    v = VER[key]
    ok = abs(v["delta"] - rec["delta"]) < 1e-6 and abs(v["p_two_sided"] - rec["p_two_sided"]) < 1e-9 and \
        all(abs(x - y) < 1e-6 for x, y in zip(v["ci95"] + v["ci90"], rec["ci95"] + rec["ci90"]))
    if holm_val is not None: ok = ok and abs(v["p_holm"] - round(holm_val, 4)) < 1e-9
    assert ok, (key, v["delta"], rec["delta"], v["p_holm"], holm_val); N_VER[0] += 1

# ------------------------------------------------------------------------------------------------ red-font baseline
def norm_txt(s):
    s = s.replace("\u00a0", " ").replace("\u2009", " ")
    s = re.sub(r"\[\d+(?:[,\u2013\-]\s*\d+)*\]", "[]", s)                      # citation numbers
    s = re.sub(r"\b(Table|Tables|Section|Sections|Figure|Eq\.)\s+\(?\d+(?:\.\d+)?\)?", r"\1 #", s)   # cross-references
    s = re.sub(r"Figure\.\s*\d+", "Figure. #", s)
    return " ".join(s.split())
_oldcopy = Path(tempfile.gettempdir()) / "r5_round4_baseline.docx"      # read a copy: Word may hold OLD open
import shutil; shutil.copyfile(OLD, _oldcopy); _od = docx.Document(str(_oldcopy))
OLD_PARAS = [p.text for p in _od.paragraphs]
OLD_TEXT = norm_txt(" \u2016 ".join(OLD_PARAS))
OLD_TABLES = []
for t in _od.tables:
    rows = [[" ".join(c.text.split()) for c in r.cells] for r in t.rows]
    OLD_TABLES.append({"header": rows[0], "cells": {(r[0], rows[0][j]): r[j] for r in rows[1:] for j in range(len(r))},
                       "labels": {r[0] for r in rows[1:]}})
def plain(markup):
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", markup); s = re.sub(r"\*([^*\s][^*]*?)\*", r"\1", s)
    s = re.sub(r"[_^]\{([^}]*)\}", r"\1", s); s = re.sub(r"\[\[(.+?)\]\]", r"\1", s); return s.replace("\n", " ")
def is_old(markup):
    t = norm_txt(plain(markup)); return (not t) or (t in OLD_TEXT)
SENT_SPLIT = re.compile(r"((?:(?<=[.!?;:])|(?<=[.!?;:]\*\*))(?<!Eq\.)(?<!e\.g\.)(?<!i\.e\.)(?<!et al\.)(?<!Figure\.)(?<!JFLEG:)\s+(?=[^a-z\s]))")
def match_table(header):
    hp = [" ".join(plain(h).split()) for h in header]; best, bj = None, 0.0
    for t in OLD_TABLES:
        j = len(set(hp) & set(t["header"])) / len(set(hp) | set(t["header"]))
        if j > bj: best, bj = t, j
    return best if bj >= 0.5 else None

# ------------------------------------------------------------------------------------------------ docx plumbing
d = docx.Document(str(SRC)); BODY = d.element.body; ELS = list(BODY.iterchildren())
def text_of(el): return "".join(t.text or "" for t in el.iter(qn("w:t")))
assert text_of(ELS[12]).startswith("1. Introduction") and text_of(ELS[116]).startswith("Conflicts of interest")
assert text_of(ELS[122]) == "References" and ELS[-1].tag == qn("w:sectPr")
TPL = {k: copy.deepcopy(ELS[i]) for k, i in (("h1", 12), ("h2", 23), ("pf", 13), ("pb", 14), ("tcap", 25), ("eq", 65),
                                             ("wide2", 37), ("fig", 38), ("figcap", 39), ("ref", 123), ("empty", 74))}
assert TPL["fig"].find(".//" + qn("a:blip")) is not None and TPL["figcap"].find(".//" + qn("w:sectPr")) is not None
ONECOL_SECT = copy.deepcopy(TPL["figcap"].find(".//" + qn("w:sectPr")))
for el in ELS[11:116] + ELS[123:-1]: BODY.remove(el)          # old body and old reference list
ANCHOR, REF_HEAD = ELS[10], ELS[122]
TOK = re.compile(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*|_\{[^}]*\}|\^\{[^}]*\}|\[\[.+?\]\]|\n)")
def base_rpr(el):
    for r in el.iter(qn("w:r")):
        rp = r.find(qn("w:rPr")); rp = copy.deepcopy(rp) if rp is not None else OxmlElement("w:rPr")
        for t in ("w:b", "w:bCs", "w:i", "w:iCs", "w:vertAlign", "w:highlight", "w:color"):
            for e in rp.findall(qn(t)): rp.remove(e)
        return rp
    return OxmlElement("w:rPr")
N_RED = {"sentences": 0, "cells": 0}
def _run(text, rpr, b=False, i=False, va=None, hl=False, br=False, red=False):
    r = OxmlElement("w:r"); rp = copy.deepcopy(rpr)
    for flag, tag, val in ((b, "w:b", None), (i, "w:i", None), (red and RED, "w:color", "FF0000"), (hl, "w:highlight", "yellow"), (va, "w:vertAlign", va)):
        if flag:
            e = OxmlElement(tag)
            if val: e.set(qn("w:val"), val)
            rp.append(e)
    r.append(rp)
    if br: r.append(OxmlElement("w:br")); return r
    t = OxmlElement("w:t"); t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); t.text = text; r.append(t)
    return r
def runs(markup, rpr, bold=False, red=False):
    out = []
    for seg in TOK.split(markup):
        if not seg: continue
        if seg == "\n": out.append(_run("", rpr, br=True))
        elif seg.startswith("**"): out.append(_run(seg[2:-2], rpr, b=True, red=red))
        elif seg.startswith("_{"): out.append(_run(seg[2:-1], rpr, b=bold, va="subscript", red=red))
        elif seg.startswith("^{"): out.append(_run(seg[2:-1], rpr, b=bold, va="superscript", red=red))
        elif seg.startswith("[["): out.append(_run(seg[2:-2], rpr, b=bold, hl=True, red=red))
        elif seg.startswith("*") and seg.endswith("*") and len(seg) > 2: out.append(_run(seg[1:-1], rpr, b=bold, i=True, red=red))
        else: out.append(_run(seg, rpr, b=bold, red=red))
    return out
def colored_runs(markup, rpr):
    """sentence-level red: each sentence is black only if it occurs in the round-3 paper"""
    out = []
    for k, chunk in enumerate(SENT_SPLIT.split(markup)):
        if k % 2 == 1: out += runs(chunk, rpr); continue
        red = not is_old(chunk); N_RED["sentences"] += red; out += runs(chunk, rpr, red=red)
    return out
def para(tpl, markup, whole=False):
    el = copy.deepcopy(TPL[tpl]); rpr = base_rpr(el)
    for ch in list(el):
        if ch.tag != qn("w:pPr"): el.remove(ch)
        else:
            for s_ in ch.findall(qn("w:sectPr")): ch.remove(s_)
    for r in (runs(markup, rpr, red=not is_old(markup)) if whole else colored_runs(markup, rpr)): el.append(r)
    return el
def cell_rpr(sz):
    rp = OxmlElement("w:rPr")
    for tag, attrs in (("w:rFonts", {"w:ascii": "Times New Roman", "w:hAnsi": "Times New Roman", "w:cs": "Times New Roman"}),
                       ("w:sz", {"w:val": str(sz)}), ("w:szCs", {"w:val": str(sz)})):
        e = OxmlElement(tag)
        for k, v in attrs.items(): e.set(qn(k), v)
        rp.append(e)
    return rp
def make_table(widths, rows, left_cols=1, sz=16, header_rows=1):
    assert all(len(r) == len(widths) for r in rows), [len(r) for r in rows]
    old = match_table(rows[0]); hdr = [" ".join(plain(h).split()) for h in rows[0]]
    def red_cell(ri, ci_, txt):
        t = " ".join(plain(txt).split())
        if old is None: return True
        if ri < header_rows: return t not in old["header"]
        lab = " ".join(plain(rows[ri][0]).split())
        if ci_ == 0: return lab not in old["labels"]
        return old["cells"].get((lab, hdr[ci_])) != t
    tbl = OxmlElement("w:tbl"); pr = OxmlElement("w:tblPr")
    jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center"); pr.append(jc)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); pr.append(lay)
    bd = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "auto")): e.set(qn(f"w:{k}"), v)
        bd.append(e)
    pr.append(bd)
    mar = OxmlElement("w:tblCellMar")
    for side, w in (("top", 0), ("left", 30), ("bottom", 0), ("right", 30)):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), str(w)); e.set(qn("w:type"), "dxa"); mar.append(e)
    pr.append(mar)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(sum(widths))); pr.append(tw)
    tbl.append(pr); grid = OxmlElement("w:tblGrid")
    for w in widths:
        g = OxmlElement("w:gridCol"); g.set(qn("w:w"), str(w)); grid.append(g)
    tbl.append(grid); rpr = cell_rpr(sz)
    for ri, row in enumerate(rows):
        tr = OxmlElement("w:tr"); trp = OxmlElement("w:trPr"); trp.append(OxmlElement("w:cantSplit"))
        if ri < header_rows: trp.append(OxmlElement("w:tblHeader"))
        tr.append(trp)
        for ci_, (w, txt) in enumerate(zip(widths, row)):
            tc = OxmlElement("w:tc"); tcp = OxmlElement("w:tcPr"); cw = OxmlElement("w:tcW")
            cw.set(qn("w:type"), "dxa"); cw.set(qn("w:w"), str(w)); tcp.append(cw)
            va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcp.append(va); tc.append(tcp)
            p = OxmlElement("w:p"); pp = OxmlElement("w:pPr")
            if ri < len(rows) - 1: pp.append(OxmlElement("w:keepNext"))
            sp = OxmlElement("w:spacing")
            for k, v in (("before", "0"), ("after", "0"), ("line", "228"), ("lineRule", "auto")): sp.set(qn(f"w:{k}"), v)
            pp.append(sp); ind = OxmlElement("w:ind"); ind.set(qn("w:firstLine"), "0"); pp.append(ind)
            if ci_ >= left_cols:
                j = OxmlElement("w:jc"); j.set(qn("w:val"), "center"); pp.append(j)
            p.append(pp)
            rc = red_cell(ri, ci_, txt); N_RED["cells"] += rc
            for r in runs(txt, rpr, bold=(ri < header_rows), red=rc): p.append(r)
            tc.append(p); tr.append(tc)
        tbl.append(tr)
    return tbl
def tab_gap(pt=6):           # round 5: a 6 pt gap after an in-column table instead of a full blank line (keeps the paper at 11 pages)
    el = para("empty", ""); pPr = el.get_or_add_pPr()
    for x in pPr.findall(qn("w:spacing")): pPr.remove(x)
    sp = pPr.get_or_add_spacing(); sp.set(qn("w:before"), "0"); sp.set(qn("w:after"), "0"); sp.set(qn("w:line"), str(20 * pt)); sp.set(qn("w:lineRule"), "exact")
    return el
def section_end(one_col):
    el = copy.deepcopy(TPL["wide2"])
    if one_col:
        old = el.find(".//" + qn("w:sectPr")); old.getparent().replace(old, copy.deepcopy(ONECOL_SECT))
    return el
def omml(latex_list):
    md = "\n\n".join(f"$${x}$$" for x in latex_list)
    tmp = Path(tempfile.gettempdir()) / "r5_eqs.docx"; pypandoc.convert_text(md, "docx", format="markdown", outputfile=str(tmp))
    ms = docx.Document(str(tmp)).element.body.findall(".//" + qn("m:oMath")); assert len(ms) == len(latex_list), len(ms)
    return [copy.deepcopy(m) for m in ms]
def eq_par(math_el, num):
    el = copy.deepcopy(TPL["eq"]); old = el.find(qn("m:oMath")); old.getparent().replace(old, math_el)
    ts = [t for t in el.iter(qn("w:t")) if re.fullmatch(r"\s*\(\d+\)\s*", t.text or "")]
    assert len(ts) == 1; ts[0].text = f"({num})"; return el

# ------------------------------------------------------------------------------------------------ content model
BLOCKS = []
def H1(t, key): BLOCKS.append(("h1", t, key))
def H2(t, key): BLOCKS.append(("h2", t, key))
def PF(t): BLOCKS.append(("pf", t))
def PB(t): BLOCKS.append(("pb", t))
def EQ(latex, key): BLOCKS.append(("eq", latex, key))
def TAB(key, caption, widths, rows, wide=False, left_cols=1, sz=16, header_rows=1):
    BLOCKS.append(("tab", key, caption, widths, rows, wide, left_cols, sz, header_rows))
def FIG(key, caption, image): BLOCKS.append(("fig", key, caption, image))
COL_W, FULL_W = 4657, 9746

# ================================================================================================ TEXT
F05 = "F_{0.5}"
HS, ID2, ID1 = rows_named(A, "T4", "human_data_stage"), rows_named(A, "T4", "noedit_two_stage"), rows_named(A, "T4", "noedit_stage1")
TH, RFN, LP = rows_named(A, "T4", "threshold_tau0"), rows_named(A, "T4", "refinement"), rows_named(A, "T4", "length_penalty_0.7_vs_1.0")
NP1, NPN1 = rows_named(AF, "TF", "nplus_vs_identity_stage1"), rows_named(AF, "TF", "nplus_vs_no_identity_stage1")
NP2, NPN2 = rows_named(AF, "TF", "nplus_vs_identity_two_stage"), rows_named(AF, "TF", "nplus_vs_no_identity_two_stage")
B50, B100 = rows_named(AF, "TF", "budget_50_vs_25_3seeds"), rows_named(AF, "TF", "budget_100_vs_50_3seeds")
DD, GV = rows_named(AF, "TF", "dedup_vs_primary"), rows_named(AF, "TF", "primary_vs_gector")
CLC4 = {r["name"]: r for r in UNCONT["comparisons"]}
CLL = {r["benchmark"]: r for r in A["cleaning_learner_benchmarks"]["comparisons"]}
CLS = {(r["name"], r["benchmark"]): r for r in A["cleaning_learner_benchmarks"]["per_seed"]}
T6 = {r["name"] + "|" + r["benchmark"]: r for r in A["tables"]["T6"]}
assert all(x > 0 for b in ("c4", "bea_dev", "conll") for x in TH[b]["per_pair_delta"])
assert all(negligible(r[b]) for r in (RFN, LP) for b in ("c4", "bea_dev", "conll"))
assert all(negligible(DD[b]) for b in ("c4", "bea_dev", "conll"))
TH_JF = [F(a, "jfleg") - F(b, "jfleg") for a, b in TH["bea_dev"]["pairs"]]
RF_JF = [F(a, "jfleg") - F(b, "jfleg") for a, b in RFN["bea_dev"]["pairs"]]
assert all(x < 0 for x in TH_JF) and all(x > 0 for x in RF_JF) and "jfleg" not in S["E/final_e42_lp1.0"]
CT = AF["ctseg"]; CTS = CT["systems"]
CT_OURS = {q: [f_([CTS[f"ours_P_s{x}"]["overall"][q] for x in SEEDS]) for f_ in (st.mean, st.stdev)] for q in ("P", "R", "F05")}      # from exact values
assert all(abs(CT_OURS[q][i] - CT["ours_mean_sd"][q][i]) < 1.01e-4 for q in CT_OURS for i in (0, 1))
CT_COMP = {k: CTS[k]["overall"] for k in ("gec-t5-base-clang8", "gec-t5-small-clang8", "gector-roberta-base-5k", "coedit-large", "qwen2.5-1.5b_fourshot")}
assert CT["tokenisation_fix"] and all(CT_OURS["F05"][0] < v["F05"] and CT_OURS["R"][0] < v["R"] for v in CT_COMP.values())
HE_ABS = (f"Blinded ratings by the two authors (Cohen's kappa {HEP['verdict_kappa']:.2f}) judge an estimated "
          f"{100 * HEP['estimate']['better']:.0f}% of its edited sentences better than the input and "
          f"{100 * HEP['estimate']['worse']:.0f}% worse.")
if HE2:
    _o2 = HE2["primary"]["per_system"]["ours"]
    HE_ABS = (f"{ {2: 'Two', 3: 'Three'}[len(HE2['raters'])] } external raters judge an estimated {100 * _o2['better']:.0f}% of "
              f"its edited sentences better than the input and {100 * _o2['worse']:.0f}% worse, similar to a same-size "
              f"comparator and less favourable than the authors' ratings ({100 * HEP['estimate']['better']:.0f}% and "
              f"{100 * HEP['estimate']['worse']:.0f}%).")

TITLE = ("What Matters for a Compact Grammatical Error Corrector? Seed-Replicated Ablations of FLAN-T5-small with "
         "Little Human Data")
ABSTRACT = (
    "Grammatical error correction (GEC) systems usually rely on large models and millions of human-corrected sentences. "
    "We ask which design choices matter for a compact 77-million-parameter FLAN-T5-small model trained on synthetic data "
    f"and {WI['train_pairs']:,} human-annotated pairs. With one corrected pipeline, essay-level held-out selection, three "
    "stage-2 seeds and paired bootstrap tests, the learner-data training stage dominates on BEA-2019 development "
    f"({sg(HS['bea_dev']['delta'])} {F05}) and a confidence threshold adds {sg(TH['bea_dev']['delta'])}; identity "
    f"pairs, a refinement pass and length-penalty tuning bring no {F05} benefit, and halving the learner data costs "
    f"{abs(B100['bea_dev']['delta']):.3f}. On the blind BEA-2019 test set the system "
    f"scores {F05} = {TEST_STR}: above an instruction-tuned editor and a 1.5-billion-parameter language model, below two "
    "T5 models trained on 2.4 million human-corrected pairs and a GECToR tagger. It corrects conservatively, with low "
    "recall. " + HE_ABS)
KEYWORDS = ("**Keywords:** Grammatical error correction, FLAN-T5, Synthetic data, Low-resource fine-tuning, Ablation study, "
            "Human evaluation.")

# ---------------------------------------------------------------- 1. Introduction
H1("Introduction", "intro")
PF("Grammatical error correction (GEC) maps a possibly ungrammatical sentence to a grammatical one. Most tokens should be "
   "copied unchanged, and the standard edit-level metric weights precision above recall, so needless edits cost more than "
   "missed ones. Strong systems combine large pre-trained models with millions of human-corrected sentence pairs "
   "[@rothe2021], and the best published results come from combining several such systems [@omelianchuk2024]. For a "
   "compact model adapted with tens of thousands of annotated sentences, several additions are commonly proposed: "
   "cleaning the synthetic corpus, adding identity (no-edit) training "
   "pairs, re-decoding the output, tuning the length penalty, thresholding on model confidence and adding a second "
   "training stage on learner data. Which of them change accuracy is rarely tested under one controlled protocol.")
PB(f"We study this question for FLAN-T5-small (77 million parameters) trained on 1.15 million synthetic pairs from C4-200M "
   f"[@stahlberg2021] and {WI['train_pairs']:,} learner pairs from the Write & Improve and LOCNESS corpus (W&I+LOCNESS) [@bryant2019]. All runs use one corrected "
   "training pipeline (Section <<S:valid>>), and the configuration of the primary system was fixed before the blind "
   "BEA-2019 test set was first used. Our contributions are: (i) one-factor ablations with paired bootstrap tests, an "
   "equivalence margin and a matched-update control; (ii) an essay-level split, overlap audits, a re-analysis without "
   "overlapping sentences and a deduplicated rerun; (iii) a three-seed budget curve; (iv) a comparison, with fixed "
   "blind-test files for every system and a targeted syntactic benchmark, against a language model, an instruction-tuned "
   "editor, two GEC-specific T5 models and a GECToR tagger; (v) quality, over-correction and cost of candidate decoders; "
   "and (vi) a blinded human evaluation with external raters and a comparator.")
PB("The learner-data stage dominates, the confidence threshold gives a small gain on BEA-2019 development and in "
   f"domain, and identity pairs, refinement, length-penalty tuning and the tested filtering policy bring no {F05} benefit. The system is "
   "conservative, with low recall: comparators trained on more human data, including a much faster GECToR tagger, score "
   "higher. Figure <<F:pipe>> gives an overview of the system.")

# ---------------------------------------------------------------- 2. Related work
H1("Related work", "rel")
PF("**Synthetic data and two-stage training.** Neural GEC [@bryant2023] is usually framed as monolingual translation "
   "[@junczys2018]. Large synthetic corpora are made by corrupting clean text [@lichtarge2019; @grundkiewicz2019; "
   "@kiyono2019]; C4-200M, which we sample, was produced with tagged corruption models [@stahlberg2021]. The dominant "
   "recipe pre-trains on synthetic pairs and then fine-tunes on human-annotated learner data [@rothe2021], whose cLang-8 "
   "corpus of about 2.4 million English pairs is now the usual fine-tuning set for T5 models; augmentation methods such "
   "as MixEdit [@ye2023] study which synthetic errors help. Low-resource GEC usually concerns languages other than "
   "English [@naplava2019], whereas we study English with deliberately little human-annotated data.")
PB("**Models and editors.** Pre-trained encoder-decoders [@vaswani2017] such as T5 [@raffel2020] and FLAN-T5 "
   "[@chung2024] are strong GEC backbones. Sequence taggers such as GECToR "
   "[@omelianchuk2020] predict token-level edit operations and are fast and precise; we use a public RoBERTa-base "
   "implementation [@gectorcard] as an efficient supervised comparator. Instruction-tuned editors such as CoEdIT "
   "[@raheja2023] are fine-tuned on several editing tasks, with GEC data from the NUS Corpus of Learner English (NUCLE) "
   "[@dahlmeier2013], Lang-8 and W&I+LOCNESS.")
PB("**Large language models.** General-purpose language models such as GPT-3.5 and GPT-4 are fluent correctors but tend "
   "to over-correct, which lowers precision on minimal-edit benchmarks [@coyne2023]; prompted open-source and commercial "
   "models do not consistently outperform supervised GEC systems on English learner text [@davis2024]. We therefore "
   "compare against a small instruction-tuned language model under exactly our protocol. Fine-tuned for minimal-edit "
   "correction with error-rate adaptation and a training schedule, decoder-only language models reach a new "
   "single-model state of the art on the BEA-2019 test set [@staruch2025]; they are far larger than ours, so we treat "
   "them as context.")
PB("**Evaluation.** Corrections are scored at the edit level with " + F05 + ", using the MaxMatch (M²) scorer "
   "[@dahlmeier2012] of the CoNLL-2014 shared task [@ng2014] or the ERRor ANnotation Toolkit (ERRANT) [@bryant2017] of "
   "BEA-2019 [@bryant2019]; fluency is scored on JFLEG [@napoles2017] with GLEU [@napoles2015; @napoles2016] (Section "
   "<<S:metrics>>). The scorers extract and match edits differently, so numbers from different protocols cannot be "
   "ranked against each other; we score every system ourselves. On the SEEDA data most metrics agree less with human "
   "ratings for modern neural systems and assess fluent rewrites poorly [@kobayashi2024], so edit-level gains need not "
   "match perceived quality (Section <<S:human>>). Targeted syntactic evaluation with CEFR-graded grammar items (CTSEG) "
   "[@koyama2025] finds that GEC systems do well on beginner items and worse on higher-level ones.")

# ---------------------------------------------------------------- 3. Data
H1("Data", "data")
H2("Synthetic corpus and filtering policy", "synth")
P626 = AF["c4_626_profile"]; U6, O6 = P626["uncontaminated_626"], P626["other_4374"]
PF("We sample Google's C4-200M corpus [@stahlberg2021], ten shards of (source, target) pairs in which the source is an "
   "automatically corrupted Common Crawl sentence and the target the original. From each shard, pairs are scanned in "
   f"file order until {MC['kept'] // 10:,} are kept ({MC['kept']:,} in total); the kept set is permuted (seed 42) into "
   "1,150,000 training, 25,000 validation and 25,000 "
   "test pairs, and a fixed random subset of 5,000 test pairs is the in-domain evaluation set. The primary system uses "
   "a filtered sample: after whitespace normalisation a pair is discarded for an empty or unchanged side, a side "
   "outside 4 to 50 words, a duplicate source, markup or mojibake, a punctuation run or repeated word in the target, "
   "a non-ASCII share above 0.25, a length difference above 10 tokens or a token overlap below 0.5 "
   f"({MC['scanned']:,} pairs scanned; definitions and per-rule counts in the release); the unfiltered comparison "
   "sample applies only the identity, length and duplicate rules. Because filtering changes which pairs are drawn, the "
   "filtered sample is a composite filtering policy, not an intervention on reference noise alone. "
   f"Because the unfiltered sample was split independently, {OVA['c4_test_subset_5k_in_noisy_train']:,} of the 5,000 "
   "in-domain test pairs occur in its training split, and none in the filtered training split; comparisons between the "
   f"two samples are therefore scored in domain on the {UNCONT['pairs_kept']} test pairs absent from both. These pairs "
   f"resemble the other {O6['pairs']:,} (median {U6['source_words_median']:.0f} source words in both, "
   f"{U6['reference_edits_mean']:.2f} against {O6['reference_edits_mean']:.2f} reference edits; the primary system edits "
   f"{st.mean(U6['primary_edited_pct_by_seed']):.1f}% and {st.mean(O6['primary_edited_pct_by_seed']):.1f}% of them).")
assert U6["source_words_median"] == O6["source_words_median"] and abs(U6["reference_edits_mean"] - O6["reference_edits_mean"]) < 0.1
assert MC["scanned"] - sum(v for k, v in MC.items() if k.startswith("drop_")) == MC["kept"]
assert MN["scanned"] - sum(v for k, v in MN.items() if k.startswith("drop_")) == MN["kept"]
H2("Learner data and essay-level split", "wi")
PF(f"The second stage uses the W&I+LOCNESS training data of the BEA-2019 shared task [@bryant2019]. Applying all edits of "
   f"the first annotator in the gold M² files of the three proficiency bands (Common European Framework of Reference, "
   f"CEFR, levels A, B and C) gives {WI['pairs']:,} sentence "
   "pairs. Sentences from one essay share topic, vocabulary and error habits, so the held-out set is formed from whole "
   "essays: we align every sentence with its essay in the corpus's JSON release (all sentences align, to "
   f"{WI['essays']:,} essays) and hold out 5% of the essays of each band (seed 42), i.e. "
   f"{WI['holdout_essays']} essays with {WI['holdout_pairs']:,} pairs. "
   f"Training pairs whose source sentence also occurs in a held-out essay are removed "
   f"({WI['train_pairs_dropped_as_source_duplicates']} pairs), leaving {WI['train_pairs']:,} training pairs, so that no "
   "essay and no source sentence occurs in both parts. The holdout selects the stage-2 checkpoint and the threshold "
   "τ (Section <<S:method>>); the BEA-2019 development and test sets are never used for training or selection.")
_rs = REC["sets"]; _all = REC["reference_sets"]["all_WI_LOCNESS_ABC"]; _dk = REC["dedup_417"]["by_strongest_match"]; _left = REC["after_removing_417"]
assert sum(_dk.values()) == DEDUP["dropped"] == 417 and _all == 34308
for _n, _o in (("bea2019_dev", OD), ("bea2019_test", OT)):        # the whole difference lies in records that are not trained on
    assert _rs[_n]["exact_vs_training_32314 (round 4)"] == _o["exact"] == _rs[_n]["exact_vs_all_34308 (round 3)"] - _rs[_n]["difference"]
    assert set(_rs[_n]["records_behind_difference"]["by_status"]) == {"holdout", "removed_source_in_holdout"}
    assert "exact" not in _left[_n]["evaluation_sentences"]
PB(f"**Overlap audit.** We compared every evaluation source with the {WI['train_pairs']:,} training sources at three "
   "levels: exact (identical tokenised string), normalised (identical lower-cased letters and digits, at least 20 of "
   "them) and near duplicate (at least six words and word-level similarity of at least 0.8). BEA-2019 development has "
   f"{OD['exact']} exact matches, {OD['exact_by_length']['<20 letters/digits']} of them shorter than 20 letters and "
   f"digits (stock phrases), {OD['normalised_only']} further normalised and {OD['near_duplicate_only']} near-duplicate "
   f"matches ({OD['any']} in total); for {SAME_CORR} of the {OD['any']} the training target equals the development "
   f"reference, {OD['bea_dev_by_correction']['same correction (reference unchanged)']} of them because both leave the "
   f"sentence unchanged. The blind test has {OT['exact']}, {OT['normalised_only']} and {OT['near_duplicate_only']} "
   f"matches ({OT['any']}). "
   "CoNLL-2014 and JFLEG have none, and no evaluation source or BEA-2019 development reference "
   "occurs among the C4 stage-1 sources or targets (exact or normalised). "
   f"Against all {_all:,} learner pairs the exact counts are {_rs['bea2019_dev']['exact_vs_all_34308 (round 3)']} (development) and "
   f"{_rs['bea2019_test']['exact_vs_all_34308 (round 3)']} (test); the other {_rs['bea2019_dev']['difference']} and {_rs['bea2019_test']['difference']} sentences "
   f"occur verbatim only in held-out essays and the {WI['train_pairs_dropped_as_source_duplicates']} removed pairs, which are not trained on. "
   f"Because stock phrases recur, the {OD['any'] + OT['any']} matching sentences correspond to {DEDUP['dropped']} training pairs "
   f"({_dk['exact']} exact, {_dk['normalised']} normalised and {_dk['near']} near-duplicate matches), which the deduplicated runs of Section <<S:abl>> omit.")
H2("Endpoints and metrics", "metrics")
PF("Edit-level scores compare the edits that turn the source into the output with gold edits. With TP correct edits, FP "
   "proposed edits not in the gold set and FN gold edits missed, precision is P = TP/(TP + FP), recall R = TP/(TP + FN) and")
EQ(r"F_{0.5}=\frac{(1+0.5^{2})\,PR}{0.5^{2}\,P+R}=\frac{1.25\,\mathrm{TP}}{1.25\,\mathrm{TP}+\mathrm{FP}+0.25\,\mathrm{FN}}", "f05")
PF("In the count form of Eq. (<<E:f05>>) a false positive increases the denominator four times as much as a false "
   "negative; this weighting applies to the corpus-level counts and is not a fixed cost per sentence. The primary "
   "endpoint is the blind BEA-2019 test set, scored by the shared task's ERRANT-based scorer on the CodaBench platform. "
   "Secondary endpoints are CoNLL-2014 test with the official M² scorer, BEA-2019 development with ERRANT's "
   "errant_compare, JFLEG test with GLEU, and the 5,000-pair in-domain subset with single-reference ERRANT. GLEU "
   "[@napoles2015; @napoles2016] rewards output n-grams that match a reference and penalises those shared with the "
   "source but not the reference; we use the official JFLEG implementation with its four references and 500 "
   "resampling iterations. CoNLL-2014 and BEA-2019 are pre-tokenised and both scorers compare whitespace-separated "
   "tokens, so every system's output is re-tokenised with one tokeniser per benchmark, chosen by how faithfully it "
   "reproduces the references: a rule-based tokeniser reproduces 99.3% of the CoNLL-2014 references (also used for "
   "JFLEG) and spaCy 98.7% of the BEA-2019 references. Because spaCy also splits benchmark tokens that a system left "
   "untouched (*I\u00a0'm* becomes *I\u00a0'\u00a0m*), before scoring we re-join "
   "every run of output tokens that equals the spaCy pieces of an unchanged source token and leave all other tokens as "
   "produced; the rule uses the sources alone, inverts the re-tokenisation exactly on all BEA-2019 sources and is applied "
   "to every system alike (Section <<S:valid>>). The targeted syntactic endpoint CTSEG [@koyama2025] has "
   f"{CT['data']['sentences']:,} sentences for {CT['data']['items']} grammar items of CEFR levels A1 to B2, tokenised and "
   "corrected like BEA-2019 and scored with the M² scorer (only scores are released, as its licence requires).")
assert CT["data"]["items_loaded"] == CT["data"]["items"] == 263 and CT["selftest"]["not_restored"] == 0

# ---------------------------------------------------------------- 4. System and analysis plan
H1("System and analysis plan", "method")
FIG("pipe", "Overview of the primary system: filtered synthetic data with identity pairs, two training stages, decoding "
            "with a confidence threshold, and evaluation", P_ / "figures/figure1_r4.png")
H2("Training", "train")
ES = AF["stage1_examples_seen"]; NPS1 = RF[1]["train|nplus_s1"]
N_CK = int(re.search(r"checkpoint-(\d+)", ES["N (no identity pairs) manifest"]["best_checkpoint"]).group(1))
PF("We fine-tune flan-t5-small [@chung2024; @flant5card] (77M parameters), prefixing every input with “Correct the "
   "grammar in this sentence: ”. Inputs and targets are truncated to 128 sub-word tokens, and each source word of an "
   "edited training pair is dropped with probability 0.05. Stage 1 trains for one epoch with AdamW (learning rate "
   "3×10^{−4}, weight decay 0.01, label smoothing 0.1, cosine schedule with 6% warm-up) at a global batch of 128 "
   "(16 per device, 4 accumulation steps, 2 GPUs) in fp16 and keeps the checkpoint with the lowest loss on the "
   "25,000-pair validation split, evaluated every 2,500 steps and at the last step. The primary system adds identity pairs: 15% of the "
   f"training split (172,500 targets) is added as target-to-target pairs without source dropout, giving "
   f"{S1['train_rows']:,} stage-1 examples and {S1['steps']:,} optimiser steps (8,985 without identity pairs). The "
   f"retained checkpoints saw all {S1['train_rows']:,} examples with identity pairs (last step) and {N_CK * 128:,} without "
   f"them (step {N_CK:,}). Stage 2 "
   f"fine-tunes the stage-1 model on the {WI['train_pairs']:,} learner pairs for three epochs at learning rate "
   f"1×10^{{−4}} and a global batch of 64 (16 per device, 2 accumulation steps, 2 GPUs), i.e. "
   f"{S2['steps'] // 3} updates per epoch and {S2['steps']:,} in total, and keeps the checkpoint with the lowest holdout "
   "loss among the three epoch ends. Stage-2 seeds are 42, 1337 and 2024; the release lists every setting.")
assert S1["train_rows"] == 1_322_500 and S1["steps"] == math.ceil(1_322_500 / 128) and S2["steps"] == 3 * math.ceil(WI["train_pairs"] / 64)
assert N_CK == 7500 and ES["N+"]["retained_checkpoint"] == ES["N+"]["planned_steps"] == S1["steps"]
H2("Decoding and confidence threshold", "decode")
PF("Outputs are decoded by beam search (5 beams, length penalty 0.7, no repeated trigram). A guarded refinement pass "
   "re-decodes every edited output and accepts the second output only if it differs from the first by at most three "
   "word-level changes. A confidence threshold then reverts edits the model is unsure of. For an input x and an output "
   "y = (y_{1}, …, y_{|y|}), whose last token is the end-of-sequence token that the T5 tokeniser appends and whose "
   "padding positions are excluded, the length-normalised log-likelihood under teacher forcing is")
EQ(r"\ell(y\mid x)=\frac{1}{|y|}\sum_{t=1}^{|y|}\log p_{\theta}\left(y_{t}\mid y_{<t},x\right)", "ell")
PF("where the instruction prefix is prepended to x. For an output ŷ ≠ x, the confidence margin compares the "
   "output with copying the input unchanged, and the final output ỹ keeps the edit only if the margin reaches τ:")
EQ(r"m(x,\hat{y})=\ell(\hat{y}\mid x)-\ell(x\mid x)", "margin")
EQ(r"\tilde{y}=\begin{cases}\hat{y}, & m(x,\hat{y})\ge\tau\\ x, & \text{otherwise}\end{cases}", "revert")
PF("τ is chosen on the "
   "essay-level holdout from {none, 0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5} by edit-level " + F05 + "; τ = 0 was "
   f"selected in all {len(TAU_SEL)} stage-2 runs of Table <<T:runs>>, including the budget, matched-update and "
   "deduplicated runs (the release manifest lists each selection), so an edit is kept only if the model finds it at "
   "least as likely as the unchanged input.")
H2("Primary system, ablations and statistics", "plan")
PF("**Primary system.** The configuration with identity pairs, both training stages, length penalty 0.7, refinement and "
   "the holdout-tuned threshold was fixed before the blind BEA-2019 test set was first used, and each of its three "
   "stage-2 seeds was submitted once before and once after the scoring correction of Section <<S:valid>> (CodaBench "
   f"submissions {IDS_OLD[0]} to {IDS_OLD[2]} and {IDS[0]} to {IDS[2]}). The comparators and the deduplicated runs were "
   "likewise produced with fixed settings and submitted once before and once after the correction (identifiers in the "
   "release); no variant was selected on blind-test scores, and among the ablations only deduplication was evaluated on "
   "the blind test. Replacing the primary system by a better-scoring ablation would select it on test data, so we "
   "keep it even where an ablation favours the alternative (Section <<S:abl>>).")
PB("**Ablations.** Each contrast changes one factor (Table <<T:runs>>). Training factors are retrained: the learner-data "
   "stage (each stage-2 model against its own stage-1 initialisation), identity pairs (stage 1 with and without them, "
   "each followed by the same stage 2) and the filtering policy (stage 1 on each sample). Stage-1 contrasts have one "
   "seed pair per stage-1 seed (42 and 1337; the N+ control seed 42 only) and are decoded without the threshold. Stage-2 contrasts pair the three stage-2 seeds trained on the seed-42 "
   "stage-1 checkpoints (shared by all P seeds and the budget and deduplicated runs, and by all N seeds); the "
   "learner-stage and identity contrasts add a pair on stage-1 seed 1337 (four pairs) and the threshold contrast pools "
   "the P and N pairs (six). Because identity pairs also add updates (10,333 against 8,985), the control N+ keeps the "
   "primary stage-1 data and update count but adds the 172,500 sampled pairs as source-to-target pairs instead. "
   "Decoding factors (threshold, refinement and length penalty) reuse one checkpoint and are exactly paired (three pairs "
   "for refinement, one for the length penalty).")
PB("**Statistics.** For systems A and B scored on the same n sentences we draw 2,000 bootstrap resamples of the "
   "sentences [@koehn2004], recompute corpus " + F05 + " from resampled per-sentence edit counts, which reproduce the "
   "official totals exactly, and report the observed difference with its 95% percentile interval; the two-sided p is "
   "twice the smaller share of resampled differences on either side of zero. When a contrast has k seed pairs "
   "(A_{j}, B_{j}), every resample uses the same sentences for all pairs and the statistic is the mean paired difference")
EQ(r"\Delta=\frac{1}{k}\sum_{j=1}^{k}\left[F_{0.5}(A_{j})-F_{0.5}(B_{j})\right]", "delta")
PF("so the interval reflects test-set variability around the seed-averaged effect; sentences are resampled, essays and "
   "seeds are not, and training variability is reported as the standard deviation across seeds. Zero differences count "
   "in both tails. With B = 2,000 resamples the two-sided p moves in steps of 0.001; when no resample crosses zero we "
   "report p < 0.001, and for Holm-adjusted values (each table is one family) we then report only significance, because "
   "the adjustment multiplies this resolution limit. Intervals are "
   "marginal: Holm governs only the significance marks, so an interval that excludes zero can belong to a comparison "
   "that is not significant after adjustment. Replacing p by the add-one estimate 2(k + 1)/(B + 1), with k the smaller "
   "tail count, %%ADD1%% Resampling whole essays instead of sentences (%%ESSAY%%) %%ESSAYRES%% An effect is negligible "
   "only when its 90% interval lies inside (−0.01, 0.01) " + F05 + ", the "
   "two one-sided tests procedure at α = 0.05 [@schuirmann1987] (not adjusted for multiplicity), and inconclusive when "
   "the interval neither excludes zero nor lies inside the margin. The margin was set after the first results of this "
   "design were seen, not in advance: it is about "
   f"{MARGIN / PRIM['bea_dev'][1]:.0f} times the seed standard deviation of the primary system on BEA-2019 development "
   f"({PRIM['bea_dev'][1]:.4f}) and about a sixth of its gap to a same-size model trained on more human data "
   "(Section <<S:main>>); %%MARGINSENS%% The official JFLEG GLEU is not decomposable by sentence, so for JFLEG we report means only.")
assert 5.5 < MARGIN / PRIM["bea_dev"][1] < 7.5
SEED_RUNS = {tag: next(d[f"train|{tag}"] for d in list(RE.values()) + list(RF.values()) if f"train|{tag}" in d)
             for tag in ("final_e42", "final_e1337", "final_e2024", "nogate_e42", "nogate_e1337", "nogate_e2024", "noedit_s1337_e1337",
                         "clean_s1337_e1337", "final_curve25", "final_curve50", "final_curve25_s1337", "final_curve25_s2024",
                         "final_curve50_s1337", "final_curve50_s2024", "nplus_e42", "nplus_e1337", "nplus_e2024", "dedup_e42",
                         "dedup_e1337", "dedup_e2024")}
SECOND = sorted(t for t, v in SEED_RUNS.items() if int(v["best_checkpoint"].rsplit("-", 1)[1]) < v["steps"])
assert SECOND == ["final_curve25", "final_e2024", "nplus_e2024"], SECOND
TAB("runs", "Runs behind every contrast. B: beam search (5 beams, length penalty 0.7); R: refinement; τ: confidence "
    "threshold (0 unless stated). Stage-1 checkpoints: lowest validation loss; stage-2 checkpoints: lowest holdout loss, "
    "the third epoch in every run except P seed 2024, N+ seed 2024 and P25 seed 42 (second epoch)",
    [700, 2350, 1500, 2700, 2496], [
    ["Run", "Stage 1: sample, identity pairs, seed", "Stage-1 checkpoint", "Stage 2: learner data, seeds", "Decoding (contrasts)"],
    ["P (primary)", "filtered, 172,500, 42", f"step {S1['steps']:,} (last)", f"essay split, {WI['train_pairs']:,} pairs; 42, 1337, 2024",
     "B+R+τ (all); also no τ and no R (all seeds); τ grid, greedy, length penalty 1.0 (seed 42)"],
    ["N", "filtered, none, 42", "step 7,500 of 8,985", "as P; 42, 1337, 2024", "B+R+τ, B+R (identity, threshold, filtering)"],
    ["N+", "filtered, sampled pairs as edits, 42", f"step {NPS1['steps']:,} (last)",
     "as P; 42, 1337, 2024", "B+R+τ, B+R (matched updates)"],
    ["P′", "filtered, 172,500, 1337", f"step {RE[3]['train|noedit_s1337']['steps']:,} (last)", "as P; 1337",
     "B+R+τ, B+R (learner stage, identity)"],
    ["N′", "filtered, none, 1337", "step 8,985 (last)", "as P; 1337", "B+R+τ, B+R (identity, filtering)"],
    ["U, U′", "unfiltered, none, 42 / 1337", "step 8,985 (last)", "none", "B+R (filtering)"],
    ["P25, P50", "stage 1 of P", "–", f"25% / 50% of the essays ({WI['budget_train_pairs']['25']:,} / "
     f"{WI['budget_train_pairs']['50']:,}); 42, 1337, 2024", "B+R+τ (learner-data budget)"],
    ["D", "stage 1 of P", "–", f"P minus {DEDUP['dropped']} pairs matching BEA-2019 ({DEDUP['kept']:,}); 42, 1337, 2024",
     "B+R+τ (deduplication)"]], wide=True, sz=15)
assert NPS1["steps"] == S1["steps"] and RN["train|nogate_s1"]["best_checkpoint"].endswith("checkpoint-7500")
assert RA["train|clean_s1337"]["best_checkpoint"].endswith("-8985") and all(RAN[f"train|noisy_{s}"]["best_checkpoint"].endswith("-8985") for s in ("s42", "s1337"))

# ---------------------------------------------------------------- 5. Results
H1("Results and discussion", "res")
H2("Main results", "main")
qa, qb = T6["final_vs_qwen_fourshot|bea_dev"], T6["final_vs_qwen_fourshot|conll"]
ca, cb = T6["final_vs_coedit_large|bea_dev"], T6["final_vs_coedit_large|conll"]
ga, gb = T6["final_vs_gec_t5_small|bea_dev"], T6["final_vs_gec_t5_small|conll"]
ba, bb = T6["final_vs_gec_t5_base|bea_dev"], T6["final_vs_gec_t5_base|conll"]
ta, tb = GV["bea_dev"], GV["conll"]
FAM3 = [qa, qb, ca, cb, ga, gb, ba, bb, ta, tb]
_h3 = family("main", [(id(r), r) for r in FAM3]); H3D = _h3
assert all(H3D[id(r)] < 0.001 for r in (qa, qb, ga, gb, ba, bb, ta, tb)) and H3D[id(ca)] < 0.05 and H3D[id(cb)] < 0.05
OURS_CONLL_P = st.mean(S[n]["conll"]["P"] for n in FIN); OURS_CONLL_R = st.mean(S[n]["conll"]["R"] for n in FIN)
assert S[QWEN]["conll"]["R"] > OURS_CONLL_R and S[QWEN]["conll"]["P"] < OURS_CONLL_P     # the gap is precision, not recall
BTS = lambda k: BTC[k]["F05"]
assert BTS("coedit-large") < TESTM < BTS("gec-t5-small-clang8") < BTS("gec-t5-base-clang8") < BTS("gector-roberta-base-5k") and BTS("qwen2.5-1.5b_fourshot") < BTS("coedit-large")
AUTH = {"gec-t5-small-clang8": 67.17, "gec-t5-base-clang8": 70.32, "gector-roberta-base-5k": 71.2}   # authors' READMEs (blind test)
assert max(abs(BTS(k) - v) for k, v in AUTH.items()) < 0.15
GL = GK["latency"]; LP_F = DEP["beam+refine+tau0 (primary)"]["cost_T4"]
PF(f"Table <<T:main>> summarises the primary system and the systems scored under the same protocol. Over three stage-2 "
   f"seeds the primary system reaches {F05} = {TEST_STR} on the blind BEA-2019 test set (P {pct(st.mean(TEST_P))}, "
   f"R {pct(st.mean(TEST_R))}), {pm(FIN, 'bea_dev')} on BEA-2019 development and {pm(FIN, 'conll')} on "
   "CoNLL-2014. The corrected gec-t5 and "
   f"GECToR blind-test scores agree with their authors' to within {math.ceil(max(abs(BTS(k) - v) for k, v in AUTH.items()) * 10) / 1000:.3f}, "
   "but blind-test differences carry no interval. Paired comparisons use "
   "BEA-2019 development and CoNLL-2014, as one Holm family. Our system outperforms Qwen2.5-1.5B-Instruct [@qwen2024] "
   f"with four in-context examples from the W&I+LOCNESS training pairs by {sg(qa['delta'])} on BEA-2019 development (95% CI "
   f"{ci(qa)}) and {sg(qb['delta'])} on CoNLL-2014 ({ci(qb)}). The language model edits "
   f"{ed(QWEN, 'conll'):.0f}% of the CoNLL-2014 sentences against {ED_OURS['conll']:.0f}% for our system, with precision "
   f"{S[QWEN]['conll']['P']:.3f} against {OURS_CONLL_P:.3f} and recall {S[QWEN]['conll']['R']:.3f} against "
   f"{OURS_CONLL_R:.3f}: over-correction, not missed errors, explains the gap.")
PB(f"CoEdIT-large [@raheja2023], an instruction-tuned FLAN-T5-large editor ten times larger, scores below our system on "
   f"BEA-2019 development ({sg(ca['delta'])}, {ci(ca)}; Holm-adjusted {pv2(H3D[id(ca)])}) and on the blind test, but "
   f"above it on CoNLL-2014 ({sg(cb['delta'])}, {ci(cb)}; Holm-adjusted {pv2(H3D[id(cb)])}) and on JFLEG. Its training data include "
   "NUCLE, the training corpus of the CoNLL-2014 shared task [@dahlmeier2013], and its model card lists JFLEG among its "
   "training datasets, so its CoNLL-2014 and JFLEG scores may not be held-out estimates in the same sense as ours. "
   f"gec-t5-small-clang8 [@gect5card], a model of the same size trained on {CLANG8:,} human-corrected cLang-8 pairs "
   "[@rothe2021], its 248M-parameter sibling and the GECToR tagger [@omelianchuk2020; @gectorcard] "
   "score higher on every endpoint, significantly on BEA-2019 development and CoNLL-2014 after Holm adjustment, and "
   f"GECToR has {LP_F['lat_median_ms'] / GL['lat_median_ms']:.0f} times lower batch-1 latency (Section <<S:dial>>). Their checkpoints "
   "were selected on BEA-2019 development, so their development scores are not held-out. The gaps are associations, not causal "
   f"estimates: besides about {HUMAN_RATIO:.0f} times more human training data, the gec-t5 models start from T5 v1.1 "
   "rather than FLAN-T5 and have no synthetic stage, and GECToR tags rather than generates.")
def row_sys(label, params, hd, sysname, test="–", ctseg="–", c4=True, jf=True):
    g = lambda b: f"{F(sysname, b):.3f}" if b in S[sysname] else "–"
    return [label, params, hd, test, g("bea_dev"), g("conll"), g("jfleg") if jf else "–", ctseg, g("c4") if c4 else "–"]
ctf = lambda k: f"{CTS[k]['overall']['F05']:.3f}"
TAB("main", "Official-scorer " + F05 + " (JFLEG: GLEU) on identical splits and tokenisation. Test: blind BEA-2019 test "
    "(corrected submissions); Dev: BEA-2019 development; CTSEG: targeted syntactic benchmark; C4: in-domain subset; "
    "Human data: human-annotated GEC training pairs. Primary system: mean ± standard deviation over three stage-2 "
    "seeds; stage 1 only: decoded like the primary system (Table <<T:abl>> decodes stage-1 contrasts without τ). "
    "† includes NUCLE, Lang-8 and W&I+LOCNESS [@raheja2023]; ‡ cLang-8 [@rothe2021]; § two fine-tuning stages "
    f"({GECTOR_DATA[1] / 1e6:.2f}M and {GECTOR_DATA[2] / 1e6:.2f}M pairs) after {GECTOR_DATA[0] / 1e6:.1f}M synthetic pairs [@gectorcard]", [2000, 700, 946, 1000, 1000, 1000, 1000, 1100, 1000], [
    ["System", "Params", "Human data", "Test", "Dev", "CoNLL", "JFLEG", "CTSEG", "C4"],
    ["Do nothing", "–", "–", "–", "0.000", "0.000", f"{JF_DN:.3f}", "–", "0.000"],
    row_sys("Qwen2.5-1.5B-Instruct, 4-shot", "1.5B", "4 (in-context)", QWEN, tst("qwen2.5-1.5b_fourshot"), ctf("qwen2.5-1.5b_fourshot")),
    row_sys("CoEdIT-large", "783M", "mixture†", CED, tst("coedit-large"), ctf("coedit-large")),
    row_sys("gec-t5-small-clang8", "77M", "2.37M‡", G5S, tst("gec-t5-small-clang8"), ctf("gec-t5-small-clang8")),
    row_sys("gec-t5-base-clang8", "248M", "2.37M‡", G5B, tst("gec-t5-base-clang8"), ctf("gec-t5-base-clang8")),
    row_sys("GECToR, RoBERTa-base", f"{GL['params_M']:.0f}M", f"{(GECTOR_DATA[1] + GECTOR_DATA[2]) / 1e6:.2f}M§", GEC, tst("gector-roberta-base-5k"), ctf("gector-roberta-base-5k")),
    row_sys("Ours, stage 1 only", "77M", "0", "final_stage1"),
    ["**Ours, primary**", "77M", f"{WI['train_pairs'] / 1e6:.2f}M", TEST_STR, pm(FIN, "bea_dev"), pm(FIN, "conll"),
     pm(FIN, "jfleg"), f"{CT_OURS['F05'][0]:.3f} ± {CT_OURS['F05'][1]:.3f}", pm(FIN, "c4")]], wide=True, sz=15)
assert all(F(n, "c4") > 0 for n in FIN) and "c4" not in S[QWEN] and "jfleg" not in S[QWEN]

H2("Which design choices matter?", "abl")
def mean_arm(pairs, b, side, mask=False):
    if mask: return st.mean(UNCONT["absolute"][p[side]]["F05"] for p in pairs)     # in-domain, uncontaminated pairs only
    return st.mean(F(p[side], b) for p in pairs)
ABL = [("Learner-data stage (4)", HS), ("Identity pairs, after stage 2 (4)", ID2), ("Identity pairs, stage 1 only (2)", ID1),
       ("Identity pairs vs. N+, stage 1 (1)", {b: flip(NP1[b]) for b in NP1}),
       ("Identity pairs vs. N+, after stage 2 (3)", {b: flip(NP2[b]) for b in NP2}),
       ("Threshold τ = 0 vs. none (6)", TH), ("Refinement vs. none (3)", RFN), ("Length penalty 0.7 vs. 1.0 (1)", LP),
       ("Filtering policy, stage 1 (2)", {"c4": CLC4["cleaning_pooled"], "bea_dev": CLL["bea_dev"], "conll": CLL["conll"]}),
       ("Deduplicated learner data (3)", DD)]
I_FILT = 8
cells = [(i, b, rec[b]) for i, (_, rec) in enumerate(ABL) for b in ("c4", "bea_dev", "conll")]
HADJ = family("abl", [((i, b), r) for i, b, r in cells])
TH_CONLL_ADD1 = holm([add_one(r) for _, _, r in cells])[[(i, b) for i, b, _ in cells].index((5, "conll"))]
def abl_cell(i, b, r):
    mask = (b == "c4" and i == I_FILT)
    a_, b_ = mean_arm(r["pairs"], b, 0, mask), mean_arm(r["pairs"], b, 1, mask)
    assert abs((a_ - b_) - r["delta"]) < 6e-4, (i, b, a_ - b_, r["delta"])
    mk = "*" if HADJ[(i, b)] < 0.05 else ("≈" if negligible(r) else "")
    if any(f[0] == "abl" and f[1] == (i, b) for f in ADD1_FLIPS): mk += "†"
    return f"{a_:.3f} / {b_:.3f}\n{sg(r['delta'])}{mk} [{short(r['ci95'][0])}, {short(r['ci95'][1])}]"
def jf_cell(rec):
    pairs = rec["bea_dev"]["pairs"]
    if not all("jfleg" in S[a] and "jfleg" in S[x] for a, x in pairs): return "–"
    a_, b_ = st.mean(F(a, "jfleg") for a, _ in pairs), st.mean(F(x, "jfleg") for _, x in pairs)
    return f"{a_:.3f} / {b_:.3f}\n{sg(a_ - b_)}"
abl_rows = [["Contrast (seed pairs)", "In-domain C4", "BEA-2019 dev", "CoNLL-2014", "JFLEG (GLEU)"]]
for i, (label, rec) in enumerate(ABL):
    abl_rows.append([label] + [abl_cell(i, b, rec[b]) for b in ("c4", "bea_dev", "conll")] + [jf_cell(rec)])
TAB("abl", "One-factor ablations. Each cell gives the score with the factor / without it (mean over seed pairs) and, "
    "below, the mean paired difference with its 95% bootstrap interval. * Holm-adjusted p < 0.05 within the table; "
    "† not significant with the add-one p estimate (borderline); ≈ 90% interval inside ±0.01 (negligible); unmarked: "
    "inconclusive. JFLEG: means only. N+: matched-update control "
    "(Section <<S:plan>>). The filtering "
    f"contrast is scored in domain on the {UNCONT['pairs_kept']} test pairs absent from both training splits. Runs: "
    "Table <<T:runs>>", [2246, 1875, 1875, 1875, 1875], abl_rows, wide=True, sz=15)
assert all(x < 0 for b in ("c4", "bea_dev", "conll") for x in ID2[b]["per_pair_delta"]) and len(ID2["c4"]["per_pair_delta"]) == 4
PF(f"Table <<T:abl>> lists every contrast with the absolute scores of both arms. The learner-data stage dominates: "
   f"averaged over four seed pairs it raises BEA-2019 development {F05} by {sg(HS['bea_dev']['delta'])} ({ci(HS['bea_dev'])}) "
   f"and CoNLL-2014 by {sg(HS['conll']['delta'])} ({ci(HS['conll'])}), "
   f"while the in-domain score falls by {abs(HS['c4']['delta']):.3f}, a forgetting effect that makes the best checkpoint "
   "domain-specific.")
assert HADJ[(3, "bea_dev")] < 0.05 and negligible(NPN1["bea_dev"]) and negligible(NP2["bea_dev"]) and HADJ[(4, "c4")] < 0.05
PB(f"Identity pairs, which the primary system contains, do not help. After stage 2 all twelve paired differences are "
   f"negative: in domain {sg(ID2['c4']['delta'])} (significant after Holm adjustment), on BEA-2019 development "
   f"{sg(ID2['bea_dev']['delta'])}, inside the ±0.01 margin, and on CoNLL-2014 {sg(ID2['conll']['delta'])}, which is "
   f"inconclusive (90% interval {ci(ID2['conll'], 'ci90')}); at stage 1 they cost more (Table <<T:abl>>). The "
   f"matched-update control N+ (stage-1 seed 42), trained for the same {S1['steps']:,} updates, beats P at stage 1 on all "
   f"three endpoints and matches N on BEA-2019 development ({sg(NPN1['bea_dev']['delta'])}, 90% interval "
   f"{ci(NPN1['bea_dev'], 'ci90')}), although N's retained checkpoint saw fewer examples: for this seed, the stage-1 cost "
   f"comes from the identity targets rather than from the number of updates. After stage 2, P trails N+ by {abs(NP2['bea_dev']['delta']):.3f} on "
   f"BEA-2019 development (inside the margin) and {abs(NP2['c4']['delta']):.3f} in domain. We keep identity pairs in the "
   "primary system because its configuration was fixed in advance, but they should be omitted in practice.")
PB(f"The threshold is the only decoding factor that matters: it improves {F05} in all 18 paired comparisons, by "
   f"{sg(TH['bea_dev']['delta'])} on BEA-2019 development ({ci(TH['bea_dev'])}), {sg(TH['conll']['delta'])} on CoNLL-2014 "
   f"({ci(TH['conll'])}; Holm-adjusted {pv2(HADJ[(5, 'conll')])}, or {_r(TH_CONLL_ADD1, 3):.3f} with the add-one "
   f"estimate: borderline) and {sg(TH['c4']['delta'])} in domain, while on JFLEG, whose fluency references reward more extensive rewriting, it "
   f"lowers GLEU slightly in every pair (mean {sg(st.mean(TH_JF))}). Refinement and the length penalty are negligible on "
   f"the three {F05} endpoints (largest absolute difference "
   f"{max(abs(r[b]['delta']) for r in (RFN, LP) for b in ('c4', 'bea_dev', 'conll')):.3f}); on JFLEG refinement raises "
   f"GLEU by {min(RF_JF):.3f} to {max(RF_JF):.3f} in its three seed pairs (no interval) and the length penalty was not "
   "tested.")
cs42, cs1337 = CLS[("cleaning_nogate_stage1", "conll")], CLS[("cleaning_clean_s1337", "conll")]
PB(f"The filtering policy of Section <<S:synth>> leaves the in-domain score ({sg(CLC4['cleaning_pooled']['delta'])}, 90% "
   f"interval {ci(CLC4['cleaning_pooled'], 'ci90')}) and BEA-2019 development ({sg(CLL['bea_dev']['delta'])}, "
   f"{ci(CLL['bea_dev'], 'ci90')}) unchanged within the margin; on CoNLL-2014 it is inconclusive and seed-dependent "
   f"({sg(cs1337['delta'])} with stage-1 seed 1337, {sg(cs42['delta'])} with seed 42).")
# overlap: the main development comparisons without the 89 matching sentences, and the deduplicated rerun
TN = {r["name"]: r for r in R5["T3n5"]}; TA_ = {r["name"]: r for r in R5["T3all5"]}          # round 5: all 14, with the pairs of Tables 2-4
assert set(TN) == set(TA_) and len(TN) == 14 and [sum(r["table"] == t for r in TN.values()) for t in ("T2", "T3", "T4")] == [5, 7, 2]
NO_DMAX = max(abs(TN[k]["delta"] - TA_[k]["delta"]) for k in TN); assert NO_DMAX < 0.00135
assert all((TN[k]["ci95"][0] > 0) == (TA_[k]["ci95"][0] > 0) and (TN[k]["ci95"][1] < 0) == (TA_[k]["ci95"][1] < 0) for k in TN)
NOV = AF["bea_dev_nonoverlap"]
def _hyp(path, col): return [r[col] for r in csv.DictReader(open(path, encoding="utf-8"))]
csv.field_size_limit(10 ** 9)
_keep = set(OV4["bea2019_dev_nonoverlap_indices"]); _ov = [i for i in range(4384) if i not in _keep]; assert len(_ov) == OD["any"]
_outs = [_hyp(R_ / f"E/session1/pred_bea_dev_final_e{s}.csv", "ref1_tau0.0") for s in SEEDS] + \
        [_hyp(R_ / f"F/session2/pred_bea_dev_dedup_e{s}.csv", "ref1_tau0.0") for s in SEEDS]
OV_IDENT = all(" ".join(o[i].split()) == " ".join(_outs[0][i].split()) for o in _outs for i in _ov)
assert OV_IDENT
PB(f"**Overlap.** Fourteen BEA-2019 development comparisons in Tables <<T:main>>, <<T:abl>> and <<T:budget>> involve a stage-2 "
   f"model: five with comparators, seven ablations and two budget steps. Without the {OD['any']} development sentences that match a "
   f"training source, each changes by at most {NO_DMAX:.4f}, and no 95% interval changes whether it excludes zero; on the remaining "
   f"{NOV['sentences']:,} sentences the primary system "
   f"scores {min(NOV['absolute'][n]['F05'] for n in FIN):.3f} to {max(NOV['absolute'][n]['F05'] for n in FIN):.3f}. Retraining "
   f"stage 2 without the {DEDUP['dropped']} matching training pairs is negligible on all three {F05} endpoints "
   f"(BEA-2019 development {sg(DD['bea_dev']['delta'])}, 90% interval {ci(DD['bea_dev'], 'ci90')}) and scores "
   f"{DED_STR} on the blind test against {TEST_STR}. No exact match then remains, and "
   f"{sum(_left['bea2019_dev']['evaluation_sentences'].values())} development and {sum(_left['bea2019_test']['evaluation_sentences'].values())} "
   f"test sentences keep a weaker one. On the {OD['any']} matching development sentences "
   "the deduplicated models produce exactly the outputs of the primary models.")

H2("Learner-data budget", "budget")
_bn = {"25%": ["E/final_curve25"] + [f"F/final_curve25_s{x}" for x in SEEDS[1:]], "50%": ["E/final_curve50"] + [f"F/final_curve50_s{x}" for x in SEEDS[1:]], "100%": FIN}
BC = {k: {b: dict(zip(("mean", "sd"), msd(_bn[k], b))) for b in ("bea_dev", "conll", "jfleg", "c4")} for k in _bn}          # round 5: from exact values
for k in BC:
    for b in BC[k]: assert all(abs(BC[k][b][q] - AF["budget_curve_3seeds"][k][b][q]) < 1.01e-4 for q in ("mean", "sd")), (k, b)
BUD = [("25%", WI["budget_train_pairs"]["25"], "25%"), ("50%", WI["budget_train_pairs"]["50"], "50%"), ("100%", WI["train_pairs"], "100%")]
FAMB = [B50["c4"], B50["bea_dev"], B50["conll"], B100["c4"], B100["bea_dev"], B100["conll"]]
_hb = family("budget", list(enumerate(FAMB))); BH = [_hb[i] for i in range(len(FAMB))]
TAB("budget", "Learner-data budget: " + F05 + " (JFLEG: GLEU) of the primary configuration trained on nested "
    "subsets of the training essays, stratified by band: mean over stage-2 seeds 42, 1337 and 2024 (standard "
    "deviation ×1,000 in brackets)", [1057, 900, 900, 900, 900], [
    ["Learner data", "Dev", "CoNLL", "JFLEG", "C4"]] +
    [[f"{lab} ({n:,})"] + [f"{BC[k][b]['mean']:.3f} ({1000 * BC[k][b]['sd']:.1f})" for b in ("bea_dev", "conll", "jfleg", "c4")] for lab, n, k in BUD])
assert abs(BC["100%"]["bea_dev"]["mean"] - PRIM["bea_dev"][0]) < 6e-5
PF(f"Table <<T:budget>> trains the primary configuration on 25%, 50% and 100% of the training essays, each with three "
   f"stage-2 seeds. Halving the learner data lowers BEA-2019 development {F05} by {abs(B100['bea_dev']['delta']):.3f} "
   f"(95% CI {ci(B100['bea_dev'])}) and halving it again by a further {abs(B50['bea_dev']['delta']):.3f} "
   f"({ci(B50['bea_dev'])}); on CoNLL-2014 the two halvings cost {abs(B100['conll']['delta']):.3f} and "
   f"{abs(B50['conll']['delta']):.3f} (both significant after Holm adjustment). The gains have not levelled off at "
   "the full budget, and the in-domain score falls as more learner data is used. Each budget is trained for three "
   "epochs on one nested subset, so smaller budgets also receive fewer updates. The curve is consistent with, but does "
   "not establish, the amount of human data as the cause of the gec-t5 "
   "advantage of Section <<S:main>>.")
assert BC["25%"]["c4"]["mean"] > BC["50%"]["c4"]["mean"] > BC["100%"]["c4"]["mean"]
assert B50["bea_dev"]["delta"] > B100["bea_dev"]["delta"] > 0 and all(x < 0.05 for x in BH)

H2("Threshold and deployment candidates", "dial")
EV42 = RE[1]["eval|final_e42"]; GR = KS["tau_grid_seed42"]
assert all(GR[e]["best_tau"] == "0.0" for e in ("c4", "bea_dev", "conll")) and GR["jfleg"]["best_tau"] == "none"
TG = {r["name"]: r for r in AF["tables"]["TF_tau_grid_bea_dev_s42"]}; assert all(r["p_holm"] < 0.05 and r["delta"] < 0 for r in TG.values())
TD = {r["name"]: r for r in AF["tables"]["TF_deploy_bea_dev_s42"]}
family("deploy", list(TD.items())); family("grid", list(TG.items()))
assert ADD1_FLIPS == [("abl", (5, "conll"), HADJ[(5, "conll")], TH_CONLL_ADD1)], ADD1_FLIPS     # the text below names this case
CFG = [("greedy", "Greedy"), ("greedy+tau0", "Greedy + τ"), ("beam", "Beam"), ("beam+tau0", "Beam + τ"), ("beam+refine+tau0 (primary)", "**Beam + ref. + τ (primary)**")]
LAT_C = [("gec-t5-small (beam 5)", G5S, LAT["gotutiyan/gec-t5-small-clang8 (beam 5)"]), ("gec-t5-base (beam 5)", G5B, LAT["gotutiyan/gec-t5-base-clang8 (beam 5)"]),
         ("CoEdIT-large (greedy)", CED, LAT["grammarly/coedit-large (greedy)"]), ("Qwen2.5-1.5B, 4-shot", QWEN, LAT["Qwen/Qwen2.5-1.5B-Instruct, 4-shot greedy"]),
         ("GECToR (5 iterations)", GEC, GL)]
def lat_cells(c): return [f"{c['lat_median_ms']:.0f}", f"{c['throughput_sent_s_b32']:.1f}", f"{c['peak_mem_MB']:,.0f}"]
drows = [["System (seed 42 for ours)", "Dev P", "Dev R", "Dev " + F05, "Edited (%)", "C4 harm (%)", "CoNLL", "ms", "Sent./s", "MB"]]
for k, lab in CFG:
    v = DEP[k]; b = v["bea_dev"]
    drows.append([lab, f"{b['P']:.3f}", f"{b['R']:.3f}", f"{b['F05']:.3f}", f"{b['edited_pct']:.1f}", f"{v['c4']['harm']:.1f}",
                  f"{v['conll']['F05']:.3f}"] + lat_cells(v["cost_T4"]))
for lab, sy, c in LAT_C:
    drows.append([lab, f"{S[sy]['bea_dev']['P']:.3f}", f"{S[sy]['bea_dev']['R']:.3f}", f"{F(sy, 'bea_dev'):.3f}",
                  f"{ed(sy, 'bea_dev'):.1f}", "–", f"{F(sy, 'conll'):.3f}"] + lat_cells(c))
RUNVAR = max(abs(LAT["ours, final pipeline (beam 5 + refinement + threshold)"]["lat_median_ms"] - LP_F["lat_median_ms"]) / LAT["ours, final pipeline (beam 5 + refinement + threshold)"]["lat_median_ms"],
             abs(LAT["ours, greedy single pass"]["lat_median_ms"] - DEP["greedy"]["cost_T4"]["lat_median_ms"]) / LAT["ours, greedy single pass"]["lat_median_ms"])
TAB("dial", "Deployment candidates and comparators: BEA-2019 development P, R, " + F05 + " and share of sentences edited; "
    "in-domain share of harmful outputs; CoNLL-2014 " + F05 + "; cost on one NVIDIA T4 GPU (first 300 CoNLL-2014 "
    "sentences: batch-1 median latency, batch-32 throughput, peak memory). τ = 0; ref.: refinement. Single timing runs "
    f"(ours and the comparators in separate runs): the same configurations differed by up to {100 * RUNVAR:.0f}% between two runs",
    [2046, 760, 760, 760, 820, 820, 760, 640, 700, 680], drows, wide=True, sz=15)
GT = DEP["greedy+tau0"]; BTA = DEP["beam+tau0"]; PR_ = DEP["beam+refine+tau0 (primary)"]
LN = KS["lengths_seed42"]; LB = LN["bea_dev|beam+refine+tau0 (primary)"]
assert TD["greedy_vs_primary"]["p_holm"] < 0.05 and TD["beam_vs_primary"]["p_holm"] < 0.05 and negligible(TD["beam+tau0_vs_primary"])
assert TD["greedy+tau0_vs_primary"]["p_holm"] >= 0.05 and not negligible(TD["greedy+tau0_vs_primary"])
_gp = {t: v["P"] for t, v in GR["bea_dev"]["details"].items() if t != "none"}; P_PEAK = max(_gp, key=_gp.get)
assert P_PEAK not in ("0.0", "0.5")
PF(f"For seed 42 we scored the whole threshold grid on every endpoint: τ = 0 is the "
   f"{F05} optimum on BEA-2019 development, CoNLL-2014 and in domain, every other value is significantly worse on "
   f"BEA-2019 development (Holm family of the eight values; from {sg(TG['tau0.02_vs_tau0']['delta'])} for τ = 0.02), and "
   f"on JFLEG decoding without the threshold is best, by {GR['jfleg']['best_minus_tau0']:.3f} GLEU. Raising τ trades "
   f"recall for safety, while BEA-2019 development precision peaks at τ = {float(P_PEAK):g}: from no threshold to "
   f"τ = 0.2 the in-domain share of harmful outputs falls from {EV42['c4|ref1_taunone']['harm']:.1f}% to "
   f"{EV42['c4|ref1_tau0.2']['harm']:.1f}% and the share of unchanged outputs rises from "
   f"{EV42['c4|ref1_taunone']['unchanged']:.1f}% to {EV42['c4|ref1_tau0.2']['unchanged']:.1f}%. Here an edited output is "
   "harmful when its word-level edit distance to the single in-domain reference exceeds that of the input, and lateral "
   "when the two distances are equal.")
_i = next(k for k, b in enumerate(BLOCKS) if b[0] == "tab" and b[1] == "dial"); assert BLOCKS[_i + 1][0] == "pf"
BLOCKS.append(BLOCKS.pop(_i))                              # Table 5 after the first paragraph, so the 5.4 heading keeps its text
TM = {r["name"]: r for r in R5["T5m"]}; T5S = {k: f"{v['F05']:.3f}" for k, v in R5["T5_scores"].items()}      # matched threshold effects
assert all(T5S[k] == f"{DEP[k]['bea_dev']['F05']:.3f}" for k in ("greedy", "greedy+tau0", "beam", "beam+tau0", "beam+refine+tau0 (primary)"))
assert TM["threshold_greedy"]["p_holm"] < 0.05 and TM["threshold_beam"]["p_holm"] < 0.05 and TM["beam_vs_greedy_no_threshold"]["delta"] < TM["threshold_beam"]["delta"]
assert all(DEP[k + "+tau0"]["bea_dev"]["edited_pct"] < DEP[k]["bea_dev"]["edited_pct"] and DEP[k + "+tau0"]["c4"]["harm"] < DEP[k]["c4"]["harm"] for k in ("greedy", "beam"))
PB(f"Table <<T:dial>> compares the candidate configurations. With the decoder held fixed, the threshold raises BEA-2019 development "
   f"{F05} by {TM['threshold_greedy']['delta']:.3f} for greedy search ({T5S['greedy']} to {T5S['greedy+tau0']}; 95% CI "
   f"{ci(TM['threshold_greedy'])}) and by {TM['threshold_beam']['delta']:.3f} for beam search ({T5S['beam']} to {T5S['beam+tau0']}; "
   f"{ci(TM['threshold_beam'])}); it also lowers the shares of edited sentences and of harmful in-domain outputs (Table <<T:dial>>). "
   f"It matters more than the decoder: beam instead of greedy search adds "
   f"{TM['beam_vs_greedy_no_threshold']['delta']:.3f} without and {TM['beam_vs_greedy_threshold']['delta']:.3f} with the threshold. "
   f"Against the primary configuration (beam search, refinement and threshold), plain greedy search loses "
   f"{abs(TD['greedy_vs_primary']['delta']):.3f} and plain beam search {abs(TD['beam_vs_primary']['delta']):.3f}, partly "
   "because the decoder or refinement also differs. Dropping "
   f"refinement is negligible ({sg(TD['beam+tau0_vs_primary']['delta'])}) and cuts latency from "
   f"{PR_['cost_T4']['lat_median_ms']:.0f} to {BTA['cost_T4']['lat_median_ms']:.0f} ms; greedy decoding with the "
   f"threshold costs {abs(TD['greedy+tau0_vs_primary']['delta']):.3f} (inconclusive, Holm-adjusted over the four "
   f"candidates {pv2(TD['greedy+tau0_vs_primary']['p_holm'])}) at {GT['cost_T4']['lat_median_ms']:.0f} ms and "
   f"{GT['cost_T4']['throughput_sent_s_b32'] / PR_['cost_T4']['throughput_sent_s_b32']:.1f} times the throughput. "
   f"Inputs are short (BEA-2019 development: median {LB['input_tokens_median']} sub-word tokens, 95th percentile "
   f"{LB['input_tokens_p95']}; {LB['inputs_truncated']} of 4,384 truncated at 128 tokens, and "
   f"{LN['conll|beam+refine+tau0 (primary)']['inputs_truncated']} of 1,312 on CoNLL-2014; at most "
   f"{max(v['outputs_at_or_over_max'] for v in LN.values())} outputs per setting reach the 128-token output limit); paragraphs would need sentence "
   "splitting and cost more. These single-run timings indicate relative cost only, not suitability for any "
   "application.")

H2("Human evaluation", "human")
POP0 = HE_MAN["population_by_stratum"]; NPOP0 = HE_MAN["population_edited_sentences"]; SAMP = HE_MAN["sample_by_stratum"]
assert NPOP0 == sum(POP0.values()) == HEF["edited_before_fix"] and sum(SAMP.values()) == 175
_jud = {int(r["bea_dev_index"]): r for r in csv.DictReader(open(P_ / "human_eval_round3/judgments_no_text.csv", encoding="utf-8"))}
assert all(_jud[i]["A_verdict_for_output"] == _jud[i]["B_verdict_for_output"] == "same" for i in HEP["dropped_items_bea_dev_index"])
PE = HEP["estimate"]; PCI = HEP["ci95"]; PST = HEP["per_stratum"]
pc = lambda x: f"{100 * x:.0f}%"; rng_ = lambda k: f"{100 * PCI[k][0]:.0f} to {100 * PCI[k][1]:.0f}%"
PF("Reference-based harm is a weak proxy, because a valid edit that differs from the single reference counts as harmful. "
   f"Both authors therefore judged a stratified random sample of {sum(SAMP.values())} of the {NPOP0:,} BEA-2019 "
   f"development sentences that the primary system (seed 42) edited before the correction: {SAMP['perfect']} whose output equals the reference "
   f"and {SAMP['improved']} each of improved, lateral and harmful outputs, defined as in Section <<S:dial>> against the "
   "first reference annotation. Each item showed the original and the output in random order, with no reference and no indication of which was which, "
   "and with the differing words highlighted in both. For each item the annotators chose which sentence is better "
   "English (either one, or neither) and whether the meaning is the same, independently and before the key was opened. "
   f"After the correction of Section <<S:valid>>, {HEF['artefact_only_sentences']} of the {NPOP0:,} sentences "
   f"({len(HEP['dropped_items_bea_dev_index'])} sampled items, all judged neither better nor worse by both annotators) "
   "differ from the input only by the tokenisation artefact and are excluded, by a rule fixed before the second round "
   f"was returned ({HEP['population']:,} sentences, {HEP['items']} items remain). Rates are the mean of the two "
   "annotators' proportions per stratum, weighted by stratum size, with 95% intervals from 2,000 stratified bootstrap "
   "resamples of items (both answers to an item kept together) that reflect item sampling, not rater variation. Before "
   "the exclusion the estimates were "
   f"{100 * HE['population_estimate_all_edited']['better']:.0f}% better, {100 * HE['population_estimate_all_edited']['same']:.0f}% "
   f"neither and {100 * HE['population_estimate_all_edited']['worse']:.0f}% worse (kappa "
   f"{HE['agreement']['verdict']['cohen_kappa']:.2f}).")
PB(f"The annotators agreed on {HEP['verdict_agreement_pct']:.0f}% of the verdicts (Cohen's kappa {HEP['verdict_kappa']:.2f}, "
   f"95% CI {HEP['verdict_kappa_ci95'][0]:.2f} to {HEP['verdict_kappa_ci95'][1]:.2f}; kappa is low relative to raw "
   "agreement because almost all outputs are judged better, which raises chance agreement) and on "
   f"{HEP['meaning_agreement_pct']:.0f}% of the meaning judgments. Weighted over all edited sentences, an estimated "
   f"{pc(PE['better'])} of the outputs are better than the input (95% CI {rng_('better')}), {pc(PE['same'])} neither "
   f"better nor worse and {pc(PE['worse'])} worse ({rng_('worse')}), and {pc(PE['meaning_kept'])} keep the meaning "
   f"(Table <<T:human>>). Reference distance therefore overstates damage on learner text: the automatic harm class covers "
   f"{100 * HEP['harm_share_of_population']:.0f}% of the edited outputs, but {100 * PE['harm_not_worse']:.0f}% of them "
   f"({100 * PCI['harm_not_worse'][0]:.0f} to {100 * PCI['harm_not_worse'][1]:.0f}%) are judged no worse than the input.")
assert PE["worse"] < PE["better"] and PE["harm_not_worse"] > 0.5 and HEP["meaning_agreement_pct"] == 100.0
M2 = HE2_MAN; IB = M2["items_by_system"]
NUMW = {1: "one", 2: "two", 3: "three"}
if HE2:
    P2 = HE2["primary"]; O2, CM2 = P2["per_system"]["ours"], P2["per_system"]["comparator"]; MT = P2["matched"]
    NR = len(HE2["raters"]); AG2 = P2["agreement"]; PW = list(AG2["pairwise"].values())
    RAW2 = st.mean(x["verdict_agreement_pct"] for x in PW)
    KAP2 = (f"Cohen's kappa {PW[0]['verdict_cohen_kappa']:.2f}, 95% CI {PW[0]['verdict_kappa_ci95'][0]:.2f} to "
            f"{PW[0]['verdict_kappa_ci95'][1]:.2f}") if NR == 2 else (
            f"Fleiss' kappa {AG2['fleiss_kappa_verdict']:.2f}, pairwise Cohen's kappa "
            f"{min(x['verdict_cohen_kappa'] for x in PW):.2f} to {max(x['verdict_cohen_kappa'] for x in PW):.2f}")
    assert NR == 2 or max(x["verdict_cohen_kappa"] for x in PW) < 0.21 and AG2["fleiss_kappa_verdict"] < 0.21   # "slightly"
    EXCL2 = sum(len(v) for v in HE2["artefact_only_items"].values())
    ci2 = lambda d, k: f"{100 * d['ci95'][k][0]:.0f} to {100 * d['ci95'][k][1]:.0f}%"
    pts = lambda x: (MINUS if x < 0 else "+") + f"{abs(100 * x):.0f}"
    assert O2["ci95"]["better"][1] < HEP["ci95"]["better"][0]                      # external intervals outside round 1's
    assert O2["ci95"]["worse"][0] > HEP["ci95"]["worse"][1] and O2["ci95"]["meaning_kept"][1] < HEP["ci95"]["meaning_kept"][0]
    assert MT["better_share_diff_ci95"][0] < 0 < MT["better_share_diff_ci95"][1]  # systems not distinguishable
    PB(f"Because both annotators are authors, blinding the assignment does not make their judgments independent of the "
       f"study. A second round therefore uses outside raters and adds a comparator: "
       f"a simple random sample of {M2['sample_sentences']} further development sentences edited by our system or by "
       f"gec-t5-small-clang8 gives {M2['items']} items ({IB['ours']} outputs of ours, {IB['comparator']} of gec-t5-small, "
       f"{M2['sentences_edited_by_both']} sentences edited by both), judged blind to the system by {NUMW[NR]} external "
       f"lecturers not involved in the study{' (a third sheet was not returned in time)' if HE2['raters_pending'] else ''}; {EXCL2} artefact-only "
       f"items are excluded by the same rule. They judge an estimated {pc(O2['better'])} of our edited outputs better "
       f"than the input (95% CI {ci2(O2, 'better')}), {pc(O2['same'])} neither and {pc(O2['worse'])} worse "
       f"({ci2(O2, 'worse')}), and {pc(O2['meaning_kept'])} as keeping the meaning, against {pc(CM2['better'])}, "
       f"{pc(CM2['same'])} and {pc(CM2['worse'])} for gec-t5-small (Table <<T:human>>). On the {MT['sentences']} "
       f"sentences edited by both systems the share judged better is {pc(MT['ours_better_share'])} for ours and "
       f"{pc(MT['comparator_better_share'])} for gec-t5-small (difference {pts(MT['better_share_diff_ours_minus_comparator'])} "
       f"points, {pts(MT['better_share_diff_ci95'][0])} to {pts(MT['better_share_diff_ci95'][1])}), so the two systems are "
       f"not distinguishable. The external estimates are less favourable than the author ratings of round 1, outside their intervals "
       f"({pc(PE['better'])} better, {pc(PE['worse'])} worse, {pc(PE['meaning_kept'])} meaning kept), and the external "
       f"raters agree only slightly ({'mean pairwise ' if NR > 2 else ''}raw agreement {RAW2:.0f}%, {KAP2}); the author ratings are therefore best read as an "
       "upper bound.")
else:
    PB(f"Because both annotators are authors, blinding the assignment does not make their judgments independent of the "
       f"study. A second round is therefore rated by three external lecturers not involved in the study and adds a "
       f"comparator: a simple random sample of "
       f"{M2['sample_sentences']} further development sentences edited by our system or by gec-t5-small-clang8 gives "
       f"{M2['items']} items ({IB['ours']} outputs of ours, {IB['comparator']} of gec-t5-small, "
       f"{M2['sentences_edited_by_both']} sentences edited by both), judged blind to the system. [[Round-2 results "
       "pending: per-system rates with 95% intervals, pairwise and Fleiss' kappa, the matched comparison on the sentences "
       "edited by both systems, and the external estimate for our system against the round-1 estimate.]]")
names = {"perfect": "Equals reference", "improved": "Improved", "lateral": "Lateral", "harm": "Harmful"}; order = ["perfect", "improved", "lateral", "harm"]
hrows = [[names[s], f"{PST[s]['population']:,}", f"{PST[s]['n']}", f"{100 * PST[s]['better']:.0f}", f"{100 * PST[s]['same']:.0f}",
          f"{100 * PST[s]['worse']:.0f}", f"{100 * PST[s]['meaning_kept']:.0f}"] for s in order]
hrows.append(["**Weighted, all edits**", f"{HEP['population']:,}", f"{HEP['items']}", f"{100 * PE['better']:.0f}",
              f"{100 * PE['same']:.0f}", f"{100 * PE['worse']:.0f}", f"{100 * PE['meaning_kept']:.0f}"])
if HE2:
    hrows += [[lab, "–", f"{d['items']}", f"{100 * d['better']:.0f}", f"{100 * d['same']:.0f}", f"{100 * d['worse']:.0f}",
               f"{100 * d['meaning_kept']:.0f}"] for lab, d in (("Round 2: ours", O2), ("Round 2: gec-t5-small", CM2))]
else:
    hrows += [["[[Round 2: ours]]", "[[…]]", f"[[{IB['ours']}]]", "[[…]]", "[[…]]", "[[…]]", "[[…]]"],
              ["[[Round 2: gec-t5-small]]", "[[…]]", f"[[{IB['comparator']}]]", "[[…]]", "[[…]]", "[[…]]", "[[…]]"]]
TAB("human", "Blinded human judgments of edited BEA-2019 development outputs: verdict on the output relative to the "
    "input (%, mean of the raters) and share with meaning kept. Round 1: primary system (seed 42), the two authors, "
    "artefact-only items excluded; weighted row: strata weighted by their share of all edited sentences. Round 2: "
    f"{NUMW[NR] if HE2 else 'three'} external lecturers, a random sample of further sentences (seed 42 outputs)",
    [1520, 530, 320, 500, 450, 520, 817], [["Stratum", "Edited", "n", "Better", "Same", "Worse", "Meaning kept"]] + hrows)

H2("Proficiency levels, error types and targeted evaluation", "levels")
LV = A["bea_dev_by_level_final_mean"]
lrows = [["Level", "n (dev)", "Dev " + F05, "Test P", "Test R", "Test " + F05]]
for name, lv, n in LEVELS:
    fs = [SC[f"final_e{s}"][name]["F05"] for s in SEEDS]
    lrows.append([name, f"{n:,}", f"{LV[lv]['F05_mean']:.3f}", pct(st.mean(SC[f'final_e{s}'][name]["P"] for s in SEEDS)),
                  pct(st.mean(SC[f"final_e{s}"][name]["R"] for s in SEEDS)), f"{pct(st.mean(fs))} ± {pct(st.stdev(fs))}"])
lrows.append(["All", "4,384", f"{PRIM['bea_dev'][0]:.3f}", pct(st.mean(TEST_P)), pct(st.mean(TEST_R)), TEST_STR])
TAB("levels", "Results by CEFR level: BEA-2019 development " + F05 + " and blind-test P, R and " + F05 + " (means over "
    "three seeds; test " + F05 + " ± standard deviation)", [1180, 560, 640, 600, 600, 1077], lrows)
TLF = {lv: st.mean(SC[f"final_e{s}"][name]["F05"] for s in SEEDS) for name, lv, _ in LEVELS}
TLR = {lv: st.mean(SC[f"final_e{s}"][name]["R"] for s in SEEDS) for name, lv, _ in LEVELS}
assert min(TLF, key=TLF.get) == "A" and max(TLF, key=TLF.get) == "C" and max(TLR["A"], TLR["B"]) < min(TLR["C"], TLR["N"])
assert max(LV, key=lambda k: LV[k]["F05_mean"]) in ("A", "B")
NAMES = {"PUNCT": "punctuation", "VERB:SVA": "subject–verb agreement", "VERB:FORM": "verb form", "NOUN:NUM": "noun number",
         "DET": "determiners", "WO": "word order", "VERB": "verb choice", "ADV": "adverbs", "OTHER": "other edits",
         "NOUN": "noun choice", "PREP": "prepositions", "SPELL": "spelling", "ORTH": "orthography", "PRON": "pronouns",
         "MORPH": "morphology", "NOUN:INFL": "noun inflection", "PART": "particles", "VERB:TENSE": "tense",
         "NOUN:POSS": "possessives", "CONTR": "contractions", "VERB:INFL": "verb inflection", "ADJ": "adjectives",
         "CONJ": "conjunctions", "ADJ:FORM": "adjective form"}
srt = sorted(STABLE, key=lambda k: -STABLE[k]["mean"])
strong, weak = srt[:5], srt[-5:][::-1]
print("error types (corrected blind test, sd <= 2.5):", [(k, round(STABLE[k]["mean"], 1)) for k in srt])
ct_lv = lambda k, L: st.mean(CTS[f"ours_P_s{s}"]["by_level_F05"][L] for s in SEEDS) if k == "ours" else CTS[k]["by_level_F05"][L]
OURS_B2 = ct_lv("ours", "B2"); OURS_AB = [ct_lv("ours", L) for L in ("A1", "A2", "B1")]
ABL_CT = {k[4:]: v for k, v in CTS.items() if k.startswith("abl_")}
UNCH = [100 - v["edited_pct"] for v in ABL_CT.values()]
assert OURS_B2 < min(OURS_AB) and all(CTS[k]["by_level_F05"]["B2"] > OURS_B2 for k in CT_COMP)
PF(f"On the blind test the system scores lowest on beginner (A) essays and highest on advanced (C) essays "
   f"(Table <<T:levels>>), with recall of {pct(TLR['A'], 2)} and {pct(TLR['B'], 2)} on A and B essays "
   f"against {pct(TLR['C'], 2)} and {pct(TLR['N'], 2)} on C and N essays, whereas on the "
   "development set the A and B levels score highest; because the ordering differs between splits we draw no "
   "conclusion about proficiency. By ERRANT error type (blind test, mean of three seeds, the "
   f"{len(STABLE)} types with at least {ET_MIN_GOLD} reference edits and a seed standard deviation of at most 0.025), "
   "the system is strongest on " +
   ", ".join(f"{NAMES[k]} ({STABLE[k]['mean'] / 100:.2f})" for k in strong[:-1]) +
   f" and {NAMES[strong[-1]]} ({STABLE[strong[-1]]['mean'] / 100:.2f}) and weakest on " +
   ", ".join(f"{NAMES[k]} ({STABLE[k]['mean'] / 100:.2f})" for k in weak[:-1]) +
   f" and {NAMES[weak[-1]]} ({STABLE[weak[-1]]['mean'] / 100:.2f}).")
PB(f"CTSEG (Table <<T:main>>) shows the same low recall. Our system has the lowest {F05} "
   f"({CT_OURS['F05'][0]:.3f} ± {CT_OURS['F05'][1]:.3f}) and the lowest recall ({CT_OURS['R'][0]:.3f}, against "
   f"{min(v['R'] for v in CT_COMP.values()):.3f} to {max(v['R'] for v in CT_COMP.values()):.3f} for the comparators). "
   f"By the CEFR level of the grammar item (not of the writer) it scores {min(OURS_AB):.2f} to {max(OURS_AB):.2f} on A1 to B1 items but {OURS_B2:.2f} on B2, where "
   f"every comparator scores higher ({min(CTS[k]['by_level_F05']['B2'] for k in CT_COMP):.2f} to "
   f"{max(CTS[k]['by_level_F05']['B2'] for k in CT_COMP):.2f}). For seed 42 the conservativeness does not come from "
   f"the decoder: the threshold changes CTSEG {F05} by at most "
   f"{max(abs(ABL_CT['P_s42_beam+refine+tau0']['overall']['F05'] - ABL_CT['P_s42_beam+refine']['overall']['F05']), abs(ABL_CT['P_s42_beam+tau0']['overall']['F05'] - ABL_CT['P_s42_beam']['overall']['F05'])):.3f}, "
   f"identity pairs cost {ABL_CT['N_s42_beam+refine+tau0']['overall']['F05'] - ABL_CT['P_s42_beam+refine+tau0']['overall']['F05']:.3f}, "
   f"and every decoding variant leaves {min(UNCH):.0f}% to {max(UNCH):.0f}% of the sentences unchanged.")
assert {"VERB:SVA", "VERB:FORM", "PUNCT"} <= set(strong) and {"WO", "VERB:TENSE", "VERB", "NOUN"} <= set(weak), (strong, weak)
assert ABL_CT["P_s42_beam+refine+tau0"]["overall"] == CTS["ours_P_s42"]["overall"]

# ---------------------------------------------------------------- 6. Validity and reproducibility
H1("Validity checks and reproducibility", "valid")
CR = J("correction_record/correction_record.json")["systems"]; assert len(CR) == 11       # analysis/verify_correction.py
_lc = [v["blind_test"]["lines_changed"] for v in CR.values()]
assert all(v["blind_test"]["corrected_file_regenerated_from_first"] and v["blind_test"]["lines_changed_in_anything_but_spaces"] == 0 for v in CR.values())
FLIPS = ("our advantage over CoEdIT on BEA-2019 development and CoEdIT's unchanged advantage on CoNLL-2014 became significant "
         "after Holm adjustment")
PF("While building this study we found and corrected five problems in our own pipeline (Table <<T:defects>>). "
   "The ratio of training to validation loss exposes the accumulation defect; in every "
   f"reported run it lies between {min(RATIOS):.2f} and {max(RATIOS):.2f}. The tokenisation artefact was "
   "found when GECToR's blind-test score fell "
   f"{(AUTH['gector-roberta-base-5k'] - BTC['gector-roberta-base-5k']['before_fix_F05']) / 100:.3f} short of its authors' "
   f"value ({(AUTH['gector-roberta-base-5k'] - BTS('gector-roberta-base-5k')) / 100:.3f} after the correction); the "
   "rule is defined on the sources alone and no blind-test score was used to choose it. No system of Table <<T:main>> was re-run for BEA-2019: "
   "each corrected file is the original file with this rule applied and differs from it only in spaces (blind test: "
   f"{min(_lc)} to {max(_lc)} of 4,477 lines per system). The release links both files of every system to its checkpoint, decoding "
   "settings, scorer version and CodaBench submissions. The correction raised the "
   "BEA-2019 development scores of the systems by "
   f"{min([PRIM['bea_dev'][0] - st.mean(AEb['scores'][n]['bea_dev']['F05'] for n in FIN)] + [S[k]['bea_dev']['F05'] - AFb['scores'][k]['bea_dev']['F05'] for k in (G5S, G5B, CED, QWEN, GEC)]):.3f} "
   f"to {max([PRIM['bea_dev'][0] - st.mean(AEb['scores'][n]['bea_dev']['F05'] for n in FIN)] + [S[k]['bea_dev']['F05'] - AFb['scores'][k]['bea_dev']['F05'] for k in (G5S, G5B, CED, QWEN, GEC)]):.3f} "
   f"and ours on the blind test from {OLD_TEST_STR} to {pct(TESTM)}, left CoNLL-2014 and JFLEG unchanged, and "
   f"changed two significance decisions: {FLIPS}.")
assert AEb["tables"]["T6"] and {r["name"] + r["benchmark"]: r["p_holm"] < 0.05 for r in AEb["tables"]["T6"]}["final_vs_coedit_largebea_dev"] is False
assert {r["name"] + r["benchmark"]: r["p_holm"] < 0.05 for r in AEb["tables"]["T6"]}["final_vs_coedit_largeconll"] is False
assert all(abs(S[n][b]["F05" if b != "jfleg" else "GLEU"] - AEb["scores"][n][b]["F05" if b != "jfleg" else "GLEU"]) < 1e-9 for n in FIN for b in ("conll", "jfleg"))
TAB("defects", "Problems found in the pipeline and their handling in this study", [2050, 1150, 1457], [
    ["Problem", "Affected", "Handling here"],
    ["Training loss not divided by the gradient-accumulation steps (earlier framework version); clipping active at almost every step",
     "all earlier training runs", "all reported runs retrained with corrected normalisation; loss-ratio check"],
    ["Stage-2 loader read the per-band and the combined W&I+LOCNESS files, so every pair appeared twice",
     "earlier stage-2 runs", "A, B and C files only (34,308 pairs)"],
    [f"Stage-2 holdout drawn by source sentence: {DOV['holdout_pairs_whose_essay_also_in_training']:,} of its "
     f"{DOV['round2_holdout_pairs']:,} pairs ({100 * DOV['share']:.1f}%) came from essays that also supplied training pairs",
     "checkpoint and τ selection", "essay-level split (Section <<S:wi>>)"],
    [f"Unfiltered sample split independently: {OVA['c4_test_subset_5k_in_noisy_train']:,} of the 5,000 in-domain test "
     "pairs are in its training split", "filtering contrast, in domain", f"scored on the {UNCONT['pairs_kept']} "
     "uncontaminated pairs"],
    ["spaCy re-tokenisation split benchmark tokens that a system left untouched (*I\u00a0'm* to *I\u00a0'\u00a0m*), "
     "creating spurious edits", "BEA-2019 development and test, CTSEG, round-1 human evaluation; all systems",
     "untouched source tokens restored before scoring; all systems re-scored, blind-test files resubmitted once"]], sz=15)
# layout (round 5): the defects table follows the first paragraph of Section 6; right after the heading it left a column gap
PB("**Release.** The implementation code is publicly available at: https://github.com/MemoXk/compact-gec-flan-t5 "
   "(archived on Zenodo, https://doi.org/10.5281/zenodo.23326147), with all settings and split indices, the overlap "
   "audit, every scored output with per-sentence edit counts (CTSEG: scores only), a script that recomputes every score "
   "and interval, the blind-test scores before and after the correction, the human judgments without sentence text and "
   "a manifest linking every table cell to its runs, checkpoint and threshold selection. Checkpoints are archived at "
   "https://doi.org/10.5281/zenodo.23328228, except the stage-1 models of N′, U and U′ and the runs N+, D and the "
   "seed-1337 and seed-2024 budget runs, which can be retrained but not verified at checkpoint level. All "
   "scores except the blind-test ones, "
   "which only the shared-task server can compute, were recomputed from the released outputs with ERRANT 3.0.2, spaCy 3.8 (en_core_web_sm 3.8.0), the official M² scorer ported "
   "to Python 3 and the JFLEG GLEU script, and match the values logged during training (for BEA-2019 development and "
   "CTSEG, before the correction). The baselines' revisions, prompts and decoding settings, all as published by their "
   "authors, are listed in the run manifest.")
assert RB["qwen"]["revision"].startswith("989aa79") and RB["qwen"]["exemplar_pool_size"] == 20734

_ti = next(i for i, b in enumerate(BLOCKS) if b[0] == "tab" and b[1] == "defects")      # after the Release paragraph, whose text fills the column
assert BLOCKS[-1][0] == "pb" and _ti == len(BLOCKS) - 2; BLOCKS.append(BLOCKS.pop(_ti))
# ---------------------------------------------------------------- 7. Conclusion
H1("Conclusion", "concl")
PF("For a compact FLAN-T5-small corrector trained on synthetic data and about "
   f"{WI['train_pairs'] / 1000:.0f},000 annotated learner sentences, the learner-data stage dominates every other factor "
   f"({sg(HS['bea_dev']['delta'])} {F05} on BEA-2019 development), a confidence threshold adds a small gain on "
   f"BEA-2019 development and in domain, and identity pairs, refinement and length-penalty tuning bring no {F05} benefit; halving the learner "
   f"data costs {abs(B100['bea_dev']['delta']):.3f}. The primary system reaches {F05} = "
   f"{TEST_STR} on the blind BEA-2019 test set, above a 1.5B-parameter language model and a ten-times-larger editor and "
   f"below a same-size model trained on {HUMAN_RATIO:.0f} times more human data, its larger sibling and a faster GECToR "
   "tagger. It is conservative, with low recall; its value is as a controlled study of design choices, not as a competitive "
   "or efficient corrector.")
PB("**Limitations and future work.** Our conclusions concern one compact backbone, one synthetic corpus and one learner "
   "corpus, in English, and the threshold gain and the negligible effects are not established for other learner domains "
   "(on CoNLL-2014 the threshold gain is borderline, and on CTSEG almost zero). Intervals describe test-set variability "
   "around seed-averaged effects; several decoding contrasts, the stage-1 matched-update control and the deployment "
   "comparison use one model, and the timings come from single runs. The round-1 "
   "raters are the authors, the external raters agree only slightly, and the human estimates cover edited sentences "
   "only. The "
   "clearest next steps are more learner data within the same pipeline, such as cLang-8 [@rothe2021] or NUCLE "
   "[@dahlmeier2013], an evaluation on a second learner domain, and larger backbones.")

# ================================================================================================ REFERENCES
def markup_of(el):
    merged = []
    for r in el.iter(qn("w:r")):
        t = "".join(x.text or "" for x in r.iter(qn("w:t")))
        if not t: continue
        rp = r.find(qn("w:rPr")); i_ = rp is not None and rp.find(qn("w:i")) is not None
        if merged and merged[-1][1] == i_: merged[-1] = (merged[-1][0] + t, i_)
        else: merged.append((t, i_))
    return "".join(f"*{t}*" if i_ else t for t, i_ in merged)
OLD_REF = {"bryant2023": 123, "junczys2018": 124, "lichtarge2019": 125, "grundkiewicz2019": 126, "kiyono2019": 127,
           "stahlberg2021": 128, "rothe2021": 129, "vaswani2017": 130, "raffel2020": 131, "chung2024": 132,
           "omelianchuk2020": 136, "raheja2023": 137, "coyne2023": 138, "napoles2015": 139, "bryant2017": 140, "ng2014": 141,
           "bryant2019": 142, "napoles2017": 143, "dahlmeier2013": 144, "flant5card": 145, "qwen2024": 146}
REFS = {k: markup_of(ELS[i]) for k, i in OLD_REF.items()}
for k, frag in (("bryant2023", "Survey of the State"), ("junczys2018", "Low-Resource Machine"), ("rothe2021", "Simple Recipe"),
                ("raheja2023", "CoEdIT"), ("coyne2023", "GPT-3.5"), ("napoles2015", "Ground Truth"), ("ng2014", "CoNLL-2014"),
                ("bryant2019", "BEA-2019"), ("napoles2017", "JFLEG"), ("dahlmeier2013", "NUS Corpus"), ("qwen2024", "Qwen2.5"),
                ("stahlberg2021", "Tagged Corruption"), ("chung2024", "Instruction-Finetuned"), ("omelianchuk2020", "GECToR"),
                ("bryant2017", "Error Types"), ("flant5card", "FLAN-T5-small")):
    assert frag in REFS[k], (k, REFS[k][:80])
NB = "\u00a0"
REFS.update({
    "omelianchuk2024": f"K.{NB}Omelianchuk, A.{NB}Liubonko, O.{NB}Skurzhanskyi, A.{NB}Chernodub, O.{NB}Korniienko, and I.{NB}Samokhin, "
                       "\u201cPillars of Grammatical Error Correction: Comprehensive Inspection Of Contemporary Approaches In The Era of "
                       "Large Language Models\u201d, In: *Proc. of the 19th Workshop on Innovative Use of NLP for Building Educational "
                       f"Applications (BEA)*, pp.{NB}17\u201333, 2024.",
    "ye2023": f"J.{NB}Ye, Y.{NB}Li, Y.{NB}Li, and H.-T.{NB}Zheng, \u201cMixEdit: Revisiting Data Augmentation and Beyond for Grammatical "
              f"Error Correction\u201d, In: *Findings of the Association for Computational Linguistics: EMNLP*, pp.{NB}10161\u201310175, 2023.",
    "naplava2019": f"J.{NB}N\u00e1plava and M.{NB}Straka, \u201cGrammatical Error Correction in Low-Resource Scenarios\u201d, In: *Proc. of "
                   f"the 5th Workshop on Noisy User-generated Text (W-NUT)*, pp.{NB}346\u2013356, 2019.",
    "davis2024": f"C.{NB}Davis, A.{NB}Caines, \u00d8.{NB}E.{NB}Andersen, S.{NB}Taslimipoor, H.{NB}Yannakoudakis, Z.{NB}Yuan, C.{NB}Bryant, "
                 f"M.{NB}Rei, and P.{NB}Buttery, \u201cPrompting Open-Source and Commercial Language Models for Grammatical Error "
                 "Correction of English Learner Text\u201d, In: *Findings of the Association for Computational Linguistics: ACL*, "
                 f"pp.{NB}11952\u201311967, 2024.",
    "dahlmeier2012": f"D.{NB}Dahlmeier and H.{NB}T.{NB}Ng, \u201cBetter Evaluation for Grammatical Error Correction\u201d, In: *Proc. of "
                     f"NAACL-HLT*, pp.{NB}568\u2013572, 2012.",
    "napoles2016": f"C.{NB}Napoles, K.{NB}Sakaguchi, M.{NB}Post, and J.{NB}Tetreault, \u201cGLEU Without Tuning\u201d, arXiv:1605.02592, 2016.",
    "kobayashi2024": f"M.{NB}Kobayashi, M.{NB}Mita, and M.{NB}Komachi, \u201cRevisiting Meta-evaluation for Grammatical Error "
                     f"Correction\u201d, *Transactions of the Association for Computational Linguistics*, Vol.{NB}12, pp.{NB}837\u2013855, 2024.",
    "koehn2004": f"P.{NB}Koehn, \u201cStatistical Significance Tests for Machine Translation Evaluation\u201d, In: *Proc. of EMNLP*, "
                 f"pp.{NB}388\u2013395, 2004.",
    "schuirmann1987": f"D.{NB}J.{NB}Schuirmann, \u201cA Comparison of the Two One-Sided Tests Procedure and the Power Approach for "
                      "Assessing the Equivalence of Average Bioavailability\u201d, *Journal of Pharmacokinetics and Biopharmaceutics*, "
                      f"Vol.{NB}15, No.{NB}6, pp.{NB}657\u2013680, 1987.",
    "gect5card": "gotutiyan, \u201cgec-t5-small-clang8 and gec-t5-base-clang8 model cards and gec-t5 code\u201d, huggingface.co/gotutiyan "
                 "and github.com/gotutiyan/gec-t5, accessed 2026.",
    # round 4 (verified on ACL Anthology / the project pages, ROUND4_HANDOFF.md section 6)
    "staruch2025": f"R.{NB}Staruch, F.{NB}Grali\u0144ski, and D.{NB}Dzienisiewicz, \u201cAdapting LLMs for Minimal-edit Grammatical Error "
                   "Correction\u201d, In: *Proc. of the 20th Workshop on Innovative Use of NLP for Building Educational Applications "
                   f"(BEA)*, pp.{NB}118\u2013128, 2025.",
    "koyama2025": f"A.{NB}Koyama, M.{NB}Mita, S.-Y.{NB}Yoon, Y.{NB}Takama, and M.{NB}Komachi, \u201cTargeted Syntactic Evaluation for "
                  "Grammatical Error Correction\u201d, In: *Proc. of the 63rd Annual Meeting of the Association for Computational "
                  f"Linguistics (ACL), Volume 1: Long Papers*, pp.{NB}21108\u201321125, 2025.",
    "gectorcard": "gotutiyan, \u201cgector: unofficial GECToR implementation and gector-roberta-base-5k model card\u201d, "
                  "github.com/gotutiyan/gector and huggingface.co/gotutiyan/gector-roberta-base-5k, accessed 2026.",
})

# ================================================================================================ RENDER
FIG_BEFORE = os.environ.get("FIG_BEFORE", "data")
_fi = next(i for i, b in enumerate(BLOCKS) if b[0] == "fig"); _fb = BLOCKS.pop(_fi)
BLOCKS.insert(next(i for i, b in enumerate(BLOCKS) if b[0] in ("h1", "h2") and b[2] == FIG_BEFORE), _fb)
num = {"S": {}, "T": {}, "F": {}, "E": {}}; h1 = h2 = 0
for b in BLOCKS:
    if b[0] == "h1": h1 += 1; h2 = 0; num["S"][b[2]] = str(h1)
    elif b[0] == "h2": h2 += 1; num["S"][b[2]] = f"{h1}.{h2}"
    elif b[0] == "tab": num["T"][b[1]] = len(num["T"]) + 1
    elif b[0] == "fig": num["F"][b[1]] = len(num["F"]) + 1
    elif b[0] == "eq": num["E"][b[2]] = len(num["E"]) + 1
def strings_of(b):
    if b[0] in ("h1", "h2", "pf", "pb"): return [b[1]]
    if b[0] == "tab": return [b[2]] + [c for r in b[4] for c in r]
    if b[0] == "fig": return [b[2]]
    return []
CITE = []
for b in BLOCKS:
    for s_ in strings_of(b):
        for m in re.finditer(r"\[@([^\]]+)\]", s_):
            for k in (x.strip().lstrip("@") for x in m.group(1).split(";")):
                assert k in REFS, f"no reference entry for {k}"
                if k not in CITE: CITE.append(k)
for s_ in (ABSTRACT,): assert "[@" not in s_
unused = sorted(set(REFS) - set(CITE)); print("unused reference entries:", unused)
# ---- every comparison and Holm value printed in the paper equals the released verifier's (release v1.2.0)
for nm, (ra, rb_) in {"final_vs_qwen_fourshot": (qa, qb), "final_vs_coedit_large": (ca, cb), "final_vs_gec_t5_small": (ga, gb),
                      "final_vs_gec_t5_base": (ba, bb), "primary_vs_gector": (ta, tb)}.items():
    _vs(f"T2|{nm}|bea_dev", ra, H3D[id(ra)]); _vs(f"T2|{nm}|conll", rb_, H3D[id(rb_)])
T3N = ["human_data_stage", "noedit_two_stage", "noedit_stage1", "nplus_vs_identity_stage1", "nplus_vs_identity_two_stage",
       "threshold_tau0", "refinement", "length_penalty_0.7_vs_1.0", None, "dedup_vs_primary"]
RAW = {3: NP1, 4: NP2}                                     # the N+ rows are flipped in the table; the verifier keeps N+ - P
for i, nm in enumerate(T3N):
    for b in ("c4", "bea_dev", "conll"):
        key = (f"T3|cleaning_pooled|c4" if b == "c4" else f"T3|cleaning_pooled_learner|{b}") if nm is None else f"T3|{nm}|{b}"
        _vs(key, RAW[i][b] if i in RAW else ABL[i][1][b], HADJ[(i, b)])
for k_, r in zip(range(6), FAMB): _vs(f"T4|{r['name']}|{r['benchmark']}", r, BH[k_])
for nm, r in TD.items(): _vs(f"T5|{nm}|bea_dev", r, r["p_holm"])
for nm, r in TG.items(): _vs(f"T5grid|{nm}|bea_dev", r, r["p_holm"])
for nm, r in TN.items(): _vs(f"T3n|{nm}|nonoverlap|bea_dev", r, r["p_holm"])
for nm, r in TM.items(): _vs(f"T5m|{nm}|bea_dev", r, r["p_holm"])
for nm, r in TA_.items(): _vs(f"T3all|{nm}|bea_dev", r, r["p_holm"])
for b in ("c4", "bea_dev", "conll"): _vs(f"T3x|nplus_vs_no_identity_stage1|{b}", NPN1[b]); _vs(f"T3x|nplus_vs_no_identity_two_stage|{b}", NPN2[b])
assert all(VER[k]["p_holm_add_one"] >= VER[k]["p_holm"] for k in VER)
_flip_ver = [k for k in VER if VER[k]["table"] in ("T2", "T3", "T4", "T5", "T5grid") and (VER[k]["p_holm"] < 0.05) != (VER[k]["p_holm_add_one"] < 0.05)]
assert _flip_ver == ["T3|threshold_tau0|conll"], _flip_ver       # the one add-one flip named in the text
print(f"released verifier v1.3.0 reproduces all {N_VER[0]} comparisons and Holm values of the paper ({len(VER)} in the release)")
_fl = ADD1_FLIPS[0]
# robustness checks requested in the strict internal review: essay-level bootstrap and margin sensitivity
EB = J("essay_bootstrap_r4.json")
assert all(v["decision_sentence"] == v["decision_essay"] for v in EB["comparisons"].values()), "essay bootstrap changes a decision"
assert EB["clusters"] == {"bea_dev": 350, "conll": 50}
_neg = [(i, b) for i, b, r in cells if HADJ[(i, b)] >= 0.05 and negligible(r)]
_inc = [(i, b) for i, b, r in cells if HADJ[(i, b)] >= 0.05 and not negligible(r)]
_rec = {(i, b): r for i, b, r in cells}
_neg5 = [k for k in _neg if -0.005 < _rec[k]["ci90"][0] and _rec[k]["ci90"][1] < 0.005]
_inc20 = [k for k in _inc if -0.02 < _rec[k]["ci90"][0] and _rec[k]["ci90"][1] < 0.02]
LATE = {"%%ADD1%%": (f"changes one decision: the threshold gain on CoNLL-2014 (Section <<S:abl>>; Holm-adjusted "
                     f"p = {_r(_fl[2], 3):.3f} against {_r(_fl[3], 3):.3f}), which we therefore call borderline."),
        "%%ESSAY%%": f"{EB['clusters']['bea_dev']} BEA-2019 development and {EB['clusters']['conll']} CoNLL-2014 essays",
        "%%ESSAYRES%%": (f"widens the 95% intervals by a median of "
                         f"{100 * (EB['median_ci95_width_ratio_essay_over_sentence']['bea_dev'] - 1):.0f}% and "
                         f"{100 * (EB['median_ci95_width_ratio_essay_over_sentence']['conll'] - 1):.0f}% and changes no "
                         "significance or equivalence decision."),
        "%%MARGINSENS%%": (f"with a margin of ±0.005, {len(_neg5)} of the {len(_neg)} negligible ablation cells (Section "
                           f"<<S:abl>>) remain negligible, and with ±0.02, "
                           + (f"all {NUMW[len(_inc)]}" if len(_inc20) == len(_inc) else f"{len(_inc20)} of the {len(_inc)}")
                           + " inconclusive ones become negligible.")}
def resolve(s_):
    for k, v in LATE.items(): s_ = s_.replace(k, v)
    s_ = re.sub(r"<<([TFES]):(\w+)>>", lambda m: str(num[m.group(1)][m.group(2)]), s_)
    return re.sub(r"\[@([^\]]+)\]", lambda m: "[" + cite_ranges(sorted(
        CITE.index(x.strip().lstrip("@")) + 1 for x in m.group(1).split(";"))) + "]", s_)
def cite_ranges(ns):                       # [7, 8, 9] -> [7–9] (IJIES style); pairs stay [7, 8]
    out, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1: j += 1
        out.append(f"{ns[i]}\u2013{ns[j]}" if j - i >= 2 else ", ".join(str(n) for n in ns[i:j + 1])); i = j + 1
    return ", ".join(out)
def set_text(el, markup):
    rpr = base_rpr(el)
    for ch in list(el):
        if ch.tag != qn("w:pPr"): el.remove(ch)
    for r in colored_runs(markup, rpr): el.append(r)
set_text(ELS[1], TITLE); set_text(ELS[8], ABSTRACT); set_text(ELS[9], KEYWORDS)
_au = [r for r in ELS[2].iter(qn("w:r"))]
assert [("".join(t.text or "" for t in r.iter(qn("w:t")))) for r in _au] == ["Mohammed A. ElTaweel", "1", " and Nermin Negied", "2"]
_star = copy.deepcopy(_au[1]); [t for t in _star.iter(qn("w:t"))][0].text = "*"
if False:      # round 5: the asterisk was already in the round-4 version
    _rp = _star.find(qn("w:rPr")); _c = OxmlElement("w:color"); _c.set(qn("w:val"), "FF0000"); _rp.append(_c)
_au[1].addnext(_star)
_contrib = text_of(ELS[119]); assert text_of(ELS[118]) == "Author contributions" and "investigation, Nermin Negied;" in _contrib
set_text(ELS[119], _contrib.replace("investigation, Nermin Negied;", "investigation, Mohammed A. ElTaweel and Nermin Negied;"))
# round-2 raters are thanked by name; the names are personal data and live outside the release (filled/ is not released)
_ack = text_of(ELS[121]); assert text_of(ELS[120]) == "Acknowledgments" and _ack.startswith("The authors thank Alaa Sabri")
_names_f = P_ / "human_eval_round4/filled/acknowledgment_names.json"
if HE2 and _names_f.exists():
    _nd = json.load(open(_names_f, encoding="utf-8"))["names"]
    _nm = [_nd.get(r, f"[[name of rater {r} pending]]") for r in HE2["raters"]]   # a missing name stays visibly pending
    _anon = sum(x is None for x in _nm); _nm = [x for x in _nm if x is not None]  # None: the rater asked not to be named
    assert _anon <= 1 and _nm
    if _anon: _nm.append(f"a {['', 'second', 'third'][len(_nm)]} rater, who preferred not to be named,")
    _ack += (" We also thank " + (", ".join(_nm[:-1]) + " and " + _nm[-1] if len(_nm) > 1 else _nm[0]) +
             " for their ratings in the second human evaluation.")
set_text(ELS[121], _ack)
NW_ABS = len(ABSTRACT.split()); assert NW_ABS <= 160, NW_ABS
EQS = omml([b[1] for b in BLOCKS if b[0] == "eq"]); eq_i = 0
cur = ANCHOR
def put(*els):
    global cur
    for e in els: cur.addnext(e); cur = e
for b in BLOCKS:
    k = b[0]
    if k == "h1": put(para("h1", f"{num['S'][b[2]]}. {resolve(b[1])}", whole=True))
    elif k == "h2": put(para("h2", f"{num['S'][b[2]]} {resolve(b[1])}", whole=True))
    elif k in ("pf", "pb"): put(para(k, resolve(b[1])))
    elif k == "eq": put(eq_par(EQS[eq_i], num["E"][b[2]])); eq_i += 1
    elif k == "tab":
        _, key, cap, widths, rows, wide, lc, sz, hr = b
        assert sum(widths) <= (FULL_W if wide else COL_W), (key, sum(widths))
        c = para("tcap", f"Table {num['T'][key]}. {resolve(cap)}")
        tb = make_table(widths, [[resolve(x) for x in r] for r in rows], left_cols=lc, sz=sz, header_rows=hr)
        put(*( [section_end(False), c, tb, section_end(True)] if wide else [c, tb, tab_gap()] ))
    elif k == "fig":
        _, key, cap, img = b
        fp = copy.deepcopy(TPL["fig"]); blip = fp.find(".//" + qn("a:blip"))
        part = d.part.related_parts[blip.get(qn("r:embed"))]
        im = Image.open(img).convert("RGB"); buf = io.BytesIO(); im.save(buf, "PNG", optimize=True); part._blob = buf.getvalue()
        cx = int(6.7 * 914400); cy = int(cx * im.size[1] / im.size[0])
        for e in list(fp.iter(qn("wp:extent"))) + list(fp.iter(qn("a:ext"))): e.set("cx", str(cx)); e.set("cy", str(cy))
        fc = para("figcap", f"Figure. {num['F'][key]} {resolve(cap)}"); fc.find(qn("w:pPr")).append(copy.deepcopy(ONECOL_SECT))
        put(section_end(False), fp, fc)
assert eq_i == len(EQS)
cur = REF_HEAD
for k in CITE: put(para("ref", REFS[k], whole=True))
import sys; sys.path.insert(0, str(P_ / "round2_rescoring/tools")); from docmeta import stamp
stamp(d, TITLE, plain(KEYWORDS).split(":", 1)[1].strip().rstrip("."))       # same properties as the response letter
d.save(str(OUT))
full = "\n".join(p.text for p in docx.Document(str(OUT)).paragraphs)
assert "<<" not in full and "[@" not in full and "**" not in full, "unresolved markup"
_tbl_txt = "\n".join(c.text for t in docx.Document(str(OUT)).tables for r in t.rows for c in r.cells)
assert not re.search(r"\{[^}]*(\(|\[|:\.|['\"])[^}]*\}|%%", full + _tbl_txt), "unrendered template code in the output"
pending = len(re.findall(r"pending|\u2026", full)); print(f"wrote {OUT} | {len(num['T'])} tables, {len(num['F'])} figure, "
      f"{len(num['E'])} equations, {len(CITE)} references | abstract {NW_ABS} words | pending markers: {pending} | "
      f"red sentences {N_RED['sentences']}, red cells {N_RED['cells']}")
