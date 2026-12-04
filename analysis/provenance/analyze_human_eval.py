"""Score the round-3 human evaluation once BOTH annotator workbooks are complete.

Reads human_eval_round3/HumanEval_annotator_{A,B}.xlsx and the key, converts each answer into a verdict about the
system output (better / same / worse than the original sentence), and reports
  * Cohen's kappa between the annotators (verdict: 3 classes; meaning: yes/no) with a 2,000-item bootstrap 95% CI;
  * per-stratum verdict rates for each annotator and their mean;
  * population estimates for all 1,732 edited dev sentences, weighting each stratum by its frequency
    (stratified estimator; sampling rates differ by stratum, so unweighted pooled rates would be biased).
Output: human_eval_round3/human_eval_results.json
"""
import csv, json
from collections import Counter
from pathlib import Path
import numpy as np
from openpyxl import load_workbook

H = Path(r"<PROJECT>/human_eval_round3")
key = {int(r["item"]): r for r in csv.DictReader(open(H / "KEY_do_not_open_until_both_annotators_finish.csv", encoding="utf-8"))}
man = json.load(open(H / "sampling_manifest.json")); POP = man["population_by_stratum"]; NPOP = sum(POP.values())

def read(label):
    ws = load_workbook(H / f"HumanEval_annotator_{label}.xlsx", data_only=True)["Annotate"]; out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None: continue
        b = str(row[3]).strip().lower() if row[3] is not None else ""; m = str(row[4]).strip().lower() if row[4] is not None else ""
        b = {"1.0": "1", "2.0": "2"}.get(b, b)
        out[int(row[0])] = (b, m)
    return out
ann = {l: read(l) for l in ("A", "B")}
missing = {l: [i for i in key if ann[l].get(i, ("", ""))[0] not in ("1", "2", "same") or ann[l].get(i, ("", ""))[1] not in ("yes", "no")] for l in ann}
if any(missing.values()):
    raise SystemExit(f"incomplete or invalid answers (item numbers): {missing}")

def verdict(i, b):
    if b == "same": return "same"
    out_pos = "1" if key[i]["output_is"] == "sentence_1" else "2"
    return "better" if b == out_pos else "worse"
items = sorted(key); strata = ["perfect", "improved", "lateral", "harm"]
V = {l: [verdict(i, ann[l][i][0]) for i in items] for l in ann}; M = {l: [ann[l][i][1] for i in items] for l in ann}
S = [key[i]["stratum"] for i in items]

def kappa(a, b):
    cats = sorted(set(a) | set(b)); n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b); pe = sum(ca[c] * cb[c] for c in cats) / n ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
def kappa_ci(a, b, B=2000):
    rng = np.random.default_rng(20261105); n = len(a); ks = []
    for _ in range(B):
        ix = rng.integers(0, n, n); ks.append(kappa([a[j] for j in ix], [b[j] for j in ix]))
    return [round(float(np.percentile(ks, 2.5)), 3), round(float(np.percentile(ks, 97.5)), 3)]
res = {"n_items": len(items), "agreement": {}}
for name, (a, b) in (("verdict", (V["A"], V["B"])), ("meaning", (M["A"], M["B"]))):
    res["agreement"][name] = {"percent_agreement": round(100 * sum(x == y for x, y in zip(a, b)) / len(a), 1),
                              "cohen_kappa": round(kappa(a, b), 3), "kappa_ci95": kappa_ci(a, b),
                              "confusion": {f"{x}|{y}": c for (x, y), c in sorted(Counter(zip(a, b)).items())}}
def rates(labels, values):
    c = Counter(v for s, v in zip(S, labels) if s == values); n = sum(c.values())
    return {k: round(c[k] / n, 3) for k in ("better", "same", "worse")}, n
res["per_stratum"] = {}
for s in strata:
    ra, n = rates(V["A"], s); rb, _ = rates(V["B"], s)
    ma = np.mean([m == "yes" for m, st in zip(M["A"], S) if st == s]); mb = np.mean([m == "yes" for m, st in zip(M["B"], S) if st == s])
    res["per_stratum"][s] = {"n": n, "population": POP[s], "A": ra, "B": rb,
                             "mean": {k: round((ra[k] + rb[k]) / 2, 3) for k in ra}, "meaning_kept_mean": round(float((ma + mb) / 2), 3)}
w = {s: POP[s] / NPOP for s in strata}
res["population_estimate_all_edited"] = {k: round(sum(w[s] * res["per_stratum"][s]["mean"][k] for s in strata), 3) for k in ("better", "same", "worse")}
res["population_estimate_all_edited"]["meaning_kept"] = round(sum(w[s] * res["per_stratum"][s]["meaning_kept_mean"] for s in strata), 3)
res["automatic_harm_judged_not_worse"] = round(1 - res["per_stratum"]["harm"]["mean"]["worse"], 3)
# uncertainty: stratified bootstrap (items resampled within each stratum; both annotators' answers kept together)
rng = np.random.default_rng(20261107); NB = 2000
by = {s: [k for k, x in enumerate(S) if x == s] for s in strata}
def share(ids, labels_a, labels_b, val): return (sum(labels_a[i] == val for i in ids) + sum(labels_b[i] == val for i in ids)) / (2 * len(ids))
def est(sel):
    o = {k: sum(w[s] * share(sel[s], V["A"], V["B"], k) for s in strata) for k in ("better", "same", "worse")}
    o["meaning_kept"] = sum(w[s] * share(sel[s], M["A"], M["B"], "yes") for s in strata)
    o["harm_not_worse"] = 1 - share(sel["harm"], V["A"], V["B"], "worse"); return o
boots = [est({s: list(rng.choice(by[s], len(by[s]))) for s in strata}) for _ in range(NB)]
res["population_estimate_ci95"] = {k: [round(float(np.percentile([b[k] for b in boots], 2.5)), 3),
                                       round(float(np.percentile([b[k] for b in boots], 97.5)), 3)]
                                   for k in ("better", "same", "worse", "meaning_kept")}
res["automatic_harm_judged_not_worse_ci95"] = [round(float(np.percentile([b["harm_not_worse"] for b in boots], q)), 3) for q in (2.5, 97.5)]
res["automatic_harm_share_of_edited"] = round(POP["harm"] / NPOP, 3)
res["uncertainty_note"] = ("95% percentile intervals from 2,000 stratified bootstrap resamples of items (within strata, "
                           "annotator pairs kept); sampling variability of the 175 items only")
res["note"] = ("Verdicts are about the system output relative to the original sentence. Population = the 1,732 BEA-2019 "
               "dev sentences that Notebook E final_e42 edited; weights = stratum shares of that population.")
json.dump(res, open(H / "human_eval_results.json", "w"), indent=1); print(json.dumps(res, indent=1))
# per-item judgments for release: indices and answers only (no sentence text, no comments -- they quote W&I+LOCNESS)
with open(H / "judgments_no_text.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.writer(fh, lineterminator="\n")
    wr.writerow(["item", "bea_dev_index", "stratum", "output_is", "A_better", "A_meaning_same", "B_better", "B_meaning_same",
                 "A_verdict_for_output", "B_verdict_for_output"])
    for k, i in enumerate(items):
        wr.writerow([i, key[i]["bea_dev_index"], key[i]["stratum"], key[i]["output_is"], ann["A"][i][0], ann["A"][i][1],
                     ann["B"][i][0], ann["B"][i][1], V["A"][k], V["B"][k]])

# ---------------------------------------------------------------- round-4 re-analysis with the tokenisation fix
# The BEA outputs had been re-tokenised with spaCy, which split untouched source tokens ("'m" -> "' m"), so some outputs
# differed from their source without any real edit (round2_rescoring/tools/retok_fix.py). Rule (written before the
# round-2 judgments, human_eval_round4/ANALYSIS_ADDENDUM_2026-11-26.json): such artefact-only sentences are not edits.
# Design-based estimate: the sampling strata stay as drawn; each stratum's population is restricted to sentences with a
# real edit (known exactly), artefact-only items leave the sample, weights are recomputed. Sensitivity: also drop items
# (and population sentences) whose shown output carries an artefact token next to real edits.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor")); from retok import restore_source_tokens
P_ = H.parent; GOLD = P_ / "release/compact-gec-flan-t5/data/wi+locness/m2/ABCN.dev.gold.bea19.m2"
rows_ = list(csv.DictReader(open(P_ / "round2_results/E/session1/pred_bea_dev_final_e42.csv", encoding="utf-8")))
def m2_targets(path):
    src, tgt = [], []
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        ls = block.split("\n"); toks = ls[0][2:].split(); edits = []
        for ln in ls[1:]:
            f = ln[2:].split("|||"); s, e = map(int, f[0].split())
            if int(f[-1]) == 0 and f[1] not in ("noop", "UNK"): edits.append((s, e, [] if f[2] in ("", "-NONE-") else f[2].split()))
        out, off = list(toks), 0
        for s, e, rep in sorted(edits):
            out[s + off:e + off] = rep; off += len(rep) - (e - s)
        src.append(" ".join(toks)); tgt.append(" ".join(out))
    return src, tgt
def lev(a, b):
    a, b = a.split(), b.split(); prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
def classify(src, tgt, pred):
    c = {}
    for i, (s, t, p) in enumerate(zip(src, tgt, pred)):
        if p.strip() == s.strip(): continue
        if p.strip() == t.strip(): c[i] = "perfect"
        else: ds, dp = lev(s, t), lev(p, t); c[i] = "improved" if dp < ds else "lateral" if dp == ds else "harm"
    return c
src_, tgt_ = m2_targets(GOLD); assert [r["src"] for r in rows_] == src_
pred_ = [r["ref1_tau0.0"] for r in rows_]; cls_ = classify(src_, tgt_, pred_)
assert dict(Counter(cls_.values())) == POP, "cannot reproduce the sampling-time strata"
fixed_ = [restore_source_tokens(s, p) for s, p in zip(src_, pred_)]
real = {i for i in cls_ if fixed_[i].strip() != src_[i].strip()}
shown = {i for i in real if fixed_[i] != pred_[i]}                     # real edit, but an artefact token is visible
bidx = {i: int(key[i]["bea_dev_index"]) for i in items}
def analyse(drop_pop, tag):
    POPx = {s: sum(1 for i, c in cls_.items() if c == s and i not in drop_pop) for s in strata}; Nx = sum(POPx.values())
    keep = [k for k, i in enumerate(items) if bidx[i] not in drop_pop]; wx = {s: POPx[s] / Nx for s in strata}
    byx = {s: [k for k in keep if S[k] == s] for s in strata}
    def estx(sel):
        o = {v: sum(wx[s] * share(sel[s], V["A"], V["B"], v) for s in strata) for v in ("better", "same", "worse")}
        o["meaning_kept"] = sum(wx[s] * share(sel[s], M["A"], M["B"], "yes") for s in strata)
        o["harm_not_worse"] = 1 - share(sel["harm"], V["A"], V["B"], "worse"); return o
    pt = estx(byx); rngx = np.random.default_rng(20261126)
    bs = [estx({s: list(rngx.choice(byx[s], len(byx[s]))) for s in strata}) for _ in range(NB)]
    a_, b_ = [V["A"][k] for k in keep], [V["B"][k] for k in keep]
    return {"rule": tag, "population_by_stratum": POPx, "population": Nx, "items": len(keep),
            "items_by_stratum": {s: len(byx[s]) for s in strata}, "dropped_items_bea_dev_index": sorted(bidx[i] for i in items if bidx[i] in drop_pop),
            "estimate": {k: round(v, 3) for k, v in pt.items()},
            "ci95": {k: [round(float(np.percentile([b[k] for b in bs], q)), 3) for q in (2.5, 97.5)] for k in pt},
            "verdict_kappa": round(kappa(a_, b_), 3), "verdict_kappa_ci95": kappa_ci(a_, b_),
            "verdict_agreement_pct": round(100 * sum(x == y for x, y in zip(a_, b_)) / len(a_), 1),
            "harm_share_of_population": round(POPx["harm"] / Nx, 3),
            "meaning_agreement_pct": round(100 * sum(M["A"][k] == M["B"][k] for k in keep) / len(keep), 1),
            "per_stratum": {s: {"n": len(byx[s]), "population": POPx[s],
                                **{v: round(share(byx[s], V["A"], V["B"], v), 3) for v in ("better", "same", "worse")},
                                "meaning_kept": round(share(byx[s], M["A"], M["B"], "yes"), 3)} for s in strata}}
artefact_only = set(cls_) - real
res["tokfix_reanalysis"] = {
    "edited_before_fix": len(cls_), "artefact_only_sentences": len(artefact_only),
    "artefact_only_by_stratum": dict(Counter(cls_[i] for i in artefact_only)), "real_edits": len(real),
    "real_edits_with_artefact_token_shown": len(shown),
    "automatic_classes_with_fixed_outputs": dict(Counter(classify(src_, tgt_, fixed_).values())),
    "primary": analyse(artefact_only, "artefact-only sentences are not edits (excluded from population and sample)"),
    "sensitivity": analyse(artefact_only | shown, "also excludes sentences whose output shows an artefact token next to real edits")}
json.dump(res, open(H / "human_eval_results.json", "w"), indent=1)
print(json.dumps(res["tokfix_reanalysis"], indent=1))
