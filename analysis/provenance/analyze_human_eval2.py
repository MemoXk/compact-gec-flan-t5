"""Round-2 human evaluation (IJIES 20267827, reviewer 2, comment 4): external raters judge outputs of our primary
system (E/final_e42) and of gec-t5-small-clang8 on BEA-2019 development sentences outside the round-1 sample.

The analysis was fixed before the key was opened:
  human_eval_round4/ANALYSIS_ADDENDUM_2026-11-26.json    exclusion of artefact-only items (+ sensitivity rule)
  human_eval_round4/ANALYSIS_ADDENDUM_2_2026-11-27.json  external raters only; estimates, agreement, matched comparison
  human_eval_round4/ANALYSIS_ADDENDUM_3_2026-12-04.json  key opened with the raters returned so far (C1, C2)
Inputs: human_eval_round4/filled/rater_C*_answers_check.json (written by tools/read_he2_sheet.py from the returned
workbooks after checking them against the blank sheet), the key, the released outputs and the BEA-2019 sources.
Outputs: human_eval_round4/human_eval2_results.json and human_eval_round4/judgments_no_text.csv (no sentence text).

Verdict for the output: 'better' if the rater chose the sentence that is the system output, 'worse' if the rater chose
the original, 'same' otherwise. Estimates per system: share of items judged better / same / worse and with the meaning
kept, averaged over raters; 95% intervals from 2,000 bootstrap resamples of the sampled sentences (all items and all
raters' answers of a sentence kept together). The sample is a simple random sample of sentences, so a system's items
are a random sample of the sentences it edits (outside the round-1 sample). Agreement: pairwise raw agreement and
Cohen's kappa, Fleiss' kappa over all raters. Matched comparison: sentences edited by both systems, paired difference of
the shares judged better and of the mean verdict score (better = 1, same = 0, worse = -1)."""
import csv, glob, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
P = Path(r"<PROJECT>"); H = P / "human_eval_round4"; PKG = P / "release/compact-gec-flan-t5"
sys.path.insert(0, str(P / "round2_rescoring/vendor")); from retok import restore_source_tokens
B_ = 2000

key = list(csv.DictReader(open(H / "KEY2_do_not_open_until_all_raters_finish.csv", encoding="utf-8")))
K = {int(r["item"]): r for r in key}
raters = sorted(Path(p).name.split("_")[1] for p in glob.glob(str(H / "filled/rater_C*_answers_check.json")))
ANS = {r: {a["item"]: a for a in json.load(open(H / f"filled/rater_{r}_answers_check.json", encoding="utf-8"))["answers"]} for r in raters}
for r in raters:
    chk = json.load(open(H / f"filled/rater_{r}_answers_check.json", encoding="utf-8"))
    assert not chk["problems"] and set(ANS[r]) == set(K), r
print("raters:", raters, "| items:", len(K))

# ---------------------------------------------------------------- artefact-only items, recomputed from the outputs
src = [l[2:].rstrip("\n") for l in open(PKG / "data/wi+locness/m2/ABCN.dev.gold.bea19.m2", encoding="utf-8") if l.startswith("S ")]
hyp = {"ours": (PKG / "outputs/bea_dev/E/final_e42.txt").read_text(encoding="utf-8").split("\n")[:-1],
       "comparator": (PKG / "outputs/bea_dev/baselines/gec-t5-small-clang8.txt").read_text(encoding="utf-8").split("\n")[:-1]}
assert len(src) == 4384 and all(len(v) == 4384 for v in hyp.values())
norm = lambda s: " ".join(s.split())
art_only, art_shown = {"ours": [], "comparator": []}, {"ours": [], "comparator": []}
for i, r in sorted(K.items()):
    j, sy = int(r["bea_dev_index"]), r["system"]; h = hyp[sy][j]; fx = restore_source_tokens(src[j], h)
    assert norm(h) != norm(src[j]), i                                     # every item was an edit before the fix
    if norm(fx) == norm(src[j]): art_only[sy].append(i)
    elif fx != h: art_shown[sy].append(i)
AD = json.load(open(H / "ANALYSIS_ADDENDUM_2026-11-26.json", encoding="utf-8"))
assert {k: sorted(v) for k, v in art_only.items()} == {k: sorted(v) for k, v in AD["excluded_items_artefact_only"].items()}, art_only
assert {k: sorted(v) for k, v in art_shown.items()} == {k: sorted(v) for k, v in AD["sensitivity_items_artefact_token_shown"].items()}, art_shown

def verdict(r, i):
    a = ANS[r][i]["better"]; pos = "1" if K[i]["output_is"] == "sentence_1" else "2"
    return "same" if a == "same" else ("better" if a == pos else "worse")
V = {r: {i: verdict(r, i) for i in K} for r in raters}
M = {r: {i: ANS[r][i]["meaning"] == "yes" for i in K} for r in raters}

def kappa(a, b):
    cats = sorted(set(a) | set(b)); n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats); return (po - pe) / (1 - pe) if pe < 1 else 1.0
def fleiss(rows):                     # rows: list of per-item lists of categories (one per rater)
    cats = sorted({c for r in rows for c in r}); n = len(rows[0]); N = len(rows)
    cnt = np.array([[r.count(c) for c in cats] for r in rows], float)
    Pi = ((cnt ** 2).sum(1) - n) / (n * (n - 1)); pj = cnt.sum(0) / (N * n); Pe = (pj ** 2).sum()
    return float((Pi.mean() - Pe) / (1 - Pe))

def analyse(drop, tag):
    keep = sorted(i for i in K if i not in drop)
    sents = sorted({int(K[i]["bea_dev_index"]) for i in keep})
    by_sent = {s: [i for i in keep if int(K[i]["bea_dev_index"]) == s] for s in sents}
    def shares(items, raters_=raters):
        if not items: return None
        o = {v: float(np.mean([[V[r][i] == v for r in raters_] for i in items])) for v in ("better", "same", "worse")}
        o["meaning_kept"] = float(np.mean([[M[r][i] for r in raters_] for i in items])); return o
    res = {"rule": tag, "items": len(keep), "sentences": len(sents), "per_system": {}, "per_rater": {}}
    rng = np.random.default_rng(20261204)
    boots = [rng.choice(sents, len(sents)) for _ in range(B_)]
    for sy in ("ours", "comparator"):
        items = [i for i in keep if K[i]["system"] == sy]
        pt = shares(items); bs = []
        for b in boots:
            it = [i for s in b for i in by_sent[s] if K[i]["system"] == sy]
            bs.append(shares(it))
        res["per_system"][sy] = {"items": len(items), **{k: round(v, 4) for k, v in pt.items()},
                                 "ci95": {k: [round(float(np.percentile([x[k] for x in bs], q)), 4) for q in (2.5, 97.5)] for k in pt}}
        res["per_rater"][sy] = {r: {k: round(v, 4) for k, v in shares(items, [r]).items()} for r in raters}
    # agreement over all kept items
    ag = {}
    for x in range(len(raters)):
        for y in range(x + 1, len(raters)):
            a, b = [V[raters[x]][i] for i in keep], [V[raters[y]][i] for i in keep]
            ma, mb = [M[raters[x]][i] for i in keep], [M[raters[y]][i] for i in keep]
            kb = []
            for bb in boots[:B_]:
                it = [i for s in bb for i in by_sent[s]]
                kb.append(kappa([V[raters[x]][i] for i in it], [V[raters[y]][i] for i in it]))
            ag[f"{raters[x]}-{raters[y]}"] = {"verdict_agreement_pct": round(100 * sum(p == q for p, q in zip(a, b)) / len(a), 1),
                                             "verdict_cohen_kappa": round(kappa(a, b), 3),
                                             "verdict_kappa_ci95": [round(float(np.percentile(kb, q)), 3) for q in (2.5, 97.5)],
                                             "meaning_agreement_pct": round(100 * sum(p == q for p, q in zip(ma, mb)) / len(ma), 1),
                                             "meaning_cohen_kappa": round(kappa(ma, mb), 3)}
    res["agreement"] = {"pairwise": ag, "fleiss_kappa_verdict": round(fleiss([[V[r][i] for r in raters] for i in keep]), 3),
                        "fleiss_kappa_meaning": round(fleiss([[M[r][i] for r in raters] for i in keep]), 3)}
    # matched comparison: sentences with a kept item from both systems
    both = [s for s in sents if {K[i]["system"] for i in by_sent[s]} == {"ours", "comparator"}]
    sc = lambda i: float(np.mean([{"better": 1, "same": 0, "worse": -1}[V[r][i]] for r in raters]))
    bt = lambda i: float(np.mean([V[r][i] == "better" for r in raters]))
    def pair(s, f):
        it = {K[i]["system"]: i for i in by_sent[s]}; return f(it["ours"]) - f(it["comparator"])
    d_sc = np.array([pair(s, sc) for s in both]); d_bt = np.array([pair(s, bt) for s in both])
    mb = [rng.integers(0, len(both), len(both)) for _ in range(B_)]
    res["matched"] = {"sentences": len(both),
                      "ours_better_share": round(float(np.mean([bt({K[i]['system']: i for i in by_sent[s]}['ours']) for s in both])), 4),
                      "comparator_better_share": round(float(np.mean([bt({K[i]['system']: i for i in by_sent[s]}['comparator']) for s in both])), 4),
                      "better_share_diff_ours_minus_comparator": round(float(d_bt.mean()), 4),
                      "better_share_diff_ci95": [round(float(np.percentile([d_bt[m].mean() for m in mb], q)), 4) for q in (2.5, 97.5)],
                      "mean_score_diff_ours_minus_comparator": round(float(d_sc.mean()), 4),
                      "mean_score_diff_ci95": [round(float(np.percentile([d_sc[m].mean() for m in mb], q)), 4) for q in (2.5, 97.5)],
                      "sentences_ours_scored_higher_equal_lower": [int((d_sc > 0).sum()), int((d_sc == 0).sum()), int((d_sc < 0).sum())]}
    return res

drop1 = set(art_only["ours"]) | set(art_only["comparator"]); drop2 = drop1 | set(art_shown["ours"]) | set(art_shown["comparator"])
R1 = json.load(open(P / "human_eval_round3/human_eval_results.json", encoding="utf-8"))["tokfix_reanalysis"]["primary"]
out = {"note": __doc__.split("\n\n")[0], "raters": raters, "rater_roles": "external lecturers, not involved in the study",
       "raters_pending": [c for c in ("C1", "C2", "C3") if c not in raters],
       "items_total": len(K), "artefact_only_items": art_only, "artefact_token_shown_items": art_shown,
       "primary": analyse(drop1, "artefact-only items excluded (addendum 2026-11-26)"),
       "sensitivity": analyse(drop2, "also excludes items whose output shows an artefact token next to real edits"),
       "round1_author_estimate_ours": {"better": R1["estimate"]["better"], "ci95": R1["ci95"]["better"],
                                       "worse": R1["estimate"]["worse"], "meaning_kept": R1["estimate"]["meaning_kept"]}}
json.dump(out, open(H / "human_eval2_results.json", "w", encoding="utf-8"), indent=1)
with open(H / "judgments_no_text.csv", "w", newline="", encoding="utf-8") as fh:      # for the release: no sentence text, no comments
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["item", "bea_dev_index", "system", "output_is", "artefact_only", "artefact_token_shown"] +
               [f"{r}_{c}" for r in raters for c in ("answer", "meaning_same", "verdict_for_output")])
    for i, r in sorted(K.items()):
        w.writerow([i, r["bea_dev_index"], r["system"], r["output_is"], int(i in drop1), int(i in drop2 - drop1)] +
                   [x for rr in raters for x in (ANS[rr][i]["better"], ANS[rr][i]["meaning"], V[rr][i])])
pr = out["primary"]
print(json.dumps({"per_system": pr["per_system"], "agreement": pr["agreement"], "matched": pr["matched"],
                  "sensitivity_better": {k: v["better"] for k, v in out["sensitivity"]["per_system"].items()},
                  "round1": out["round1_author_estimate_ours"]}, indent=1))
