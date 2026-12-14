"""Round 5 (all 14 overlap comparisons; matched threshold effects), from the released per-sentence counts with the released bootstrap code.

T3n5 / T3all5  every BEA-2019 development comparison of Tables 2-4 that involves a stage-2 model, with exactly the seed
               pairs of those tables, on the 4,295 sentences without training overlap / on all 4,384 sentences. There are
               14: five comparators (Table 2), seven ablations (Table 3), two budget steps (Table 4). The round-4 analysis
               had 13 rows: the length-penalty contrast was missing, and the learner-data stage used three of its four pairs.
T5m            matched threshold effects (same decoder, with minus without tau; seed 42) and, for context, the decoder
               effect at a fixed threshold setting. One Holm family.
Writes round2_results/r5_analysis.json."""
import json, re, sys
from pathlib import Path
import numpy as np
P = Path(r"<PROJECT>"); PKG = P / "release/compact-gec-flan-t5"; R = P / "round2_results"
src = (PKG / "analysis/verify.py").read_text(encoding="utf-8")
V = {"np": np, "json": json, "hashlib": __import__("hashlib"), "MARGIN": 0.01, "B_": 2000}
exec(re.search(r"def f05\(tp.*?\n(?=def read_hyps)", src, re.S).group(0), V); CNT = V["CNT"] = {}
exec(src[src.index("def weights(name, n):"):src.index("comparisons = {}")], V); compare, prf = V["compare"], V["prf"]
def load(s):
    if (s, "bea_dev") not in CNT:
        CNT[(s, "bea_dev")] = np.loadtxt(PKG / f"results/per_sentence_counts/bea_dev/{s}.tsv", skiprows=1, dtype=int); assert len(CNT[(s, "bea_dev")]) == 4384
spec = json.load(open(P / "round2_rescoring/release_src/analysis/table_spec.json", encoding="utf-8"))
pairs = {(e["table"], e["name"]): e["pairs"] for e in spec if "bea_dev" in e["benchmarks"]}
STAGE1_ONLY = {"noedit_stage1", "nplus_vs_identity_stage1", "cleaning_pooled_learner"}            # no stage-2 model on either side
FAM = [(t, n) for t, n in pairs if t in ("T2", "T3", "T4") and n not in STAGE1_ONLY]
assert [sum(t == x for t, _ in FAM) for x in ("T2", "T3", "T4")] == [5, 7, 2], FAM
keep = [int(x) for x in (PKG / "splits/bea_dev_nonoverlap_index.txt").read_text().split()]; MASK = np.zeros(4384, bool); MASK[keep] = True; assert MASK.sum() == 4295
def family(rows, mask=None, suffix=""):
    out = []
    for t, n, pr in rows:
        for a, b in pr: load(a); load(b)
        out.append({"table": t, "name": n, **compare(n + suffix, pr, "bea_dev", mask)})
    for pk, hk in (("p_two_sided", "p_holm"), ("p_two_sided_add_one", "p_holm_add_one")):
        run = 0.0
        for rank, r in enumerate(sorted(out, key=lambda r: r[pk])): run = max(run, min(1.0, (len(out) - rank) * r[pk])); r[hk] = round(run, 4)
    return out
rows = [(t, n, pairs[(t, n)]) for t, n in FAM]
out = {"T3all5": family(rows), "T3n5": family(rows, MASK, "|nonoverlap")}
v = lambda c: f"F/var_{c}"
MATCH = [("T5m", "threshold_greedy", [[v("greedy+tau0"), v("greedy")]]), ("T5m", "threshold_beam", [[v("beam+tau0"), v("beam")]]),
         ("T5m", "threshold_beam_refine", [[v("beam+refine+tau0 (primary)"), v("grid_taunone")]]),
         ("T5m", "beam_vs_greedy_no_threshold", [[v("beam"), v("greedy")]]), ("T5m", "beam_vs_greedy_threshold", [[v("beam+tau0"), v("greedy+tau0")]])]
out["T5m"] = family(MATCH)
out["T5_scores"] = {c: prf(CNT[(v(c), "bea_dev")]) for c in ("greedy", "greedy+tau0", "beam", "beam+tau0", "grid_taunone", "beam+refine+tau0 (primary)")}
# which T3n5 decisions differ from the full set?
zero = lambda r: r["ci95"][0] > 0 or r["ci95"][1] < 0
eq = lambda r: r["ci90"][0] > -0.01 and r["ci90"][1] < 0.01
chg = [(a["name"], round(a["delta"], 6), round(b["delta"], 6), round(b["delta"] - a["delta"], 6), zero(a) == zero(b), eq(a) == eq(b), a["p_holm"], b["p_holm"]) for a, b in zip(out["T3all5"], out["T3n5"])]
out["nonoverlap_vs_all"] = {"comparisons": len(chg), "max_abs_change": max(abs(c[3]) for c in chg), "ci95_zero_exclusion_changes": [c[0] for c in chg if not c[4]], "equivalence_changes": [c[0] for c in chg if not c[5]]}
json.dump(out, open(R / "r5_analysis.json", "w"), indent=1)
for c in chg: print(c)
print(out["nonoverlap_vs_all"])
for r in out["T5m"]: print(r["name"], r["delta"], r["ci95"], r["p_two_sided"], r["p_holm"], r["p_holm_add_one"])
for k, s in out["T5_scores"].items(): print(k, s)
