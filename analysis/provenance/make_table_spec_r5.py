"""Write release_src/analysis/table_spec.json for the round-5 paper (T3n / T3all: 14 rows with the pairs of Tables 2-4; T5m new) from the exact pairs and comparison names used in
E_analysis.json and F_analysis.json (the bootstrap generator is seeded by "<comparison name>|<benchmark>", so identical
names and pairs give identical intervals). Table ids follow the round-4 paper; each table id is one Holm family:
  T2      Table 2 comparisons with the baselines (BEA-2019 development and CoNLL-2014)
  T3      Table 3 one-factor ablations (30 cells; N+ rows are reported in the paper with the sign reversed, P - N+)
  T3x     N+ against N (quoted in Section 5.2 for equivalence only)
  T3s     per-seed filtering results quoted in Section 5.2
  T3n     the 14 BEA-2019 development comparisons of Tables 2-4 that involve a stage-2 model, on the 4,295 sentences without
          training overlap (Section 5.2)
  T3all   the same 14 comparisons on all 4,384 sentences
  T4      Table 4 learner-data budget, three seeds
  T5      Table 5 deployment candidates (seed 42, BEA-2019 development)
  T5m     matched threshold and decoder effects among the deployment candidates (Section 5.4)
  T5grid  threshold grid against tau = 0 (seed 42, BEA-2019 development)"""
import json
from pathlib import Path
P = Path(r"<PROJECT>"); R = P / "round2_results"
A = json.load(open(R / "E_analysis.json", encoding="utf-8")); AF = json.load(open(R / "F_analysis.json", encoding="utf-8"))
def pairs_of(A_, tab, name):
    ps = {json.dumps(r["pairs"]) for r in A_["tables"][tab] if r["name"] == name}; assert len(ps) == 1, (tab, name, ps)
    return json.loads(ps.pop())
def benches(A_, tab, name): return sorted({r["benchmark"] for r in A_["tables"][tab] if r["name"] == name}, key=["c4", "bea_dev", "conll"].index)
spec = []
def add(table, name, pairs, bl, subset=None, note=None):
    e = {"table": table, "name": name, "pairs": pairs, "benchmarks": bl}
    if subset: e["subset"] = subset
    if note: e["note"] = note
    spec.append(e)
for name in ("final_vs_qwen_fourshot", "final_vs_coedit_large", "final_vs_gec_t5_small", "final_vs_gec_t5_base"):
    add("T2", name, pairs_of(A, "T6", name), ["bea_dev", "conll"])
add("T2", "primary_vs_gector", pairs_of(AF, "TF", "primary_vs_gector"), ["bea_dev", "conll"])
for name in ("human_data_stage", "noedit_two_stage", "noedit_stage1", "threshold_tau0", "refinement", "length_penalty_0.7_vs_1.0"):
    add("T3", name, pairs_of(A, "T4", name), ["c4", "bea_dev", "conll"])
for name in ("nplus_vs_identity_stage1", "nplus_vs_identity_two_stage"):
    add("T3", name, pairs_of(AF, "TF", name), ["c4", "bea_dev", "conll"], note="Table 3 shows the negated difference (P minus N+)")
cu = {r["name"]: r for r in A["cleaning_c4_uncontaminated"]["comparisons"]}
add("T3", "cleaning_pooled", cu["cleaning_pooled"]["pairs"], ["c4"], subset="c4_uncontaminated")
cl = A["cleaning_learner_benchmarks"]["comparisons"]; assert len({json.dumps(r["pairs"]) for r in cl}) == 1
add("T3", "cleaning_pooled_learner", cl[0]["pairs"], ["bea_dev", "conll"])
add("T3", "dedup_vs_primary", pairs_of(AF, "TF", "dedup_vs_primary"), ["c4", "bea_dev", "conll"])
for name in ("nplus_vs_no_identity_stage1", "nplus_vs_no_identity_two_stage"):
    add("T3x", name, pairs_of(AF, "TF", name), ["c4", "bea_dev", "conll"])
for r in A["cleaning_learner_benchmarks"]["per_seed"]:
    e = {"table": "T3s", "name": r["name"] + "_learner", "pairs": r["pairs"], "benchmarks": ["bea_dev", "conll"]}
    if e not in spec: spec.append(e)
for name in ("budget_50_vs_25_3seeds", "budget_100_vs_50_3seeds"):
    add("T4", name, pairs_of(AF, "TF", name), ["c4", "bea_dev", "conll"])
for r in AF["tables"]["TF_deploy_bea_dev_s42"]: add("T5", r["name"], r["pairs"], ["bea_dev"])
STAGE1_ONLY = {"noedit_stage1", "nplus_vs_identity_stage1", "cleaning_pooled_learner"}                 # no stage-2 model on either side
FAM14 = [e for e in spec if e["table"] in ("T2", "T3", "T4") and "bea_dev" in e["benchmarks"] and e["name"] not in STAGE1_ONLY]
for e in FAM14: add("T3n", e["name"] + "|nonoverlap", e["pairs"], ["bea_dev"], subset="bea_dev_nonoverlap")
for e in FAM14: add("T3all", e["name"], e["pairs"], ["bea_dev"])
_v = lambda c: f"F/var_{c}"
for name, a_, b_ in (("threshold_greedy", "greedy+tau0", "greedy"), ("threshold_beam", "beam+tau0", "beam"), ("threshold_beam_refine", "beam+refine+tau0 (primary)", "grid_taunone"),
                     ("beam_vs_greedy_no_threshold", "beam", "greedy"), ("beam_vs_greedy_threshold", "beam+tau0", "greedy+tau0")):
    add("T5m", name, [[_v(a_), _v(b_)]], ["bea_dev"])
for r in AF["tables"]["TF_tau_grid_bea_dev_s42"]: add("T5grid", r["name"], r["pairs"], ["bea_dev"])
fam = {}
for e in spec: fam[e["table"]] = fam.get(e["table"], 0) + len(e["benchmarks"])
assert fam["T2"] == 10 and fam["T3"] == 30 and fam["T4"] == 6 and fam["T5"] == 4 and fam["T5grid"] == 8 and fam["T3n"] == fam["T3all"] == 14 and fam["T5m"] == 5, fam
out = P / "round2_rescoring/release_src/analysis/table_spec.json"
json.dump(spec, open(out, "w", encoding="utf-8"), indent=1); print("wrote", out, len(spec), "rows; cells per family:", fam)
