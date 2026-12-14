"""Round 5: reconcile the round-3 overlap counts (80 / 107 exact, 25 / 22 normalised) with the
round-4 counts (53 / 67 exact) and relate both to the 417 training pairs removed in the deduplicated runs.

Reference sets
  ALL    every W&I+LOCNESS A, B, C training pair (34,308; indices in A+B+C file order)
  TRAIN  the 32,314 pairs used to train stage 2 (essay-level split; unchanged since round 3)
  ALL minus TRAIN = 1,623 holdout pairs + 371 pairs removed because their source also occurs in a holdout essay
Matching definitions
  exact       identical tokenised source string (case, punctuation and spacing included)
  normalised  identical after lower-casing and deleting everything except letters and digits, >= 20 such characters;
              the round-3 count includes exact matches, the round-4 count excludes them ("normalised only")
  near        neither of these; >= 6 word tokens and word-level similarity >= 0.8
The matcher is the one of overlap_audit_r4.py (its code is executed, not copied). Writes
round2_results/overlap_reconciliation_r5.json and overlap_records_r5.tsv (indices only; no sentence text)."""
import csv, hashlib, io, json, contextlib
from collections import Counter, defaultdict
from pathlib import Path
P = Path(r"<PROJECT>"); R = P / "round2_results"
code = (P / "round2_rescoring/overlap_audit_r4.py").read_text(encoding="utf-8").split("out = {\"rules\"")[0]
exec(code)                                                  # read_m2, norm, words, wi, train_idx, hold, match, dev, evals
OV4 = json.load(open(R / "overlap_audit_r4.json")); OV3 = json.load(open(R / "overlap_audit.json"))["wi_train_vs_evaluation_sources"]
train = set(train_idx); holdset = set(hold)
removed = [i for i in range(len(wi)) if i not in train and i not in holdset]
assert (len(wi), len(train), len(holdset), len(removed)) == (34308, 32314, 1623, 371)
status = lambda i: "train" if i in train else ("holdout" if i in holdset else "removed_source_in_holdout")
all_exact, all_norm = defaultdict(list), defaultdict(list)
for i, (s, _) in enumerate(wi):
    all_exact[s].append(i)
    if len(norm(s)) >= 20: all_norm[norm(s)].append(i)
out = {"definitions": __doc__, "reference_sets": {"all_WI_LOCNESS_ABC": 34308, "stage2_training": 32314, "holdout": 1623,
       "removed_source_in_holdout": 371, "distinct_sources_all": len({s for s, _ in wi}), "distinct_sources_training": len({wi[i][0] for i in train})}, "sets": {}}
rows = []
for name in ("bea2019_dev", "bea2019_test"):
    srcs = evals[name]; d = {"sentences": len(srcs)}
    ex_all = [k for k, s in enumerate(srcs) if s in all_exact]
    ex_tr = [k for k in ex_all if any(i in train for i in all_exact[srcs[k]])]
    diff = [k for k in ex_all if k not in set(ex_tr)]
    d["exact_vs_all_34308 (round 3)"] = len(ex_all); d["exact_vs_training_32314 (round 4)"] = len(ex_tr)
    assert len(ex_all) == OV3[name]["exact_matches"] and len(ex_tr) == OV4["sets"][name]["exact"]
    d["difference"] = len(diff)
    recs = sorted({i for k in diff for i in all_exact[srcs[k]]})
    assert not any(i in train for i in recs)
    d["records_behind_difference"] = {"training_file_pairs": len(recs), "by_status": dict(Counter(status(i) for i in recs)),
        "distinct_source_strings": len({wi[i][0] for i in recs}), "evaluation_sentences_shorter_than_20_letters_digits": sum(len(norm(srcs[k])) < 20 for k in diff),
        "evaluation_sentences_whose_source_is_in_the_holdout": sum(any(i in holdset for i in all_exact[srcs[k]]) for k in diff)}
    # round-3 normalised count (>= 20 chars, exact included) against both reference sets
    nl = [k for k, s in enumerate(srcs) if len(norm(s)) >= 20 and norm(s) in all_norm]
    nt = [k for k in nl if any(i in train for i in all_norm[norm(srcs[k])])]
    assert len(nl) == OV3[name]["normalised_matches_(>=20_chars)"]
    kinds = Counter(); per = {}; pairs = defaultdict(set)
    for k, s in enumerate(srcs):
        kind, hits = match(s)
        if kind: kinds[kind] += 1; per[k] = (kind, hits); pairs[kind].update(hits)
    long_exact = sum(1 for k, (kd, _) in per.items() if kd == "exact" and len(norm(srcs[k])) >= 20)
    d["normalised_incl_exact_ge20_vs_all (round 3)"] = len(nl); d["normalised_incl_exact_ge20_vs_training"] = len(nt)
    d["normalised_check"] = {"exact_ge20": long_exact, "normalised_only (round 4)": kinds["normalised"], "sum": long_exact + kinds["normalised"]}
    assert long_exact + kinds["normalised"] == len(nt), (long_exact, kinds, len(nt))
    d["round4_kinds"] = dict(kinds); d["round4_any"] = len(per)
    d["training_pairs_matched"] = {kd: len(v) for kd, v in pairs.items()} | {"any": len(set().union(*pairs.values()))}
    for k in sorted(set(ex_all) | set(per)):
        kd, hits = per.get(k, (None, []))
        rows.append([name, k, int(k in set(ex_all)), int(k in set(ex_tr)), kd or "", int(len(norm(srcs[k])) >= 20),
                     " ".join(map(str, all_exact.get(srcs[k], []))), " ".join(status(i) for i in all_exact.get(srcs[k], [])),
                     " ".join(map(str, sorted(hits)))])
    d["_pairs"] = {kd: v for kd, v in pairs.items()}; d["_per"] = per
    out["sets"][name] = d
_u = {i for r in rows if r[2] == 1 and r[3] == 0 for i in map(int, r[6].split())}
assert not (_u & train)
out["records_behind_both_differences"] = {"file_records": len(_u), "by_status": dict(Counter(status(i) for i in _u)), "distinct_source_strings": len({wi[i][0] for i in _u}),
    "evaluation_sentence_indices": {n: [r[1] for r in rows if r[0] == n and r[2] == 1 and r[3] == 0] for n in ("bea2019_dev", "bea2019_test")}}
# ---- the 417 removed training pairs
D_, T_ = out["sets"]["bea2019_dev"], out["sets"]["bea2019_test"]
sd = set().union(*D_["_pairs"].values()); st = set().union(*T_["_pairs"].values()); drop = sd | st
assert sorted(drop) == OV4["wi_train_indices_to_drop_for_dedup"] and len(drop) == 417
kind_of = {}
for order in ("exact", "normalised", "near"):
    for S in (D_, T_):
        for i in S["_pairs"].get(order, ()): kind_of.setdefault(i, order)
per_eval = [len(h) for S in (D_, T_) for _, h in S["_per"].values()]
cnt_src = Counter(wi[i][0] for i in drop)
out["dedup_417"] = {"training_pairs_removed": 417, "matched_by_dev_only": len(sd - st), "matched_by_test_only": len(st - sd), "matched_by_both": len(sd & st),
    "by_strongest_match": dict(Counter(kind_of.values())), "evaluation_sentences_with_a_match": {"dev": D_["round4_any"], "test": T_["round4_any"], "total": len(per_eval)},
    "training_pairs_matched_per_evaluation_sentence": {"max": max(per_eval), "evaluation_sentences_matching_exactly_one": sum(x == 1 for x in per_eval), "evaluation_sentences_matching_two_or_more": sum(x > 1 for x in per_eval)},
    "distinct_sources_among_417": len(cnt_src), "pairs_whose_source_is_shorter_than_20_letters_digits": sum(len(norm(wi[i][0])) < 20 for i in drop),
    "most_repeated_source_occurrences": sorted(cnt_src.values(), reverse=True)[:10],
    "exact_pairs_dev": len(D_["_pairs"]["exact"]), "exact_pairs_test": len(T_["_pairs"]["exact"]),
    "exact_pairs_union": len(D_["_pairs"]["exact"] | T_["_pairs"]["exact"])}
# ---- anything left after removal? (re-run the matcher on the 31,897 remaining pairs)
left = {}
for i in drop:
    s = wi[i][0]; by_exact[s] = [j for j in by_exact[s] if j != i]
    if not by_exact[s]: del by_exact[s]
    n = norm(s)
    if n in by_norm:
        by_norm[n] = [j for j in by_norm[n] if j != i]
        if not by_norm[n]: del by_norm[n]
    w = tw[i]
    for k in range(len(w) - 2): tri[tuple(w[k:k + 3])].discard(i)
for name in ("bea2019_dev", "bea2019_test"):
    c = Counter(); pr = set(); idx = []
    for k, s in enumerate(evals[name]):
        kd, h = match(s)
        if kd: c[kd] += 1; pr.update(h); idx.append(k)
    left[name] = {"evaluation_sentences": dict(c), "training_pairs": len(pr), "indices": idx}
out["after_removing_417"] = left
# ---- did any data change between the rounds?
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
out["data_files_sha256"] = {Path(f).name: sha(D / f) for f in ("wi+locness/m2/A.train.gold.bea19.m2", "wi+locness/m2/B.train.gold.bea19.m2", "wi+locness/m2/C.train.gold.bea19.m2", "wi+locness/m2/ABCN.dev.gold.bea19.m2", "wi+locness/test/ABCN.test.bea19.orig")}
for d in out["sets"].values(): d.pop("_pairs"); d.pop("_per")
json.dump(out, open(R / "overlap_reconciliation_r5.json", "w", encoding="utf-8"), indent=1)
with open(R / "overlap_records_r5.tsv", "w", encoding="utf-8", newline="\n") as f:
    f.write("evaluation_set\tsentence_index\texact_in_all_34308\texact_in_training_32314\tround4_match_type\tat_least_20_letters_digits\texact_matching_file_indices\tstatus_of_those_records\ttraining_indices_counted_in_round4\n")
    for r in rows: f.write("\t".join(map(str, r)) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "definitions"}, indent=1))
