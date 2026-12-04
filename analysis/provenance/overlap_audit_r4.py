"""Round 4 (reviewer 1, comment 1): break the learner-data overlap down by match type and by correction.

Training set = the 32,314 essay-level stage-2 training pairs (Notebook E). For every evaluation sentence we report the
strongest match against the training SOURCES:
  exact       identical tokenised string
  normalised  same lower-cased letters and digits (case, spacing and punctuation ignored), >= 20 such characters
  near        not exact/normalised; >= 6 word tokens and word-level similarity ratio >= 0.8 (difflib) to a training source
              that shares at least two word trigrams (candidate filter)
For BEA-2019 development (which has references) a match 'keeps the same correction' when the training target equals
the development reference of annotator 0 for that sentence.
Writes round2_results/overlap_audit_r4.json (counts, rules, index lists; no sentence text) and
round2_results/wi_train_drop_for_dedup.txt (W&I training indices, A+B+C file order, to remove in the dedup rerun)."""
import csv, json, re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

P = Path(r"<PROJECT>"); R = P / "round2_results"
D = P / "release/compact-gec-flan-t5/data"
def norm(s): return re.sub(r"[^0-9a-z]", "", s.lower())
def words(s): return re.findall(r"[0-9a-z]+", s.lower())
def read_m2(path):
    out = []
    for b in Path(path).read_text(encoding="utf-8").strip().split("\n\n"):
        ls = b.split("\n"); toks = ls[0][2:].split(); ed = defaultdict(list)
        for ln in ls[1:]:
            f = ln[2:].split("|||"); s, e = map(int, f[0].split()); a = int(f[-1])
            if f[1] not in ("noop", "UNK"): ed[a].append((s, e, [] if f[2] in ("", "-NONE-") else f[2].split()))
        tg = {}
        for a, es in (ed.items() if ed else [(0, [])]):
            o, off = list(toks), 0
            for s, e, rep in sorted(es): o[s + off:e + off] = rep; off += len(rep) - (e - s)
            tg[a] = " ".join(o)
        out.append((" ".join(toks), tg))
    return out
# W&I training pairs in A+B+C order and the essay-level training subset of Notebook E
wi = [x for b in "ABC" for x in read_m2(D / f"wi+locness/m2/{b}.train.gold.bea19.m2")]
assert len(wi) == 34308
ess = {int(r["index"]): r["essay_id"] for r in csv.DictReader(open(R / "E/session1/wi_sentence_essay.tsv", encoding="utf-8"), delimiter="\t")}
hold = [int(x) for x in (R / "E/session1/wi_holdout_essay_index.txt").read_text().split()]
hold_ess = {ess[i] for i in hold}; hold_src = {wi[i][0] for i in hold}
train_idx = [i for i in range(len(wi)) if ess[i] not in hold_ess and wi[i][0] not in hold_src]
assert len(train_idx) == json.load(open(R / "E/session1/r2E_results.json"))["wi_essay_split"]["train_pairs"] == 32314
tsrc = {i: wi[i][0] for i in train_idx}; ttgt = {i: wi[i][1][0] for i in train_idx}
by_exact, by_norm = defaultdict(list), defaultdict(list)
for i, s in tsrc.items():
    by_exact[s].append(i)
    if len(norm(s)) >= 20: by_norm[norm(s)].append(i)
tri = defaultdict(set); tw = {}
for i, s in tsrc.items():
    w = words(s); tw[i] = w
    for k in range(len(w) - 2): tri[tuple(w[k:k + 3])].add(i)
def match(s):
    if s in by_exact: return "exact", by_exact[s]
    n = norm(s)
    if len(n) >= 20 and n in by_norm: return "normalised", by_norm[n]
    w = words(s)
    if len(w) >= 6:
        cnt = Counter(j for k in range(len(w) - 2) for j in tri.get(tuple(w[k:k + 3]), ()))
        best = [(SequenceMatcher(None, w, tw[j], autojunk=False).ratio(), j) for j, c in cnt.items() if c >= 2]
        hits = [j for r, j in best if r >= 0.8]
        if hits: return "near", hits
    return None, []
dev = read_m2(D / "wi+locness/m2/ABCN.dev.gold.bea19.m2")
evals = {"bea2019_dev": [s for s, _ in dev],
         "bea2019_test": [l.rstrip("\n") for l in open(D / "wi+locness/test/ABCN.test.bea19.orig", encoding="utf-8")],
         "conll2014_test": [s for s, _ in read_m2(D / "conll14st-test-data/noalt/official-2014.combined.m2")],
         "jfleg_test": [l.rstrip("\n") for l in open(D / "jfleg/test.src", encoding="utf-8")]}
out = {"rules": __doc__.split("\n\n")[1], "training_pairs": len(train_idx), "sets": {}}
drop = set(); dev_nonoverlap = []
for name, srcs in evals.items():
    kinds, per, examples_len = Counter(), [], Counter()
    same_corr = Counter()
    for k, s in enumerate(srcs):
        kind, hits = match(s); per.append(kind)
        if kind:
            kinds[kind] += 1
            if name.startswith("bea2019"): drop.update(hits)
            if kind == "exact": examples_len["<20 letters/digits" if len(norm(s)) < 20 else ">=20 letters/digits"] += 1
            if name == "bea2019_dev":
                ref = dev[k][1].get(0, s); unchanged = ref == s
                same = any(ttgt[j] == ref for j in hits)
                same_corr[("same correction" if same else "different correction") + (" (reference unchanged)" if unchanged else "")] += 1
        elif name == "bea2019_dev": dev_nonoverlap.append(k)
    out["sets"][name] = {"sentences": len(srcs), "exact": kinds["exact"], "normalised_only": kinds["normalised"],
                         "near_duplicate_only": kinds["near"], "any": sum(kinds.values()),
                         "exact_by_length": dict(examples_len), **({"bea_dev_by_correction": dict(same_corr)} if name == "bea2019_dev" else {})}
    print(name, out["sets"][name])
out["bea2019_dev_nonoverlap_indices"] = dev_nonoverlap
out["wi_train_indices_to_drop_for_dedup"] = sorted(drop)
out["dedup_note"] = "training pairs whose source matches a BEA-2019 dev or test sentence (any of the three match types)"
json.dump(out, open(R / "overlap_audit_r4.json", "w"), indent=1)
(R / "wi_train_drop_for_dedup.txt").write_text("\n".join(map(str, sorted(drop))) + "\n")
print("training pairs to drop for the dedup rerun:", len(drop), "| BEA dev sentences without any overlap:", len(dev_nonoverlap))
