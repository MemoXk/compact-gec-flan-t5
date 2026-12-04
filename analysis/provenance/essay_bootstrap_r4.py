"""Essay-level (cluster) bootstrap as a robustness check for every BEA-2019 development and CoNLL-2014 comparison of the
round-4 paper (strict-review request: sentences of one essay are not independent).

Inputs: the released per-sentence edit counts (release/.../results/per_sentence_counts, written by analysis/verify.py
with the round-4 tokenisation fix), the comparisons of analysis/table_spec.json and the sentence-level results in
results/verified/verified_scores.json. Essay of every sentence: BEA-2019 development from the official JSON essays (the
sequential alignment of wi_essays.py, A, B, C and N dev files in ABCN order); CoNLL-2014 from the 50 <DOC> elements of
official-2014.0.sgml (sequential alignment of the M2 sentences to the document texts).
Method: 2,000 resamples of essays with replacement (generator seeded by "<name>|<benchmark>|essay"); a sentence's weight
is the number of times its essay is drawn; the statistic is the same mean of per-pair F0.5 differences; 95% / 90%
percentile intervals, two-sided p as in the paper, Holm within the same table families. Subset rows (c4, non-overlap)
are skipped. Output: round2_results/essay_bootstrap_r4.json and a printed list of decisions that differ."""
import hashlib, html, json, re, sys
from pathlib import Path
import numpy as np
P = Path(r"<PROJECT>"); PKG = P / "release/compact-gec-flan-t5"; DATA = PKG / "data"
sys.path.insert(0, str(P / "round2_rescoring")); from wi_essays import essay_ids, _norm
B_, MARGIN = 2000, 0.01

# ---------------------------------------------------------------- essay of every sentence
dev = []
for lev in "ABCN":
    ids, n_e, unm, _, _ = essay_ids(DATA / f"wi+locness/json/{lev}.dev.json", DATA / f"wi+locness/m2/{lev}.dev.gold.bea19.m2")
    dev += [f"{lev}:{x}" for x in ids]; print(f"dev {lev}: {len(ids)} sentences, {n_e} essays, {unm} unmatched")
assert len(dev) == 4384
sg = (DATA / "conll14st-test-data/noalt/official-2014.0.sgml").read_text(encoding="utf-8", errors="replace")
docs = [(m.group(1), _norm(html.unescape(re.sub(r"<[^>]+>", " ", m.group(2))))) for m in re.finditer(r'<DOC nid="(\d+)">(.*?)</DOC>', sg, re.S)]
conll_src = [l[2:].rstrip("\n") for l in open(DATA / "conll14st-test-data/noalt/official-2014.combined.m2", encoding="utf-8") if l.startswith("S ")]
conll, d_, cur, unm = [], 0, 0, 0
for s in conll_src:
    k = _norm(s); pos = docs[d_][1].find(k, cur) if k else cur
    if pos < 0 and d_ + 1 < len(docs) and k and docs[d_ + 1][1].find(k) >= 0: d_ += 1; pos = docs[d_][1].find(k)
    if pos < 0: unm += 1
    else: cur = pos + len(k)
    conll.append(docs[d_][0])
print(f"conll: {len(conll)} sentences, {len(docs)} documents, {len(set(conll))} used, {unm} unmatched")
assert len(conll) == 1312 and len(docs) == 50 and len(set(conll)) == 50
CLUSTER = {"bea_dev": dev, "conll": conll}

# ---------------------------------------------------------------- comparisons
def cnt(system, b):
    return np.loadtxt(PKG / f"results/per_sentence_counts/{b}/{system}.tsv", skiprows=1, dtype=np.int64).reshape(-1, 3)
def f05(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0; r = tp / (tp + fn) if tp + fn else 1.0
    return 1.25 * p * r / (0.25 * p + r) if (p + r) else 0.0
def f05v(t):
    tp, fp, fn = t[:, 0].astype(float), t[:, 1].astype(float), t[:, 2].astype(float)
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0); r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 1.0)
    return np.where(p + r > 0, 1.25 * p * r / np.maximum(0.25 * p + r, 1e-12), 0.0)
def cluster_weights(name, b):
    lab = CLUSTER[b]; u = sorted(set(lab)); idx = np.array([u.index(x) for x in lab])
    rng = np.random.default_rng(int(hashlib.sha1(f"{name}|{b}|essay".encode()).hexdigest()[:8], 16))
    draws = rng.integers(0, len(u), size=(B_, len(u)))
    return np.stack([np.bincount(r, minlength=len(u))[idx] for r in draws]).astype(np.int32), len(u)
VER = json.load(open(PKG / "results/verified/verified_scores.json"))["comparisons"]
spec = json.load(open(PKG / "analysis/table_spec.json"))
res = {}
for row in spec:
    if row.get("subset"): continue
    for b in row["benchmarks"]:
        if b not in CLUSTER: continue
        key = f"{row['table']}|{row['name']}|{b}"
        ca = [cnt(a, b) for a, _ in row["pairs"]]; cb = [cnt(x, b) for _, x in row["pairs"]]
        W, n_cl = cluster_weights(row["name"], b)
        d = np.mean([f05v(W @ x) - f05v(W @ y) for x, y in zip(ca, cb)], axis=0)
        obs = float(np.mean([f05(*x.sum(0)) - f05(*y.sum(0)) for x, y in zip(ca, cb)]))
        assert abs(obs - VER[key]["delta"]) < 1e-6, key
        res[key] = {"table": row["table"], "benchmark": b, "clusters": n_cl, "delta": round(obs, 6),
                    "ci95": [round(float(np.percentile(d, 2.5)), 6), round(float(np.percentile(d, 97.5)), 6)],
                    "ci90": [round(float(np.percentile(d, 5)), 6), round(float(np.percentile(d, 95)), 6)],
                    "p_two_sided": round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4),
                    "sentence_level": {k: VER[key][k] for k in ("ci95", "ci90", "p_two_sided", "p_holm")}}
# Holm within each table, using every comparison of the family: the c4 and subset cells keep their sentence-level p
for tab in sorted({v["table"] for v in VER.values()}):
    ks = [k for k, v in VER.items() if v["table"] == tab]
    ps = {k: (res[k]["p_two_sided"] if k in res else VER[k]["p_two_sided"]) for k in ks}
    run = 0.0
    for rank, k in enumerate(sorted(ks, key=ps.get)):
        run = max(run, min(1.0, (len(ks) - rank) * ps[k]))
        if k in res: res[k]["p_holm"] = round(run, 4)
def dec(ci95, ci90, ph): return ("SIG" if ph < 0.05 else "NEG" if -MARGIN < ci90[0] and ci90[1] < MARGIN else "inc", ci95[0] > 0 or ci95[1] < 0)
changes = []
for k, v in res.items():
    s_ = v["sentence_level"]; a, b_ = dec(s_["ci95"], s_["ci90"], s_["p_holm"]), dec(v["ci95"], v["ci90"], v["p_holm"])
    v["decision_sentence"], v["decision_essay"] = a[0], b_[0]; v["ci95_excludes_zero_sentence"], v["ci95_excludes_zero_essay"] = a[1], b_[1]
    if a != b_: changes.append(k)
width = {b: float(np.median([(v["ci95"][1] - v["ci95"][0]) / max(1e-9, v["sentence_level"]["ci95"][1] - v["sentence_level"]["ci95"][0])
                             for v in res.values() if v["benchmark"] == b])) for b in CLUSTER}
out = {"method": __doc__.split("\n\n", 1)[1].strip(), "clusters": {"bea_dev": len(set(dev)), "conll": 50},
       "median_ci95_width_ratio_essay_over_sentence": {b: round(w, 3) for b, w in width.items()},
       "decision_changes": changes, "comparisons": res}
json.dump(out, open(P / "round2_results/essay_bootstrap_r4.json", "w", encoding="utf-8"), indent=1)
print(len(res), "comparisons; median CI width ratio (essay / sentence):", out["median_ci95_width_ratio_essay_over_sentence"])
for k in changes:
    v = res[k]; print(f"  CHANGE {k}: sentence {v['decision_sentence']} CI {v['sentence_level']['ci95']} Holm {v['sentence_level']['p_holm']} "
                      f"-> essay {v['decision_essay']} CI {v['ci95']} Holm {v['p_holm']}")
