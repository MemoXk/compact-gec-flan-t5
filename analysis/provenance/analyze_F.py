"""Round-4 analysis of Notebook F (IJIES 20267827, accept after major revision).

Every score is recomputed locally with the released verifier's own scorer code (analysis/verify.py, executed up to its
scoring loop) and each Notebook F system is asserted to reproduce the score Kaggle reported. Notebook E systems and the
package systems come from the shared score cache (same keys as analyze_E.py).

    python analyze_F.py --part 0 --nparts 5     # optional: fill the shared score cache in parallel (no python -I: numpy)
    python analyze_F.py                          # statistics -> round2_results/F_analysis.json

Contents (reviewer comment in brackets):
  TF            round-4 contrasts on C4 / BEA dev / CoNLL: matched-update identity control N+ at stage 1 and after
                stage 2 [R1.4]; three-seed budget curve [R2.3]; overlap-deduplicated stage 2 vs primary [R1.1];
                GECToR vs ours when session 3 is present [R2.1]
  TF_nonoverlap the main paired comparisons recomputed on the 4,295 BEA-2019 dev sentences without any overlap with the
                essay-level training sources [R1.1]
  seed spreads, budget curve (mean, SD), absolute scores on the non-overlap subset
  comparator profile: P / R / F0.5 / share of sentences edited, incl. Qwen [R1.6]
  c4_626_profile: the 626 uncontaminated C4 pairs vs the other 4,374 (length, reference edits, ERRANT types) [R2.3]
  copied from the Kaggle results (single run, no saved outputs, so no bootstrap): threshold grid optimum per endpoint
  [R1.3], deployment variants with quality, over-correction and cost [R2.5], length/truncation counts [R1.6], CTSEG
  summary [R2.1], C4 stage-1 audit [R1.1], blind-test files
Statistics as analyze_E.py: paired bootstrap over sentences (2,000 resamples, generator seeded by comparison name and
benchmark); several seed pairs -> mean of per-pair F0.5 deltas under the same resample; 95%/90% percentile intervals
(marginal, unadjusted); p = 2 min(share <= 0, share >= 0) (zeros count in both tails) with the tail counts, plus the
add-one version 2 min((k_le + 1), (k_ge + 1)) / (B + 1); Holm within each table; TOST for a +/-0.01 margin.
"""
import argparse, csv, hashlib, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

P = Path(r"<PROJECT>")
PKG = P / "release/compact-gec-flan-t5"; R = P / "round2_results"; E = R / "E"; F = R / "F"
ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int); ap.add_argument("--nparts", type=int, default=1); ap.add_argument("--before-fix", action="store_true", help="BEA dev without the round-4 tokenisation fix (for the letter)")
args = ap.parse_args()

# ---------------------------------------------------------------- the released verifier's scorers, verbatim
src = (PKG / "analysis/verify.py").read_text(encoding="utf-8")
head = src[:src.index("# ---------------------------------------------------------------- score every released output")]
V = {"__file__": str(PKG / "analysis/verify.py"), "__name__": "verify_lib"}
argv, sys.argv = sys.argv, ["verify.py"]; exec(compile(head, "verify.py", "exec"), V); sys.argv = argv
f05, prf, cached, CACHE = V["f05"], V["prf"], V["cached"], V["CACHE"]

csv.field_size_limit(10 ** 9)
def col(path, c): return [r[c] for r in csv.DictReader(open(path, encoding="utf-8"))]
BENCH4 = ("c4", "bea_dev", "conll", "jfleg")
SYS = {}                                          # name -> {bench: (csv path, column)}
def add(name, d, tag, c, benches=BENCH4):
    SYS[name] = {b: (d / f"pred_{b}_{tag}.csv", c) for b in benches if (d / f"pred_{b}_{tag}.csv").exists()}
    assert SYS[name], name
SEEDS = (42, 1337, 2024)
# Notebook E systems used here (already verified by analyze_E.py; cache hits)
for s in SEEDS:
    add(f"E/final_e{s}", E / "session1", f"final_e{s}", "ref1_tau0.0")
    add(f"E/final_e{s}_no_threshold", E / "session1", f"final_e{s}", "ref1_taunone")
    add(f"E/final_e{s}_no_refinement", E / "session1", f"final_e{s}", "ref0_tau0.0")
    add(f"E/nogate_e{s}", E / "session2", f"nogate_e{s}", "ref1_tau0.0")
    add(f"E/nogate_e{s}_no_threshold", E / "session2", f"nogate_e{s}", "ref1_taunone")
for f_ in (25, 50): add(f"E/final_curve{f_}", E / "session2", f"final_curve{f_}", "ref1_tau0.0")
add("E/noedit_s1337_e1337", E / "session3", "noedit_s1337_e1337", "ref1_tau0.0")
add("E/clean_s1337_e1337", E / "session3", "clean_s1337_e1337", "ref1_tau0.0")
add("baselines/coedit-large", E / "session1", "coedit-large", "pred_retok", ("bea_dev", "conll", "jfleg"))
# Notebook F systems (asserted against Kaggle below)
F1, F2, F3 = F / "session1", F / "session2", F / "session3"
add("F/nplus_stage1", F1, "nplus_stage1", "ref1_tau0.0")
add("F/nplus_stage1_no_threshold", F1, "nplus_stage1", "ref1_taunone")
for s in SEEDS:
    add(f"F/nplus_e{s}", F1, f"nplus_e{s}", "ref1_tau0.0")
    add(f"F/dedup_e{s}", F2, f"dedup_e{s}", "ref1_tau0.0")
for f_ in (25, 50):
    for s in (1337, 2024): add(f"F/final_curve{f_}_s{s}", F1, f"final_curve{f_}_s{s}", "ref1_tau0.0")
HAVE_GECTOR = (F3 / "pred_bea_dev_gector.csv").exists()
if HAVE_GECTOR: add("baselines/gector-roberta-base-5k", F3, "gector", "pred_retok", ("bea_dev", "conll", "jfleg"))
# session 6: the seed-42 BEA-dev threshold grid and deployment variants of session 2 again, with the outputs saved
F6 = F / "session6"; VAR_CSV = F6 / "pred_bea_dev_variants_s42.csv"
VAR_COLS = next(csv.reader(open(VAR_CSV, encoding="utf-8")))[1:] if VAR_CSV.exists() else []
for c_ in VAR_COLS: add(f"F/var_{c_}", F6, "variants_s42", c_, ("bea_dev",))
VPRIM = "F/var_beam+refine+tau0 (primary)"
PKG_SYS = ["final_stage1", "final_stage1_no_threshold", "nogate_stage1",
           "baselines/gec-t5-small-clang8", "baselines/gec-t5-base-clang8", "baselines/qwen2.5-1.5b_fourshot"]
manifest = json.load(open(PKG / "outputs/manifest.json"))

def hyps(system, bench):
    if system in SYS: p, c = SYS[system][bench]; return col(p, c)
    return V["read_hyps"](system, bench)
def benches(system): return list(SYS[system]) if system in SYS else [b for b in manifest[system] if b in BENCH4]

# alignment checks: every prediction file is in the verifier's sentence order
C4SRC = [r["src"] for r in V["C4"]]; BEASRC, _ = V["bea_gold"]()
CONLLSRC = [b.split("\n")[0][2:].strip() for b in V["CONLL_GOLD"].read_text(encoding="utf-8").strip().split("\n\n")]
JFSRC = [l.rstrip("\n") for l in open(V["JF"] / "test.src", encoding="utf-8")]
SRC = {"c4": C4SRC, "bea_dev": BEASRC, "conll": CONLLSRC, "jfleg": JFSRC}
for name, bs in SYS.items():
    for b, (p, c) in bs.items():
        s_ = col(p, "src")
        if b in ("c4", "bea_dev"): assert s_ == SRC[b], f"{name}: {b} order differs"
        assert len(s_) == len(SRC[b]), f"{name}: {b} has {len(s_)} rows"

def jfleg(h, tag):
    p = CACHE / ("jf_" + hashlib.sha1("\n".join(h).encode()).hexdigest() + ".json")
    if p.exists(): return json.load(open(p))
    v = V["jfleg_gleu"](h, tag); json.dump(v, open(p, "w")); return v
def counts(system, b, tokfix=None):
    """tokfix (round 4): BEA-dev counts with retok.restore_source_tokens; tokfix=False gives the pre-fix counts (old cache key),
    used only to check that local scoring reproduces the numbers Kaggle reported."""
    tokfix = (not args.before_fix) if tokfix is None else tokfix
    h = hyps(system, b); sha = hashlib.sha1(chr(10).join(h).encode()).hexdigest()
    key = f"{(V['BEA_KEY'] if tokfix else b) if b == 'bea_dev' else b}|{system}|{sha}"
    if b == "conll": return cached(key, lambda: V["conll_counts"](h, system.replace("/", "_")))
    if b == "bea_dev": return cached(key, lambda: V["bea_counts"](h, tokfix=tokfix))
    if b == "c4": return cached(key, lambda: V["c4_counts"](h))
    raise ValueError(b)

jobs = [(s, b) for s in list(SYS) + PKG_SYS for b in benches(s)]
if args.part is not None:                                   # cache-filling worker
    for i, (s, b) in enumerate(jobs):
        if i % args.nparts == args.part:
            (jfleg(hyps(s, b), s.replace("/", "_")) if b == "jfleg" else counts(s, b))
            if b == "bea_dev" and s.startswith("F/"): counts(s, b, tokfix=False)    # for the Kaggle-reproduction check
            print("done", s, b, flush=True)
    sys.exit(0)

CNT, SC = {}, {}
for s, b in jobs:
    if b == "jfleg": SC.setdefault(s, {})[b] = jfleg(hyps(s, b), s.replace("/", "_"))
    else: CNT[(s, b)] = np.asarray(counts(s, b)); SC.setdefault(s, {})[b] = prf(CNT[(s, b)])

# ---------------------------------------------------------------- local scores must reproduce Kaggle's
RF = {k: json.load(open(F / f"session{k}/r2F_results.json", encoding="utf-8")) for k in (1, 2, 3, 4, 5, 6) if (F / f"session{k}/r2F_results.json").exists()}
def kaggle(system, b):
    if system == "baselines/gector-roberta-base-5k": return RF[3]["gector"][b]
    if system.startswith("F/var_"):                 # session 6 must reproduce session 2's (pre-fix) BEA-dev grid / deployment rows
        c = system[len("F/var_"):]; V2 = RF[2]["variants|P_stage2_s42"]
        return V2[f"grid|bea_dev|{c[5:]}" if c.startswith("grid_") else f"deploy|bea_dev|{c}"]
    (p, c), sess = SYS[system][b], int(SYS[system][b][0].parent.name[-1])
    tag = p.name[len(f"pred_{b}_"):-4]
    return RF[sess][f"eval|{tag}"][f"{b}|{c}"]
mismatch, nchk = [], 0
for s in SYS:
    if not (s.startswith("F/") or s == "baselines/gector-roberta-base-5k"): continue
    for b in SYS[s]:
        k = "GLEU" if b == "jfleg" else "F05"; a_ = kaggle(s, b)[k]
        l_ = prf(counts(s, b, tokfix=False))[k] if b == "bea_dev" else SC[s][b][k]; nchk += 1   # Kaggle scored BEA dev before the fix
        if abs(a_ - l_) > 6e-4: mismatch.append((s, b, a_, l_))
        if s.startswith("F/var_"):                  # session 6 vs session 2: identical edit counts, not just F0.5
            u_, k2 = prf(counts(s, b, tokfix=False)), kaggle(s, b)
            if any(u_[x] != k2[x] for x in ("TP", "FP", "FN")): mismatch.append((s, "counts", [k2[x] for x in ("TP", "FP", "FN")], [u_[x] for x in ("TP", "FP", "FN")]))
if VAR_COLS:
    pp = RF[6]["variants_bea|P_stage2_s42"]["primary_prefix_scoring"]; u_ = prf(counts(VPRIM, "bea_dev", tokfix=False))
    if any(u_[x] != pp[x] for x in ("TP", "FP", "FN")): mismatch.append(("session6 primary_prefix_scoring", pp, u_))
    assert RF[6]["variants_bea|P_stage2_s42"]["columns"] == VAR_COLS
print("Kaggle vs local:", nchk, "Notebook F scores", "reproduce" if not mismatch else mismatch)
assert not mismatch

# ---------------------------------------------------------------- statistics
B_ = 2000; MARGIN = 0.01
def weights(name, n):
    rng = np.random.default_rng(int(hashlib.sha1(name.encode()).hexdigest()[:8], 16))
    idx = rng.integers(0, n, size=(B_, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.int32)
def f05v(t):
    tp, fp, fn = t[:, 0].astype(float), t[:, 1].astype(float), t[:, 2].astype(float)
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0); r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 1.0)
    return np.where(p + r > 0, 1.25 * p * r / np.maximum(0.25 * p + r, 1e-12), 0.0)
def compare(name, pairs, b, mask=None):
    """pairs: list of (system_a, system_b); delta = mean over pairs of F0.5(a) - F0.5(b)."""
    ca = [CNT[(a, b)] for a, _ in pairs]; cb = [CNT[(x, b)] for _, x in pairs]
    if mask is not None: ca, cb = [c[mask] for c in ca], [c[mask] for c in cb]
    W = weights(f"{name}|{b}", len(ca[0]))
    d = np.mean([f05v(W @ x) - f05v(W @ y) for x, y in zip(ca, cb)], axis=0)
    obs = float(np.mean([f05(*x.sum(0)) - f05(*y.sum(0)) for x, y in zip(ca, cb)]))
    per = [round(f05(*x.sum(0)) - f05(*y.sum(0)), 6) for x, y in zip(ca, cb)]
    kle, kge = int((d <= 0).sum()), int((d >= 0).sum())
    return {"benchmark": b, "pairs": [list(p) for p in pairs], "n": int(len(ca[0])), "delta": round(obs, 6),
            "per_pair_delta": per, "ci95": [round(float(np.percentile(d, 2.5)), 6), round(float(np.percentile(d, 97.5)), 6)],
            "p_two_sided": round(float(min(1.0, 2 * min(kle, kge) / B_)), 4), "tail_counts_le0_ge0": [kle, kge],
            "p_two_sided_add_one": round(float(min(1.0, 2 * (min(kle, kge) + 1) / (B_ + 1))), 4),
            "ci90": [round(float(np.percentile(d, 5)), 6), round(float(np.percentile(d, 95)), 6)],
            "tost_p_margin_0.01": round(float(max((d <= -MARGIN).mean(), (d >= MARGIN).mean())), 4)}
def holm(rows, key="p_two_sided", out_key="p_holm"):
    ps = sorted(range(len(rows)), key=lambda i: rows[i][key]); m = len(rows); run = 0.0
    for rank, i in enumerate(ps):
        run = max(run, min(1.0, (m - rank) * rows[i][key])); rows[i][out_key] = round(run, 4)
    return rows
def table(spec, bl, mask=None, suffix=""):
    rows = []
    for name, pairs in spec:
        for b in bl:
            if all((a, b) in CNT and (x, b) in CNT for a, x in pairs): rows.append({"name": name, **compare(name + suffix, pairs, b, mask)})
    return holm(holm(rows), "p_two_sided_add_one", "p_holm_add_one")

TF = [("nplus_vs_identity_stage1", [("F/nplus_stage1_no_threshold", "final_stage1_no_threshold")]),
      ("nplus_vs_no_identity_stage1", [("F/nplus_stage1_no_threshold", "nogate_stage1")]),
      ("nplus_vs_identity_two_stage", [(f"F/nplus_e{s}", f"E/final_e{s}") for s in SEEDS]),
      ("nplus_vs_no_identity_two_stage", [(f"F/nplus_e{s}", f"E/nogate_e{s}") for s in SEEDS]),
      ("budget_50_vs_25_3seeds", [("E/final_curve50", "E/final_curve25")] +
       [(f"F/final_curve50_s{s}", f"F/final_curve25_s{s}") for s in (1337, 2024)]),
      ("budget_100_vs_50_3seeds", [("E/final_e42", "E/final_curve50")] +
       [(f"E/final_e{s}", f"F/final_curve50_s{s}") for s in (1337, 2024)]),
      ("dedup_vs_primary", [(f"F/dedup_e{s}", f"E/final_e{s}") for s in SEEDS])]
if HAVE_GECTOR: TF.append(("primary_vs_gector", [(f"E/final_e{s}", "baselines/gector-roberta-base-5k") for s in SEEDS]))
out = {"scores": SC, "tables": {"TF": table(TF, ("c4", "bea_dev", "conll"))}}

# the main comparisons on the BEA-2019 dev sentences without any overlap with the essay-level training sources
OV = json.load(open(R / "overlap_audit_r4.json", encoding="utf-8"))
keep = OV["bea2019_dev_nonoverlap_indices"]; MASK = np.zeros(len(BEASRC), bool); MASK[keep] = True
assert MASK.sum() == 4295 and len(BEASRC) == 4384
T_MAIN = [("noedit_two_stage", [(f"E/final_e{s}", f"E/nogate_e{s}") for s in SEEDS] + [("E/noedit_s1337_e1337", "E/clean_s1337_e1337")]),
          ("human_data_stage", [(f"E/final_e{s}", "final_stage1") for s in SEEDS]),
          ("threshold_tau0", [(f"E/{a}_e{s}", f"E/{a}_e{s}_no_threshold") for a in ("final", "nogate") for s in SEEDS]),
          ("refinement", [(f"E/final_e{s}", f"E/final_e{s}_no_refinement") for s in SEEDS]),
          ("nplus_vs_identity_two_stage", [(f"F/nplus_e{s}", f"E/final_e{s}") for s in SEEDS]),
          ("budget_50_vs_25_3seeds", TF[4][1]), ("budget_100_vs_50_3seeds", TF[5][1]),
          ("dedup_vs_primary", [(f"F/dedup_e{s}", f"E/final_e{s}") for s in SEEDS]),
          ("final_vs_coedit_large", [(f"E/final_e{s}", "baselines/coedit-large") for s in SEEDS]),
          ("final_vs_gec_t5_small", [(f"E/final_e{s}", "baselines/gec-t5-small-clang8") for s in SEEDS]),
          ("final_vs_gec_t5_base", [(f"E/final_e{s}", "baselines/gec-t5-base-clang8") for s in SEEDS]),
          ("final_vs_qwen_fourshot", [(f"E/final_e{s}", "baselines/qwen2.5-1.5b_fourshot") for s in SEEDS])]
if HAVE_GECTOR: T_MAIN.append(("primary_vs_gector", [(f"E/final_e{s}", "baselines/gector-roberta-base-5k") for s in SEEDS]))
out["tables"]["TF_nonoverlap_bea_dev"] = table(T_MAIN, ("bea_dev",), MASK, "|nonoverlap")
out["tables"]["TF_all_bea_dev_same_rows"] = table(T_MAIN, ("bea_dev",))          # the same rows on all 4,384 sentences
if VAR_COLS:                                     # session 6 (seed 42, single model): deployment variants and threshold grid [R2.5, R1.3]
    out["tables"]["TF_deploy_bea_dev_s42"] = table([(f"{c}_vs_primary", [(f"F/var_{c}", VPRIM)])
                                                    for c in ("greedy", "greedy+tau0", "beam", "beam+tau0")], ("bea_dev",))
    out["tables"]["TF_tau_grid_bea_dev_s42"] = table([(f"tau{c[8:]}_vs_tau0", [(f"F/var_{c}", "F/var_grid_tau0.0")])
                                                      for c in VAR_COLS if c.startswith("grid_tau") and c != "grid_tau0.0"], ("bea_dev",))
NONOV_SYS = [f"E/final_e{s}" for s in SEEDS] + [f"F/dedup_e{s}" for s in SEEDS] + \
            ["baselines/coedit-large", "baselines/gec-t5-small-clang8", "baselines/gec-t5-base-clang8", "baselines/qwen2.5-1.5b_fourshot"] + \
            (["baselines/gector-roberta-base-5k"] if HAVE_GECTOR else [])
out["bea_dev_nonoverlap"] = {"sentences": int(MASK.sum()), "dropped": int((~MASK).sum()),
                             "absolute": {s: prf(CNT[(s, "bea_dev")][MASK]) for s in NONOV_SYS},
                             "overlapping_89_only": {s: prf(CNT[(s, "bea_dev")][~MASK]) for s in NONOV_SYS}}

# ---------------------------------------------------------------- seed spreads and the three-seed budget curve
def spread(names):
    r = {}
    for b in BENCH4:
        v = [SC[n][b]["GLEU" if b == "jfleg" else "F05"] for n in names if b in SC[n]]
        if v: r[b] = {"values": v, "mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None}
    return r
out["seed_spread"] = {"primary (E/final)": spread([f"E/final_e{s}" for s in SEEDS]),
                      "without identity pairs (E/nogate)": spread([f"E/nogate_e{s}" for s in SEEDS]),
                      "N+ matched-update control": spread([f"F/nplus_e{s}" for s in SEEDS]),
                      "dedup stage 2": spread([f"F/dedup_e{s}" for s in SEEDS])}
CURVE = {25: ["E/final_curve25", "F/final_curve25_s1337", "F/final_curve25_s2024"],
         50: ["E/final_curve50", "F/final_curve50_s1337", "F/final_curve50_s2024"], 100: [f"E/final_e{s}" for s in SEEDS]}
out["budget_curve_3seeds"] = {f"{k}%": spread(v) for k, v in CURVE.items()}
out["budget_curve_3seeds"]["train_pairs"] = {"25%": 8094, "50%": 16271, "100%": 32314}

# ---------------------------------------------------------------- comparator profile (P / R / F0.5 / edited share)
def ws(x): return " ".join(str(x).split())
def edited(system, b):
    h = hyps(system, b)
    if b == "bea_dev" and not args.before_fix: h = [V["restore_source_tokens"](s, x) for s, x in zip(SRC[b], h)]   # round-4 fix
    return round(100 * sum(ws(a) != ws(c) for a, c in zip(h, SRC[b])) / len(h), 2)
PROF = [f"E/final_e{s}" for s in SEEDS] + ["baselines/gec-t5-small-clang8", "baselines/gec-t5-base-clang8", "baselines/coedit-large",
                                           "baselines/qwen2.5-1.5b_fourshot"] + (["baselines/gector-roberta-base-5k"] if HAVE_GECTOR else [])
out["comparator_profile"] = {s: {b: {**{k: SC[s][b][k] for k in ("P", "R", "F05")}, "edited_pct": edited(s, b),
                                     "no_edit_pct": round(100 - edited(s, b), 2)}
                                 for b in ("bea_dev", "conll") if b in SC[s]} for s in PROF}

# ---------------------------------------------------------------- the 626 uncontaminated C4 pairs vs the other 4,374
rows626 = [int(x) for x in (PKG / "splits/c4_test_subset_uncontaminated.txt").read_text().split()]
M626 = np.zeros(len(C4SRC), bool); M626[rows626] = True; assert M626.sum() == 626
def types_c4():
    a = V["ann"](); res = []
    for r in V["C4"]:
        s, t = r["src"], r["tgt"]
        res.append([] if s == t else [e.type for e in a.annotate(a.parse(s), a.parse(t)) if e.type != "noop"])
    return res
tp_ = CACHE / "c4_reference_edit_types_v1.json"             # reference edit types (lists, so not via cached())
if tp_.exists(): TYP = json.load(open(tp_))
else: TYP = types_c4(); json.dump(TYP, open(tp_, "w"))
def group(m):
    idx = np.where(m)[0]; n_ed = [len(TYP[i]) for i in idx]; ln = [len(C4SRC[i].split()) for i in idx]
    cat = Counter(t.split(":", 1)[1] if ":" in t else t for i in idx for t in TYP[i]); tot = sum(cat.values())
    op = Counter(t.split(":")[0] for i in idx for t in TYP[i])
    prim = [CNT[(f"E/final_e{s}", "c4")][m] for s in SEEDS]
    return {"pairs": int(len(idx)), "identity_pairs_pct": round(100 * sum(C4SRC[i] == V["C4"][i]["tgt"] for i in idx) / len(idx), 2),
            "source_words_median": float(np.median(ln)), "source_words_mean": round(float(np.mean(ln)), 2),
            "reference_edits_mean": round(float(np.mean(n_ed)), 3), "reference_edits_median": float(np.median(n_ed)),
            "reference_edits_0_1_2_3plus_pct": [round(100 * np.mean([x == k for x in n_ed]), 2) for k in (0, 1, 2)] + [round(100 * np.mean([x >= 3 for x in n_ed]), 2)],
            "operation_share": {k: round(v / max(tot, 1), 3) for k, v in op.most_common()},
            "top_types_share": {k: round(v / max(tot, 1), 3) for k, v in cat.most_common(12)},
            "primary_F05_by_seed": [prf(c)["F05"] for c in prim],
            "primary_edited_pct_by_seed": [round(100 * float(np.mean([ws(h) != ws(s_) for h, s_, k in zip(hyps(f"E/final_e{s}", "c4"), C4SRC, m) if k])), 2) for s in SEEDS]}
out["c4_626_profile"] = {"uncontaminated_626": group(M626), "other_4374": group(~M626), "all_5000": group(np.ones(len(C4SRC), bool))}

# ---------------------------------------------------------------- copied from the Kaggle results (single runs)
R2 = RF.get(2, {}); VAR = R2.get("variants|P_stage2_s42", {})
def gl(v): return v.get("F05", v.get("GLEU"))
grid = {}
for ep in ("c4", "bea_dev", "conll", "jfleg"):
    g = {k.split("|")[2][3:]: gl(v) for k, v in VAR.items() if k.startswith(f"grid|{ep}|")}
    if g: best = max(g, key=g.get); grid[ep] = {"metric": "GLEU" if ep == "jfleg" else "F0.5", "scores": g, "best_tau": best,
                                                   "tau0_is_best": best == "0.0", "best_minus_tau0": round(g[best] - g["0.0"], 4)}
deploy = {}
for k, v in VAR.items():
    if k.startswith("deploy|"):
        _, ep, cfg = k.split("|", 2); deploy.setdefault(cfg, {})[ep] = {**{x: v[x] for x in ("P", "R", "F05", "GLEU", "edited_pct", "harm", "lateral", "unchanged", "improved", "perfect") if x in v}}
for row in VAR.get("latency", {}).get("rows", []): deploy.setdefault(row["system"], {})["cost_T4"] = {k: v for k, v in row.items() if k != "system"}
if VAR_COLS:          # BEA dev from the session-6 saved outputs, scored locally (with the fix unless --before-fix)
    how = "session 6 saved outputs, scored locally" + ("" if args.before_fix else " with the round-4 tokenisation fix")
    def vrow(c):
        s_ = f"F/var_{c}"; return {**SC[s_]["bea_dev"], "edited_pct": edited(s_, "bea_dev"), "source": how}
    g = {c[8:]: SC[f"F/var_{c}"]["bea_dev"]["F05"] for c in VAR_COLS if c.startswith("grid_tau")}; best = max(g, key=g.get)
    grid["bea_dev"] = {"metric": "F0.5", "scores": g, "best_tau": best, "tau0_is_best": best == "0.0",
                       "best_minus_tau0": round(g[best] - g["0.0"], 4), "details": {c[8:]: vrow(c) for c in VAR_COLS if c.startswith("grid_tau")},
                       "source": how, "before_fix_scores_session2": {k.split("|")[2][3:]: v["F05"] for k, v in VAR.items() if k.startswith("grid|bea_dev|")}}
    for c in VAR_COLS:
        if not c.startswith("grid_tau"):
            old = VAR.get(f"deploy|bea_dev|{c}", {}); deploy.setdefault(c, {})["bea_dev"] = {**vrow(c), "before_fix_session2": {x: old.get(x) for x in ("P", "R", "F05", "edited_pct")}}
    _d = [i for i, (a, b) in enumerate(zip(hyps(VPRIM, "bea_dev"), hyps("E/final_e42", "bea_dev"))) if ws(a) != ws(b)]
    _u = [i for i, (a, b) in enumerate(zip(hyps("F/var_grid_taunone", "bea_dev"), hyps("E/final_e42_no_threshold", "bea_dev"))) if ws(a) != ws(b)]
    out["variants_bea_dev_s42"] = {"primary_column_identical_to_E_final_e42": not _d,
                                   "sentences_differing_from_E_final_e42": _d, "no_threshold_sentences_differing_from_E": _u,
                                   "note": "separate Kaggle runs of the same checkpoint; a difference with identical no-threshold outputs is "
                                           "a confidence margin at the tau = 0 boundary (GPU arithmetic differs slightly between runs)",
                                   "primary_column_identical_to_grid_tau0": hyps(VPRIM, "bea_dev") == hyps("F/var_grid_tau0.0", "bea_dev"),
                                   "reproduces_session2_counts_before_fix": True}     # asserted above
out["kaggle_single_run"] = {
    "tau_grid_seed42": grid, "deployment_seed42": deploy,
    "lengths_seed42": {k.split("|", 1)[1]: v for k, v in VAR.items() if k.startswith("length|")},
    "comparator_test_files": R2.get("comparators", {}), "c4_stage1_audit": R2.get("c4_audit", {}),
    "dedup_split": R2.get("dedup_split", {}), "ctseg_length_ours": R2.get("ctseg_length|ours", {}),
    "gector": RF.get(3, {}).get("gector", {"status": "pending session 3 (session-2 run failed to load the model)"})}
# CTSEG (scores only; CTSEG outputs are never exported because the data may not be redistributed)
# sessions 2-4 scored CTSEG with the tokenisation artefact; session 5 rescored everything with the fix (tokfix=True)
CT_OLD = {k: v for sess in sorted(RF) for k, v in RF[sess].items() if k.startswith("ctseg|") and not v.get("tokfix")}
CT_FIX = {k: v for sess in sorted(RF) for k, v in RF[sess].items() if k.startswith("ctseg|") and v.get("tokfix")}
CT = CT_FIX if CT_FIX else CT_OLD
for C_ in (CT_OLD, CT_FIX):                       # the ablation's primary decoding must reproduce the 3-seed run's seed 42
    if "ctseg|abl_P_s42_beam+refine+tau0" in C_ and "ctseg|ours_P_s42" in C_:
        assert C_["ctseg|abl_P_s42_beam+refine+tau0"]["overall"] == C_["ctseg|ours_P_s42"]["overall"], "ctseg_ablate does not reproduce ours_P_s42"
ours = [CT[f"ctseg|ours_P_s{s}"]["overall"]["F05"] for s in SEEDS if f"ctseg|ours_P_s{s}" in CT]
out["ctseg"] = {"data": R2.get("ctseg_data", {}), "tokenisation_fix": bool(CT_FIX),
                "selftest": next((RF[s]["ctseg_tokfix_selftest"] for s in sorted(RF) if "ctseg_tokfix_selftest" in RF[s]), None),
                "before_fix_F05": {k.split("|", 1)[1]: v["overall"]["F05"] for k, v in CT_OLD.items()} if CT_FIX else None,
                "ours_mean_sd": {m: [round(float(np.mean([CT[f"ctseg|ours_P_s{s}"]["overall"][m] for s in SEEDS])), 4),
                                     round(float(np.std([CT[f"ctseg|ours_P_s{s}"]["overall"][m] for s in SEEDS], ddof=1)), 4)]
                                 for m in ("P", "R", "F05")} if len(ours) == 3 else None,
                "ours_edited_pct": [CT[f"ctseg|ours_P_s{s}"]["edited_pct"] for s in SEEDS if f"ctseg|ours_P_s{s}" in CT],
                "systems": {k.split("|", 1)[1]: {"overall": v["overall"], "edited_pct": v["edited_pct"],
                                                  "by_level_F05": {L: x["F05"] for L, x in v["by_level"].items()},
                                                  "by_level_R": {L: x["R"] for L, x in v["by_level"].items()}} for k, v in CT.items()}}
# BEA-2019 blind test (CodaBench 10960): primary (Notebook E, 3 seeds), dedup (3 seeds) and the comparators, each file
# produced with fixed settings and submitted once [R2.2, R1.1]; no per-sentence output -> point estimates only
# Round 4: every file was resubmitted once with the tokenisation fix; the corrected scores are the reported ones and the
# first submissions are kept as before_fix (Notebook E primary: bea19_test_codabench_E.json; session-2/3 files: _F.json)
BE = json.load(open(E / "bea19_test_codabench_E.json", encoding="utf-8"))
BF = json.load(open(F / "codabench/bea19_test_codabench_F.json", encoding="utf-8")) if (F / "codabench/bea19_test_codabench_F.json").exists() else None
BT = json.load(open(F / "codabench_tokfix/bea19_test_codabench_tokfix.json", encoding="utf-8")) if (F / "codabench_tokfix/bea19_test_codabench_tokfix.json").exists() else None
if BT:
    S_ = BT["systems"]; prim = [S_[f"final_e{s}"]["F05"] for s in SEEDS]; ded = [S_[f"dedup_e{s}"]["F05"] for s in SEEDS]
    comp = {k: v for k, v in S_.items() if not k.startswith(("dedup", "final"))}
    out["blind_test"] = {
        "procedure": BT["procedure"], "tokenisation_fix": True,
        "primary": {"F05_by_seed": prim, "mean": round(float(np.mean(prim)), 2), "sd": round(float(np.std(prim, ddof=1)), 2),
                    "P_by_seed": [S_[f"final_e{s}"]["P"] for s in SEEDS], "R_by_seed": [S_[f"final_e{s}"]["R"] for s in SEEDS],
                    "by_level_F05_by_seed": [S_[f"final_e{s}"].get("by_level_F05") for s in SEEDS],
                    "ids": [S_[f"final_e{s}"]["submission_id"] for s in SEEDS],
                    "before_fix": {"F05_by_seed": [BE["submissions"][f"final_e{s}"]["F05"] for s in SEEDS],
                                   "ids": [BE["submissions"][f"final_e{s}"]["codabench_id"] for s in SEEDS]}},
        "dedup": {"F05_by_seed": ded, "mean": round(float(np.mean(ded)), 2), "sd": round(float(np.std(ded, ddof=1)), 2),
                  "ids": [S_[f"dedup_e{s}"]["submission_id"] for s in SEEDS], "minus_primary_mean": round(float(np.mean(ded) - np.mean(prim)), 2),
                  "before_fix_F05_by_seed": [S_[f"dedup_e{s}"]["before_fix_F05"] for s in SEEDS]},
        "comparators": {k: {"id": v["submission_id"], **{x: v[x] for x in ("P", "R", "F05", "TP", "FP", "FN")},
                            "by_level_F05": v.get("by_level_F05"), "before_fix_F05": v["before_fix_F05"], "source": v.get("source"),
                            "primary_mean_minus": round(float(np.mean(prim)) - v["F05"], 2)} for k, v in comp.items()},
        "before_fix_ids": {k: v["submission_id"] for k, v in (BF["systems"].items() if BF else [])}}
# examples seen by each stage-1 checkpoint (R1.4); global batch 128
def ckpt_step(r): return int(re.search(r"checkpoint-(\d+)", r.get("best_checkpoint", "")).group(1)) if re.search(r"checkpoint-(\d+)", r.get("best_checkpoint", "")) else None
RM = json.load(open(PKG / "results/run_manifest.json", encoding="utf-8"))["runs"]
def rm(key):
    for k, v in (RM.items() if isinstance(RM, dict) else enumerate(RM)):
        if key in json.dumps(v): return v
nps1 = RF[1]["train|nplus_s1"]
out["stage1_examples_seen"] = {
    "note": "global batch 128; examples seen at the retained checkpoint = min(step x 128, rows x epochs)",
    "N+": {"rows": RF[1]["nplus_data"]["rows"], "planned_steps": nps1.get("planned_steps"), "steps": nps1.get("steps"),
           "retained_checkpoint": ckpt_step(nps1), "examples_seen": min(ckpt_step(nps1) * 128, RF[1]["nplus_data"]["rows"]) if ckpt_step(nps1) else None,
           "best_eval_loss": nps1.get("best_eval_loss"), "train_eval_loss_ratio": nps1.get("train_eval_loss_ratio")},
    "P (identity pairs) manifest": rm('"results_key": "train|final_s1"'), "N (no identity pairs) manifest": rm('"results_key": "train|nogate_s1"')}

out["notes"] = {"margin": MARGIN, "margin_timing": "chosen after the Notebook E results were seen (analyze_E.py, round 3); not pre-registered",
                "bootstrap": B_, "pooling": "mean of per-pair F0.5 deltas, the same sentence resample for all seed pairs; seeds are not resampled",
                "p_values": "p_two_sided = 2 min(k_le0, k_ge0)/B (zeros count in both tails; 0 means no resample crossed zero: "
                            "report p < 0.001); p_two_sided_add_one = 2 min(k_le0 + 1, k_ge0 + 1)/(B + 1) (minimum 0.001); "
                            "intervals are marginal 95% / 90% percentile intervals; Holm adjusts only the significance decisions",
                "nonoverlap": "BEA-2019 dev sentences with no exact, normalised or near-duplicate match among the 32,314 "
                              "essay-level training sources (overlap_audit_r4.py)",
                "kaggle_single_run": "tau grid, deployment variants, latency and CTSEG come from one Kaggle run each (seed 42); "
                                     "C4 / CoNLL / JFLEG grid and deployment rows and CTSEG have no saved outputs, so no bootstrap "
                                     "intervals; the BEA-dev grid and deployment rows were re-run in session 6 with saved outputs "
                                     "(reproducing session 2's edit counts exactly), scored locally with the fix and bootstrapped "
                                     "(tables TF_deploy_bea_dev_s42, TF_tau_grid_bea_dev_s42; one model, so sentence variation only)"}
json.dump(out, open(R / ("F_analysis_before_tokfix.json" if args.before_fix else "F_analysis.json"), "w", encoding="utf-8"), indent=1)

# ---------------------------------------------------------------- printout
def show(rows):
    for r in rows:
        print(f"  {r['name']:32s} {r['benchmark']:8s} d={r['delta']:+.4f} per-pair {r['per_pair_delta']} CI95 {r['ci95']} "
              f"p={r['p_two_sided']:.3f} (add-one {r['p_two_sided_add_one']:.3f}) holm={r['p_holm']:.3f} TOST={r['tost_p_margin_0.01']:.3f}")
for t, rows in out["tables"].items(): print(t); show(rows)
for k in ("seed_spread", "budget_curve_3seeds", "bea_dev_nonoverlap", "comparator_profile", "c4_626_profile", "ctseg", "stage1_examples_seen"):
    print(k, json.dumps(out[k])[:1800])
print("tau grid:", {k: (v["best_tau"], v["best_minus_tau0"]) for k, v in grid.items()})
if VAR_COLS:
    print("BEA-dev grid:", grid["bea_dev"]["scores"]); print("variants:", out["variants_bea_dev_s42"])
    for c, v in deploy.items():
        if "bea_dev" in v: print(f"  deploy {c:28s}", {x: v["bea_dev"][x] for x in ("P", "R", "F05", "edited_pct")}, "before", v["bea_dev"].get("before_fix_session2"))
if "blind_test" in out: print("blind test", json.dumps(out["blind_test"])[:1500])
print("wrote", R / ("F_analysis_before_tokfix.json" if args.before_fix else "F_analysis.json"))
