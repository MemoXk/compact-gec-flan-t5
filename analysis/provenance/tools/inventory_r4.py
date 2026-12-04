"""Round-4 data inventory (read-only): every result behind the revision, by reviewer comment, with consistency checks.

    python round2_rescoring/tools/inventory_r4.py      -> ROUND4_DATA_INVENTORY.md (project root)

Reads only: round2_results/{E,F}_analysis*.json, the Kaggle result files of every session, the corrected CodaBench scores,
overlap_audit_r4.json, human_eval_round3/human_eval_results.json, human_eval_round4/ (round-2 status), the release package
(file presence only). Writes nothing else. Every check that fails is listed under "PROBLEMS" at the top."""
import datetime, glob, hashlib, json, os, statistics as st
from pathlib import Path

P = Path(r"<PROJECT>"); R = P / "round2_results"; PKG = P / "release/compact-gec-flan-t5"
J = lambda p: json.load(open(p, encoding="utf-8"))
E, Eb, F, Fb = (J(R / f) for f in ("E_analysis.json", "E_analysis_before_tokfix.json", "F_analysis.json", "F_analysis_before_tokfix.json"))
OV = J(R / "overlap_audit_r4.json"); HE = J(P / "human_eval_round3/human_eval_results.json")
BT = J(R / "F/codabench_tokfix/bea19_test_codabench_tokfix.json")
RE = {k: J(R / f"E/session{k}/r2E_results.json") for k in (1, 2, 3)}
RF = {k: J(R / f"F/session{k}/r2F_results.json") for k in range(1, 7) if (R / f"F/session{k}/r2F_results.json").exists()}
L, PROBLEMS = [], []
def w(s=""): L.append(s)
def chk(ok, msg):
    if not ok: PROBLEMS.append(msg)
    return "ok" if ok else "**FAIL**"
def f3(x): return "–" if x is None else f"{x:.3f}"
def f4(x): return "–" if x is None else f"{x:.4f}"
def sc(A, s, b):
    v = A["scores"].get(s, {}).get(b); return None if v is None else v.get("F05", v.get("GLEU"))
def neg(r): return -0.01 < r["ci90"][0] and r["ci90"][1] < 0.01
def row(r):
    p = r.get("p_holm"); pa = r.get("p_two_sided_add_one")
    return (f"{r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] p={r['p_two_sided']:.3f}"
            + (f" (add-one {pa:.3f})" if pa is not None else "") + f" Holm={p:.3f}"
            + (" SIG" if p < 0.05 else (" NEGLIGIBLE" if neg(r) else " inconclusive")) + f"  pairs={len(r['pairs'])}")
def tab(A, t): return {(r["name"], r["benchmark"]): r for r in A["tables"].get(t, [])}
def mtime(p): return datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M")
SEEDS = (42, 1337, 2024); FIN = [f"E/final_e{s}" for s in SEEDS]
def m3(A, names, b):
    v = [sc(A, n, b) for n in names]; return (st.mean(v), st.stdev(v)) if None not in v else (None, None)

w("# Round-4 data inventory (generated, read-only)"); w()
w(f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} by `round2_rescoring/tools/inventory_r4.py`. Numbers are copied from the files named; "
  "nothing here is typed by hand except where marked *(manual)*."); w()
w("<!-- PROBLEMS -->"); w()

# ------------------------------------------------------------------------------------------------ 0. inputs
w("## 0. Inputs and their status"); w()
for p in ["E_analysis.json", "E_analysis_before_tokfix.json", "F_analysis.json", "F_analysis_before_tokfix.json", "overlap_audit_r4.json"]:
    w(f"* `round2_results/{p}` ({mtime(R / p)})")
for k, d in RF.items():
    done = sorted(x[5:] for x in d if x.startswith("done|")); errs = sorted(x for x in d if "error" in x.lower())
    w(f"* Notebook F session {k}: done = {done}; error keys = {errs or 'none'}")
    chk(not errs, f"F session {k} has error keys {errs}")
chk(sorted(RF) == [1, 2, 3, 4, 5, 6], f"F sessions present: {sorted(RF)}")
for k, d in RE.items(): w(f"* Notebook E session {k}: {len([x for x in d if x.startswith('train|')])} training runs")
w(f"* Corrected blind-test scores: {len(BT['systems'])} systems in `F/codabench_tokfix/bea19_test_codabench_tokfix.json`")
chk(len(BT["systems"]) == 11, "expected 11 corrected CodaBench rows")
filled = sorted(glob.glob(str(P / "human_eval_round4/filled/*.xlsx")))
w(f"* Human evaluation round 2 filled sheets: {[Path(x).name for x in filled] or 'NONE YET (waiting for raters A, B, C)'}")
w("* External rater (C) name/role: *(manual)* not yet provided")
w()

# ------------------------------------------------------------------------------------------------ 1. tokenisation correction
w("## 1. Tokenisation correction: before -> after (all systems re-scored alike)"); w()
w("BEA-2019 dev F0.5 (ERRANT):"); w()
w("| System | before | after |"); w("|---|---|---|")
for lab, names in (("Ours primary (3 seeds, mean)", FIN), ("Ours without identity pairs (3 seeds)", [f"E/nogate_e{s}" for s in SEEDS]),
                   ("Ours stage 1 only", ["final_stage1"]), ("Ours stage 1 without identity pairs", ["nogate_stage1"])):
    a, b = (m3(A, names, "bea_dev")[0] if len(names) > 1 else sc(A, names[0], "bea_dev") for A in (Eb, E))
    if a is None: a, b = (m3(A, names, "bea_dev")[0] if len(names) > 1 else sc(A, names[0], "bea_dev") for A in (Fb, F))
    w(f"| {lab} | {f4(a)} | {f4(b)} |")
for s in ("baselines/gec-t5-small-clang8", "baselines/gec-t5-base-clang8", "baselines/coedit-large", "baselines/qwen2.5-1.5b_fourshot", "baselines/gector-roberta-base-5k"):
    a, b = sc(Fb, s, "bea_dev"), sc(F, s, "bea_dev"); w(f"| {s.split('/')[1]} | {f4(a)} | {f4(b)} |")
w(); w("CoNLL-2014 and JFLEG are re-tokenised by a rule-based tokeniser and are unaffected:")
for s in FIN:
    for b in ("conll", "jfleg"): chk(abs(sc(E, s, b) - sc(Eb, s, b)) < 1e-9, f"{s} {b} changed with the BEA-only fix")
w("  checked equal before/after for the three primary seeds: " + ("ok" if not any("BEA-only" in p for p in PROBLEMS) else "**FAIL**")); w()
w("Blind BEA-2019 test (CodaBench 10960), F0.5:"); w()
w("| System | before (id) | after (id) |"); w("|---|---|---|")
for k, v in BT["systems"].items(): w(f"| {k} | {v['before_fix_F05']} | {v['F05']} ({v['submission_id']}) |")
B = F["blind_test"]
w(f"\nPrimary mean ± SD: before {st.mean(B['primary']['before_fix']['F05_by_seed']):.2f} ± {st.stdev(B['primary']['before_fix']['F05_by_seed']):.2f}"
  f" -> after {B['primary']['mean']:.2f} ± {B['primary']['sd']:.2f}; dedup {B['dedup']['mean']:.2f} ± {B['dedup']['sd']:.2f}")
chk(abs(st.mean(B["primary"]["F05_by_seed"]) - B["primary"]["mean"]) < 0.006, "blind primary mean")
w(); w("CTSEG F0.5 (session 5 = fixed; before = sessions 2-4):"); w()
C = F["ctseg"]; w(f"tokenisation fix applied: {C['tokenisation_fix']}; self-test: {C['selftest']}"); w()
w("| System | before | after | P | R | edited % |"); w("|---|---|---|---|---|---|")
for k, v in sorted(C["systems"].items(), key=lambda kv: -kv[1]["overall"]["F05"]):
    w(f"| {k} | {f3((C['before_fix_F05'] or {}).get(k))} | {f3(v['overall']['F05'])} | {f3(v['overall']['P'])} | {f3(v['overall']['R'])} | {v['edited_pct']} |")
w(f"\nOurs mean ± SD (P, R, F0.5): {C['ours_mean_sd']}"); w()
T = HE["tokfix_reanalysis"]; pr = T["primary"]
w("Human evaluation round 1 (design-based, artefact-only items removed):"); w()
w("| Quantity | before | after (primary) | after (sensitivity) |"); w("|---|---|---|---|")
w(f"| population of edited sentences | {T['edited_before_fix']} | {pr['population']} | {T['sensitivity']['population']} |")
w(f"| items | {HE['n_items']} | {pr['items']} | {T['sensitivity']['items']} |")
for q in ("better", "same", "worse", "meaning_kept"):
    w(f"| {q} | {HE['population_estimate_all_edited'][q]:.3f} | {pr['estimate'][q]:.3f} {pr['ci95'][q]} | {T['sensitivity']['estimate'][q]:.3f} |")
w(f"| harm stratum judged not worse | {HE['automatic_harm_judged_not_worse']:.3f} | {pr['estimate']['harm_not_worse']:.3f} {pr['ci95']['harm_not_worse']} | {T['sensitivity']['estimate']['harm_not_worse']:.3f} |")
w(f"| verdict kappa | {HE['agreement']['verdict']['cohen_kappa']:.3f} {HE['agreement']['verdict']['kappa_ci95']} | {pr['verdict_kappa']} {pr['verdict_kappa_ci95']} | {T['sensitivity']['verdict_kappa']} |")
w(f"| verdict raw agreement % | {HE['agreement']['verdict']['percent_agreement']:.1f} | {pr['verdict_agreement_pct']} | {T['sensitivity']['verdict_agreement_pct']} |")
w(f"| automatic harm share | {HE['automatic_harm_share_of_edited']:.3f} | {pr['harm_share_of_population']:.3f} | {T['sensitivity']['harm_share_of_population']:.3f} |")
chk(pr["population"] == T["edited_before_fix"] - T["artefact_only_sentences"], "HE population = edited - artefact-only")
w(); w("Significance / equivalence decisions that change with the fix (Holm p < .05 = SIG; 90% CI inside ±0.01 = NEG):"); w()
flips = []
for A, Ab, tabs in ((E, Eb, ("T4", "T6")), (F, Fb, tuple(F["tables"]))):
    for t in tabs:
        new, old = tab(A, t), tab(Ab, t)
        for key, r in new.items():
            o = old.get(key)
            if o is None: flips.append(f"{t} {key}: no before-fix row"); continue
            st_ = lambda x: "SIG" if x["p_holm"] < 0.05 else ("NEG" if neg(x) else "inc")
            if st_(r) != st_(o): flips.append(f"{t} {key[0]} [{key[1]}]: {st_(o)} {o['delta']:+.4f} -> {st_(r)} {r['delta']:+.4f}")
for x in flips: w(f"* {x}")
if not flips: w("* none")
w()

# ------------------------------------------------------------------------------------------------ 2. by reviewer comment
w("## 2. Evidence by reviewer comment"); w()
w("### R1.1 Overlap, non-overlap subset, C4 audit, dedup rerun"); w()
for k, v in OV["sets"].items():
    w(f"* {k}: exact {v['exact']} (by length {v.get('exact_by_length')}), normalised-only {v['normalised_only']}, "
      f"near-duplicate-only {v['near_duplicate_only']}, any {v['any']}" + (f"; corrections: {v['bea_dev_by_correction']}" if "bea_dev_by_correction" in v else ""))
NO = F["bea_dev_nonoverlap"]; w(f"* Non-overlap subset: {NO['sentences']} sentences ({NO['dropped']} dropped). Absolute F0.5 (fixed):")
for s, v in NO["absolute"].items(): w(f"  * {s}: {v['F05']:.4f} (overlapping {NO['dropped']} only: {NO['overlapping_89_only'][s]['F05']:.4f}; all: {f4(sc(F, s, 'bea_dev'))})")
w("* Main paired contrasts, BEA dev, non-overlap subset vs all sentences (same rows):")
TN, TA = tab(F, "TF_nonoverlap_bea_dev"), tab(F, "TF_all_bea_dev_same_rows")
for key, r in TN.items(): w(f"  * {key[0]}: nonoverlap {row(r)}\n    all {row(TA[key])}")
CA = F["kaggle_single_run"]["c4_stage1_audit"]
tot = sum(v.get("exact", 0) + v.get("normalised_>=20", 0) for v in CA["results"].values())
w(f"* C4 stage-1 audit ({CA['data']}): total exact + normalised matches over {len(CA['results'])} comparisons = {tot}  {chk(tot == 0, 'C4 audit not all zero')}")
w(f"* Dedup split: {F['kaggle_single_run']['dedup_split']}")
w(f"* Dedup seed spread (fixed): {json.dumps(F['seed_spread']['dedup stage 2'])}")
for key, r in tab(F, "TF").items():
    if key[0] == "dedup_vs_primary": w(f"  * dedup vs primary [{key[1]}]: {row(r)}")
w(f"* Dedup blind test: {B['dedup']['F05_by_seed']} (ids {B['dedup']['ids']}), mean {B['dedup']['mean']} ± {B['dedup']['sd']}, minus primary {B['dedup']['minus_primary_mean']:+.2f}"); w()

w("### R1.2 Replication design and threshold selections"); w()
for t in ("T4", "T6"):
    for key, r in tab(E, t).items():
        if key[1] == "bea_dev": w(f"* E {t} {key[0]}: {len(r['pairs'])} seed pairs {r['pairs']}")
for key, r in tab(F, "TF").items():
    if key[1] == "bea_dev": w(f"* F TF {key[0]}: {len(r['pairs'])} pairs")
taus = {k[4:]: v["tau"] for d in list(RE.values()) + list(RF.values()) for k, v in d.items() if k.startswith("tau|")}
w(f"* Holdout threshold selections ({len(taus)} stage-2 runs): {taus}  {chk(set(taus.values()) == {0.0}, 'a tau selection is not 0')}"); w()

w("### R1.3 Blind comparators, endpoints, threshold grid, F0.5-only equivalence"); w()
for k, v in B["comparators"].items():
    w(f"* blind {k} (id {v['id']}): F0.5 {v['F05']} (P {v['P']}, R {v['R']}); before fix {v['before_fix_F05']}; primary mean minus = {v['primary_mean_minus']:+.2f}")
G = F["kaggle_single_run"]["tau_grid_seed42"]
for ep, g in G.items():
    w(f"* tau grid {ep} ({g['metric']}, {g.get('source', 'Kaggle session 2')}): best {g['best_tau']}, best - tau0 = {g['best_minus_tau0']:+.4f}; scores {g['scores']}")
for key, r in tab(E, "T4").items():
    if key[0] in ("refinement", "length_penalty_0.7_vs_1.0", "threshold_tau0"): w(f"* E T4 {key[0]} [{key[1]}]: {row(r)}")
for nm, a, b in (("refinement", "E/final_e{s}", "E/final_e{s}_no_refinement"), ("threshold", "E/final_e{s}", "E/final_e{s}_no_threshold")):
    d = [sc(E, a.format(s=s), "jfleg") - sc(E, b.format(s=s), "jfleg") for s in SEEDS]; w(f"* JFLEG GLEU {nm} per seed: {[round(x, 4) for x in d]} (mean {st.mean(d):+.4f}; no interval)")
w(f"* length penalty JFLEG: lp1.0 run has jfleg = {'jfleg' in E['scores'].get('E/final_e42_lp1.0', {})}"); w()

w("### R1.4 Matched-update identity control (N+)"); w()
for key, r in tab(F, "TF").items():
    if key[0].startswith("nplus"): w(f"* {key[0]} [{key[1]}]: {row(r)}")
w(f"* N+ seed spread: {json.dumps(F['seed_spread']['N+ matched-update control'])}")
s1 = F["stage1_examples_seen"]; w(f"* Examples seen: N+ {s1['N+']}; P ckpt {s1['P (identity pairs) manifest'].get('best_checkpoint')} rows {s1['P (identity pairs) manifest'].get('train_rows')}; "
                                  f"N ckpt {s1['N (no identity pairs) manifest'].get('best_checkpoint')} rows {s1['N (no identity pairs) manifest'].get('train_rows')}"); w()

w("### R1.5 Statistics details"); w()
w(f"* {json.dumps(F['notes'])}")
for A, nm in ((E, "E"), (F, "F")):
    for t, rows in A["tables"].items():
        z = [r["name"] + "|" + r["benchmark"] for r in rows if r["p_two_sided"] == 0]
        w(f"* {nm} {t}: {len(rows)} rows, {len(z)} with p = 0 (report p < 0.001)" + (f"; add-one minimum {min(r['p_two_sided_add_one'] for r in rows):.4f}" if rows and "p_two_sided_add_one" in rows[0] else ""))
for key in (("final_vs_coedit_large", "conll"), ("final_vs_coedit_large", "bea_dev")):
    r = tab(E, "T6")[key]; w(f"* CoEdIT {key[1]}: nominal 95% CI {r['ci95']}, raw p {r['p_two_sided']}, Holm {r['p_holm']}")
w()

w("### R1.6 Table 3 human-data column, cLang-8 count, lengths/truncation, Qwen P/R/no-edit"); w()
w("* cLang-8 English pairs: 2,372,119 *(manual: gec-t5 README, recorded in ROUND4_HANDOFF.md §2)* -> ratio "
  f"{2372119 / RE[1]['wi_essay_split']['train_pairs']:.1f}x of {RE[1]['wi_essay_split']['train_pairs']:,}")
for k, v in F["kaggle_single_run"]["lengths_seed42"].items(): w(f"* length ours {k}: {v}")
for k, v in F["kaggle_single_run"]["comparator_test_files"].items():
    if isinstance(v, dict): w(f"* length {k} (blind test): {v.get('length_test')}" + (f"; Qwen outputs at max new tokens: {v['outputs_at_max_new_tokens_test']}" if "outputs_at_max_new_tokens_test" in v else ""))
w(f"* GECToR lengths: {F['kaggle_single_run']['gector'].get('length')}")
w(f"* CTSEG lengths ours: {F['kaggle_single_run']['ctseg_length_ours']}")
for s, v in F["comparator_profile"].items(): w(f"* profile {s}: {v}")

w(); w("### R1.7 Reproducibility package (presence in release/compact-gec-flan-t5)"); w()
for rel in ("splits/c4_split_index_clean.tsv.gz", "splits/c4_split_index_noisy.tsv.gz", "analysis/verify.py", "analysis/retok.py",
            "results/run_manifest.json", "results/human_eval/judgments_no_text.csv", "results/verified/verified_scores.json"):
    p = PKG / rel; w(f"* {rel}: {'present (' + mtime(p) + ')' if p.exists() else 'MISSING'}")
vs = PKG / "results/verified/verified_scores.json"
w(f"* verified_scores.json regenerated after the tokenisation fix: {'yes' if vs.exists() and os.path.getmtime(vs) > os.path.getmtime(PKG / 'analysis/retok.py') else 'NO (to do for v1.2.0)'}")
w("* To add in v1.2.0 *(plan)*: overlap_audit_r4 code+json, Notebook F systems/outputs (not CTSEG outputs), round-2 judgments (no text), CTSEG scores only, before/after blind scores, make_tables"); w()

w("### R2.1 Recent work, CTSEG, efficient comparator (GECToR)"); w()
g = "baselines/gector-roberta-base-5k"
w(f"* GECToR scores (fixed): dev {f4(sc(F, g, 'bea_dev'))}, CoNLL {f4(sc(F, g, 'conll'))}, JFLEG {f4(sc(F, g, 'jfleg'))}; blind {BT['systems']['gector-roberta-base-5k']['F05']}")
w(f"* GECToR settings/latency: { {k: F['kaggle_single_run']['gector'][k] for k in ('model', 'commit', 'keep_confidence', 'min_error_prob', 'n_iteration', 'latency')} }")
for key, r in tab(F, "TF").items():
    if key[0] == "primary_vs_gector": w(f"* ours vs GECToR [{key[1]}]: {row(r)}")
w("* CTSEG by level F0.5: " + "; ".join(f"{k}: {v['by_level_F05']}" for k, v in C["systems"].items() if not k.startswith("abl_"))); w()

w("### R2.2 Blind procedure"); w(); w(f"* {B['procedure']}"); w(f"* first-submission ids: {B['before_fix_ids']}"); w()

w("### R2.3 Corpus dependence: 626 subset, 3-seed budget curve"); w()
for k in ("uncontaminated_626", "other_4374"):
    v = F["c4_626_profile"][k]; w(f"* {k}: { {x: v[x] for x in ('pairs', 'identity_pairs_pct', 'source_words_median', 'reference_edits_mean', 'primary_F05_by_seed', 'primary_edited_pct_by_seed')} }")
for k, v in F["budget_curve_3seeds"].items(): w(f"* budget {k}: {v}")
for key, r in tab(F, "TF").items():
    if key[0].startswith("budget"): w(f"* {key[0]} [{key[1]}]: {row(r)}")
w()

w("### R2.4 Human evaluation"); w(); w("* Round 1: section 1 above (before/after).")
m2 = P / "human_eval_round4/sampling_manifest.json"
if m2.exists():
    M = J(m2); w(f"* Round 2 sampling manifest: { {k: M[k] for k in list(M)[:8]} }")
w(f"* Round 2 judgments: {'present' if filled else 'PENDING'}"); w()

w("### R2.5 Deployment variants (seed 42): quality, over-correction, cost"); w()
D = F["kaggle_single_run"]["deployment_seed42"]
w("| Config | BEA dev P/R/F0.5 (edited %) | before fix F0.5 | C4 F0.5 (harm %, unch. %) | CoNLL F0.5 | JFLEG GLEU | T4 median ms / sent/s b32 / MB |")
w("|---|---|---|---|---|---|---|")
for cfg, v in D.items():
    bd, c4, co, jf, ct = (v.get(x, {}) for x in ("bea_dev", "c4", "conll", "jfleg", "cost_T4"))
    w(f"| {cfg} | {f3(bd.get('P'))}/{f3(bd.get('R'))}/{f3(bd.get('F05'))} ({bd.get('edited_pct')}) | {f3(bd.get('before_fix_session2', {}).get('F05'))} | "
      f"{f3(c4.get('F05'))} ({c4.get('harm')}, {c4.get('unchanged')}) | {f3(co.get('F05'))} | {f3(jf.get('GLEU'))} | "
      f"{ct.get('lat_median_ms')} / {ct.get('throughput_sent_s_b32')} / {ct.get('peak_mem_MB')} |")
for t in ("TF_deploy_bea_dev_s42", "TF_tau_grid_bea_dev_s42"):
    for key, r in tab(F, t).items(): w(f"* {t} {key[0]}: {row(r)}")
w()

# ------------------------------------------------------------------------------------------------ 3. cross-checks
w("## 3. Cross-checks"); w()
V6 = F.get("variants_bea_dev_s42", {})
dif, difu = V6.get("sentences_differing_from_E_final_e42"), V6.get("no_threshold_sentences_differing_from_E")
w(f"* session-6 primary vs Notebook E seed-42 outputs (separate Kaggle runs, same checkpoint): sentences differing {dif}; "
  f"without the threshold {difu}  {chk(dif is not None and len(dif) <= 3 and difu == [], 'session-6 outputs differ from E/final_e42 beyond tau-boundary cases')}")
w(f"  ({V6.get('note')})")
w(f"* session-6 primary column identical to its tau0 grid column: {V6.get('primary_column_identical_to_grid_tau0')}  {chk(V6.get('primary_column_identical_to_grid_tau0') is True, 'primary != grid tau0')}")
vp = sc(F, "F/var_beam+refine+tau0 (primary)", "bea_dev")
w(f"* fixed BEA dev: session-6 primary {f4(vp)} vs E/final_e42 {f4(sc(E, 'E/final_e42', 'bea_dev'))}  {chk(vp is not None and abs(vp - sc(E, 'E/final_e42', 'bea_dev')) < 6e-4, 'session-6 primary fixed score differs from E/final_e42 by >= 6e-4')}")
w(f"* session-6 reproduces session-2 BEA-dev edit counts before the fix (asserted in analyze_F): {V6.get('reproduces_session2_counts_before_fix')}")
bad = [s for s in E["scores"] if s in F["scores"] for b in E["scores"][s] if b in F["scores"][s] and abs(sc(E, s, b) - sc(F, s, b)) > 1e-9]
w(f"* systems scored in both E and F analyses agree: {chk(not bad, f'E/F score mismatch {bad[:5]}')} ({len([s for s in E['scores'] if s in F['scores']])} systems)")
for nm, d in (("primary", B["primary"]["F05_by_seed"]), ("dedup", B["dedup"]["F05_by_seed"])):
    w(f"* blind {nm} recomputed mean {st.mean(d):.3f} sd {st.stdev(d):.3f}")
ab = C["systems"].get("abl_P_s42_beam+refine+tau0", {}).get("overall"); o42 = C["systems"].get("ours_P_s42", {}).get("overall")
w(f"* CTSEG ablation primary == ours_P_s42: {chk(ab == o42, 'CTSEG ablation primary differs')}")
w()

w("## 4. Still missing before the paper can be written"); w()
w("* Human-evaluation round 2: three filled sheets (A, B, C) and rater C's name/role -> `analyze_human_eval2.py` (addendum exclusion rule).")
w("* Release v1.2.0 (verified_scores regenerated with the fix, new systems, overlap audit, CTSEG scores only); push only with permission.")
w("* Then: paper (red font vs `_bk_round4_start_inass_paper.docx`, 10-page check) and response letter.")

txt = "\n".join(L).replace("<!-- PROBLEMS -->", ("## PROBLEMS\n\n" + "\n".join(f"* {p}" for p in PROBLEMS)) if PROBLEMS else "**No check failed.**")
(P / "ROUND4_DATA_INVENTORY.md").write_text(txt + "\n", encoding="utf-8")
print("wrote ROUND4_DATA_INVENTORY.md;", len(PROBLEMS), "problems"); [print(" -", p) for p in PROBLEMS]
