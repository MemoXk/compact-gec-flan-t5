# What matters for a compact grammatical error corrector? FLAN-T5-small with little human data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23326147.svg)](https://doi.org/10.5281/zenodo.23326147)

Archived on Zenodo: https://doi.org/10.5281/zenodo.23326147 (all versions). Trained checkpoints:
https://doi.org/10.5281/zenodo.23328228 (all versions; version 2 holds one archive per archived run of Table 1, listed
in `results/run_manifest.json`).

Code, configurations, data splits, system outputs, per-sentence edit counts and analysis results for

> M. A. ElTaweel and N. Negied, *What Matters for a Compact Grammatical Error Corrector? Seed-Replicated Ablations of
> FLAN-T5-small with Little Human Data*, International Journal of Intelligent Engineering and Systems (accepted after
> revision, awaiting publication).

The paper asks which commonly added design choices change the accuracy of a 77M-parameter FLAN-T5-small corrector
trained on synthetic data (C4-200M) and 32,314 human-annotated learner pairs (W&I+LOCNESS). Every number in the paper
can be traced to a file in this repository through `results/run_manifest.json`.

## Main results

F0.5 from the official scorers (JFLEG: GLEU). Our row is the mean and standard deviation over three stage-2 seeds.

| System | Parameters | Human-corrected training pairs | BEA-2019 test (blind) | CoNLL-2014 | JFLEG |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct, 4-shot | 1.5B | 4 examples in the prompt | 0.363 | 0.439 | |
| CoEdIT-large | 783M | mixture | 0.571 | 0.552 | 0.593 |
| **Ours** | **77M** | **0.03M** | **0.615 ± 0.002** | **0.527 ± 0.002** | **0.530 ± 0.001** |
| gec-t5-small-clang8 | 77M | 2.37M | 0.671 | 0.583 | 0.573 |
| gec-t5-base-clang8 | 248M | 2.37M | 0.703 | 0.623 | 0.600 |
| GECToR, RoBERTa-base | 128M | 0.60M | 0.711 | 0.632 | 0.567 |

What changed the score, on BEA-2019 development:

* The stage trained on human-corrected learner writing: **+0.191**. Halving that data costs 0.017.
* A confidence threshold: +0.016.
* Identity pairs, a refinement pass and length-penalty tuning: no F0.5 benefit.

Three external raters judged an estimated 81% of the edited sentences better than the input and 13% worse. The model is
conservative and its recall is low, so read this as a controlled study of design choices, not as a state-of-the-art corrector.

## Versions

**Version 1.2.0** (revision of the paper, round 4) adds: the matched-update identity control N+, three-seed budget
curve, overlap-deduplicated stage 2 and the three-level overlap audit; GECToR as an efficient comparator; blind-test
files and scores for every comparator; CTSEG scores; the BEA-2019 development threshold grid and deployment variants with
saved outputs; the corrected BEA-2019 scorer (see *Corrections*) with blind-test scores before and after the correction;
the per-rule C4 sampling counts; the essay-level bootstrap of every BEA-2019 development and CoNLL-2014 comparison; and
the human-evaluation material of both rounds (round 2: three external raters and a comparator, `results/human_eval_round2/`).

**Version 1.3.0** (final clarifications) adds: a traceable record of the BEA-2019 correction that links the original and the
corrected output file of every blind-test system to its checkpoint, decoding settings, scorer and CodaBench submissions
(`results/correction_record/`, checked by `analysis/verify_correction.py`); the reconciliation of the overlap counts
(80 / 107 exact matches against all 34,308 W&I+LOCNESS pairs, 53 / 67 against the 32,314 training pairs) with the file records
behind the difference (`results/analysis/overlap_reconciliation_r5.json`, `overlap_records_r5.tsv`); all 14 BEA-2019
development comparisons in the overlap analysis (v1.2.0 had 13: the length-penalty contrast was missing and the learner-data
stage used three of its four seed pairs); and the matched threshold effects for greedy and beam search. No output,
model or split changed. The paper now rounds every score once, from its TP / FP / FN counts: the mean blind-test F0.5 of the
primary system (0.6131, 0.6178, 0.6155; mean 0.61548) is 0.615, which the previous version of the paper printed as 0.616.

## Repository map

| Path | Contents |
|---|---|
| `notebooks/` | The Kaggle notebooks that produced the results. `R2_E_round3.ipynb` trains and evaluates the primary and no-identity stage-2 runs, the extra stage-1 seed, the first budget runs, CoEdIT-large and the latency measurements; `R2_F_round4.ipynb` (six sessions) the N+ control, the further budget seeds, the deduplicated runs, GECToR, the comparators' blind-test files, CTSEG and the deployment variants. `notebooks/earlier/` keeps earlier notebooks for provenance only. |
| `generators/` | Scripts that generate the notebooks (`nb_common.py` holds shared cells). |
| `configs/` | Training, decoding and baseline configurations (including the Qwen prompt and exemplar rule) and split definitions. |
| `splits/` | C4-200M split indices for both samples, the 5,000-pair in-domain test subset and its 626 uncontaminated rows, the essay of every W&I+LOCNESS training sentence, the essay-level holdout, the 417 training pairs removed for the deduplicated runs and the 4,295 BEA-2019 development rows without training overlap. |
| `outputs/<benchmark>/<system>.txt` | System outputs exactly as scored (one line per benchmark sentence, after the benchmark retokeniser). `bea_test` holds the files as submitted to CodaBench after the round-4 correction, `bea_test_before_fix` the first submissions. `outputs/manifest.json` lists them. |
| `results/run_manifest.json` | For every table of the paper: the systems behind each row, the training runs behind each system (notebook, data, identity pairs, seeds, selected checkpoint, loss ratio, selected threshold and holdout curve), the decoder, the output files, the per-sentence counts, the checkpoint archive and the scorer versions. |
| `results/verified/verified_scores.json` | Output of `analysis/verify.py`: every score and every paired comparison of the paper. |
| `results/per_sentence_counts/` | Per-sentence TP/FP/FN behind every edit-level score (written by `verify.py`). |
| `results/` (other) | Notebook result files (incl. CTSEG scores; no CTSEG text), trainer logs, official CodaBench results of the blind BEA-2019 test (before and after the correction), overlap audits, the essay-level bootstrap (`results/analysis/essay_bootstrap_r4.json`), C4 per-rule sampling counts, human-evaluation keys and judgments of both rounds (answers only). |
| `results/correction_record/` | The BEA-2019 correction, system by system: checkpoint, settings, original and corrected file (SHA-256), CodaBench IDs and scores before and after. |
| `analysis/verify_correction.py` | Regenerates every corrected blind-test file from the original one and checks the correction record. |
| `analysis/verify.py` | Re-scores every output with the official scorers and recomputes all comparisons in `analysis/table_spec.json`. |
| `analysis/provenance/` | The exact analysis and paper-building scripts (local paths masked). |
| `third_party/m2scorer_py3/` | Python-3 port of the official MaxMatch (M2) scorer (GPL-2.0, see its LICENSE). |

### Systems in `outputs/`

* `E/final_e{42,1337,2024}`: the **primary system** (filtered C4-200M sample with 15% identity pairs, stage 1; stage 2
  on the essay-level W&I+LOCNESS split with three seeds; beam 5, length penalty 0.7, refinement, threshold tau = 0),
  with decoding variants `_no_threshold`, `_no_refinement`, `E/final_e42_tau*` and `E/final_e42_lp1.0`.
* `E/nogate_e*`: the same without identity pairs; `E/noedit_s1337_*` and `E/clean_s1337_e1337`: the second stage-1 seed
  pair; `E/final_curve{25,50}` and `F/final_curve{25,50}_s{1337,2024}`: the learner-data budget curve (three seeds).
* `F/nplus_*`: the matched-update control N+ (stage 1 and three stage-2 seeds); `F/dedup_e*`: stage 2 without the 417
  training pairs that match a BEA-2019 development or test sentence; `F/var_*`: seed-42 BEA-2019 development outputs
  of the threshold grid and the deployment variants (greedy, greedy + tau, beam, beam + tau, primary).
* `final_stage1*`, `nogate_stage1`, `clean_s1337`, `noisy_s42`, `noisy_s1337`: stage-1 models (identity-pair and
  filtering contrasts).
* `baselines/*`: CoEdIT-large, gec-t5-small/base-clang8, Qwen2.5-1.5B-Instruct (0- and 4-shot) and
  GECToR (gotutiyan/gector-roberta-base-5k).
* `round2/*`, `superseded/*`, `earlier_config/*`: systems of earlier versions of this work (see *Corrections*); they
  are not used in the current paper, and their `bea_test` files predate the round-4 correction.

CTSEG (Koyama et al., 2025) may not be redistributed: only its scores are released (in
`results/notebooks/r2F_results_session5.json` and `results/analysis/F_analysis.json`); get the data from its authors.

## Verifying the paper's numbers

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python analysis/get_data.py          # CoNLL-2014 test, W&I+LOCNESS v2.1, JFLEG (public downloads)
python analysis/verify.py --check    # re-scores all outputs, recomputes the comparisons, compares with results/verified/
python analysis/verify_correction.py --check   # regenerates the corrected blind-test files and checks results/correction_record/
```

`verify.py` asserts that the per-sentence counts reproduce the official M2 totals. Comparisons are paired bootstraps
over sentences (2,000 resamples, generator seeded by comparison name); a comparison with several seed pairs reports the
mean paired difference, with 95% and 90% intervals, the two-sided p (and the add-one variant), Holm-adjusted p within
each table and the TOST p for a +/-0.01 F0.5 margin. ERRANT scoring of all systems takes a few hours on one CPU core
(`--only <system> ...` restricts the run; parallel runs share the cache in `.cache/`).

The blind BEA-2019 test set cannot be scored locally. `results/bea19_test_codabench/round4_corrected/` holds the
official CodaBench results (competition 10960) of every submitted file after the round-4 correction: primary system
1069058-1069060 (F0.5 61.31, 61.78, 61.55), deduplicated runs 1069055-1069057, CoEdIT-large 1069054, gec-t5-base
1069062, gec-t5-small 1069063, GECToR 1069064, Qwen2.5 4-shot 1069066. The first submissions are in
`results/bea19_test_codabench/E_primary/` (primary: 1035236-1035238; F0.5 59.25, 59.76, 59.53) and
`round4_first_submissions/` (GECToR: 1069044). Each file was produced with fixed settings and submitted once in each round.

## Reproducing the experiments

All training ran on Kaggle (2 x NVIDIA T4), GPU T4 x2 and Internet on.

| Notebook | What | Inputs | Time |
|---|---|---|---|
| `R2_A_cleaning_full_budget.ipynb` | stage-1 runs of the filtering contrast (filtered/unfiltered, seeds 42 and 1337) | Kaggle dataset `dariocioni/c4200m` | 2 sessions x ~7 h |
| `R2_C_retrain_core.ipynb` | stage-1 models with (`final`) and without (`nogate`) identity pairs, seed 42 | `dariocioni/c4200m` | ~4 h per job |
| `R2_E_round3.ipynb` | session 1: primary stage 2 x 3 seeds, CoEdIT-large, latency; session 2: no-identity stage 2 x 3 seeds, budget curve; session 3: second stage-1 seed pair | outputs of `R2_C` (and `R2_A` for session 3) | 3 sessions, < 12 h each |
| `R2_F_round4.ipynb` | session 1: N+ and budget seeds; 2: deduplicated runs, comparators' blind-test files, threshold grid and deployment variants, C4 audit; 3: GECToR; 4: CTSEG ablation; 5: CTSEG with the corrected scorer; 6: BEA-2019 development variants with saved outputs | checkpoint record (Zenodo), `dariocioni/c4200m` | 6 sessions |
| `R2_B_final_system_eval.ipynb` | Qwen2.5 and gec-t5 baselines (and decode factors of the earlier configuration) | earlier checkpoints | one session |

Every training run in the paper uses the corrected loss normalisation; the ratio of training to validation loss is
recorded for every run in `results/run_manifest.json` (1.04-1.17). The stage-1 models of N', U and U' and the runs added
in round 4 (N+, the further budget seeds, D) are not archived as checkpoints; they can be retrained with the notebooks,
seeds and split indices.

## Corrections relative to earlier versions of this work

* **BEA-2019 re-tokenisation (round 4).** Outputs are re-tokenised with spaCy before ERRANT scoring. spaCy also split
  benchmark tokens that a system had left untouched ("'m" in "I 'm" became "' m"), which the scorer counted as edits.
  `analysis/retok.py:restore_source_tokens` puts untouched source tokens back before scoring (it inverts the
  re-tokenisation exactly on every BEA-2019 source); `verify.py` applies it to BEA-2019 development, the blind-test files
  were corrected the same way and resubmitted once (`outputs/bea_test/`, scores above), and CTSEG was re-scored.
  CoNLL-2014, JFLEG and the in-domain set use another tokeniser and are unaffected. Scores before the correction:
  `results/analysis/*_before_tokfix.json` and `outputs/bea_test_before_fix/`.
* **Loss normalisation.** The Kaggle image used for the earliest runs did not divide the training loss by the number
  of gradient-accumulation steps, so gradient clipping was active at almost every step. All runs in the paper were
  retrained with corrected normalisation; systems from the earlier configuration are kept under `outputs/earlier_config/`.
* **Duplicated stage-2 data.** Earlier notebooks read the W&I+LOCNESS files `A`, `B`, `C` and the combined `ABC` file,
  so every stage-2 pair appeared twice (`outputs/superseded/`). Fixed: A, B and C only (34,308 pairs).
* **Sentence-level holdout.** The round-2 stage-2 holdout was drawn by source sentence, and 1,704 of its 1,708 pairs
  came from essays that also supplied training pairs (`results/analysis/D_holdout_essay_overlap.json`;
  `outputs/round2/`). Fixed: essay-level holdout (`splits/wi_holdout_essay_index.txt`).
* **In-domain contamination of the unfiltered sample.** Its split was drawn independently, so 4,374 of the 5,000
  in-domain test pairs are in its training split. The filtering contrast is scored in domain on the 626 rows of
  `splits/c4_test_subset_uncontaminated.txt` (`results/analysis/overlap_audit.json`).

## Licences

Code: MIT (`LICENSE`). Third-party M2 scorer: GPL-2.0. Data-derived files: see `LICENSE-DATA.md`. Benchmark sources
and references (CoNLL-2014, W&I+LOCNESS, JFLEG, CTSEG) are not redistributed; `analysis/get_data.py` downloads the
first three from their official locations.
