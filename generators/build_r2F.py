"""Build R2_F_round4.ipynb -- the experiments requested in the round-4 review (IJIES 20267827, accept after major revision).

Session 1 (stage-1 control + seeds)          inputs: R2_C 'final' output (t5v3_model/, clean_*.parquet)
  s1_nplus            stage 1 'N+': identical to the primary stage 1 except that the 172,500 sampled rows keep their
                      original correction (src -> tgt) instead of becoming identity pairs (tgt -> tgt): same data order,
                      same 10,333 updates, same checkpoint-selection rule (reviewer 1, comment 5)
  s2_nplus_s{42,1337,2024}   stage 2 from N+ on the essay-level split
  curve{25,50}_s{1337,2024}  extra seeds for the learner-data budget curve (reviewer 2, comment 4)
Session 2 (inference, audits, dedup)          inputs: R2_C 'final' output; primary checkpoints are downloaded from Zenodo
  c4_audit            exact / normalised overlap of the stage-1 C4 data with every benchmark (reviewer 1, comment 1)
  dedup_s{42,1337,2024}  stage 2 without the W&I training pairs that overlap BEA-2019 dev/test (exact, normalised or
                      near-duplicate; list computed by round2_rescoring/overlap_audit_r4.py), with blind-test files
  variants            seed-42 primary checkpoint: full threshold grid on every endpoint (reviewer 1, comment 3); quality,
                      over-correction and cost of greedy / no-refinement / thresholded variants; input and output length
                      and truncation counts (reviewer 1 comment 6, reviewer 2 comment 6)
  comparators         blind-test (and CTSEG) outputs of gec-t5-small/base, CoEdIT-large, Qwen2.5-1.5B 4-shot, each
                      written as a CodaBench file to be submitted ONCE (reviewer 2, comment 3); length/truncation counts
  ctseg               CEFR-based targeted syntactic evaluation (Koyama et al., 2025) for ours (3 seeds) and comparators
  gector              GECToR (gotutiyan/gector-roberta-base-5k, authors' reported setting) in a subprocess: dev, CoNLL,
                      JFLEG, blind test, CTSEG, latency (reviewer 2, comment 2)
Session 3 (2026-11-26)                        inputs: as session 2
  gector              rerun: in session 2 GECToR.from_pretrained failed under the Kaggle image's newer transformers
                      ("from_pretrained with a meta device context"); the loader now falls back to GECToR(config) +
                      load_state_dict with every key/shape/value checked, restores max_length=80 that transformers 5
                      drops from the config, pins gector commit a4a342e, and counts inputs over 80 subwords.
                      Tested locally on CPU with transformers 5.24.1.
  ctseg_ablate        CTSEG for the seed-42 P and N (no identity pairs) stage-2 checkpoints under beam / beam+tau0 /
                      beam+refine / beam+refine+tau0 / greedy / greedy+tau0: separates the threshold, refinement and
                      identity-pair contributions to the low CTSEG recall of the primary system
Session 5 (2026-11-26)
  ctseg ctseg_ablate ctseg_comparators gector_ctseg   every CTSEG score again with the round-4 tokenisation fix
                      (restore_source_tokens: spaCy re-tokenisation had split untouched benchmark tokens such as "'m",
                      creating spurious edits for every system that copies tokenised input); comparators pinned to the
                      session-2 revisions; GECToR CTSEG-only
Session 6 (2026-11-26)
  variants_bea        the BEA-dev part of `variants` again with the outputs saved, for local scoring with the fix
"""
import ast, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(HERE); sys.path.insert(0, HERE)
import build_r2C as BC          # NOTE: rewrites R2_C_retrain_core.ipynb -- back it up and restore around this build
C = BC.C
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
# reuse Notebook E's essay-split and baseline cells verbatim, read from its builder WITHOUT executing it
_E = ast.parse(open(os.path.join(HERE, "build_r2E.py"), encoding="utf-8").read())
def e_string(name):
    for n in _E.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.literal_eval(n.value)
    raise KeyError(name)
WI, BASELINES = e_string("WI"), e_string("BASELINES")
EVAL = BC.EVAL
for a, b in (('(OUT / "bea19_test_hyp.txt").write_text(', '(OUT / f"bea19_test_hyp_{tag}.txt").write_text('),
             ('z.write(OUT / "bea19_test_hyp.txt", "bea19_test_hyp.txt")', 'z.write(OUT / f"bea19_test_hyp_{tag}.txt", "bea19_test_hyp.txt")'),
             ('OUT / "bea19_test_submission_retrained.zip"', 'OUT / f"bea19_test_submission_{tag}.zip"'),
             ('"file": "bea19_test_submission_retrained.zip"', '"file": f"bea19_test_submission_{tag}.zip"')):
    assert EVAL.count(a) == 1, a
    EVAL = EVAL.replace(a, b)
DROP = [int(x) for x in open(os.path.join(P, "round2_results", "wi_train_drop_for_dedup.txt")).read().split()]
assert len(DROP) == 417, len(DROP)

CFG = r'''# ============================== CONFIG ==============================
import os; os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# JOBS = ["s1_nplus", "s2_nplus_s42", "s2_nplus_s1337", "s2_nplus_s2024",
#         "curve25_s1337", "curve25_s2024", "curve50_s1337", "curve50_s2024"]                                  # SESSION 1 (done)
# JOBS = ["c4_audit", "dedup_s42", "dedup_s1337", "dedup_s2024", "variants", "comparators", "ctseg", "gector"]  # SESSION 2 (done)
# JOBS = ["gector"]                 # SESSION 3 (done 2026-11-26)
# JOBS = ["ctseg_ablate"]           # SESSION 4 (done 2026-11-26)
# JOBS = ["ctseg", "ctseg_ablate", "ctseg_comparators", "gector_ctseg"]   # SESSION 5 (2026-11-26)
JOBS = ["variants_bea"]             # SESSION 6 (~30 min): BEA-dev decoding variants with saved outputs (tokenisation fix)
QUICK_TEST = False               # True: ~40-minute smoke test of the chosen jobs on small subsets
SESSION_BUDGET_H = 11.6
RESULTS_NAME, EXPORT_NAME = "r2F_results.json", "r2F_results.zip"
SEED = 42
TEST_N, C4_EVAL_N, SUBSET_SEED = 25_000, (5_000 if not QUICK_TEST else 300), 2026
PER_DEVICE_BATCH, GRAD_ACCUM, EPOCHS = 16, 4, 1
LEARNING_RATE, WARMUP_FRAC, WEIGHT_DECAY = 3e-4, 0.06, 0.01
LABEL_SMOOTHING, SRC_DROPOUT_P, NOEDIT_FRAC = 0.1, 0.05, 0.15
EVAL_SAVE_STEPS = 2500 if not QUICK_TEST else 50
STAGE2_EPOCHS, STAGE2_LR, STAGE2_GA = 3, 1e-4, 2
HOLDOUT_FRAC = 0.05
GATE_INIT_BIAS = 2.0
TAUS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
MAX_TRAIN_EVAL_RATIO = 2.0
LLM_NAME, LLM_MAX_NEW, LLM_BATCH = "Qwen/Qwen2.5-1.5B-Instruct", 96, 32
COEDIT_NAME = "grammarly/coedit-large"
GEC_T5 = ["gotutiyan/gec-t5-small-clang8", "gotutiyan/gec-t5-base-clang8"]
GECTOR_NAME, GECTOR_KEEP_CONF, GECTOR_MIN_ERR, GECTOR_ITER = "gotutiyan/gector-roberta-base-5k", 0.3, 0.6, 5   # authors' reported setting
GECTOR_COMMIT = "a4a342ed7c4733a34263443b605b7edffbef7099"   # gotutiyan/gector v1.2.0 (2025-11-22), the code tested locally
LAT_N, LAT_WARM = (300, 10) if not QUICK_TEST else (30, 3)
ZENODO_CKPT = "https://zenodo.org/records/24040753/files/{}.zip?download=1"        # checkpoint record, version 2
CTSEG_RAW = "https://raw.githubusercontent.com/SDS-NLP/CTSEG/master/"               # research use only; not redistributed
RUN2_CLEAN_TEST_SHA256 = "%s"
WI_DROP_FOR_DEDUP = %s        # W&I training indices (A+B+C order) overlapping BEA-2019 dev/test: overlap_audit_r4.py
''' % (BC.CLEAN_TEST_SHA, json.dumps(DROP))

LOCATE = r'''# ---------------------------------------------------------------- inputs (attached R2_C 'final' output) + C4 test subset
import hashlib
def find_dirs(name):
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        if Path(root).name == name and "config.json" in files and any(f.endswith((".safetensors", ".bin")) for f in files):
            return Path(root)
    return None
def find_file(name):
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        if name in files: return Path(root) / name
    return None
S1 = {"final": find_dirs("t5v3_model")}
DATA_IN = {n: find_file(n) for n in ("clean_test.parquet", "clean_val.parquet", "clean_train.parquet", "clean_train_noedit.parquet")}
print("stage-1 model:", {k: str(v) if v else "NOT FOUND" for k, v in S1.items()})
print("data files:", {k: str(v) if v else "NOT FOUND" for k, v in DATA_IN.items()})
if DATA_IN["clean_test.parquet"] is None or S1["final"] is None:
    print("\n!! What is attached under /kaggle/input (top three levels):")
    base = Path("/kaggle/input")
    for p in sorted(base.glob("*")) + sorted(base.glob("*/*")) + sorted(base.glob("*/*/*")): print("   ", p.relative_to(base))
assert DATA_IN["clean_test.parquet"] is not None, "attach the R2_C 'final' output (it contains clean_test.parquet)"
te = pq.read_table(DATA_IN["clean_test.parquet"]).to_pandas()
assert hashlib.sha256("\n".join(f"{s}\t{t}" for s, t in zip(te.src, te.tgt)).encode("utf-8")).hexdigest() == RUN2_CLEAN_TEST_SHA256
SUB_IDX = np.sort(np.random.default_rng(SUBSET_SEED).permutation(TEST_N)[:C4_EVAL_N])
C4_SRC = [te.src[i] for i in SUB_IDX]; C4_TGT = [te.tgt[i] for i in SUB_IDX]; del te
NEED = {"s1_nplus": ["clean_train_noedit.parquet", "clean_val.parquet"], "c4_audit": ["clean_train.parquet"]}
missing = {j: [n for n in NEED.get(j, []) if DATA_IN.get(n) is None] + (["t5v3_model"] if j.startswith(("curve", "dedup")) and S1["final"] is None else [])
           for j in JOBS}
JOBS = [j for j in JOBS if not missing[j]]
print("jobs to run:", JOBS, "| skipped (missing inputs):", {j: m for j, m in missing.items() if m})
'''

EXTRA = r'''# ---------------------------------------------------------------- round-4 helpers
MODEL_NAME_S1 = "google/flan-t5-small"
def zenodo_model(name):
    """Download a released checkpoint (Zenodo record 24040753) once and return its directory."""
    d = OUT / "zenodo" / name
    if not (d / "config.json").exists():
        (OUT / "zenodo").mkdir(exist_ok=True)
        z = fetch(ZENODO_CKPT.format(name), OUT / "zenodo" / f"{name}.zip")
        with zipfile.ZipFile(z) as f: f.extractall(OUT / "zenodo")
        z.unlink()
    assert (d / "config.json").exists(), d
    return d
def norm_letters(s): return re.sub(r"[^0-9a-z]", "", str(s).lower())
def edited_pct(srcs, preds): return round(100 * sum(norm_ws(a) != norm_ws(b) for a, b in zip(srcs, preds)) / max(len(srcs), 1), 2)
def write_test_zip(name, hyps):
    hyps = [RETOK["bea"](h) for h in hyps]; assert len(hyps) == len(BEA_TEST_SRC) or QUICK_TEST
    (OUT / f"bea19_test_hyp_{name}.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
    with zipfile.ZipFile(OUT / f"bea19_test_submission_{name}.zip", "w") as z:
        z.write(OUT / f"bea19_test_hyp_{name}.txt", "bea19_test_hyp.txt")
    return {"file": f"bea19_test_submission_{name}.zip", "n": len(hyps), "edited_pct": edited_pct(BEA_TEST_SRC, hyps)}

# ---- N+ stage-1 data: same rows and order as clean_train_noedit.parquet, but the sampled rows keep src -> tgt
def build_nplus_data():
    out = OUT / "clean_train_nplus.parquet"
    if out.exists(): return out
    Pt = pq.read_table(DATA_IN["clean_train_noedit.parquet"]).select(["src", "tgt"])
    if DATA_IN.get("clean_train.parquet"):
        tr = pq.read_table(DATA_IN["clean_train.parquet"]).select(["src", "tgt"]); n_ne = int(tr.num_rows * NOEDIT_FRAC)
        ne_idx = np.random.default_rng(SEED + 13).choice(tr.num_rows, n_ne, replace=False)     # as R2_C built the identity pairs
        extra = tr.take(pa.array(ne_idx))
        perm = np.random.default_rng(SEED + 7).permutation(tr.num_rows + n_ne)
        ident = pa.concat_tables([tr, pa.table({"src": extra.column("tgt"), "tgt": extra.column("tgt")})]).take(pa.array(perm))
        assert ident.column("src").to_pylist() == Pt.column("src").to_pylist(), "cannot reproduce clean_train_noedit.parquet"
        assert ident.column("tgt").to_pylist() == Pt.column("tgt").to_pylist()
        nplus = pa.concat_tables([tr, extra]).take(pa.array(perm)); method = "exact reconstruction (seed 55 sample, seed 49 shuffle)"
    else:                                          # fallback: map each identity row to an edit pair with the same target
        src, tgt = Pt.column("src").to_pylist(), Pt.column("tgt").to_pylist(); by_t = {}
        for s, t in zip(src, tgt):
            if s != t: by_t.setdefault(t, s)
        nplus = pa.table({"src": [by_t.get(t, s) if s == t else s for s, t in zip(src, tgt)], "tgt": tgt})
        method = "fallback: identity rows mapped to the first edit pair with the same target"
    pq.write_table(nplus, out)
    a, b = Pt.column("src").to_pylist(), nplus.column("src").to_pylist()
    RESULTS["nplus_data"] = {"method": method, "rows": nplus.num_rows, "rows_changed": sum(x != y for x, y in zip(a, b)),
                             "identity_rows_in_primary": sum(s == t for s, t in zip(a, Pt.column("tgt").to_pylist())),
                             "identity_rows_in_nplus": sum(s == t for s, t in zip(b, nplus.column("tgt").to_pylist()))}
    save_results(); print("N+ data:", RESULTS["nplus_data"]); return out

# ---- dedup split: essay-level training set minus the pairs that overlap BEA-2019 dev/test
def build_dedup_split():
    out = OUT / "wi_train_essay_dedup.parquet"
    if out.exists(): return out
    drop = set(WI_DROP_FOR_DEDUP); keep = [i for i in tr_idx if i not in drop]
    write_pairs(keep, out.name)
    RESULTS["dedup_split"] = {"train_pairs": len(tr_idx), "dropped": len(tr_idx) - len(keep), "kept": len(keep),
                              "rule": "drop W&I training pairs whose source matches a BEA-2019 dev/test sentence (exact, normalised or near-duplicate)"}
    save_results(); print(RESULTS["dedup_split"]); return out

# ---- C4 stage-1 data vs every benchmark (sources and references)
def run_c4_audit():
    tr = pq.read_table(DATA_IN["clean_train.parquet"]).select(["src", "tgt"]).to_pandas()
    sides = {"c4_src": set(tr.src), "c4_tgt": set(tr.tgt)}
    nside = {k: {norm_letters(x) for x in v if len(norm_letters(x)) >= 20} for k, v in sides.items()}
    bench = {"bea_dev_src": BEA_SRC, "bea_dev_ref": BEA_TGT, "bea_test_src": BEA_TEST_SRC, "conll_src": CONLL_SRC,
             "jfleg_src": JF_SRC, **{f"jfleg_ref{k}": [l.rstrip("\n") for l in open(r, encoding="utf-8")] for k, r in enumerate(JF_REFS)}}
    r = {}
    for bn, sents in bench.items():
        for sk in sides:
            ex = sum(s in sides[sk] for s in sents)
            nm = sum(len(norm_letters(s)) >= 20 and norm_letters(s) in nside[sk] for s in sents)
            r[f"{bn}|{sk}"] = {"sentences": len(sents), "exact": ex, "normalised_>=20": nm}
    RESULTS["c4_audit"] = {"data": "clean_train.parquet (the 1,150,000 filtered stage-1 training pairs; identity pairs are copies of these targets)",
                           "results": r}
    save_results(); print(json.dumps(RESULTS["c4_audit"], indent=1)[:3000])

# ---- per-sentence M2 counts for any gold file (as analysis/verify.py), used for CTSEG per-item recall
def m2_counts(hyps, gold, tag):
    hp = OUT / f"_m2c_{tag}.txt"; hp.write_text("\n".join(hyps) + "\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(M2_SCRIPT), "-v", str(hp), str(gold)], capture_output=True, text=True,
                         env={**os.environ, "PYTHONUTF8": "1"}).stdout
    cum, cur, a = [], {}, None
    for ln in out.splitlines():
        m = re.match(r">> Annotator: (\d+)", ln)
        if m: a = int(m.group(1)); cur[a] = [0, 0, 0]; continue
        m = re.match(r"# (correct|proposed|gold)\s*:\s*(\d+)", ln)
        if m and a is not None: cur[a][("correct", "proposed", "gold").index(m.group(1))] = int(m.group(2)); continue
        m = re.match(r">> Chosen Annotator for line (\d+) : (\d+)", ln)
        if m: c, p_, g = cur[int(m.group(2))]; cum.append((c, p_ - c, g - c)); cur = {}; a = None
    return np.diff(np.vstack([np.zeros((1, 3), int), np.array(cum)]), axis=0) if cum else np.zeros((0, 3), int)
def prf_counts(c):
    tp, fp, fn = (int(x) for x in np.asarray(c).sum(0)); p = tp / (tp + fp) if tp + fp else 1.0; r = tp / (tp + fn) if tp + fn else 1.0
    return {"TP": tp, "FP": fp, "FN": fn, "P": round(p, 4), "R": round(r, 4), "F05": round(1.25 * p * r / (0.25 * p + r), 4) if p + r else 0.0}

# ---- CTSEG data (downloaded at run time; research use only, not redistributed)
def load_ctseg():
    d = EV / "ctseg"; d.mkdir(exist_ok=True); items = []
    for l in fetch(CTSEG_RAW + "grammar_item_list.txt", d / "items.txt").read_text(encoding="utf-8").splitlines()[1:]:
        f = [x.strip() for x in l.split("\t")]
        if not l.strip(): continue
        if f[0].isdigit(): items.append([f[0], f[1] if len(f) > 1 else "", f[2] if len(f) > 2 else ""])
        elif items:                                   # an item name that runs onto a second line (no ID of its own)
            items[-1][1] += " " + (f[1] if len(f) > 1 else f[0])
            if len(f) > 2 and f[2] and not items[-1][2]: items[-1][2] = f[2]
    if QUICK_TEST: items = items[:12]
    rows, golds, missing = [], [], []
    for it in items:
        try:
            g = fetch(CTSEG_RAW + f"m2/ID{it[0]}.m2", d / f"ID{it[0]}.m2").read_text(encoding="utf-8").strip()
        except Exception as ex:
            missing.append((it[0], repr(ex)[:80])); continue
        for b in g.split("\n\n"): rows.append((it[0], it[2], b.split("\n")[0][2:].strip())); golds.append(b)
    (d / "all.m2").write_text("\n\n".join(golds) + "\n", encoding="utf-8")
    RESULTS["ctseg_data"] = {"items": len(items), "items_loaded": len(items) - len(missing), "sentences": len(rows),
                             "missing": missing, "by_level_items": dict(Counter(it[2] for it in items))}
    save_results(); print("CTSEG:", {k: v for k, v in RESULTS["ctseg_data"].items() if k != "missing"}, "| missing:", missing[:5])
    return rows, d / "all.m2", {it[0]: it[2] for it in items}
# ---- round-4 tokenisation fix (identical to round2_rescoring/tools/retok_fix.py): spaCy re-tokenisation splits some
#      benchmark tokens that a system left untouched ("'m" in "I 'm" -> "' m", "I've" -> "I 've"), creating spurious edits.
#      After re-tokenising, every source token whose spaCy pieces appear unchanged at the aligned position is restored.
import difflib
def restore_source_tokens(src, hyp, tok=None):
    tok = tok or RETOK["bea"]
    st = [(t, tok(t).split()) for t in src.split()]; flat, owner = [], []
    for i, (t, ps) in enumerate(st):
        for p in ps: flat.append(p); owner.append(i)
    h = hyp.split(); out = []; j = 0; keep = {}
    for a0, b0, n in difflib.SequenceMatcher(a=flat, b=h, autojunk=False).get_matching_blocks():
        for k in range(n): keep[b0 + k] = (a0 + k, owner[a0 + k])
    while j < len(h):
        if j in keep:
            a, i = keep[j]; t, ps = st[i]
            if (a == 0 or owner[a - 1] != i) and len(ps) > 1 and t != " ".join(ps) and \
                    all(keep.get(j + q, (None, None))[1] == i for q in range(len(ps))):
                out.append(t); j += len(ps); continue
        out.append(h[j]); j += 1
    return " ".join(out)
TOKFIX = True                    # round 4, session 5 onwards: CTSEG scores use the fix

CTSEG = None
def ctseg():
    """Load CTSEG on first use; a download problem only affects the CTSEG scores, never the other jobs."""
    global CTSEG
    if CTSEG is None:
        CTSEG = load_ctseg()
        bad = sum(restore_source_tokens(x[2], RETOK["bea"](x[2])) != x[2] for x in CTSEG[0])
        RESULTS["ctseg_tokfix_selftest"] = {"sources": len(CTSEG[0]), "changed_by_spacy": sum(RETOK["bea"](x[2]) != x[2] for x in CTSEG[0]),
                                            "not_restored": bad}
        assert bad == 0, f"restore_source_tokens fails on {bad} CTSEG sources"
    return CTSEG
def score_ctseg(name, hyps):
    rows, gold, lev = ctseg(); raw = list(hyps)
    if TOKFIX: hyps = [restore_source_tokens(x[2], h) for x, h in zip(rows, raw)]
    c = m2_counts(hyps, gold, f"ctseg_{name}"); assert len(c) == len(rows), (len(c), len(rows))
    r = {"overall": prf_counts(c), "edited_pct": edited_pct([x[2] for x in rows], hyps), "by_level": {}, "by_item_recall": {},
         "tokfix": TOKFIX, "tokfix_lines_changed": sum(a != b for a, b in zip(raw, hyps))}
    for L in sorted({x[1] for x in rows}): r["by_level"][L] = prf_counts(c[[k for k, x in enumerate(rows) if x[1] == L]])
    for it in sorted({x[0] for x in rows}, key=int):
        r["by_item_recall"][it] = prf_counts(c[[k for k, x in enumerate(rows) if x[0] == it]])["R"]
    RESULTS[f"ctseg|{name}"] = r; save_results(); print("CTSEG", name, r["overall"], {L: v["R"] for L, v in r["by_level"].items()})

# ---- lengths and truncation under each inference setting (T5 tokenizer counts include the instruction prefix)
def length_stats(tok, srcs, outs=None, max_in=128, max_out=128, prefix=PREFIX):
    li = [len(tok(prefix + s).input_ids) for s in srcs]
    r = {"n": len(srcs), "input_tokens_median": int(np.median(li)), "input_tokens_p95": int(np.percentile(li, 95)),
         "input_tokens_max": int(max(li)), "inputs_truncated": int(sum(x > max_in for x in li))}
    if outs is not None:
        lo = [len(tok(o).input_ids) for o in outs]; r.update({"outputs_at_or_over_max": int(sum(x >= max_out for x in lo)), "output_tokens_max": int(max(lo))})
    return r
'''

JOBS = r'''# ---------------------------------------------------------------- the jobs
NEED_H = {"variants_bea": 0.6, "s1_nplus": 4.6, "s2_nplus": 0.8, "curve": 0.6, "c4_audit": 0.3, "dedup": 0.9, "variants": 2.0,
          "comparators": 1.6, "ctseg_ablate": 0.4, "ctseg_comparators": 0.6, "ctseg": 0.3, "gector_ctseg": 0.3,
          "gector": 1.0}                 # longer names before their prefixes (need() takes the first prefix match)
def need(job): return NEED_H[next(k for k in NEED_H if job.startswith(k))] if not QUICK_TEST else 0.3
def run_stage2(tag, init, train_file, seed, with_test=False):
    save = OUT / f"model_{tag}"
    train(tag, OUT / train_file, OUT / "wi_holdout_essay.parquet", init, save, stage=2, seed=seed)
    tok, m = load_model(save)
    tau, curve = tune_tau(tok, m, HOLD_SRC, HOLD_TGT); RESULTS[f"tau|{tag}"] = {"tau": tau, "curve": curve}; save_results()
    score_all(tag, tok, m, taus=tuple(dict.fromkeys([tau, None])), refines=(False, True) if with_test else (True,),
              with_test=with_test, test_tau=tau)
    del m; gc.collect(); torch.cuda.empty_cache()

def run_variants():
    """Seed-42 primary checkpoint: full threshold grid per endpoint; deployment variants with quality and cost."""
    tok, m = load_model(zenodo_model("P_stage2_s42")); r = {}
    sets = (("c4", C4_SRC, None), ("bea_dev", BEA_SRC[:BEA_N], "bea"), ("conll", CONLL_SRC, "conll"), ("jfleg", JF_SRC[:JF_N], "jfleg"))
    def score(name, srcs, rt, p):
        if name == "c4": mm, _ = single_ref_errant(C4_SRC, C4_TGT, p); return {**mm, **outcome_table(C4_SRC, C4_TGT, p)}
        pr = [RETOK[rt](x) for x in p]
        s = (errant_official(srcs, pr, BEA_DEV_M2, f"var_{name}_{len(r)}") if name == "bea_dev" else
             official_m2(pr, f"var_{name}_{len(r)}") if name == "conll" else jfleg_gleu(pr, JF_N))
        return {**s, "edited_pct": edited_pct(srcs, pr)}
    greedy = {"num_beams": 1, "length_penalty": 1.0}
    for name, srcs, rt in sets:
        V = decode_variants(tok, m, srcs, (0.7,), (True,), tuple([None] + TAUS), desc=f"grid/{name}")
        for (lp, rf, t), p in V.items(): r[f"grid|{name}|tau{'none' if t is None else t}"] = score(name, srcs, rt, p)
        cand = {}
        g = [norm_ws(x) for x in t5_gen(tok, m, srcs, greedy, desc=f"greedy/{name}")]
        cand["greedy"] = g; cand["greedy+tau0"] = [norm_ws(x) for x in revert(srcs, g, margins(tok, m, srcs, g), 0.0)]
        b = decode_variants(tok, m, srcs, (0.7,), (False,), (None, 0.0), desc=f"beam/{name}")
        cand["beam"], cand["beam+tau0"] = b[(0.7, False, None)], b[(0.7, False, 0.0)]
        cand["beam+refine+tau0 (primary)"] = V[(0.7, True, 0.0)]
        for k, p in cand.items():
            r[f"deploy|{name}|{k}"] = score(name, srcs, rt, p)
            r[f"length|{name}|{k}"] = length_stats(tok, srcs, p)
        save_results()
    lat = []
    def greedy_tau0(bb):
        gg = t5_gen(tok, m, bb, greedy); return revert(bb, gg, margins(tok, m, bb, gg), 0.0)
    fns = {"greedy": lambda bb: t5_gen(tok, m, bb, greedy),
           "greedy+tau0": greedy_tau0,
           "beam": lambda bb: t5_gen(tok, m, bb),
           "beam+tau0": lambda bb: decode_variants(tok, m, bb, (0.7,), (False,), (0.0,)),
           "beam+refine+tau0 (primary)": lambda bb: decode_variants(tok, m, bb, (0.7,), (True,), (0.0,))}
    for k, f in fns.items(): lat.append(measure(k, f, nparams(m)))
    r["latency"] = {"gpu": torch.cuda.get_device_name(0), "rows": lat}
    RESULTS["variants|P_stage2_s42"] = r; save_results(); del m; gc.collect(); torch.cuda.empty_cache()

def run_comparators():
    """Blind-test and CTSEG outputs of the comparators, each written once for CodaBench; length/truncation counts."""
    r = {}
    try: ct_src = [x[2] for x in ctseg()[0]]
    except Exception as ex: ct_src = None; r["ctseg_error"] = repr(ex)[:300]
    def ct(name, fn):                                # CTSEG is optional: a failure here never loses the blind-test file
        if ct_src is None: return
        try: score_ctseg(name, [RETOK["bea"](norm_ws(x)) for x in fn(ct_src)])
        except Exception as ex: r[f"ctseg_error|{name}"] = repr(ex)[:300]
    try:
        from gec_t5 import generate as g5
        for mid in GEC_T5:
            tk = AutoTokenizer.from_pretrained(mid); mm = AutoModelForSeq2SeqLM.from_pretrained(mid).to(DEV).eval()
            name = mid.split("/")[-1]
            out_t = [norm_ws(x) for x in g5(model=mm, tokenizer=tk, sources=BEA_TEST_SRC, batch_size=32)]
            r[name] = {"test": write_test_zip(name, out_t), "length_test": length_stats(tk, BEA_TEST_SRC, out_t, prefix="")}
            save_results(); ct(name, lambda xs, mm=mm, tk=tk: g5(model=mm, tokenizer=tk, sources=xs, batch_size=32))
            del mm; gc.collect(); torch.cuda.empty_cache()
    except Exception as ex: r["gec_t5_error"] = repr(ex)
    try:
        rev = model_info(COEDIT_NAME).sha; tk = AutoTokenizer.from_pretrained(COEDIT_NAME, revision=rev)
        mm = AutoModelForSeq2SeqLM.from_pretrained(COEDIT_NAME, revision=rev).to(DEV).eval()
        out_t = coedit_gen(tk, mm, BEA_TEST_SRC)
        r["coedit-large"] = {"revision": rev, "test": write_test_zip("coedit-large", out_t),
                             "length_test": length_stats(tk, BEA_TEST_SRC, out_t, max_in=256, max_out=256,
                                                         prefix="Fix grammatical errors in this sentence: ")}
        save_results(); ct("coedit-large", lambda xs, mm=mm, tk=tk: coedit_gen(tk, mm, xs))
        del mm; gc.collect(); torch.cuda.empty_cache()
    except Exception as ex: r["coedit_error"] = repr(ex)
    try:
        rev = model_info(LLM_NAME).sha; tk = AutoTokenizer.from_pretrained(LLM_NAME, revision=rev); tk.padding_side = "left"
        if tk.pad_token is None: tk.pad_token = tk.eos_token
        mm = AutoModelForCausalLM.from_pretrained(LLM_NAME, revision=rev, torch_dtype=torch.float16, device_map={"": 0}).eval()
        shots = pick_exemplars()
        out_t = llm_gen(mm, tk, BEA_TEST_SRC, shots)
        n_long = sum(len(tk(o).input_ids) >= LLM_MAX_NEW for o in out_t)
        r["qwen2.5-1.5b_fourshot"] = {"revision": rev, "test": write_test_zip("qwen2.5-1.5b_fourshot", out_t),
                                      "outputs_at_max_new_tokens_test": int(n_long)}
        save_results(); ct("qwen2.5-1.5b_fourshot", lambda xs, mm=mm, tk=tk, shots=shots: llm_gen(mm, tk, xs, shots))
        del mm; gc.collect(); torch.cuda.empty_cache()
    except Exception as ex: r["qwen_error"] = repr(ex)
    RESULTS["comparators"] = r; save_results(); print(json.dumps(r, indent=1)[:3000])

def run_ctseg_ours():
    ct_src = [x[2] for x in ctseg()[0]]
    for s in (42, 1337, 2024):
        tok, m = load_model(zenodo_model(f"P_stage2_s{s}"))
        p = decode_variants(tok, m, ct_src, (0.7,), (True,), (0.0,), desc=f"ctseg/{s}")[(0.7, True, 0.0)]
        score_ctseg(f"ours_P_s{s}", [RETOK["bea"](x) for x in p])
        if s == 42: RESULTS["ctseg_length|ours"] = length_stats(tok, ct_src, p); save_results()
        del m; gc.collect(); torch.cuda.empty_cache()

def run_variants_bea():
    """Session 6: seed-42 primary checkpoint on BEA-2019 dev under the full threshold grid and the deployment candidates
    (as in `variants`), with the outputs SAVED (re-tokenised like every BEA output) so that they can be scored locally with
    the round-4 tokenisation fix and bootstrapped. The primary column must reproduce session 2 (pre-fix F0.5 .4262)."""
    tok, m = load_model(zenodo_model("P_stage2_s42")); srcs = BEA_SRC[:BEA_N]; cols = {}
    V = decode_variants(tok, m, srcs, (0.7,), (True,), tuple([None] + TAUS), desc="grid/bea_dev")
    for (lp, rf, t), p in V.items(): cols[f"grid_tau{'none' if t is None else t}"] = p
    g = [norm_ws(x) for x in t5_gen(tok, m, srcs, {"num_beams": 1, "length_penalty": 1.0}, desc="greedy/bea_dev")]
    cols["greedy"] = g; cols["greedy+tau0"] = [norm_ws(x) for x in revert(srcs, g, margins(tok, m, srcs, g), 0.0)]
    b = decode_variants(tok, m, srcs, (0.7,), (False,), (None, 0.0), desc="beam/bea_dev")
    cols["beam"], cols["beam+tau0"] = b[(0.7, False, None)], b[(0.7, False, 0.0)]
    cols["beam+refine+tau0 (primary)"] = V[(0.7, True, 0.0)]
    df = pd.DataFrame({"src": srcs, **{k: [RETOK["bea"](x) for x in v] for k, v in cols.items()}})
    df.to_csv(OUT / "pred_bea_dev_variants_s42.csv", index=False)
    s = errant_official(srcs, df["beam+refine+tau0 (primary)"].tolist(), BEA_DEV_M2, "var6_primary")
    RESULTS["variants_bea|P_stage2_s42"] = {"columns": list(cols), "primary_prefix_scoring": s}; save_results()
    print(RESULTS["variants_bea|P_stage2_s42"]); del m; gc.collect(); torch.cuda.empty_cache()

COEDIT_REV, LLM_REV ="5637bcdf9d8d4419f97c8cfea36f7d35c79232b6", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"   # as in session 2
def run_ctseg_comparators():
    """Session 5: CTSEG outputs of the comparators again (same models and revisions as session 2), scored with the fix."""
    ct_src = [x[2] for x in ctseg()[0]]; r = {}
    def ct(name, fn):
        try: score_ctseg(name, [RETOK["bea"](norm_ws(x)) for x in fn(ct_src)])
        except Exception as ex: r[f"ctseg_error|{name}"] = repr(ex)[:300]
    try:
        from gec_t5 import generate as g5
        for mid in GEC_T5:
            tk = AutoTokenizer.from_pretrained(mid); mm = AutoModelForSeq2SeqLM.from_pretrained(mid).to(DEV).eval()
            ct(mid.split("/")[-1], lambda xs, mm=mm, tk=tk: g5(model=mm, tokenizer=tk, sources=xs, batch_size=32))
            del mm; gc.collect(); torch.cuda.empty_cache()
    except Exception as ex: r["gec_t5_error"] = repr(ex)
    try:
        tk = AutoTokenizer.from_pretrained(COEDIT_NAME, revision=COEDIT_REV)
        mm = AutoModelForSeq2SeqLM.from_pretrained(COEDIT_NAME, revision=COEDIT_REV).to(DEV).eval()
        ct("coedit-large", lambda xs, mm=mm, tk=tk: coedit_gen(tk, mm, xs)); del mm; gc.collect(); torch.cuda.empty_cache()
    except Exception as ex: r["coedit_error"] = repr(ex)
    try:
        tk = AutoTokenizer.from_pretrained(LLM_NAME, revision=LLM_REV); tk.padding_side = "left"
        if tk.pad_token is None: tk.pad_token = tk.eos_token
        mm = AutoModelForCausalLM.from_pretrained(LLM_NAME, revision=LLM_REV, torch_dtype=torch.float16, device_map={"": 0}).eval()
        shots = pick_exemplars()
        ct("qwen2.5-1.5b_fourshot", lambda xs, mm=mm, tk=tk, shots=shots: llm_gen(mm, tk, xs, shots))
        del mm; gc.collect(); torch.cuda.empty_cache()
    except Exception as ex: r["qwen_error"] = repr(ex)
    RESULTS["ctseg_comparators"] = r; save_results(); print(json.dumps(r, indent=1)[:2000])

def run_ctseg_ablate():
    """Why is the primary system conservative on CTSEG? Seed-42 stage-2 checkpoints with (P) and without (N) identity
    pairs under the same decodings: beam with/without refinement and with/without the threshold, and greedy.
    abl_P_s42_beam+refine+tau0 must reproduce ctseg|ours_P_s42."""
    ct_src = [x[2] for x in ctseg()[0]]; greedy = {"num_beams": 1, "length_penalty": 1.0}
    for arm in ("P", "N"):
        tok, m = load_model(zenodo_model(f"{arm}_stage2_s42"))
        V = decode_variants(tok, m, ct_src, (0.7,), (False, True), (None, 0.0), desc=f"ctseg_ablate/{arm}")
        cand = {"beam": V[(0.7, False, None)], "beam+tau0": V[(0.7, False, 0.0)],
                "beam+refine": V[(0.7, True, None)], "beam+refine+tau0": V[(0.7, True, 0.0)]}
        g = [norm_ws(x) for x in t5_gen(tok, m, ct_src, greedy, desc=f"ctseg_greedy/{arm}")]
        cand["greedy"] = g; cand["greedy+tau0"] = [norm_ws(x) for x in revert(ct_src, g, margins(tok, m, ct_src, g), 0.0)]
        for k, p in cand.items(): score_ctseg(f"abl_{arm}_s42_{k}", [RETOK["bea"](x) for x in p])
        del m; gc.collect(); torch.cuda.empty_cache()

GECTOR_SCRIPT = r"""
import json, sys, time, torch, numpy as np, transformers
from transformers import AutoTokenizer
from gector import GECToR, GECToRConfig, predict, load_verb_dict
from huggingface_hub import hf_hub_download, list_repo_files

def gector_config(name):
    # transformers 5 drops generation-style keys (max_length=80) from the config; gector's predict() needs them
    c = GECToRConfig.from_pretrained(name); raw = json.load(open(hf_hub_download(name, "config.json"), encoding="utf-8"))
    restored = [k for k in raw if not hasattr(c, k)]
    for k in restored: setattr(c, k, raw[k])
    assert c.max_length == raw["max_length"] and len(c.label2id) == len(raw["label2id"]), (c.max_length, len(c.label2id))
    return c, restored

def load_gector(name):
    # newer transformers refuse the nested AutoModel.from_pretrained inside GECToR.__init__ (meta-device loading context):
    # then build GECToR(config) normally and copy in the released weights, checking every key, shape and value
    c, restored = gector_config(name)
    try:
        return GECToR.from_pretrained(name, config=c), {"method": "from_pretrained", "config_keys_restored": restored}
    except RuntimeError as ex:
        if "meta" not in str(ex): raise
        why = str(ex).splitlines()[0][:200]
    model = GECToR(c); files = list_repo_files(name)
    if "model.safetensors" in files:
        from safetensors.torch import load_file; sd = load_file(hf_hub_download(name, "model.safetensors"))
    else:
        sd = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    own = model.state_dict()
    missing = [k for k in own if k not in sd and not k.endswith("position_ids")]
    unexpected = [k for k in sd if k not in own and not k.endswith("position_ids")]    # position_ids: constant buffer
    shape = [k for k in sd if k in own and tuple(sd[k].shape) != tuple(own[k].shape)]
    assert not missing and not unexpected and not shape, (missing[:5], unexpected[:5], shape[:5])
    sd = {k: v for k, v in sd.items() if k in own}; model.load_state_dict(sd, strict=False); new = model.state_dict()
    assert all(torch.equal(new[k].cpu(), sd[k].cpu()) for k in sd), "weights not copied"
    return model, {"method": "GECToR(config) + load_state_dict (all keys, shapes and values checked)", "tensors": len(sd),
                   "config_keys_restored": restored, "from_pretrained_error": why}

cfg = json.load(open(sys.argv[1]))
model, how = load_gector(cfg["model"]); model = model.to("cuda").eval(); tok = AutoTokenizer.from_pretrained(cfg["model"])
enc, dec = load_verb_dict(cfg["verb"])
kw = dict(keep_confidence=cfg["keep"], min_error_prob=cfg["minerr"], n_iteration=cfg["iter"], batch_size=32)
out = {"_load": {**how, "transformers": transformers.__version__, "torch": torch.__version__}, "_over_max_length": {}}
for name, srcs in cfg["inputs"].items():
    out[name] = predict(model, tok, srcs, enc, dec, **kw)
    # inputs longer than max_length subwords: gector leaves the words beyond the limit unchanged
    n = [len(tok(["$START"] + s.split(" "), is_split_into_words=True,
                 add_special_tokens=not model.config.is_official_model).input_ids) for s in srcs]
    out["_over_max_length"][name] = {"n": len(srcs), "max_length": int(model.config.max_length),
                                     "inputs_over_max_length": int(sum(x > model.config.max_length for x in n)),
                                     "input_subwords_median": float(np.median(n)), "input_subwords_max": int(max(n))}
if "conll" in cfg["inputs"]:                  # latency on CoNLL sentences (skipped in the CTSEG-only rerun)
    srcs = cfg["inputs"]["conll"][:cfg["lat_n"]]; predict(model, tok, srcs[:10], enc, dec, **kw)
    torch.cuda.reset_peak_memory_stats(0); lat = []
    for s in srcs:
        torch.cuda.synchronize(); t0 = time.perf_counter(); predict(model, tok, [s], enc, dec, **kw); torch.cuda.synchronize()
        lat.append(1000 * (time.perf_counter() - t0))
    t0 = time.perf_counter(); predict(model, tok, srcs, enc, dec, **kw); torch.cuda.synchronize(); thr = len(srcs) / (time.perf_counter() - t0)
    out["_latency"] = {"lat_median_ms": float(np.median(lat)), "lat_p90_ms": float(np.percentile(lat, 90)), "throughput_sent_s_b32": thr,
                       "peak_mem_MB": torch.cuda.max_memory_allocated(0) / 2**20, "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
json.dump(out, open(cfg["out"], "w"))
"""
def run_gector(ctseg_only=False):
    r = {"model": GECTOR_NAME, "keep_confidence": GECTOR_KEEP_CONF, "min_error_prob": GECTOR_MIN_ERR, "n_iteration": GECTOR_ITER}
    r["commit"] = GECTOR_COMMIT
    pip("--no-deps", f"git+https://github.com/gotutiyan/gector@{GECTOR_COMMIT}"); pip("python-Levenshtein")
    verb = fetch("https://github.com/grammarly/gector/raw/master/data/verb-form-vocab.txt", EV / "verb-form-vocab.txt")
    ins = {} if ctseg_only else {"bea_dev": BEA_SRC[:BEA_N], "conll": CONLL_SRC, "jfleg": JF_SRC[:JF_N], "bea_test": BEA_TEST_SRC}
    try: ins["ctseg"] = [x[2] for x in ctseg()[0]]
    except Exception as ex: r["ctseg_error"] = repr(ex)[:300]
    if ctseg_only and "ctseg" not in ins: RESULTS["gector_ctseg"] = r; save_results(); return
    cfgp = OUT / "_gector_cfg.json"; outp = OUT / "_gector_out.json"; scp = OUT / "_gector_run.py"; scp.write_text(GECTOR_SCRIPT)
    json.dump({"model": GECTOR_NAME, "verb": str(verb), "keep": GECTOR_KEEP_CONF, "minerr": GECTOR_MIN_ERR, "iter": GECTOR_ITER,
               "inputs": ins, "out": str(outp), "lat_n": LAT_N}, open(cfgp, "w"))
    key = "gector_ctseg" if ctseg_only else "gector"
    pr = subprocess.run([sys.executable, str(scp), str(cfgp)], capture_output=True, text=True)
    if pr.returncode or not outp.exists():
        r["error"] = (pr.stderr or pr.stdout)[-1500:]; RESULTS[key] = r; save_results(); print("GECToR failed:", r["error"]); return
    o = json.load(open(outp)); r["load"] = o["_load"]; r["length"] = o["_over_max_length"]
    if ctseg_only:
        score_ctseg("gector-roberta-base-5k", [RETOK["bea"](norm_ws(x)) for x in o["ctseg"]])
        RESULTS[key] = r; save_results(); print(json.dumps(r, indent=1)[:2000]); return
    r["latency"] = o["_latency"]
    for name, rt in (("bea_dev", "bea"), ("conll", "conll"), ("jfleg", "jfleg")):
        pr_ = [RETOK[rt](norm_ws(x)) for x in o[name]]
        s = (errant_official(ins[name], pr_, BEA_DEV_M2, "gector_dev") if name == "bea_dev" else
             official_m2(pr_, "gector_conll") if name == "conll" else jfleg_gleu(pr_, JF_N))
        r[name] = {**s, "edited_pct": edited_pct(ins[name], pr_)}
        pd.DataFrame({"src": ins[name], "pred_retok": pr_}).to_csv(OUT / f"pred_{name}_gector.csv", index=False)
    r["test"] = write_test_zip("gector-roberta-base-5k", [norm_ws(x) for x in o["bea_test"]])
    if "ctseg" in o: score_ctseg("gector-roberta-base-5k", [RETOK["bea"](norm_ws(x)) for x in o["ctseg"]])
    RESULTS["gector"] = r; save_results(); print(json.dumps(r, indent=1)[:2000])

for job in JOBS:
    if RESULTS.get(f"done|{job}"): print("done already:", job); continue
    if not budget_ok(need(job), job): continue
    print("=" * 30, job, "=" * 30, flush=True)
    try:                                   # one failing job is recorded and skipped; the others and the export still run
        if job == "s1_nplus":
            trf = build_nplus_data(); vaf = DATA_IN["clean_val.parquet"]
            if QUICK_TEST:
                pq.write_table(pq.read_table(trf).slice(0, 3000), OUT / "_quick_np_train.parquet"); trf = OUT / "_quick_np_train.parquet"
            train("nplus_s1", trf, vaf, MODEL_NAME_S1, OUT / "model_nplus", stage=1, seed=SEED)
            tok, m = load_model(OUT / "model_nplus"); score_all("nplus_stage1", tok, m, taus=(None, 0.0), refines=(True,))
            del m; gc.collect(); torch.cuda.empty_cache()
        elif job.startswith("s2_nplus_s"):
            init = OUT / "model_nplus"; assert (init / "config.json").exists(), "run s1_nplus first (same session)"
            s = int(job.split("_s")[-1]); run_stage2(f"nplus_e{s}", init, "wi_train_essay.parquet", s)
        elif job.startswith("curve"):
            frac, s = int(job[5:7]), int(job.split("_s")[-1])
            run_stage2(f"final_curve{frac}_s{s}", S1["final"], f"wi_train_essay_{frac}.parquet", s)
        elif job == "c4_audit": run_c4_audit()
        elif job.startswith("dedup_s"):
            s = int(job.split("_s")[-1]); build_dedup_split()
            run_stage2(f"dedup_e{s}", S1["final"], "wi_train_essay_dedup.parquet", s, with_test=True)
        elif job == "variants_bea": run_variants_bea()
        elif job == "variants": run_variants()
        elif job == "comparators": run_comparators()
        elif job == "ctseg": run_ctseg_ours()
        elif job == "ctseg_ablate": run_ctseg_ablate()
        elif job == "ctseg_comparators": run_ctseg_comparators()
        elif job == "gector_ctseg": run_gector(ctseg_only=True)
        elif job == "gector": run_gector()
        RESULTS[f"done|{job}"] = True
    except Exception:
        import traceback
        RESULTS[f"error|{job}"] = traceback.format_exc()[-3000:]
        print(f"!! job {job} failed -- recorded in the results file, continuing:\n", RESULTS[f"error|{job}"][-1500:], flush=True)
        gc.collect(); torch.cuda.empty_cache()
    save_results()
'''

INSTALL = C.INSTALL + '\npip("--no-deps", "git+https://github.com/gotutiyan/gec-t5")\n'
INTRO = md("""# Round 4 - Notebook F: experiments requested in the major revision (IJIES 20267827)

**Setup (Kaggle):** GPU **T4 x2**, Internet **on**. Add Input -> Your Work -> `R2_C_retrain_core`, the version that ran
`JOBS = ["final"]` (its output has `t5v3_model/`, `clean_train.parquet`, `clean_train_noedit.parquet`, `clean_val.parquet`,
`clean_test.parquet`) - **both sessions**. The released stage-2 checkpoints are downloaded from Zenodo automatically.

| Session | `JOBS` (first code cell) | ~Time |
|---|---|---|
| 1 | `s1_nplus s2_nplus_s42 s2_nplus_s1337 s2_nplus_s2024 curve25_s1337 curve25_s2024 curve50_s1337 curve50_s2024` | 7-8 h |
| 2 | `c4_audit dedup_s42 dedup_s1337 dedup_s2024 variants comparators ctseg gector` | 6-7 h |
| 3 | `gector` (its session-2 run failed to load the model under the new transformers; loader fixed) | ~1 h |
| 4 | `ctseg_ablate` (optional) | ~30-40 min |
| 5 | `ctseg ctseg_ablate ctseg_comparators gector_ctseg`: every CTSEG score again with the tokenisation fix | ~1-1.5 h |
| 6 | `variants_bea`: BEA-dev threshold grid and deployment variants with saved outputs | ~30 min |

Run `QUICK_TEST = True` once first (about 40 min; not needed for session 3). Each session writes **`r2F_results.zip`**.
Session 2 also writes blind-test files for CodaBench: `bea19_test_submission_dedup_e{42,1337,2024}.zip` and one per
comparator (`gec-t5-small-clang8`, `gec-t5-base-clang8`, `coedit-large`, `qwen2.5-1.5b_fourshot`); session 3 writes
`bea19_test_submission_gector-roberta-base-5k.zip`. Each file is submitted once; no variant is chosen on the blind-test scores.""")

cells = [INTRO, code(CFG), code(INSTALL), code(C.IMPORTS), code(C.DATA), code(C.SCORE), code(C.T5DECODE),
         code(LOCATE), code(WI), code(BC.GATE), code(BC.TRAIN), code(EVAL), code(BASELINES), code(EXTRA), code(JOBS), code(C.EXPORT)]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = f"{P}/R2_F_round4.ipynb"
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
for c in cells:
    if c["cell_type"] == "code": ast.parse("".join(c["source"]))
print("wrote", out, "-", len(cells), "cells | syntax OK")
