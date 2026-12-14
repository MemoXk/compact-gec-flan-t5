"""Round 5 (record of the BEA-2019 correction): collect, for the 11 blind-test files, the checkpoint identifiers, decoding settings, both CodaBench
submissions and the SHA-256 of both submitted zips -> round2_results/correction_record/submissions.json (input of the released
analysis/verify_correction.py). Also records the git blob identities that show the first-submitted files, the development outputs and
the split files are unchanged since release v1.1.0 (2026-11-07, before the correction of 2026-11-26)."""
import hashlib, json, subprocess, zipfile
from pathlib import Path
P = Path(r"<PROJECT>"); R = P / "round2_results"; PKG = P / "release/compact-gec-flan-t5"
J = lambda p: json.load(open(p, encoding="utf-8")); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
TK = R / "F/codabench_tokfix"; after = J(TK / "bea19_test_codabench_tokfix.json")["systems"]; man = J(TK / "manifest.json")
E = J(R / "E/bea19_test_codabench_E.json")["submissions"]; F = J(R / "F/codabench/bea19_test_codabench_F.json")["systems"]
G = J(R / "F/codabench/bea19_test_scores_gector-roberta-base-5k.json")
git = lambda *a: subprocess.run(["git", "-C", str(PKG), *a], capture_output=True, text=True, check=True).stdout.strip()
runs = json.loads(git("show", "v1.2.0:results/run_manifest.json")); old = json.loads(git("show", "v1.1.0:results/run_manifest.json"))
PRIM = "beam 5, length penalty 0.7, no-repeat 3-gram, refinement, tau 0"
GECTOR_FIRST = {"submission_id": 1069044, **G["gector-roberta-base-5k"]["ALL"]}      # scores: scoring_result zip; ID: CodaBench submission list (handoff 4f)
def sc(d): return {k: d[k] for k in ("TP", "FP", "FN", "P", "R", "F05")}
f05 = lambda tp, fp, fn: 100 * 1.25 * tp / (1.25 * tp + 0.25 * fn + fp)
HF = {"gec-t5-small-clang8": ("gotutiyan/gec-t5-small-clang8", "1eeccc732e04611c49883ecfd52e92d9fc32f889", "only revision since 2024-01-27; the run did not log it"),
      "gec-t5-base-clang8": ("gotutiyan/gec-t5-base-clang8", "54dcb1a5afab01991218d0e26f6b227ee4870187", "only revision since 2024-01-28; the run did not log it"),
      "coedit-large": ("grammarly/coedit-large", "5637bcdf9d8d4419f97c8cfea36f7d35c79232b6", "logged by the run"),
      "qwen2.5-1.5b_fourshot": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "logged by the run"),
      "gector-roberta-base-5k": ("gotutiyan/gector-roberta-base-5k", "adaac6fb919431fb5a038b1e449055ae638613a4", "repository unchanged since 2026-03-07; the run logged the code commit a4a342ed7c4733a34263443b605b7edffbef7099")}
DEC = {"gec-t5-small-clang8": "gec_t5.generate defaults: beam 5, max_length 128, length penalty 1.0", "gec-t5-base-clang8": "gec_t5.generate defaults: beam 5, max_length 128, length penalty 1.0",
       "coedit-large": "greedy, max_length 256 (model card)", "qwen2.5-1.5b_fourshot": "four in-context examples, greedy (configs/qwen_baseline.json)",
       "gector-roberta-base-5k": "keep_confidence 0.3, min_error_prob 0.6, 5 iterations"}
out = {"blind_test_scorer": "CodaBench competition 10960 (official BEA-2019 blind test, ERRANT span-level correction); both submissions of a system went to the same competition and phase. "
                            "The platform does not report a scorer version.",
       "dates": {"first submission of the primary system": "2026-11-05", "first submission of the other systems": "2026-11-26", "corrected submissions": "2026-11-26, 06:14 to 06:16"}, "systems": {}}
for k in [f"final_e{s}" for s in (42, 1337, 2024)] + [f"dedup_e{s}" for s in (42, 1337, 2024)] + ["gec-t5-small-clang8", "gec-t5-base-clang8", "coedit-large", "qwen2.5-1.5b_fourshot", "gector-roberta-base-5k"]:
    z0, z1 = P / man[k]["from"].replace("\\", "/"), P / man[k]["file"]; seed = k.split("_e")[-1]
    if k.startswith("final"):
        b = E[k]; bid = b["codabench_id"]; run = f"P/stage2/s{seed}"; ck = runs["runs"][run]["checkpoint_archive"]
        assert ck["sha256"] == old["runs"][run]["checkpoint_archive"]["sha256"]                                          # same checkpoint in the manifests of both releases
        outp, dec, model = f"E/{k}", PRIM, {"id": run, "checkpoint_file": ck["file"], "checkpoint_sha256": ck["sha256"], "record": "10.5281/zenodo.24040753 (published 2026-11-07)"}
        assert runs["systems"][outp]["decoding"] == old["systems"][outp]["decoding"] == PRIM
    elif k.startswith("dedup"):
        b = F[k]; bid = b["submission_id"]; outp, dec = f"F/{k}", PRIM; assert runs["systems"][outp]["decoding"] == PRIM
        model = {"id": f"D/stage2/s{seed}", "checkpoint_file": None, "note": "not archived; retrain with notebooks/R2_F_round4.ipynb"}
    else:
        b = F[k] if k in F else GECTOR_FIRST; bid = b["submission_id"]
        outp, dec = f"baselines/{k}", DEC[k]; model = {"id": HF[k][0], "revision": HF[k][1], "revision_note": HF[k][2]}
    a = after[k]
    for d in (a, b): assert abs(f05(d["TP"], d["FP"], d["FN"]) - d["F05"]) < 0.006, (k, d["F05"])
    assert abs(a["before_fix_F05"] - b["F05"]) < 0.006, k
    for z, o in ((z0, "bea_test_before_fix"), (z1, "bea_test")):
        assert zipfile.ZipFile(z).read("bea19_test_hyp.txt") == (PKG / f"outputs/{o}/{outp}.txt").read_bytes(), (k, o)       # submitted file == released file
    out["systems"][k] = {"outputs": outp, "model": model, "decoding": dec,
        "first_submission": {"codabench_id": bid, "submitted_zip": z0.name, "submitted_zip_sha256": sha(z0), **sc(b)},
        "corrected_submission": {"codabench_id": a["submission_id"], "submitted_zip": z1.name, "submitted_zip_sha256": sha(z1), **sc(a)}}
blob = lambda tag, f: git("rev-parse", f"{tag}:{f}")
out["unchanged_since_release_v1.1.0"] = {"note": "git blob identifiers; release v1.1.0 (commit " + git("rev-parse", "--short", "v1.1.0^{commit}") + ", " + git("log", "-1", "--format=%cs", "v1.1.0") + ", archived as 10.5281/zenodo.24040444) predates the correction", "files": {}}
chk = [(f"outputs/bea_test/E/final_e{s}.txt", f"outputs/bea_test_before_fix/E/final_e{s}.txt") for s in (42, 1337, 2024)] + \
      [(f"outputs/bea_dev/E/final_e{s}.txt",) * 2 for s in (42, 1337, 2024)] + \
      [(f"outputs/bea_dev/baselines/{b}.txt",) * 2 for b in ("gec-t5-small-clang8", "gec-t5-base-clang8", "coedit-large", "qwen2.5-1.5b_fourshot")] + \
      [(f"splits/{f}",) * 2 for f in ("wi_sentence_essay.tsv", "wi_holdout_essay_index.txt")]
for f_old, f_new in chk:
    h = blob("v1.1.0", f_old); assert h == blob("v1.2.0", f_new), (f_old, f_new)
    out["unchanged_since_release_v1.1.0"]["files"][f_new] = {"file_in_v1.1.0": f_old, "git_blob": h}
(R / "correction_record").mkdir(exist_ok=True); json.dump(out, open(R / "correction_record/submissions.json", "w", encoding="utf-8", newline="\n"), indent=1)
print(json.dumps(out, indent=1)[:2600]); print(len(out["systems"]), "systems;", len(chk), "files unchanged since v1.1.0")
