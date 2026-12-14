"""Traceable record of the BEA-2019 tokenisation correction (Section 6 of the paper).

    python analysis/get_data.py                     # once: W&I+LOCNESS v2.1 and the BEA-2019 blind-test sources
    python analysis/verify_correction.py            # writes results/correction_record/correction_record.json and .tsv
    python analysis/verify_correction.py --check    # recomputes everything, compares with the committed record: PASS / FAIL

The correction changes how outputs are tokenised before scoring, not the outputs' words. For each of the 11 blind-test
files (three primary seeds, three deduplicated seeds, five comparators) the script
  1. applies retok.restore_source_tokens to the file first submitted (outputs/bea_test_before_fix/) and asserts that the
     result is, byte for byte, the corrected file submitted afterwards (outputs/bea_test/);
  2. counts the lines that changed and asserts that no line changed in anything but spaces;
  3. counts the edits ERRANT proposes in each of the two files (no references needed) and sets them beside TP + FP reported by the
     CodaBench server for the corresponding submission: equal counts tie each submission ID to its file and show that the
     server extracted edits in the same way both times;
  4. copies the SHA-256 of both files, the checkpoint identifiers, the decoding settings and both CodaBench IDs and scores.
For BEA-2019 development there is one output file per system; it is scored with and without the correction by the same
scorer (analysis/verify.py: bea_counts; about five minutes per system unless verify.py has filled .cache/). results/correction_record/submissions.json is the input (checkpoints, IDs, scores).
"""
import argparse, csv, hashlib, importlib.metadata as md, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); args = ap.parse_args()
sys.path.insert(0, str(ROOT / "analysis")); from retok import restore_source_tokens, spacy_tok
code = (ROOT / "analysis" / "verify.py").read_text(encoding="utf-8")                       # the paper's scorer functions
V = {"__file__": str(ROOT / "analysis" / "verify.py"), "__name__": "verify_lib"}; argv, sys.argv = sys.argv, ["verify.py"]
exec(compile(code[:code.index("# ---------------------------------------------------------------- score every released output")], "verify.py", "exec"), V)
sys.argv = argv
REC = ROOT / "results" / "correction_record"; SUB = json.load(open(REC / "submissions.json", encoding="utf-8"))
TEST = (ROOT / "data/wi+locness/test/ABCN.test.bea19.orig").read_text(encoding="utf-8").split("\n")[:-1]; assert len(TEST) == 4477
DEV, _ = V["bea_gold"](); assert len(DEV) == 4384
assert all(restore_source_tokens(s, spacy_tok(s)) == s for s in TEST + DEV), "the rule does not invert the re-tokenisation on the sources"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: p.read_text(encoding="utf-8").split("\n")[:-1]
letters = lambda s: "".join(s.split())
ann = V["ann"](); PARSED = {}
def n_edits(src, hyp):
    if src == hyp: return 0
    if src not in PARSED: PARSED[src] = ann.parse(src)
    return sum(e.type != "noop" for e in ann.annotate(PARSED[src], ann.parse(hyp)))
out = {"rule": "analysis/retok.py restore_source_tokens", "rule_sha256_of_file": sha(ROOT / "analysis/retok.py"),
       "scorers": {"development": f"ERRANT {md.version('errant')}, spaCy {md.version('spacy')}, en_core_web_sm {md.version('en_core_web_sm')} (analysis/verify.py), the same for both scorings",
                   "blind test": SUB["blind_test_scorer"]}, "systems": {}}
for name, s in SUB["systems"].items():
    f0, f1, fd = (ROOT / "outputs" / b / f"{s['outputs']}.txt" for b in ("bea_test_before_fix", "bea_test", "bea_dev"))
    h0, h1, hd = read(f0), read(f1), read(fd); assert len(h0) == len(h1) == 4477 and len(hd) == 4384
    assert ("\n".join(restore_source_tokens(a, b) for a, b in zip(TEST, h0)) + "\n").encode("utf-8") == f1.read_bytes(), f"{name}: rule does not reproduce the corrected file"
    ch = [i for i in range(4477) if h0[i] != h1[i]]; assert all(letters(h0[i]) == letters(h1[i]) for i in ch), f"{name}: a word changed"
    base = {i: n_edits(TEST[i], h0[i]) for i in range(4477)}
    e0 = sum(base.values()); e1 = e0 + sum(n_edits(TEST[i], h1[i]) - base[i] for i in ch)
    b0, b1 = s["first_submission"], s["corrected_submission"]
    devkey = hashlib.sha1("\n".join(hd).encode()).hexdigest(); dfix = [restore_source_tokens(a, b) for a, b in zip(DEV, hd)]
    assert all(letters(a) == letters(b) for a, b in zip(hd, dfix)), f"{name}: a development word changed"
    d0 = V["prf"](V["cached"](f"bea_dev|{s['outputs']}|{devkey}", lambda: V["bea_counts"](hd, tokfix=False)))
    d1 = V["prf"](V["cached"](f"{V['BEA_KEY']}|{s['outputs']}|{devkey}", lambda: V["bea_counts"](hd)))
    out["systems"][name] = {"model": s["model"], "decoding": s["decoding"],
        "blind_test": {"first": {"file": f"outputs/bea_test_before_fix/{s['outputs']}.txt", "sha256": sha(f0), **b0, "server_edits_TP+FP": b0["TP"] + b0["FP"], "errant_edits_in_file": e0},
                       "corrected": {"file": f"outputs/bea_test/{s['outputs']}.txt", "sha256": sha(f1), **b1, "server_edits_TP+FP": b1["TP"] + b1["FP"], "errant_edits_in_file": e1},
                       "corrected_file_regenerated_from_first": True, "lines_changed": len(ch), "lines_changed_in_anything_but_spaces": 0},
        "development": {"file": f"outputs/bea_dev/{s['outputs']}.txt", "sha256": sha(fd), "lines_changed_by_rule": sum(a != b for a, b in zip(hd, dfix)), "before": d0, "after": d1}}
    print(f"{name:24s} test F0.5 {b0['F05']:.2f} -> {b1['F05']:.2f} (IDs {b0['codabench_id']} -> {b1['codabench_id']}), lines {len(ch)}, edits file/server "
          f"{e0}/{b0['TP'] + b0['FP']} -> {e1}/{b1['TP'] + b1['FP']}; dev {d0['F05']:.4f} -> {d1['F05']:.4f}", flush=True)
if args.check:
    ref = json.load(open(REC / "correction_record.json", encoding="utf-8"))
    bad = [k for k in out["systems"] if out["systems"][k] != ref["systems"].get(k)] + ([] if out["systems"].keys() == ref["systems"].keys() and out["rule_sha256_of_file"] == ref["rule_sha256_of_file"] else ["record"])
    print("PASS" if not bad else f"FAIL: {bad}")
else:
    json.dump(out, open(REC / "correction_record.json", "w", encoding="utf-8", newline="\n"), indent=1)
    with open(REC / "correction_record.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["system", "model", "decoding", "first_file_sha256", "first_codabench_id", "first_F05", "first_TP", "first_FP", "first_FN", "first_errant_edits", "corrected_file_sha256", "corrected_codabench_id",
                    "corrected_F05", "corrected_TP", "corrected_FP", "corrected_FN", "corrected_errant_edits", "test_lines_changed", "dev_file_sha256", "dev_F05_before", "dev_F05_after", "dev_lines_changed"])
        for k, r in out["systems"].items():
            a, b, d = r["blind_test"]["first"], r["blind_test"]["corrected"], r["development"]
            w.writerow([k, r["model"]["id"], r["decoding"], a["sha256"], a["codabench_id"], a["F05"], a["TP"], a["FP"], a["FN"], a["errant_edits_in_file"], b["sha256"], b["codabench_id"],
                        b["F05"], b["TP"], b["FP"], b["FN"], b["errant_edits_in_file"], r["blind_test"]["lines_changed"], d["sha256"], d["before"]["F05"], d["after"]["F05"], d["lines_changed_by_rule"]])
    print("wrote", REC / "correction_record.json")
