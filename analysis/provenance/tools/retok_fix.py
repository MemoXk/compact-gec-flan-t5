"""Measure / undo a re-tokenisation artefact in the BEA scoring pipeline.

The pipeline re-tokenises every system output with spaCy (retok.spacy_tok). spaCy does not reproduce the benchmark's
tokenisation for some source tokens it never saw split that way, e.g. the source token "'m" in "I 'm" becomes "' m",
and the source token "I've" becomes "I 've". A system that leaves such a token untouched therefore receives a spurious
edit. restore_source_tokens(src, hyp) aligns the re-tokenised hypothesis with spacy_tok(src) and, wherever all the
pieces of one source token appear unchanged in the aligned position, puts the original source token back.

usage: python retok_fix.py <out.json> <system>=<csv path>:<column> ...   (BEA-2019 dev; CSV in verifier order)"""
import sys, csv, json, difflib, os, hashlib
from pathlib import Path
P = Path(r"<PROJECT>")
sys.path.insert(0, str(P / "round2_rescoring/vendor")); from retok import spacy_tok

def pieces(src):
    """source tokens with the spaCy pieces each one becomes"""
    return [(t, spacy_tok(t).split()) for t in src.split()]

def restore_source_tokens(src, hyp):
    st = pieces(src); flat, owner = [], []
    for i, (t, ps) in enumerate(st):
        for p in ps: flat.append(p); owner.append(i)
    h = hyp.split(); out = []; j = 0
    sm = difflib.SequenceMatcher(a=flat, b=h, autojunk=False)
    keep = {}                                        # hyp position -> source token index, for fully matched multi-piece tokens
    for a0, b0, n in sm.get_matching_blocks():
        for k in range(n): keep[b0 + k] = (a0 + k, owner[a0 + k])
    while j < len(h):
        if j in keep:
            a, i = keep[j]; t, ps = st[i]
            first = a == 0 or owner[a - 1] != i
            if first and len(ps) > 1 and all(keep.get(j + q, (None, None))[1] == i for q in range(len(ps))) and t != " ".join(ps):
                out.append(t); j += len(ps); continue
        out.append(h[j]); j += 1
    return " ".join(out)

if __name__ == "__main__":
    import importlib.util
    csv.field_size_limit(10 ** 9)
    PKG = P / "release/compact-gec-flan-t5"; src_ = (PKG / "analysis/verify.py").read_text(encoding="utf-8")
    head = src_[:src_.index("# ---------------------------------------------------------------- score every released output")]
    V = {"__file__": str(PKG / "analysis/verify.py"), "__name__": "verify_lib"}; argv, sys.argv = sys.argv, ["verify.py"]
    exec(compile(head, "verify.py", "exec"), V); sys.argv = argv
    SRC, _ = V["bea_gold"]()
    assert all(restore_source_tokens(s, spacy_tok(s)) == s for s in SRC), "restore() does not invert spacy_tok on the sources"
    res = {}
    for spec in sys.argv[2:]:
        name, rest = spec.split("=", 1); path, colname = rest.rsplit(":", 1)
        if path.endswith(".csv"): h = [r[colname] for r in csv.DictReader(open(path, encoding="utf-8"))]
        else: h = (PKG / "outputs/bea_dev" / f"{path}.txt").read_text(encoding="utf-8").split("\n")[:-1]
        fixed = [restore_source_tokens(s, x) for s, x in zip(SRC, h)]
        before = V["prf"](V["cached"](f"bea_dev|retokfix-before|{hashlib.sha1(chr(10).join(h).encode()).hexdigest()}", lambda: V["bea_counts"](h)))
        after = V["prf"](V["cached"](f"bea_dev|retokfix-after|{hashlib.sha1(chr(10).join(fixed).encode()).hexdigest()}", lambda: V["bea_counts"](fixed)))
        res[name] = {"lines_changed_by_fix": sum(a != b for a, b in zip(h, fixed)), "before": before, "after": after,
                     "F05_change": round(after["F05"] - before["F05"], 4)}
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
