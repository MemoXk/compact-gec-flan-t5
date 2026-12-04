"""Fill the shared score cache with tokfix BEA-dev counts for every released system (round-4 re-scoring).
usage: python fill_bea_cache.py --part i --nparts n      (no python -I: numpy/spaCy live in user site-packages)"""
import argparse, hashlib, json, sys
from pathlib import Path
PKG = Path(r"<PROJECT>/release/compact-gec-flan-t5")
ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1); a = ap.parse_args()
src = (PKG / "analysis/verify.py").read_text(encoding="utf-8")
head = src[:src.index("# ---------------------------------------------------------------- score every released output")]
V = {"__file__": str(PKG / "analysis/verify.py"), "__name__": "verify_lib"}; argv, sys.argv = sys.argv, ["verify.py"]
exec(compile(head, "verify.py", "exec"), V); sys.argv = argv
man = json.load(open(PKG / "outputs/manifest.json"))
jobs = sorted(s for s, bs in man.items() if "bea_dev" in bs)
for i, s in enumerate(jobs):
    if i % a.nparts != a.part: continue
    h = V["read_hyps"](s, "bea_dev"); key = f"{V['BEA_KEY']}|{s}|{hashlib.sha1(chr(10).join(h).encode()).hexdigest()}"
    c = V["cached"](key, lambda: V["bea_counts"](h)); print("done", s, V["prf"](c)["F05"], flush=True)
