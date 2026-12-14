"""Verify the two Zenodo archives cited in the paper without downloading them in full.

Code archive: the zip's central directory (names, sizes, CRC-32) is read with HTTP range requests and compared with the
files of the git tag (CRC-32 computed from the tag's blobs). Checkpoint archive: file list, sizes and MD5 from the
public API, and its SHA256SUMS.txt against the checksums in results/run_manifest.json.
usage: python check_zenodo.py <repo dir> <tag> <code record id> <checkpoint record id> <out.json>"""
import datetime, io, json, struct, subprocess, sys, urllib.request, zipfile, zlib
repo, tag, code_id, ckpt_id, outp = sys.argv[1:6]
UA = {"User-Agent": "python-urllib"}
def get(url, rng=None):
    h = dict(UA, **({"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}))
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r: return r.status, r.read(), r.geturl()
class Remote(io.RawIOBase):                       # seekable view of a remote file; reads only what zipfile asks for
    def __init__(s, url, size): s.url, s.size, s.pos, s.read_bytes = url, size, 0, 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0): s.pos = o if w == 0 else (s.pos + o if w == 1 else s.size + o); return s.pos
    def read(s, n=-1):
        n = s.size - s.pos if n is None or n < 0 else min(n, s.size - s.pos)
        if n <= 0: return b""
        st, b, _ = get(s.url, (s.pos, s.pos + n - 1)); assert st == 206, f"no range support (HTTP {st})"
        s.pos += len(b); s.read_bytes += len(b); return b
rec = lambda i: json.loads(get(f"https://zenodo.org/api/records/{i}")[1])
out = {"checked": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
for doi in ("10.5281/zenodo.23326147", "10.5281/zenodo.23328228"):
    st, _, u = get("https://doi.org/" + doi); out[doi] = {"http": st, "resolves_to": u}
c = rec(code_id); f = c["files"][0]; url = f"https://zenodo.org/api/records/{code_id}/files/{f['key']}/content"
R = Remote(url, f["size"]); z = zipfile.ZipFile(R)
arch = {i.filename.split("/", 1)[1]: (i.file_size, i.CRC) for i in z.infolist() if not i.is_dir()}
ls = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "-z", tag], capture_output=True, check=True).stdout.split(b"\0")
git = {}
p = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
for l in ls:
    if not l: continue
    meta, name = l.split(b"\t", 1); h = meta.split()[2]
    p.stdin.write(h + b"\n"); p.stdin.flush(); n = int(p.stdout.readline().split()[2]); b = p.stdout.read(n); p.stdout.read(1)
    git[name.decode("utf-8")] = (n, zlib.crc32(b))
p.stdin.close()
diff = sorted(k for k in set(arch) | set(git) if arch.get(k) != git.get(k))
out["code_archive"] = {"record": c["doi"], "concept": c["conceptdoi"], "version": c["metadata"]["version"], "access": c["metadata"]["access_right"],
    "file": f["key"], "bytes": f["size"], "md5": f["checksum"], "files_in_archive": len(arch), "files_in_git_tag": len(git),
    "identical_size_and_crc32": sum(arch.get(k) == v for k, v in git.items()), "different_or_missing": diff, "bytes_read": R.read_bytes}
k = rec(ckpt_id); fs = {x["key"]: (x["size"], x["checksum"]) for x in k["files"]}
sums = dict(reversed(l.split(None, 1)) for l in get(f"https://zenodo.org/api/records/{ckpt_id}/files/SHA256SUMS.txt/content")[1].decode().splitlines() if l.strip())
sums = {a.strip().lstrip("*"): b for a, b in sums.items()}
man = json.load(open(repo + "/results/run_manifest.json", encoding="utf-8"))["runs"]
want = {r["checkpoint_archive"]["file"]: r["checkpoint_archive"]["sha256"] for r in man.values() if r.get("checkpoint_archive")}
out["checkpoint_archive"] = {"record": k["doi"], "concept": k["conceptdoi"], "version": k["metadata"]["version"], "access": k["metadata"]["access_right"],
    "files": {a: {"bytes": s, "md5": m.split(":")[1], "sha256_listed": sums.get(a)} for a, (s, m) in sorted(fs.items())},
    "manifest_checkpoints": len(want), "present_with_same_sha256": sum(a in fs and sums.get(a) == h for a, h in want.items())}
json.dump(out, open(outp, "w"), indent=1); print(json.dumps(out, indent=1))
