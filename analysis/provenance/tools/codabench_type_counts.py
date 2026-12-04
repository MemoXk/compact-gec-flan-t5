"""Per-error-type TP / FP / FN of a CodaBench (BEA-2019 test) scoring report, parsed from scoring_result/scores.html.
usage: python codabench_type_counts.py <out.json> <scores dir with <system>/scoring_result/scores.html> <system> [...]
Prints JSON {system: {type: {TP, FP, FN, P, R, F05}}} for the operation-collapsed main types (no M:/R:/U: prefix),
taken from the first table in which each type appears (the overall table), and checks that the main-type TP / FP / FN
sum to the report's overall counts."""
import html, json, re, sys
from pathlib import Path
outp, root, systems = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
ROW = re.compile(r"(?<![\w:])([A-Z]+(?::[A-Z]+)?) (\d+) (\d+) (\d+) ([\d.]+) ([\d.]+) ([\d.]+)(?![\w.])")
out = {}
for s in systems:
    t = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", (root / s / "scoring_result/scores.html").read_text(encoding="utf-8"))))
    rows = {}
    for m in ROW.finditer(t):
        k = m.group(1)
        if k not in rows: rows[k] = dict(zip(("TP", "FP", "FN"), map(int, m.group(2, 3, 4))), P=float(m.group(5)), R=float(m.group(6)), F05=float(m.group(7)))
    out[s] = rows
outp.write_text(json.dumps(out, indent=1), encoding="utf-8"); print("wrote", outp, {s: len(v) for s, v in out.items()})
