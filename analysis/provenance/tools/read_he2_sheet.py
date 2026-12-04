"""Read a returned round-2 human-evaluation workbook with the standard library only (run with python -I), compare it with
the blank workbook sent to the rater, and validate the answers.

    python -I read_he2_sheet.py <returned.xlsx> <blank.xlsx> <out.json>

Checks: same sheets, same items, identical sentence texts (rich text flattened) in the same order; column D in
{1, 2, same}, column E in {yes, no}. Writes the answers (item, better, meaning, has_comment) and the check results to
<out.json>; comments themselves are not copied (they may quote W&I+LOCNESS text). Prints a short summary only."""
import json, re, sys, zipfile
import xml.etree.ElementTree as ET
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}

def load(path):
    z = zipfile.ZipFile(path)
    names = set(z.namelist())
    ss = []
    if "xl/sharedStrings.xml" in names:
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    sheets = {}
    for s in wb.find("m:sheets", NS):
        target = rels[s.get("{%s}id" % NS["r"])].lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        cells = {}
        for c in ET.fromstring(z.read(target)).iter("{%s}c" % NS["m"]):
            ref, t = c.get("r"), c.get("t")
            v = c.find("m:v", NS); is_ = c.find("m:is", NS)
            if t == "s" and v is not None: val = ss[int(v.text)]
            elif t == "inlineStr" and is_ is not None: val = "".join(x.text or "" for x in is_.iter("{%s}t" % NS["m"]))
            elif v is not None: val = v.text
            else: continue
            cells[ref] = val
        sheets[s.get("name")] = cells
    return sheets

def rows(cells):
    out = {}
    for ref, v in cells.items():
        m = re.fullmatch(r"([A-Z]+)(\d+)", ref); out.setdefault(int(m.group(2)), {})[m.group(1)] = v
    return out

ret, blank = load(sys.argv[1]), load(sys.argv[2])
res = {"sheets_returned": list(ret), "sheets_blank": list(blank), "problems": []}
P = res["problems"]
if list(ret) != list(blank): P.append("sheet names differ")
name = next((v for v in ret.get("Instructions", {}).values() if "Name:" in str(v)), None)
res["name_field"] = name
ra, rb = rows(ret["Annotate"]), rows(blank["Annotate"])
items_b = sorted(k for k in rb if k > 1); items_r = sorted(k for k in ra if k > 1 and ra[k].get("A"))
if [rb[k]["A"] for k in items_b] != [ra.get(k, {}).get("A") for k in items_b]: P.append("item numbers / order differ")
norm = lambda s: " ".join(str(s or "").split())
diff = [rb[k]["A"] for k in items_b if norm(ra.get(k, {}).get("B")) != norm(rb[k].get("B")) or norm(ra.get(k, {}).get("C")) != norm(rb[k].get("C"))]
if diff: P.append(f"sentence text changed in items {diff[:10]} ({len(diff)} items)")
if [norm(ra[1].get(c)) for c in "ABCDEF"] != [norm(rb[1].get(c)) for c in "ABCDEF"]: P.append("header row changed")
ans, bad = [], []
for k in items_b:
    r = ra.get(k, {}); d = norm(r.get("D")).lower(); e = norm(r.get("E")).lower()
    d = {"1.0": "1", "2.0": "2"}.get(d, d)
    if d not in ("1", "2", "same") or e not in ("yes", "no"): bad.append((rb[k]["A"], d, e))
    ans.append({"item": int(float(rb[k]["A"])), "better": d, "meaning": e, "has_comment": bool(norm(r.get("F")))})
if bad: P.append(f"{len(bad)} invalid or missing answers, first: {bad[:5]}")
res["items"] = len(items_b); res["answers"] = ans
res["counts"] = {"better": {x: sum(a["better"] == x for a in ans) for x in ("1", "2", "same")},
                 "meaning": {x: sum(a["meaning"] == x for a in ans) for x in ("yes", "no")},
                 "comments": sum(a["has_comment"] for a in ans)}
json.dump(res, open(sys.argv[3], "w", encoding="utf-8"), indent=1)
print(json.dumps({k: res[k] for k in ("sheets_returned", "name_field", "items", "counts", "problems")}, ensure_ascii=False))
