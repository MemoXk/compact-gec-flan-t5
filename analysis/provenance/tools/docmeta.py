"""One set of document properties for the submission files (paper, clean copy, response letter), so that they match and
no property of an earlier version (title, abstract, editor) or of a library default ("python-docx", 2013) is left.
The e-mail address is deliberately not stored in the properties."""
import datetime as dt
AUTHORS, EDITOR, PAPER_ID = "Mohammed A. ElTaweel; Nermin Negied", "Mohammed A. ElTaweel", "20267827"
APP = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Properties xmlns="http://schemas.openxmlformats.org/'
       'officeDocument/2006/extended-properties"><Application>Microsoft Office Word</Application><DocSecurity>0</DocSecurity>'
       '<AppVersion>16.0000</AppVersion></Properties>').encode("utf-8")      # no stale page/word counts: Word fills them in

def stamp(doc, title, keywords, created=None):
    c = doc.core_properties
    c.title, c.author, c.last_modified_by, c.keywords = title, AUTHORS, EDITOR, keywords
    c.subject = f"International Journal of Intelligent Engineering and Systems, Paper ID {PAPER_ID}"
    c.comments = c.category = c.content_status = c.identifier = c.version = ""; c.language = "en-US"
    if created is not None: c.created = created
    c.modified = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)
    pkg = doc.part.package
    for rid, rel in list(pkg.rels.items()):                    # custom properties (old abstract) and template thumbnail
        if rel.reltype.endswith(("/custom-properties", "/thumbnail")): pkg.rels.pop(rid)
        elif rel.reltype.endswith("/extended-properties"): rel.target_part._blob = APP
