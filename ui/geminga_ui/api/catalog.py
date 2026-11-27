"""The catalog: every dataset you have met, what the profiler thinks it is, what you say it is."""
from __future__ import annotations

import dataclasses
import os

from ..web import HTTPError
from ._util import body


def register(r):
    r.get("/api/catalog")(entries)
    r.get("/api/catalog/facets")(facets)
    r.post("/api/catalog")(record)
    r.post("/api/catalog/scan")(scan)
    r.get("/api/catalog/sheet")(sheet)
    r.post("/api/catalog/sheet")(import_sheet)
    r.post("/api/catalog/compact")(compact)
    # (the fixed paths above come before the {key} ones: the first match wins)
    r.get("/api/catalog/{key}")(get)
    r.post("/api/catalog/{key}/annotate")(annotate)
    r.post("/api/catalog/{key}/refresh")(refresh)
    r.post("/api/catalog/{key}/link")(link)
    r.post("/api/catalog/{key}/forget")(forget)


def _entry(e) -> dict:
    d = dataclasses.asdict(e)
    d["exists"] = ("://" in e.target) or os.path.exists(e.target) if e.target else False
    return d


def entries(req):
    """Every catalog entry, or those matching a needle; unsettled ones flagged."""
    c = req.session.catalog
    q = req.arg("q") or ""
    rows = c.find(q) if q else list(c.entries().values())
    proj = req.arg("project")
    if proj:
        rows = [e for e in rows if proj in e.projects]
    if req.bool("unsettled"):
        keys = {e.key for e in c.unsettled()}
        rows = [e for e in rows if e.key in keys]
    rows = sorted(rows, key=lambda e: -(e.last_seen or 0))
    from geminga.catalog import FACETS
    open_by = {d.target: d.id for d in req.session.datasets.values()}
    out = []
    for e in rows[:2000]:
        d = _entry(e)
        d["open_as"] = open_by.get(e.target)
        out.append(d)
    return {"path": c.path, "n": len(rows), "facets": list(FACETS), "entries": out,
            "projects": sorted(c.projects())}


def facets(req):
    """One row per dataset with every controlled facet — the table a methods section needs."""
    from geminga.catalog import FACETS
    c = req.session.catalog
    return {"facets": list(FACETS), "rows": c.facet_table(), "problems": c.validate()}


def get(req):
    """One catalog entry."""
    e = req.session.catalog.get(req.params["key"])
    if e is None:
        raise HTTPError(404, f"no catalog entry {req.params['key']}")
    return _entry(e)


def record(req):
    """Profile a file (or URL) and record what it is under a key, in the background."""
    import geminga as g
    s = req.session
    b = body(req)
    target = str(b.get("target") or "").strip()
    if not target:
        raise HTTPError(400, "missing target")
    path = target if "://" in target else s.roots.resolve(target)
    key = str(b.get("key") or os.path.basename(path.rstrip("/")) or path)

    def run(job):
        job.step(None, f"profiling {key}")
        p = g.profile(path, scan_content=True, fetch_page=bool(b.get("page", False)))
        e = s.catalog.record(key, path, url=str(b.get("url") or ""), profile=p,
                             note=str(b.get("note") or ""), tags=list(b.get("tags") or []))
        return {"entry": _entry(e), "profile": p.to_dict()}

    job = s.jobs.submit("catalog", f"Catalog {key}", run, meta={"key": key})
    return {"job": job.summary()}


def annotate(req):
    """Your own judgement: note, tags, assay, and the controlled facets (tissue, organism…)."""
    c = req.session.catalog
    key = req.params["key"]
    if c.get(key) is None:
        raise HTTPError(404, f"no catalog entry {key}")
    b = body(req)
    fields = {k: b[k] for k in ("note", "tags", "assay", "molecule", "url", "protocol_summary",
                                "sources") if k in b}
    c.annotate(key, facets=b.get("facets") or None, **fields)
    return _entry(c.get(key))


def scan(req):
    """Catalog every dataset under a folder, in the background: each gets an entry with what its
    headers say. `project` puts them in a project; `profile` also guesses each assay (slower);
    `refresh` reads headers again even where the file has not changed."""
    s = req.session
    b = body(req)
    root = str(b.get("root") or "").strip()
    if not root:
        raise HTTPError(400, "missing root: the folder to scan")
    root = s.roots.resolve(root)
    project = str(b.get("project") or "").strip() or None
    fac = b.get("facets") if isinstance(b.get("facets"), dict) else None

    def run(job):
        state = {"n": 0}

        def progress(i, path):
            state["n"] = i + 1
            if i % 5 == 0:
                job.step(None, f"{i + 1}: {os.path.basename(path)}")

        rep = s.catalog.scan(root, project=project, profile=bool(b.get("profile")),
                             refresh=bool(b.get("refresh")), recursive=b.get("recursive", True),
                             limit=int(b.get("limit") or 20000), on_progress=progress,
                             facets=fac, tags=list(b.get("tags") or []) or None)
        return rep.to_dict()

    job = s.jobs.submit("catalog", f"Catalog {os.path.basename(root.rstrip('/')) or root}", run,
                        meta={"root": root})
    return {"job": job.summary()}


def sheet(req):
    """The catalog as a CSV to fill in: one row per dataset, a column per facet. `project`
    limits it to one project; `format=tsv` for tabs."""
    import tempfile
    from ..web import Response
    c = req.session.catalog
    tsv = (req.arg("format") or "") == "tsv"
    with tempfile.TemporaryDirectory() as d:
        p = c.export_sheet(os.path.join(d, "catalog.tsv" if tsv else "catalog.csv"),
                           project=req.arg("project") or None)
        with open(p, "rb") as fh:
            data = fh.read()
    name = "geminga-catalog." + ("tsv" if tsv else "csv")
    return Response(data, "text/tab-separated-values" if tsv else "text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


def import_sheet(req):
    """Read a filled-in sheet back: `path` (a CSV or TSV under your folders) or `text` (its
    contents). Rows whose target is cataloged are annotated; new ones are added."""
    import tempfile
    s = req.session
    b = body(req)
    project = str(b.get("project") or "").strip() or None
    if b.get("text"):
        text = str(b["text"])
        if len(text) > (8 << 20):
            raise HTTPError(400, "the sheet is larger than 8 MB")
        base = s.roots.resolve(str(b["base"])) if b.get("base") else os.path.expanduser("~")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sheet.tsv" if text.split("\n", 1)[0].count("\t") else "sheet.csv")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(text)
            rep = s.catalog.import_sheet(p, project=project, base=base)
    elif b.get("path"):
        rep = s.catalog.import_sheet(s.roots.resolve(str(b["path"])), project=project)
    else:
        raise HTTPError(400, "give the sheet as path or as text")
    return rep.to_dict()


def _need(req):
    c = req.session.catalog
    key = req.params["key"]
    if c.get(key) is None:
        raise HTTPError(404, f"no catalog entry {key}")
    return c, key


def refresh(req):
    """Read one dataset's headers again (and, with `profile`, guess its assay again)."""
    import geminga as g
    c, key = _need(req)
    e = c.get(key)
    b = body(req)
    kw = {}
    if b.get("profile") and "://" not in e.target and os.path.exists(e.target):
        kw["profile"] = g.profile(e.target, scan_content=True)
    c.record(key, e.target, extract=True, **kw)
    return _entry(c.get(key))


def link(req):
    """Put a dataset into a project, or with `remove` take it out."""
    c, key = _need(req)
    b = body(req)
    name = str(b.get("project") or "").strip()
    if not name:
        raise HTTPError(400, "missing project")
    if b.get("remove"):
        c.unlink(key, name)
    else:
        c.link(key, name)
    return _entry(c.get(key))


def forget(req):
    """Drop an entry from the catalog. The file is not touched, and the log keeps the history."""
    c, key = _need(req)
    c.forget(key)
    return {"forgotten": key}


def compact(req):
    """Rewrite the catalog's log as its current state. It reads the same afterwards (checked
    before the old file is replaced, which is kept as `.bak`); only the history goes."""
    try:
        return req.session.catalog.compact()
    except RuntimeError as e:
        raise HTTPError(409, str(e))
