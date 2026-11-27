"""Regions you pinned and everything else you flagged: the library, its workflow, its leads."""
from __future__ import annotations

import dataclasses
import os
import time

from ..web import HTTPError, Response, dumps
from ._util import body, dataset

STATUSES = ("open", "described", "searched", "in-review", "confirmed", "refuted", "resolved")


def register(r):
    r.get("/api/library")(query)
    r.get("/api/library/export")(export)
    r.get("/api/library/{sid}")(get)
    r.patch("/api/library/{sid}")(patch)
    r.delete("/api/library/{sid}")(delete)
    r.post("/api/library/{sid}/status")(status)
    r.post("/api/library/{sid}/describe")(describe)
    r.post("/api/library/{sid}/similar")(similar)
    r.post("/api/library/{sid}/leads")(leads)
    r.post("/api/library/{sid}/link")(link)
    r.post("/api/library/flag")(flag)
    r.get("/api/datasets/{id}/selections")(for_dataset)
    r.post("/api/datasets/{id}/selections")(select)


def _book(req):
    s = req.session
    which = (req.arg("book") or "library").lower()
    if which == "selections":
        return s.book, "selections"
    return s.library, "library"


def record(sel, source: str = "library") -> dict:
    d = dataclasses.asdict(sel)
    try:
        d["bounds"] = list(sel.bounds)
    except Exception:
        d["bounds"] = None
    d["source"] = source
    return d


def _get(req, sid: str):
    lib = req.session.library
    sel = lib.get(sid)
    if sel is not None:
        return sel, lib, "library"
    sel = req.session.book.get(sid)
    if sel is not None:
        return sel, req.session.book, "selections"
    raise HTTPError(404, f"no record {sid}")


def query(req):
    """Filter the library (or the explorer's selection book with book=selections)."""
    book, name = _book(req)
    kw = {}
    for k in ("kind", "intent", "status", "tag", "gene", "text"):
        v = req.arg(k)
        if v:
            kw[k] = tuple(v.split(",")) if k in ("kind", "intent", "status") and "," in v else v
    dkey = req.arg("dataset")
    if dkey:
        kw["dataset"] = {"key": dkey}
    if hasattr(book, "query"):
        rows = book.query(**kw)
    else:                                       # a plain selection book: filter by hand
        rows = list(book.all().values())
        for k, v in kw.items():
            if k == "dataset":
                rows = [s for s in rows if s.dataset.get("key") == v["key"]]
            elif k in ("kind", "intent", "status"):
                vs = v if isinstance(v, tuple) else (v,)
                rows = [s for s in rows if getattr(s, k) in vs]
            elif k == "text":
                t = v.lower()
                rows = [s for s in rows if t in (s.name + " " + s.note).lower()]
    rows = sorted(rows, key=lambda s: -(s.updated or s.created or 0))
    counts = {st: 0 for st in STATUSES}
    for s in rows:
        counts[s.status] = counts.get(s.status, 0) + 1
    limit = max(1, min(req.int("limit", 500), 5000))
    return {"book": name, "path": book.path, "n": len(rows), "by_status": counts,
            "records": [record(s, name) for s in rows[:limit]]}


def get(req):
    """One record, with what it is related to."""
    sel, book, name = _get(req, req.params["sid"])
    out = record(sel, name)
    if hasattr(book, "related"):
        try:
            out["related"] = [{"id": s.id, "name": s.name, "kind": s.kind, "why": list(w)}
                              for s, w in book.related(sel)[:20]]
        except Exception:
            out["related"] = []
    return out


def patch(req):
    """Rename, re-note, re-tag, change intent, or merge metadata."""
    sel, book, name = _get(req, req.params["sid"])
    b = body(req)
    fields = {}
    for k in ("name", "note", "intent", "tags"):
        if k in b:
            fields[k] = b[k]
    if "intent" in fields:
        import geminga as g
        if fields["intent"] not in g.INTENTS:
            raise HTTPError(400, f"intent is one of {', '.join(g.INTENTS)}")
    if fields:
        sel = book.update(sel, **fields)
    if b.get("metadata"):
        if not hasattr(book, "annotate"):
            raise HTTPError(400, "metadata lives in the library, not the selection book")
        sel = book.annotate(sel, **dict(b["metadata"]))
    return record(sel, name)


def delete(req):
    """Remove a record (the log keeps the history; the record leaves every query)."""
    sel, book, name = _get(req, req.params["sid"])
    book.delete(sel)
    return {"deleted": sel.id}


def status(req):
    """Move a record along the workflow: in-review, confirmed, refuted, resolved…"""
    sel, book, name = _get(req, req.params["sid"])
    (st,) = req.need("status")
    if not hasattr(book, "set_status"):
        raise HTTPError(400, "the review workflow lives in the library; copy the record there")
    b = body(req)
    sel = book.set_status(sel, st, note=str(b.get("note") or ""), by=req.session.settings.user)
    return record(sel, name)


def _view_for(req, sel):
    """A fresh view on the record's dataset, sharing the open dataset's slice — so a describe
    running in the background does not stop that dataset's screen from answering."""
    import geminga as g
    key = (sel.dataset or {}).get("key")
    for ds in list(req.session.datasets.values()):
        if ds.key and ds.key == key and ds.state != "closed":
            if ds.kind == "remote-gef":
                return g.open_remote_gef(ds.target, ds.cell.budget), ds
            return g.view(ds.target, budget=ds.cell.budget), ds
    return None, None


def describe(req):
    """Measure a record (enrichment for a region, occurrences for a sequence, …) in the background."""
    import geminga as g
    s = req.session
    sel, book, name = _get(req, req.params["sid"])
    needs_view = sel.kind in ("rect", "polygon", "interval")
    view, ds = _view_for(req, sel) if needs_view or sel.kind in ("genes", "cells") else (None, None)
    if needs_view and view is None:
        raise HTTPError(409, f"open {os.path.basename(str(sel.dataset.get('path')))} first — "
                             f"describing a region reads it", kind="needs-dataset",
                        path=sel.dataset.get("path"))
    sources = [d.target for d in s.datasets.values()]

    def run(job):
        job.step(None, f"describing {sel.name}")
        try:
            if book is s.library:
                summ = g.describe_any(sel, view, sources=sources, lib=book)
            else:
                summ = g.describe(sel, view, book=book)
        finally:
            if view is not None:
                view.close()
        return {"summary": summ, "record": record(book.get(sel.id) or sel, name)}

    job = s.jobs.submit("describe", f"Describe {sel.name}", run, meta={"record": sel.id})
    return {"job": job.summary()}


def similar(req):
    """Regions like this one elsewhere in the same dataset, added as candidates."""
    import geminga as g
    s = req.session
    sel, book, name = _get(req, req.params["sid"])
    view, ds = _view_for(req, sel)
    if view is None:
        raise HTTPError(409, f"open {os.path.basename(str(sel.dataset.get('path')))} first",
                        kind="needs-dataset", path=sel.dataset.get("path"))
    k = max(1, min(int(body(req).get("k") or 6), 30))

    def run(job):
        job.step(None, f"looking for regions like {sel.name}")
        try:
            found = g.similar(sel, view, k=k, book=book)
        finally:
            view.close()
        return {"candidates": [record(c, name) for c in found]}

    job = s.jobs.submit("similar", f"More like {sel.name}", run, meta={"record": sel.id})
    return {"job": job.summary()}


def leads(req):
    """Where more data on this record might be: your open files, and public repositories
    (as ready-to-run queries, or run them with online=true)."""
    import geminga as g
    s = req.session
    sel, book, name = _get(req, req.params["sid"])
    b = body(req)
    online = bool(b.get("online", False))
    context = [c for c in (b.get("context") or []) if c]
    organism = b.get("organism") or None
    sources = [d.target for d in s.datasets.values()]

    def run(job):
        job.step(None, "searching" + (" online" if online else ""))
        if book is s.library:
            got = g.leads_any(sel, sources=sources, context=context, organism=organism,
                              online=online, lib=book)
        else:
            got = g.leads(sel, context=context, organism=organism, local=sources, online=online,
                          book=book)
        return {"leads": got, "record": record(book.get(sel.id) or sel, name)}

    job = s.jobs.submit("leads", f"Leads for {sel.name}", run, meta={"record": sel.id})
    return {"job": job.summary()}


def link(req):
    """A typed link between two library records — explains, contradicts, same-sample…"""
    lib = req.session.library
    a = lib.get(req.params["sid"])
    if a is None:
        raise HTTPError(404, "links live between library records")
    to, = req.need("to")
    b = body(req)
    if lib.get(to) is None:
        raise HTTPError(404, f"no record {to}")
    lib.link(a, to, relation=str(b.get("relation") or "related"), note=str(b.get("note") or ""))
    return record(lib.get(a.id))


def flag(req):
    """Flag something that is not a region: a locus, a variant, a sequence, genes, cells."""
    import geminga as g
    s = req.session
    b = body(req)
    kind = b.get("kind")
    common = {"intent": b.get("intent") or None, "note": str(b.get("note") or ""),
              "tags": list(b.get("tags") or []), "lib": s.library}
    common = {k: v for k, v in common.items() if v is not None}
    name = b.get("name") or None
    genes = [x for x in (b.get("genes") or []) if x]
    try:
        if kind == "locus":
            sel = g.flag_locus(str(b["locus"]), name, build=b.get("build") or "GRCh38",
                               genes=genes, **common)
        elif kind == "variant":
            sel = g.flag_variant(b.get("chrom"), int(b["pos"]) if b.get("pos") else None,
                                 b.get("ref") or "", b.get("alt") or "", rsid=b.get("rsid") or None,
                                 name=name, build=b.get("build") or "GRCh38", genes=genes, **common)
        elif kind == "sequence":
            sel = g.flag_sequence(b.get("sequence") or None, name=name, genes=genes, **common)
        elif kind == "genes":
            if not genes:
                raise HTTPError(400, "give at least one gene")
            sel = g.flag_genes(genes, name=name, organism=b.get("organism") or "Homo sapiens",
                               **common)
        elif kind == "cells":
            bc = [x for x in (b.get("barcodes") or []) if x]
            if not bc:
                raise HTTPError(400, "give at least one barcode")
            sel = g.flag_cells(bc, name=name, genes=genes, **common)
        else:
            raise HTTPError(400, "kind is locus, variant, sequence, genes or cells")
    except KeyError as e:
        raise HTTPError(400, f"missing {e.args[0]}")
    return record(sel)


def for_dataset(req):
    """Every record on this dataset, from the library and the selection book, for the overlay."""
    ds = dataset(req)
    key = ds.key
    if key is None:
        with ds.lock:
            key = (ds.learn_key() or {}).get("key")
    out = []
    s = req.session
    if key:
        for book, name in ((s.library, "library"), (s.book, "selections")):
            for sel in book.all().values():
                if (sel.dataset or {}).get("key") == key:
                    out.append(record(sel, name))
    return {"dataset_key": key, "records": out}


def select(req):
    """Pin a region of this dataset: a rectangle (x0,x1,y0,y1), a polygon, or an interval."""
    import geminga as g
    s = req.session
    ds = dataset(req)
    b = body(req)
    name = str(b.get("name") or "").strip() or time.strftime("region %H:%M:%S")
    intent = b.get("intent") or "interesting"
    if intent not in g.INTENTS:
        raise HTTPError(400, f"intent is one of {', '.join(g.INTENTS)}")
    kw = {"intent": intent, "note": str(b.get("note") or ""), "tags": list(b.get("tags") or [])}
    with ds.lock:
        v = ds.view
        if ds.nav is not None:
            ds.nav._restore()                 # the level recorded is the one on screen
        if b.get("points"):
            pts = [[float(p[0]), float(p[1])] for p in b["points"]]
            if len(pts) < 3:
                raise HTTPError(400, "a polygon needs at least three points")
            sel = g.select_polygon(v, name, pts, book=s.library, **kw)
        else:
            bounds = b.get("bounds")
            if not bounds or len(bounds) not in (2, 4):
                raise HTTPError(400, "bounds are (lo, hi) or (x0, x1, y0, y1)")
            sel = g.flag_region(v, name, tuple(float(x) for x in bounds), lib=s.library, **kw)
    return record(sel)


def export(req):
    """The library as GeoJSON (regions), BED (loci and variants) or a dispatch file."""
    import tempfile
    fmt = (req.arg("format") or "geojson").lower()
    book, name = _book(req)
    if fmt == "geojson":
        dkey = req.arg("dataset")
        gj = book.to_geojson({"key": dkey} if dkey else None)
        return Response(dumps(gj), "application/geo+json",
                        headers={"Content-Disposition": f'attachment; filename="{name}.geojson"'})
    with tempfile.TemporaryDirectory() as d:
        if fmt == "bed":
            if not hasattr(book, "to_bed"):
                raise HTTPError(400, "BED export is a library feature")
            p = os.path.join(d, f"{name}.bed")
            book.to_bed(p, build=req.arg("build") or None)
            ctype = "text/plain; charset=utf-8"
        elif fmt == "dispatch":
            p = os.path.join(d, "dispatch.json")
            book.write_dispatch(p)
            ctype = "application/json"
        else:
            raise HTTPError(400, "format is geojson, bed or dispatch")
        with open(p, "rb") as fh:
            data = fh.read()
    return Response(data, ctype, headers={
        "Content-Disposition": f'attachment; filename="{os.path.basename(p)}"'})
