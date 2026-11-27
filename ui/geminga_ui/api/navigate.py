"""Getting around: one search, the index of everything under the roots, bookmarks, the same place
in another dataset, and — inside a dataset — hotspots, coverage, and rows found by value."""
from __future__ import annotations

import os

from .. import navigation as nav
from ..web import HTTPError
from ._util import body, dataset, frame_response


def register(r):
    r.get("/api/find")(find)
    r.get("/api/index")(index)
    r.get("/api/index/siblings")(siblings)
    r.post("/api/index/scan")(scan)
    r.get("/api/bookmarks")(bookmarks)
    r.post("/api/bookmarks")(add_bookmark)
    r.patch("/api/bookmarks/{bid}")(edit_bookmark)
    r.delete("/api/bookmarks/{bid}")(delete_bookmark)
    r.post("/api/workspace/align")(align)
    r.get("/api/datasets/{id}/coverage")(coverage)
    r.get("/api/datasets/{id}/map/hotspots")(hotspots)
    r.get("/api/datasets/{id}/rows/fields")(fields)
    r.post("/api/datasets/{id}/rows/find")(rows_find)
    r.get("/api/datasets/{id}/rows/seek")(rows_seek)


# ---- across datasets ------------------------------------------------------------------------

def find(req):
    """One ranked search across open datasets, bookmarks, regions, trails, the catalog, the
    file index and the genes of open maps — the command palette's results."""
    types = req.list("types") or None
    return nav.find(req.session, req.arg("q") or "", max(1, min(req.int("limit", 40), 200)), types)


def index(req):
    """Every dataset known here, one row per file: what the walk of the roots found, what is
    open, what the journal has seen, what the catalog says, and how many bookmarks and regions
    each has."""
    s = req.session
    rows: dict = {}

    def row(path: str) -> dict:
        p = nav._norm(path)
        if p not in rows:
            local = "://" not in p
            rows[p] = {"path": p, "name": nav._basename(p), "folder": os.path.dirname(p) if local else "",
                       "kind": None, "family": None, "openable": False, "size": None, "mtime": None,
                       "indexed": False, "exists": (not local) or os.path.exists(p),
                       "open_as": None, "state": None, "trail": None, "catalog": None,
                       "bookmarks": 0, "regions": 0}
        return rows[p]

    for f in s.file_index.snapshot():
        r = row(f["path"])
        r.update({k: f.get(k) for k in ("name", "folder", "kind", "family", "openable", "size", "mtime")})
        r["indexed"] = True
        r["exists"] = True
    for d in list(s.datasets.values()):
        r = row(d.target)
        r.update({"open_as": d.id, "state": d.state, "name": d.name, "family": d.family,
                  "kind": r["kind"] or d.kind, "openable": True, "key": d.key})
    try:
        tr = nav.trails(s)
    except Exception:
        tr = {}
    for key, t in tr.items():
        r = row(t.path)
        r["trail"] = {"key": key, "last": t.last, "first": t.first, "n": t.n, "bytes": t.bytes,
                      "units": t.units, "sessions": t.sessions}
        r["key"] = r.get("key") or key
        if r["family"] is None:
            r["family"] = nav.family_of(t.path, t.kind)
            r["openable"] = r["family"] is not None and r["exists"]
            r["kind"] = r["kind"] or t.kind
    try:
        cat = list(s.catalog.entries().values())
    except Exception:
        cat = []
    for e in cat:
        if not e.target:
            continue
        r = row(e.target)
        fac = e.facets or {}
        r["catalog"] = {"key": e.key, "assay": e.assay, "molecule": e.molecule, "note": e.note,
                        "tags": list(e.tags or []), "organism": fac.get("organism"),
                        "tissue": fac.get("tissue")}
        if r["family"] is None:
            r["family"] = nav.family_of(e.target, "")
            r["openable"] = r["family"] is not None and r["exists"]
    by_path = {}
    for p, r in rows.items():
        by_path[p] = r
    for b in s.bookmarks.all():
        r = by_path.get(nav._norm(b.get("path")))
        if r is not None:
            r["bookmarks"] += 1
    for book in (s.library, s.book):
        try:
            recs = list(book.all().values())
        except Exception:
            recs = []
        for sel in recs:
            if sel.kind not in ("rect", "polygon", "interval"):
                continue
            r = by_path.get(nav._norm((sel.dataset or {}).get("path")))
            if r is not None:
                r["regions"] += 1
    out = sorted(rows.values(), key=lambda r: (r["open_as"] is None,
                                               -((r["trail"] or {}).get("last") or 0),
                                               r["name"].lower()))
    fams: dict = {}
    groups: dict = {}
    for r in out:
        fams[r["family"] or "other"] = fams.get(r["family"] or "other", 0) + 1
        r["group"] = nav.group_of(r.get("kind"), r.get("family"))
        groups[r["group"]] = groups.get(r["group"], 0) + 1
    return {"entries": out, "families": fams, "groups": groups, "index": s.file_index.summary(),
            "roots": s.roots.roots}


def siblings(req):
    """The other datasets in a dataset's folder (an open dataset's id, or a path): from the
    index, with what is open and what can be converted, by name."""
    s = req.session
    arg = req.arg("dataset") or req.arg("path")
    if not arg:
        raise HTTPError(400, "missing dataset (an open dataset's id) or path")
    target = s.datasets[arg].target if arg in s.datasets else arg
    if "://" in target:
        return {"folder": None, "entries": []}
    p = nav._norm(target)
    folder = os.path.dirname(p.rstrip(os.sep))
    from ..convert import convertible
    open_by_path = {nav._norm(d.target): d.id for d in s.datasets.values() if d.state != "closed"}
    out = []
    for f in s.file_index.snapshot():
        fp = nav._norm(f["path"])
        if os.path.dirname(fp) != folder or fp == p:
            continue
        out.append({"path": fp, "name": f["name"], "kind": f["kind"], "family": f.get("family"),
                    "openable": f.get("openable"), "size": f.get("size"),
                    "open_as": open_by_path.get(fp), "convertible": convertible(fp)})
    out.sort(key=lambda e: (e["family"] is None, e["name"].lower()))
    return {"folder": folder, "name": nav._basename(folder), "entries": out[:300],
            "indexed": s.file_index.summary()["state"] == "ready", "total": len(out)}


def scan(req):
    """Walk the folder roots again for datasets, in the background (bounded in entries and
    time, hidden and package folders skipped); the index is kept for the next run."""
    s = req.session
    b = body(req)
    if s.file_index.scanning:
        raise HTTPError(409, "the folders are being indexed already")
    max_entries = max(1000, min(int(b.get("max_entries") or 200_000), 2_000_000))
    max_seconds = max(1.0, min(float(b.get("max_seconds") or 60.0), 600.0))
    return {"job": s.start_index(max_entries=max_entries, max_seconds=max_seconds).summary()}


def _key_of(req, ds_arg):
    """A dataset given as an open dataset's id (its journal key), or a key, or a path."""
    s = req.session
    if ds_arg in s.datasets:
        d = s.datasets[ds_arg]
        if not d.key:
            with d.lock:
                d.learn_key()
        return d.key, d.target
    return ds_arg, ds_arg


def bookmarks(req):
    """Bookmarks, newest first: all of them, or one dataset's (an open id, a key or a path)."""
    s = req.session
    ds = req.arg("dataset")
    if ds:
        key, path = _key_of(req, ds)
        items = s.bookmarks.all(key=key, path=path)
    else:
        items = s.bookmarks.all()
    open_by_key = {d.key: d.id for d in s.datasets.values() if d.key}
    open_by_path = {nav._norm(d.target): d.id for d in s.datasets.values()}
    for b in items:
        b["open_as"] = open_by_key.get(b.get("key")) or open_by_path.get(nav._norm(b.get("path")))
        b["text"] = nav.place_text(b.get("family"), b.get("place") or {})
    return {"bookmarks": items, "path": s.bookmarks.path}


def add_bookmark(req):
    """Bookmark a place on an open dataset: {dataset, name, note, place: {tab, window, rung,
    genes, axis, index, channel}}. It is kept by the dataset's journal key."""
    s = req.session
    b = body(req)
    did = b.get("dataset")
    if did not in s.datasets:
        raise HTTPError(404, f"no open dataset {did}")
    d = s.datasets[did]
    if not d.key:
        with d.lock:
            d.learn_key()
    out = s.bookmarks.add(key=d.key, path=d.target, dataset_name=d.name, family=d.family,
                          kind=d.kind, name=str(b.get("name") or ""), note=str(b.get("note") or ""),
                          place=b.get("place") or {})
    out["open_as"] = d.id
    out["text"] = nav.place_text(out["family"], out["place"])
    return out


def edit_bookmark(req):
    """Rename a bookmark, change its note, or move it to a new place."""
    b = body(req)
    out = req.session.bookmarks.update(req.params["bid"], name=b.get("name"), note=b.get("note"),
                                       place=b.get("place"))
    out["text"] = nav.place_text(out.get("family"), out.get("place") or {})
    return out


def delete_bookmark(req):
    """Forget a bookmark."""
    req.session.bookmarks.delete(req.params["bid"])
    return {"deleted": req.params["bid"]}


def align(req):
    """The same place in every other open dataset: by the same fraction of each extent
    (mode=frac) or the same coordinates (mode=absolute), with the map's price for each."""
    b = body(req)
    src = b.get("from")
    w = b.get("window")
    if not src or not w:
        raise HTTPError(400, "give from (an open dataset) and window")
    return nav.align(req.session, str(src), w, str(b.get("mode") or "frac"))


# ---- inside one dataset ---------------------------------------------------------------------

def coverage(req):
    """Where a map or image has been read at a level at least as fine as finer_than (a bin, or
    a stride), from the journal, as a count image over the whole extent."""
    ds = dataset(req)
    shape = max(16, min(req.int("shape", 128), 1024))
    meta, img = nav.coverage(req.session, ds, shape, req.float("finer_than"))
    return frame_response(req, meta, [("coverage", img)])


def hotspots(req):
    """The places where genes (or, with none, all of them) are densest: smoothed peaks of a
    coarse raster, at least a few pixels apart — a tour of where a gene is."""
    ds = dataset(req)
    if ds.family != "map":
        raise HTTPError(400, f"{ds.name} is not a map")
    return ds.map_hotspots(req.list("genes") or None, max(1, min(req.int("k", 8), 50)),
                           req.window("window", 4), max(32, min(req.int("shape", 128), 512)))


def fields(req):
    """What this table's rows can be found by: its columns, or an h5ad's cell names and obs."""
    ds = dataset(req)
    if ds.family != "rows":
        raise HTTPError(400, f"{ds.name} is not a table")
    return ds.find_fields()


def rows_find(req):
    """Rows whose column holds some text, or lies in a range — streamed one column at a time
    in the background; the matches come back with their row numbers."""
    s = req.session
    ds = dataset(req)
    if ds.family != "rows":
        raise HTTPError(400, f"{ds.name} is not a table")
    b = body(req)
    text = str(b.get("text") or "").strip()
    column = str(b.get("column") or "").strip()

    def num(v):
        if v in (None, ""):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            raise HTTPError(400, f"{v!r} is not a number")
    lo, hi = num(b.get("lo")), num(b.get("hi"))
    if not text and lo is None and hi is None:
        raise HTTPError(400, "give text to look for, or a range (lo, hi)")
    limit = max(1, min(int(b.get("limit") or 200), 5000))
    what = text or f"{'' if lo is None else lo}…{'' if hi is None else hi}"

    def run(job):
        job.step(0.0, f"looking for {what} in {column or 'the cell names'}")
        return ds.rows_find(text, column, lo, hi, limit, job=job)

    job = s.jobs.submit("find", f"Find {what} in {ds.name}", run, meta={"dataset": ds.id})
    return {"job": job.summary()}


def rows_seek(req):
    """Where a Parquet column's values lie, row group by row group, from the footers alone;
    with lo and hi, which groups can hold such a value."""
    ds = dataset(req)
    column = req.arg("column")
    if not column:
        raise HTTPError(400, "missing column")

    def val(name):
        v = req.arg(name)
        if v in (None, ""):
            return None
        try:
            return float(v)
        except ValueError:
            return v
    return ds.rows_seek(column, val("lo"), val("hi"))
