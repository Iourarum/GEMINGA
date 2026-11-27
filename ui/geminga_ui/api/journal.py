"""The journal: every piece streamed or investigated, searchable, mappable, replayable."""
from __future__ import annotations

import dataclasses
import os
import time

import numpy as np

from ..web import HTTPError, Response
from ._util import body, frame_response


def register(r):
    r.get("/api/journal")(search)
    r.get("/api/journal/tail")(tail)
    r.get("/api/journal/grep")(grep)
    r.get("/api/journal/datasets")(datasets)
    r.get("/api/journal/coverage")(coverage)
    r.get("/api/journal/schema")(schema)
    r.post("/api/journal/note")(note)
    r.get("/api/journal/trail")(trail)
    r.post("/api/journal/annotate")(annotate)
    r.get("/api/journal/projects")(projects)
    r.post("/api/journal/assign")(assign)
    r.post("/api/journal/index")(build_index)
    r.post("/api/journal/replay")(replay)
    r.get("/api/journal/export")(export)


def entry(e) -> dict:
    d = dataclasses.asdict(e)
    d["line"] = e.line
    d["name"] = os.path.basename(e.path) or e.path
    return d


def _dataset_arg(req, v):
    """A dataset given as an open dataset's id, a journal key, or a path."""
    if not v:
        return None
    s = req.session
    if v in s.datasets:
        ds = s.datasets[v]
        if ds.key:
            return ds.key
        if ds.cell._view is None:                  # parked: asking about it must not wake it
            return ds.target
        with ds.lock:
            return (ds.learn_key() or {}).get("key") or ds.target
    return v


def search(req):
    """Records matching every filter: text (or regex), dataset, op, a window they overlap or lie
    within, genes, via, selection, a time range. Newest first."""
    s = req.session
    j = s.journal()
    kw = {}
    text = req.arg("text") or req.arg("q")
    if text:
        kw["text"] = text
        kw["regex"] = req.bool("regex")
        kw["ignore_case"] = not req.bool("case")
    ds = _dataset_arg(req, req.arg("dataset"))
    if ds:
        kw["dataset"] = ds
    ops = req.list("op")
    if ops:
        kw["op"] = ops
    for k in ("overlaps", "within"):
        w = req.window(k)
        if w:
            kw[k] = list(w)
    for k in ("since", "until"):
        v = req.float(k)
        if v is not None:
            kw[k] = v
    genes = req.list("genes")
    if genes:
        kw["genes"] = genes
    for k in ("via", "selection", "project", "ref"):
        v = req.arg(k)
        if v:
            kw[k] = v
    if req.arg("project") == "-":                 # the records filed under no project
        kw["project"] = ""
    limit = max(1, min(req.int("limit", 300), 5000))
    t0 = time.perf_counter()
    hits = j.search(**kw)
    hits = sorted(hits, key=lambda e: -e.t)
    return {"path": j.path, "engine": j.engine, "n": len(hits),
            "seconds": round(time.perf_counter() - t0, 4),
            "entries": [entry(e) for e in hits[:limit]], "truncated": len(hits) > limit}


def tail(req):
    """The last records, newest first."""
    j = req.session.journal()
    n = max(1, min(req.int("n", 100), 2000))
    ents = list(reversed(j.tail(n)))
    size = os.path.getsize(j.path) if os.path.exists(j.path) else 0
    return {"path": j.path, "bytes": size, "entries": [entry(e) for e in ents]}


def grep(req):
    """Raw matching lines, as `rg -n` prints them, through the fastest engine available."""
    j = req.session.journal()
    pat = req.arg("pattern") or req.arg("q")
    if not pat:
        raise HTTPError(400, "missing pattern")
    limit = max(1, min(req.int("limit", 500), 10000))
    t0 = time.perf_counter()
    lines = j.grep(pat, regex=req.bool("regex"), ignore_case=not req.bool("case"))
    return {"engine": j.engine, "n": len(lines), "seconds": round(time.perf_counter() - t0, 4),
            "lines": [{"line": ln, "text": t[:2000]} for ln, t in lines[:limit]],
            "truncated": len(lines) > limit}


def datasets(req):
    """One trail per dataset ever opened: pieces, bytes, levels, the union of windows."""
    from ..navigation import trails as _trails
    j = req.session.journal()
    trails = _trails(req.session)          # folded as the journal grows, not from the start
    out = []
    open_keys = {d.key: d.id for d in req.session.datasets.values() if d.key}
    for key, t in trails.items():
        d = dataclasses.asdict(t)
        d["name"] = os.path.basename(t.path) or t.path
        d["open_as"] = open_keys.get(key)
        d["exists"] = ("://" in t.path) or os.path.exists(t.path)
        d["file_kind"] = _file_kind(t.path, t.kind) if d["exists"] else t.kind
        out.append(d)
    out.sort(key=lambda d: -d["last"])
    return {"path": j.path, "datasets": out}


def _file_kind(path: str, kind: str) -> str:
    """What the file is, as the file browser names it (gef, h5ad, volume), not the view class."""
    if "://" in path:
        return kind
    from ..fsaccess import kind_of
    k = kind_of(path)
    return kind if k in ("file", "folder") else k


def coverage(req):
    """How often each part of a 2-D dataset was streamed, as a count image over its extent."""
    s = req.session
    j = s.journal()
    ds = _dataset_arg(req, req.arg("dataset"))
    if not ds:
        raise HTTPError(400, "missing dataset (an open dataset's id, a key or a path)")
    shape = max(16, min(req.int("shape", 256), 1024))
    ext = req.window("extent", 4)
    if ext is None and req.arg("dataset") in s.datasets:
        d = s.datasets[req.arg("dataset")]
        with d.lock:
            try:
                ext = tuple(d.view._full_window())
            except Exception:
                ext = None
            if ext is not None and len(ext) != 4:
                ext = None
    level = {}
    if req.arg("bin"):
        level["bin"] = req.int("bin")
    img = j.coverage(ds, shape, extent=ext, level=level or None)
    ents = [e for e in j.visited(ds, level=level or None) if e.window and len(e.window) == 4]
    if ext is None and ents:
        ext = (min(e.window[0] for e in ents), max(e.window[1] for e in ents),
               min(e.window[2] for e in ents), max(e.window[3] for e in ents))
    seen = float((img > 0).mean()) if img.size else 0.0
    meta = {"dataset": ds, "extent": list(ext) if ext else None, "shape": [shape, shape],
            "pieces": len(ents), "max": int(img.max()) if img.size else 0, "seen_fraction": seen}
    return frame_response(req, meta, [("coverage", np.asarray(img, np.int32))])


def schema(req):
    """The record format other tools read: fields, types, meanings."""
    from geminga.journal import JOURNAL_SCHEMA, OPS, Entry
    j = req.session.journal()
    return {"schema": JOURNAL_SCHEMA, "ops": list(OPS),
            "fields": {k: {"type": t, "meaning": m} for k, (t, m) in Entry.SCHEMA.items()},
            "path": j.path, "engine": j.engine, "index": j.index_path,
            "recording": req.session.jmod.active() is not None}


def note(req):
    """Write a note into the journal against a dataset. With `window`, `level` or `where` it is
    a note at that place; with `here` (and an open dataset) at the place the dataset is showing
    now; with `ref` it is a note about one earlier record. `project` files it under a project
    other than the active one."""
    j = req.session.journal()
    b = body(req)
    text = str(b.get("text") or "").strip()
    if not text:
        raise HTTPError(400, "the note is empty")
    tags = [str(t) for t in (b.get("tags") or [])][:20]
    kw = {"tags": tags}
    if b.get("project") is not None:
        kw["project"] = str(b["project"])
    if b.get("ref"):
        try:
            e = j.annotate(str(b["ref"]), text, **kw)
        except KeyError:
            raise HTTPError(404, f"no journal record {b['ref']}")
        return entry(e) if e is not None else {"written": False}
    ds = b.get("dataset")
    s = req.session
    window, level, where = b.get("window"), b.get("level"), b.get("where")
    if ds in s.datasets:
        d = s.datasets[ds]
        if d.cell._view is None:
            # parked: the note is written against the file, and the dataset stays parked
            from geminga.selections import dataset_key
            dk = dataset_key(d.target)
            if d.key:
                dk["key"] = d.key
            e = j.note(dk, text, window=window, level=level or None,
                       where=where if isinstance(where, dict) else None, **kw)
            return entry(e) if e is not None else {"written": False}
        with d.lock:
            target = d.view
            if b.get("here") and window is None:
                # the place on show: the last read of it, when the view has not moved since
                # (then the note sits beside that read); otherwise the view's own window
                try:
                    window = [float(x) for x in target.window]
                except Exception:
                    window = None
                from geminga.trail import READ_OPS
                last = None
                try:
                    hits = j.search(dataset=d.key or target, op=list(READ_OPS))
                    last = max(hits, key=lambda x: x.t) if hits else None
                except Exception:
                    last = None
                if last is not None and window is not None and last.window is not None and \
                        [float(x) for x in last.window] == window:
                    e = j.annotate(last, text, **kw)
                    return entry(e) if e is not None else {"written": False}
                if last is not None and window is None and last.where:
                    e = j.annotate(last, text, **kw)
                    return entry(e) if e is not None else {"written": False}
                if window is not None and not level and getattr(target, "zoom", 0):
                    level = {"zoom": int(target.zoom)}
            e = j.note(target, text, window=window, level=level or None,
                       where=where if isinstance(where, dict) else None, **kw)
        return entry(e) if e is not None else {"written": False}
    if not ds:
        raise HTTPError(400, "missing dataset")
    e = j.note(ds, text, window=window, level=level or None,
               where=where if isinstance(where, dict) else None, **kw)
    return entry(e) if e is not None else {"written": False}


def annotate(req):
    """A note about one earlier record (`ref`, its id): shown beside it in the trail."""
    b = body(req)
    if not b.get("ref"):
        raise HTTPError(400, "missing ref: the id of the record the note is about")
    return note(req)


def trail(req):
    """Where one dataset was accessed: its visits (when, for which project, how much), the
    distinct places read with the notes written there, and the last place. `format=md` gives
    the same as a Markdown page for a lab notebook."""
    s = req.session
    j = s.journal()
    ds = _dataset_arg(req, req.arg("dataset"))
    if not ds:
        raise HTTPError(400, "missing dataset (an open dataset's id, a key or a path)")
    project = req.arg("project")
    if project == "-":
        project = ""
    t = j.trail(ds, project=project if project is not None and project != "" or req.arg("project") == "-" else None)
    if (req.arg("format") or "") in ("md", "markdown"):
        return Response(t.to_markdown().encode("utf-8"), "text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{t.name}.trail.md"'})
    out = t.to_dict(places=max(1, min(req.int("places", 200), 2000)))
    open_keys = {d.key: d.id for d in s.datasets.values() if d.key}
    out["open_as"] = open_keys.get(t.key)
    # each place also in the terms a screen goes back to (its tab, window, level, plane)
    from ..navigation import family_of
    fam = family_of(t.path, t.kind)
    if out["open_as"] in s.datasets:
        fam = s.datasets[out["open_as"]].family
    out["family"] = fam
    for p in out["places"] + ([out["last_place"]] if out["last_place"] else []) + \
            [v["last"] for v in out["visits"] if v.get("last")]:
        p["go"] = _go(fam, p)
    out["exists"] = ("://" in t.path) or os.path.exists(t.path)
    return out


def assign(req):
    """File a dataset's earlier reads under a project: those that carry none, between `since`
    and `until` (default: all of them up to now). Nothing is rewritten; one record is added."""
    j = req.session.journal()
    b = body(req)
    project = str(b.get("project") or "").strip()
    if not project:
        raise HTTPError(400, "missing project")
    ds = b.get("dataset")
    s = req.session
    if not ds:
        raise HTTPError(400, "missing dataset")
    from geminga.selections import dataset_key
    if ds in s.datasets:
        d = s.datasets[ds]
        target = dataset_key(d.target)
        if d.key:
            target["key"] = d.key
    else:
        hit = [t for t in j.datasets().values() if t.key == ds or t.path == ds]
        if not hit:
            raise HTTPError(404, f"the journal has nothing from {ds}")
        target = {"key": hit[0].key, "path": hit[0].path, "kind": hit[0].kind}
    since = float(b["since"]) if b.get("since") is not None else None
    until = float(b["until"]) if b.get("until") is not None else None
    e = j.assign(target, project, since=since, until=until)
    return {"assigned": e is not None, "project": project}


def _go(family, p: dict) -> dict:
    """A trail place as the place a screen takes: tab, window, rung, genes, axis, index."""
    from types import SimpleNamespace

    from ..navigation import place_from_entry
    e = SimpleNamespace(window=p.get("window"), level=p.get("level") or {},
                        genes=p.get("genes") or None, op="load")
    place = place_from_entry(family, e)
    wh = p.get("where") or {}
    if family == "volume" and "axis" in wh and "index" in wh and "index" not in place:
        place["axis"] = int(wh["axis"])
    if "channel" in wh:
        place["channel"] = wh["channel"]
    return place


def projects(req):
    """What was read for each project, from the journal alone."""
    j = req.session.journal()
    rows = [p.to_dict() for p in j.projects().values()]
    rows.sort(key=lambda p: -p["last"])
    return {"path": j.path, "projects": rows}


def build_index(req):
    """Build (or rebuild) the journal's trigram index, so text search skips the lines it can."""
    s = req.session
    j = s.journal()

    def run(job):
        job.step(None, "indexing the journal")
        t0 = time.perf_counter()
        j.index(rebuild=True)
        return {"index": j.index_path, "engine": j.engine,
                "seconds": round(time.perf_counter() - t0, 3)}

    job = s.jobs.submit("journal-index", "Index the journal", run)
    return {"job": job.summary()}


def replay(req):
    """Open the dataset a record describes, placed at the record's window and level. Give
    `line` for one record, or `dataset` (a key or a path) to go back to the last place that
    dataset was looked at."""
    s = req.session
    j = s.journal()
    b = body(req)
    line = b.get("line")
    hit = None
    if line is None:
        ds_arg = _dataset_arg(req, b.get("dataset"))
        if not ds_arg:
            raise HTTPError(400, "missing line (a record) or dataset (to go back to where you were)")
        looked = [e for e in j.search(dataset=ds_arg, op=["load", "chunks", "read_window"])
                  if e.window is not None]
        if not looked:
            looked = [e for e in j.search(dataset=ds_arg) if e.window is not None]
        if not looked:
            raise HTTPError(404, "the journal has no window of that dataset to go back to")
        hit = max(looked, key=lambda e: e.t)
    else:
        for e in j.entries():
            if e.line == int(line):
                hit = e
                break
    if hit is None:
        raise HTTPError(404, f"no record on line {line}")
    path = hit.path
    if "://" not in path:
        if not os.path.exists(path):
            raise HTTPError(404, f"{path} is not on this machine")
        size = (hit.dataset.get("fingerprint") or {}).get("size")
        if size is not None and os.path.getsize(path) != int(size) and not b.get("force"):
            raise HTTPError(409, f"{os.path.basename(path)} is {os.path.getsize(path):,} bytes now "
                                 f"and was {int(size):,} when the piece was streamed — not the same "
                                 f"file", kind="fingerprint")
    ds = s.find_open(path if "://" in path else s.roots.resolve(path))
    job = None
    if ds is None:
        ds, job = s.open(path, kind=b.get("kind"))
    with ds.lock:
        saved = {}
        if hit.window is not None and hit.op != "open":
            saved["window"] = tuple(hit.window)
        if "bin" in hit.level:
            saved["bin"] = int(hit.level["bin"])
        if "zoom" in hit.level:
            saved["zoom"] = int(hit.level["zoom"])
        if hit.genes and hit.op != "open":
            saved["genes"] = list(hit.genes)
        if ds.state == "open":
            from geminga.workspace import _apply_position
            ds.drop_frame()
            _apply_position(ds.view, saved)
        else:
            ds.cell._saved = saved
    from ..navigation import place_from_entry
    return {"dataset": ds.report(), "job": job.summary() if job else None,
            "window": list(hit.window) if hit.window else None, "level": hit.level,
            "genes": hit.genes if hit.op != "open" else None, "line": hit.line,
            "place": place_from_entry(ds.family, hit)}


def export(req):
    """The journal as Parquet, for DuckDB, Polars or R."""
    import tempfile
    j = req.session.journal()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "journal.parquet")
        j.to_parquet(p)
        with open(p, "rb") as fh:
            data = fh.read()
    return Response(data, "application/vnd.apache.parquet",
                    headers={"Content-Disposition": 'attachment; filename="journal.parquet"'})
