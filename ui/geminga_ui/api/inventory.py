"""Inventories: a sheet of datasets you want, where each one is, and which genes they cover.

A sheet comes from your folders, or is uploaded from the browser (kept under the interface's
own home, in `sheets/`). Paths named in its cells that exist under your folders are attached to
their pieces when it is read, so a row that says where its data is starts out "here".
"""
from __future__ import annotations

import os
import re
import threading
import time

from ..web import HTTPError, Response
from ._util import body

_LOCK = threading.RLock()
#: what an uploaded sheet may be
SHEET_TYPES = (".xlsx", ".xlsm", ".csv", ".tsv", ".txt")


def register(r):
    r.get("/api/inventory")(state)
    r.delete("/api/inventory")(reset)
    r.post("/api/inventory/upload")(upload)
    r.get("/api/inventory/uploads")(uploads)
    r.get("/api/inventory/sheets")(sheets)
    r.post("/api/inventory/describe")(describe)
    r.get("/api/inventory/piece")(piece)
    r.post("/api/inventory/genes")(learn_genes)
    r.post("/api/inventory/resolve")(resolve)
    r.post("/api/inventory/attach")(attach)
    r.get("/api/inventory/coverage")(coverage)
    r.post("/api/inventory/annotate")(annotate)
    r.get("/api/inventory/export")(export)


def _orch(s):
    with _LOCK:
        o = getattr(s, "orchestrator", None)
        if o is None:
            import geminga as g
            o = g.Orchestrator(catalog=s.catalog, library=s.library, budget=s.ws.budget)
            s.orchestrator = o
        return o


def _state(o) -> dict:
    rows = o.pieces_table().to_pylist() if o.pieces else []
    res = {pid: {"status": r.status, "route_kind": r.route_kind, "route_url": r.route_url,
                 "bytes": r.bytes, "cost_usd": r.cost_usd, "cost_known": r.cost_known,
                 "needs": r.needs, "note": r.note, "via": r.via, "controlled": r.controlled,
                 "local_paths": r.local_paths, "explain": r.explain()}
           for pid, r in (o.resolutions or {}).items()}
    from geminga.orchestrate import RESOLUTION_STATUSES
    return {"pieces": rows, "n": len(rows), "report": o.report() if o.pieces else None,
            "resolutions": res, "sources": list(o.sources), "statuses": list(RESOLUTION_STATUSES)}


def state(req):
    """The pieces described so far, where each is, and the totals."""
    return _state(_orch(req.session))


def sheets_dir() -> str:
    from ..settings import ui_home
    d = os.path.join(ui_home(), "sheets")
    os.makedirs(d, exist_ok=True)
    return d


def _sheet_path(s, path: str) -> str:
    """A sheet's real path: one uploaded here, or one under your folders."""
    p = str(path or "").strip()
    if not p:
        raise HTTPError(400, "missing path (a sheet under your folders, or one you uploaded)")
    d = os.path.realpath(sheets_dir())
    real = os.path.realpath(os.path.expanduser(p))
    try:
        if os.path.commonpath([real, d]) == d:
            if not os.path.isfile(real):
                raise HTTPError(404, f"{os.path.basename(p)} is no longer among the uploaded sheets")
            return real
    except ValueError:
        pass
    return s.roots.resolve(p)


def upload(req):
    """Keep a sheet sent from the browser (the request body is the file; ?name= its name)."""
    name = os.path.basename(str(req.arg("name") or "").replace("\\", "/")).strip()
    ext = os.path.splitext(name.lower())[1]
    if ext not in SHEET_TYPES:
        raise HTTPError(400, f"send an Excel workbook or a CSV or TSV sheet, not {ext or 'a file without an extension'}")
    data = req.body or b""
    if not data:
        raise HTTPError(400, "the sheet is empty")
    if ext in (".xlsx", ".xlsm") and not data.startswith(b"PK"):
        raise HTTPError(400, f"{name} is not an Excel workbook (an .xlsx is a zip file)")
    safe = re.sub(r"[^A-Za-z0-9._ -]+", "_", name)[:120] or f"sheet{ext}"
    dest = os.path.join(sheets_dir(), f"{time.strftime('%Y%m%d-%H%M%S')}-{safe}")
    with open(dest, "wb") as fh:
        fh.write(data)
    out = {"path": dest, "name": name, "size": len(data), "sheets": []}
    if ext in (".xlsx", ".xlsm"):
        try:
            out["sheets"] = _workbook_sheets(dest)
        except Exception as e:
            os.remove(dest)
            raise HTTPError(400, f"{name} could not be read as a workbook: {e}")
    return out


def uploads(req):
    """The sheets uploaded so far, newest first."""
    d = sheets_dir()
    out = []
    for f in sorted(os.listdir(d), reverse=True)[:50]:
        p = os.path.join(d, f)
        if os.path.isfile(p):
            out.append({"path": p, "name": f.split("-", 2)[-1] if f[:8].isdigit() else f,
                        "size": os.path.getsize(p), "mtime": os.path.getmtime(p)})
    return {"uploads": out, "dir": d}


def _workbook_sheets(path: str) -> list:
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        return [{"name": n, "rows": int(wb[n].max_row or 0), "columns": int(wb[n].max_column or 0)}
                for n in wb.sheetnames]
    finally:
        wb.close()


_PATHISH = re.compile(r"""(?:^|[\s;,|"'(])((?:~|/|[A-Za-z]:[\\/]|\.{1,2}/)[^\s;,|"'()]+|[\w.-]+(?:/[\w.-]+)+|[\w.-]+\.(?:h5ad|h5|hdf5|gef|gem|gem\.gz|loom|h5mu|parquet|zarr|tif|tiff|nii|nii\.gz|fastq|fastq\.gz|fq\.gz|bam|vcf|vcf\.gz|csv|tsv|mtx|mtx\.gz))""", re.I)


def _named_paths(s, piece, sheet_dir: str) -> list:
    """Existing files or folders under your folders that a piece's row names: absolute paths,
    paths relative to the sheet's folder or to a folder of yours, and bare file names beside
    the sheet."""
    found = []
    bases = ([sheet_dir] if sheet_dir else []) + list(s.roots.roots)
    for v in (piece.row or {}).values():
        if not isinstance(v, str) or len(v) < 3 or "://" in v:
            continue
        for m in _PATHISH.finditer(v):
            tok = m.group(1).rstrip(".")
            cands = [tok] if os.path.isabs(os.path.expanduser(tok)) else [os.path.join(b, tok) for b in bases]
            for c in cands:
                real = os.path.realpath(os.path.expanduser(c))
                if os.path.exists(real) and s.roots.allowed(real) and real not in found:
                    found.append(real)
                    break
    return found[:8]


def reset(req):
    """Forget the inventory (the catalog and library keep what was annotated)."""
    req.session.orchestrator = None
    return {"reset": True}


def sheets(req):
    """The tabs of a workbook, with a row count each."""
    s = req.session
    path = _sheet_path(s, req.arg("path") or "")
    if not path.lower().endswith((".xlsx", ".xlsm")):
        return {"path": path, "sheets": []}
    return {"path": path, "sheets": _workbook_sheets(path)}


def describe(req):
    """Read a sheet (CSV, TSV, XLSX tab) of dataset descriptions into pieces, in the background."""
    s = req.session
    b = body(req)
    path = _sheet_path(s, str(b.get("path") or ""))
    sheet = b.get("sheet") or None
    find_paths = bool(b.get("attach_paths", True))
    o = _orch(s)
    uploaded = os.path.commonpath([path, os.path.realpath(sheets_dir())]) == os.path.realpath(sheets_dir())

    def run(job):
        job.step(None, f"reading {os.path.basename(path)}" + (f" / {sheet}" if sheet else ""))
        attached = []
        with _LOCK:
            got = o.describe(path, sheet)
            if find_paths:
                job.step(None, "looking for the paths the sheet names")
                keep, o.catalog = o.catalog, None          # a sheet's own paths are not catalogued unasked
                try:
                    for p in got:
                        for f in _named_paths(s, p, "" if uploaded else os.path.dirname(path)):
                            o.attach(p.id, f, note="named in the sheet")
                            attached.append({"piece": p.id, "path": f})
                finally:
                    o.catalog = keep
        return {"added": len(got), "attached": attached, "ids": [p.id for p in got], **_state(o)}

    job = s.jobs.submit("inventory", f"Describe {os.path.basename(path)}", run, meta={"path": path})
    return {"job": job.summary()}


def learn_genes(req):
    """Teach gene identities (symbols, Ensembl ids, aliases) from a node or gene sheet."""
    s = req.session
    b = body(req)
    path = s.roots.resolve(str(b.get("path") or ""))
    o = _orch(s)
    with _LOCK:
        gm = o.learn_genes(path, b.get("sheet") or None)
    return {"genes": len(getattr(gm, "rows", []) or getattr(gm, "_by_symbol", {}) or [])}


def resolve(req):
    """Say where every piece is — here, one fetch away, behind approval — without moving a byte."""
    s = req.session
    b = body(req)
    dirs = [s.roots.resolve(d) for d in (b.get("search_dirs") or [])]
    offline = bool(b.get("offline", True))
    o = _orch(s)
    if not o.pieces:
        raise HTTPError(400, "describe a sheet of datasets first")

    def run(job):
        job.step(None, "resolving" + ("" if offline else " (asking the archives)"))
        with _LOCK:
            o.resolve(search_dirs=dirs, offline=offline)
        return _state(o)

    job = s.jobs.submit("inventory", "Resolve the inventory", run)
    return {"job": job.summary()}


def _piece_dict(p) -> dict:
    return {"id": p.id, "title": p.title, "reference": p.reference, "status": p.status,
            "assay": p.primary_assay, "modalities": list(p.modalities),
            "accessions": [{"id": a.id, "kind": a.kind} for a in p.accessions],
            "facets": dict(p.facets), "context": p.context, "genes": dict(p.genes),
            "perturbation": dict(p.perturbation), "panel": p.panel, "formats": list(p.formats),
            "access": p.access, "priority": p.priority, "priority_reason": p.priority_reason,
            "expected": {k: v for k, v in p.expected.items() if not k.endswith("_text")},
            "notes": p.notes, "row": dict(p.row), "source": p.source, "local": list(p.local), "via": p.via}


def piece(req):
    """One piece in full: what its row says, where it is, how it was resolved."""
    o = _orch(req.session)
    pid = req.arg("id") or ""
    with _LOCK:
        p = o.pieces.get(pid)
        if p is None:
            raise HTTPError(404, f"no piece {pid}")
        ids = list(o.pieces)
        r = (o.resolutions or {}).get(pid)
        out = _piece_dict(p)
        out["index"], out["n"] = ids.index(pid), len(ids)
        out["prev"] = ids[ids.index(pid) - 1] if ids.index(pid) > 0 else None
        out["next"] = ids[ids.index(pid) + 1] if ids.index(pid) + 1 < len(ids) else None
        out["resolution"] = None if r is None else {
            "status": r.status, "route_kind": r.route_kind, "route_url": r.route_url, "bytes": r.bytes,
            "cost_usd": r.cost_usd, "cost_known": r.cost_known, "needs": r.needs, "note": r.note,
            "via": r.via, "controlled": r.controlled, "local_paths": r.local_paths, "explain": r.explain()}
    return out


def attach(req):
    """You say: this local file is that piece."""
    s = req.session
    piece, path = req.need("piece", "path")
    o = _orch(s)
    p = s.roots.resolve(str(path))
    with _LOCK:
        if piece not in o.pieces:
            raise HTTPError(404, f"no piece {piece}")
        o.attach(piece, p, note=str(body(req).get("note") or ""))
    return _state(o)


def coverage(req):
    """Gene × piece evidence: P protein, X perturbed, x implied, F focus, R measured locally."""
    o = _orch(req.session)
    if not o.pieces:
        raise HTTPError(400, "describe a sheet of datasets first")
    genes = req.list("genes") or None
    with _LOCK:
        cov = o.coverage(genes=genes)
    rows = cov.rows()
    limit = max(1, min(req.int("limit", 400), 5000))
    return {"pieces": cov.pieces, "n_genes": len(cov.genes), "rows": rows[:limit],
            "truncated": len(rows) > limit, "uncovered": cov.uncovered()[:500],
            "unmapped": {k: list(v) for k, v in list(cov.unmapped.items())[:100]},
            "legend": {"P": "protein measured", "X": "perturbed", "x": "implied by a genome-wide screen",
                       "F": "named as a focus", "R": "present in a local matrix"}}


def annotate(req):
    """Write every piece into the catalog and every hole into the library as need-data."""
    o = _orch(req.session)
    b = body(req)
    with _LOCK:
        out = o.annotate(to_catalog=bool(b.get("catalog", True)), to_library=bool(b.get("library", True)))
    return {"annotated": len(out)}


def export(req):
    """The pieces as CSV."""
    import tempfile
    o = _orch(req.session)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "inventory.csv")
        with _LOCK:
            o.to_csv(p)
        with open(p, "rb") as fh:
            data = fh.read()
    return Response(data, "text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="inventory.csv"'})
