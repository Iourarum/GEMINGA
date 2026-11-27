"""Folders, what a file is, trees on a server, and vaults of data too big to move."""
from __future__ import annotations

import os

from ..web import HTTPError
from ._util import body


def register(r):
    r.get("/api/files")(listing)
    r.get("/api/files/roots")(roots)
    r.post("/api/files/roots")(add_root)
    r.delete("/api/files/roots")(remove_root)
    r.get("/api/files/profile")(profile)
    r.get("/api/files/convert")(convert_plan)
    r.post("/api/files/convert")(convert)
    r.post("/api/remote/tree")(remote_tree)
    r.post("/api/vault/scan")(vault_scan)
    r.get("/api/vault")(vault_find)


def convert_plan(req):
    """What converting a CSV, TSV or Arrow IPC file to Parquet would do: the target beside it,
    whether that exists, the delimiter, the memory a block takes."""
    from .. import convert as cv
    path = req.arg("path")
    if not path:
        raise HTTPError(400, "missing path")
    return cv.plan(req.session, path, req.arg("out"), req.int("block"))


def convert(req):
    """Write a CSV, TSV or Arrow IPC file as Parquet beside it, streamed in blocks, as a job;
    with open=true the Parquet opens as a dataset when it is written."""
    from .. import convert as cv
    s = req.session
    b = body(req)
    path = b.get("path")
    if not path:
        raise HTTPError(400, "missing path")
    block = int(b["block"]) if b.get("block") else None          # bytes per block (tests, tuning)
    p = cv.plan(s, str(path), b.get("out"), block)
    if p["exists"] and not b.get("overwrite"):
        raise HTTPError(409, f"{p['out']} exists; tick overwrite to replace it, or open it")
    want_open = bool(b.get("open"))

    def run(job):
        job.step(0.0, f"reading {os.path.basename(p['source'])}")
        out = cv.to_parquet(s, p["source"], p["out"], bool(b.get("overwrite")), job=job, block=block)
        if want_open:
            ds, j = s.open(out["out"], kind="parquet")
            out["dataset"] = ds.report()
        try:
            s.file_index.note(out["out"])
        except Exception:
            pass
        return out

    job = s.jobs.submit("convert", f"Convert {os.path.basename(p['source'])} to Parquet", run,
                        meta={"path": p["source"], "out": p["out"]})
    return {"job": job.summary(), "plan": p}


def listing(req):
    """A folder under the roots: entries with size, date and a guess at what each holds."""
    s = req.session
    path = req.arg("path") or (s.roots.roots[0] if s.roots.roots else None)
    if not path:
        raise HTTPError(400, "no folders configured; add one under Settings")
    out = s.roots.listing(path, show_hidden=req.bool("hidden"))
    out["roots"] = s.roots.roots
    return out


def roots(req):
    """The folders this interface may read and write under."""
    return {"roots": req.session.roots.roots}


def add_root(req):
    """Allow another folder. It must exist; it is remembered in the settings."""
    s = req.session
    (path,) = req.need("path")
    p = os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))
    if not os.path.isdir(p):
        raise HTTPError(404, f"{path} is not a folder on the server")
    if p not in s.settings.roots:
        s.settings.roots.append(p)
        s.settings.save()
    s.roots.set(s.settings.roots)
    return {"roots": s.roots.roots}


def remove_root(req):
    """Stop allowing a folder (datasets already open from it stay open)."""
    s = req.session
    path = req.arg("path") or body(req).get("path")
    if not path:
        raise HTTPError(400, "missing path")
    p = os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))
    keep = [r for r in s.settings.roots if os.path.realpath(r) != p]
    if len(keep) == len(s.settings.roots):
        raise HTTPError(404, f"{path} is not one of the folders")
    s.settings.roots = keep
    s.settings.save()
    s.roots.set(keep)
    return {"roots": s.roots.roots}


def profile(req):
    """What a file is: format, molecule, assay hypotheses and the evidence for each."""
    import geminga as g
    s = req.session
    path = req.arg("path")
    if not path:
        raise HTTPError(400, "missing path")
    target = path if "://" in path else s.roots.resolve(path)
    p = g.profile(target, scan_content=req.bool("content", True), fetch_page=req.bool("page", False))
    d = p.to_dict()
    d["explain"] = p.explain()
    d["discriminating"] = len(p.discriminating_evidence)
    return d


def remote_tree(req):
    """List a remote tree (FTP or HTTP index) in the background: files, sizes, types."""
    import geminga as g
    s = req.session
    b = body(req)
    url = str(b.get("url") or "").strip()
    if "://" not in url:
        raise HTTPError(400, "give an ftp:// or http(s):// address")
    depth = int(b.get("max_depth") or 6)
    include = b.get("include") or None

    def run(job):
        job.step(None, f"listing {url}")
        entries = g.list_tree(url, max_depth=depth, include=include)
        job.step(0.9, f"{len(entries)} files")
        summ = g.summarise_tree(entries)
        rows = [{"url": e.url, "path": e.path, "size": e.size, "ext": e.ext,
                 "modify": e.modify} for e in entries[:5000]]
        return {"url": url, "files": summ["files"], "bytes": summ["bytes"],
                "by_type": [{"ext": e, "files": n, "bytes": by} for e, n, by in summ["by_type"]],
                "entries": rows, "truncated": len(entries) > 5000}

    job = s.jobs.submit("remote-tree", f"List {url}", run, meta={"url": url})
    return {"job": job.summary()}


def vault_scan(req):
    """Walk a folder as a vault — every dataset under it, optionally profiled — in the background."""
    import geminga as g
    s = req.session
    b = body(req)
    root = s.roots.resolve(str(b.get("root") or ""))
    do_profile = bool(b.get("profile", False))

    def run(job):
        job.step(None, f"scanning {root}")
        v = g.vault(root)
        v.scan(profile=do_profile, rescan=bool(b.get("rescan", False)))
        try:
            v.save()
        except OSError:
            pass
        return _vault_rows(v, "")

    job = s.jobs.submit("vault-scan", f"Scan {os.path.basename(root) or root}", run,
                        meta={"root": root})
    return {"job": job.summary()}


def vault_find(req):
    """Members of a scanned vault matching a needle, an assay or a format."""
    import geminga as g
    s = req.session
    root = s.roots.resolve(req.arg("root") or "")
    v = g.vault(root)
    return _vault_rows(v, req.arg("q") or "", req.arg("assay") or "", req.arg("format") or "")


def _vault_rows(v, needle: str, assay: str = "", fmt: str = "") -> dict:
    members = v.find(needle, assay=assay, fmt=fmt)
    return {"root": v.root, "total_bytes": int(v.total_bytes()), "n": len(members),
            "members": [{"path": m.path, "abspath": v.abspath(m.path), "bytes": m.bytes,
                         "mtime": m.mtime, "format": m.format, "assay": m.assay,
                         "assay_confidence": m.assay_confidence, "molecule": m.molecule,
                         "confident": m.confident, "profiled": m.profiled, "note": m.note}
                        for m in members[:5000]]}
