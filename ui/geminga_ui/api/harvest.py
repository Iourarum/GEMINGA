"""Handing regions to other tools: a harvest folder of Parquet/Arrow files and a manifest."""
from __future__ import annotations

import os

from ..web import HTTPError
from ._util import body, dataset


def register(r):
    r.get("/api/harvest")(manifest)
    r.post("/api/datasets/{id}/harvest")(add)


def manifest(req):
    """What a harvest folder holds: every region, its source window, format and readers."""
    import geminga as g
    s = req.session
    path = s.roots.resolve(req.arg("path") or "")
    if not os.path.isdir(path):
        raise HTTPError(404, f"{path} is not a folder")
    h = g.harvest(path)
    m = h.manifest()
    try:
        m["verify"] = h.verify()
    except Exception as e:
        m["verify"] = {"error": f"{type(e).__name__}: {e}"}
    return m


def add(req):
    """Write a window of this dataset (default: where it is now) into a harvest folder."""
    import geminga as g
    s = req.session
    ds = dataset(req)
    b = body(req)
    dest = s.roots.resolve(str(b.get("path") or ""), must_exist=False)
    name = str(b.get("name") or "").strip()
    if not name:
        raise HTTPError(400, "name the region")
    fmt = str(b.get("format") or "parquet")
    if fmt not in g.FORMATS:
        raise HTTPError(400, f"format is one of {', '.join(g.FORMATS)}")
    with ds.lock:
        win = b.get("window") or list(ds.view.window)
        level = {}
        if ds.nav is not None and ds.nav.loaded_rung is not None:
            level["rung"] = ds.nav.loaded_rung
        genes = getattr(ds.view, "genes", None)

    def run(job):
        job.step(None, f"writing {name}")
        os.makedirs(dest, exist_ok=True)
        if ds.kind == "remote-gef":
            v = g.open_remote_gef(ds.target, ds.cell.budget)
        else:
            v = g.view(ds.target, budget=ds.cell.budget)
        try:
            v.select(*[int(round(float(x))) for x in win])
            if "rung" in level and hasattr(v, "use_bin"):
                v.use_bin(level["rung"])
            if genes and hasattr(v, "select_genes"):
                v.select_genes(genes)
            h = g.harvest(dest)
            roi = h.add(v, name, fmt=fmt, targets=list(b.get("targets") or []),
                        note=str(b.get("note") or ""), overwrite=bool(b.get("overwrite")))
            h.write_manifest()
        finally:
            v.close()
        import dataclasses
        return {"region": dataclasses.asdict(roi), "path": dest}

    job = s.jobs.submit("harvest", f"Harvest {name}", run, meta={"dataset": ds.id, "path": dest})
    return {"job": job.summary()}
