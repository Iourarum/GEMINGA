"""Open, describe, price, park, resize and close datasets."""
from __future__ import annotations

from ..web import HTTPError
from ._util import body, dataset, frame_response, size_arg


def register(r):
    r.get("/api/datasets")(list_datasets)
    r.post("/api/datasets")(open_dataset)
    r.get("/api/datasets/{id}")(describe)
    r.delete("/api/datasets/{id}")(close)
    r.post("/api/datasets/{id}/park")(park)
    r.post("/api/datasets/{id}/resume")(resume)
    r.post("/api/datasets/{id}/resize")(resize)
    r.get("/api/datasets/{id}/cost")(cost)
    r.get("/api/datasets/{id}/overview")(overview)


def list_datasets(req):
    """Every dataset this server holds, with its slice and state."""
    s = req.session
    return {"datasets": s.list(), "default_slice": s.default_slice()}


def open_dataset(req):
    """Reserve a slice and open a file, a URL (GEF or Parquet) or a Hub id. Opening runs as a
    job; the dataset is listed at once, as `declared`, and becomes `open` when the job ends."""
    s = req.session
    b = body(req)
    target = b.get("target") or b.get("path")
    if not target:
        raise HTTPError(400, "missing target: a path, a URL or a Hub id")
    if b.get("reuse", True):
        hit = s.find_open(s.classify(target, b.get("kind"))[0])
        if hit is not None:
            return {"dataset": hit.report(), "job": None, "reused": True}
    ram = size_arg(b["ram"], "ram") if b.get("ram") else None
    origin = b.get("image_origin") or (0, 0)
    ds, job = s.open(target, kind=b.get("kind"), name=b.get("name"), ram=ram,
                     note=str(b.get("note") or ""), image=b.get("image"),
                     image_scale=float(b.get("image_scale") or 1.0),
                     image_origin=(float(origin[0]), float(origin[1])),
                     open_kw=b.get("open_kw") or None)
    return {"dataset": ds.report(), "job": job.summary()}


def describe(req):
    """Everything about one dataset: extent, levels, columns or shape, its key in the journal."""
    return dataset(req).describe()


def close(req):
    """Close a dataset and give its slice back to the workspace."""
    req.session.close(req.params["id"])
    return {"closed": req.params["id"]}


def park(req):
    """Close the reader but keep the place; `release` (default) gives the slice back too."""
    b = body(req)
    req.session.park(req.params["id"], release=bool(b.get("release", True)))
    return dataset(req).report()


def resume(req):
    """Reopen a parked dataset where it was, taking its slice back first."""
    req.session.resume(req.params["id"])
    return dataset(req).report()


def resize(req):
    """Give a dataset a different slice, keeping its place. All or nothing."""
    (ram,) = req.need("ram")
    return req.session.resize(req.params["id"], size_arg(ram, "ram"))


def cost(req):
    """What loading a window at a zoom would take — reads nothing."""
    ds = dataset(req)
    w = req.window("window")
    z = req.int("zoom")
    return ds.cost(w, z)


def overview(req):
    """A level-of-detail summary of the current window (or, with full=1, of the whole
    dataset: a minimap, a volume's projections), as a frame of arrays."""
    ds = dataset(req)
    n = max(8, min(req.int("n", 256), 1024))
    meta, arrays = ds.overview(n, full=req.bool("full"))
    return frame_response(req, meta, arrays)
