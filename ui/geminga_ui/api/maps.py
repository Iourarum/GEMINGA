"""The point-cloud map: frames, the price of the next one, genes, rasters, morphology."""
from __future__ import annotations

import os

from ..web import HTTPError
from ._util import body, dataset, frame_response


def register(r):
    r.get("/api/datasets/{id}/map/estimate")(estimate)
    r.get("/api/datasets/{id}/map/frame")(map_frame)
    r.get("/api/datasets/{id}/map/at")(at)
    r.get("/api/datasets/{id}/map/genes")(genes)
    r.put("/api/datasets/{id}/map/genes")(set_genes)
    r.get("/api/datasets/{id}/map/profile")(profile)
    r.get("/api/datasets/{id}/map/raster")(raster)
    r.get("/api/datasets/{id}/map/morphology")(morphology)
    r.put("/api/datasets/{id}/map/image")(attach_image)
    r.post("/api/datasets/{id}/map/patterns")(patterns)


def _vis(req):
    w = req.window("vis", 4)
    if w is None:
        raise HTTPError(400, "missing vis=x0,x1,y0,y1 (the visible window)")
    return w


def _rung(req):
    """A level the analyst holds (a GEF bin, a GEM zoom); absent, the explorer chooses."""
    return req.int("rung")


def estimate(req):
    """What showing a window would take — the plan the explorer would make (or the level held
    with rung=), its price, and whether memory already covers it. Metadata only; this is the
    budget strip's ghost."""
    return dataset(req).map_estimate(_vis(req), _rung(req))


def map_frame(req):
    """The frame for a visible window: unchanged (no arrays) when memory still covers it,
    else the aggregated bins as a binary frame (x, y, v), raw or bit-packed. rung= holds a
    level instead of the explorer's choice."""
    ds = dataset(req)
    meta, arrays = ds.map_frame(_vis(req), force=req.bool("force"), rung=_rung(req))
    seq = req.int("seq")
    if arrays is None and not meta.get("empty") and (seq is None or meta.get("seq") != seq):
        # the page holds an older frame than the server: send the current one again
        with ds.lock:
            if ds.map_arrays is not None:
                x, y, v = ds.map_arrays
                arrays = [("x", x), ("y", y), ("v", v)]
                meta = dict(meta, reloaded=True)
    return frame_response(req, meta, arrays)


def at(req):
    """The bin (or point) drawn at a world position, and its value."""
    x, y = req.float("x"), req.float("y")
    if x is None or y is None:
        raise HTTPError(400, "missing x or y")
    return dataset(req).map_at(x, y)


def genes(req):
    """Gene names matching a query, most widespread first."""
    return dataset(req).map_genes(req.arg("q") or "", max(1, min(req.int("limit", 50), 500)))


def set_genes(req):
    """Filter the map to genes (an empty list shows every gene's total again)."""
    b = body(req)
    g = b.get("genes") or []
    if isinstance(g, str):
        g = [x.strip() for x in g.split(",") if x.strip()]
    return dataset(req).set_genes(g)


def profile(req):
    """The top genes inside a window, at the finest rung the point cap allows there."""
    w = req.window("window", 4)
    if w is None:
        raise HTTPError(400, "missing window=x0,x1,y0,y1")
    return dataset(req).map_profile(w, max(1, min(req.int("k", 20), 200)))


def raster(req):
    """A square raster of a window (default: the whole chip) — the minimap."""
    w = req.window("window", 4)
    meta, arrays = dataset(req).map_raster(w, max(16, min(req.int("shape", 256), 1024)))
    return frame_response(req, meta, arrays)


def morphology(req):
    """The registered image sampled on the window's grid, as display bytes."""
    w = req.window("window", 4)
    if w is None:
        raise HTTPError(400, "missing window=x0,x1,y0,y1")
    meta, arrays = dataset(req).morphology(w, max(64, min(req.int("shape", 512), 2048)))
    return frame_response(req, meta, arrays)


def attach_image(req):
    """Register a morphology image (ssDNA, H&E) to a map: path, pixels per chip unit, origin."""
    s = req.session
    ds = dataset(req)
    b = body(req)
    path = b.get("image")
    with ds.lock:
        if not path:
            ds.image = None
        else:
            p = s.roots.resolve(str(path))
            if not os.path.isfile(p):
                raise HTTPError(404, f"{path} is not a file")
            ds.image = p
        ds.image_scale = float(b.get("image_scale") or 1.0)
        o = b.get("image_origin") or (0, 0)
        ds.image_origin = (float(o[0]), float(o[1]))
        if ds._morph is not None:
            try:
                ds._morph.close()
            except Exception:
                pass
            ds._morph = None
    return {"image": ds.image, "image_scale": ds.image_scale, "image_origin": list(ds.image_origin)}


def patterns(req):
    """Genes with a spatial pattern: the `top` most widespread genes ranked by Moran's I of their
    share of the reads on a `shape`-square raster of the tissue, as a job (each gene is a
    raster, or for Visium one pass over the matrix for all of them)."""
    from .. import patterns as pt
    s = req.session
    ds = dataset(req)
    if ds.family != "map":
        raise HTTPError(400, f"{ds.name} is not a map")
    b = body(req)
    top = max(2, min(int(b.get("top") or 50), 500))
    shape = max(16, min(int(b.get("shape") or 64), 256))
    key = (top, shape)
    cache = getattr(ds, "_patterns", None)
    if cache and cache.get("key") == key and not b.get("again"):
        return {"job": None, "result": cache["result"]}

    def run(job):
        res = pt.spatially_variable(ds, top, shape, job=job)
        ds._patterns = {"key": key, "result": res}
        return res

    job = s.jobs.submit("patterns", f"Spatial patterns in {ds.name}", run, meta={"dataset": ds.id})
    return {"job": job.summary()}
