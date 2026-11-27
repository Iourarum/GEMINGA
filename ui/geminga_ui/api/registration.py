"""Registration between two scans: find the transform, keep it with the pair, give it back."""
from __future__ import annotations

from .. import register as rg
from ..web import HTTPError, Response
from ._util import body


def register(r):
    r.post("/api/register")(start)
    r.get("/api/registrations")(listing)
    r.get("/api/registrations/link")(link)
    r.get("/api/registrations/{rid}")(one)
    r.delete("/api/registrations/{rid}")(remove)
    r.get("/api/registrations/{rid}/itk")(itk)


def _vol(req, did, what):
    if not did:
        raise HTTPError(400, f"missing {what}: an open volume")
    try:
        ds = req.session.get(str(did))
    except KeyError:
        raise HTTPError(404, f"no open dataset {did}")
    if ds.family != "volume":
        raise HTTPError(400, f"{ds.name} is not a volume")
    return ds


def start(req):
    """Register `moving` to `fixed` (two open volumes) as a job: `kind` rigid (default) or
    affine, `metric` nmi (default; any two sequences) or ncc (the same sequence). The job's
    result is the transform kept: `x_moving = T · x_fixed`, in millimetres."""
    b = body(req)
    fixed = _vol(req, b.get("fixed"), "fixed")
    moving = _vol(req, b.get("moving"), "moving")
    kind = str(b.get("kind") or "rigid")
    metric = str(b.get("metric") or "nmi")
    if kind not in rg.KINDS or metric not in rg.METRICS:
        raise HTTPError(400, f"kind is one of {', '.join(rg.KINDS)}; metric one of {', '.join(rg.METRICS)}")
    if fixed.id == moving.id:
        raise HTTPError(400, "pick two different scans")
    job = req.session.jobs.submit(
        "register", f"Register {moving.name} to {fixed.name}",
        lambda job: rg.register(req.session, fixed, moving, kind=kind, metric=metric, job=job),
        meta={"fixed": fixed.id, "moving": moving.id})
    return {"job": job.summary()}


def _key_of(req, did):
    ds = _vol(req, did, "dataset")
    from geminga.selections import dataset_key
    return dataset_key(ds.target).get("key")


def listing(req):
    """The transforms kept, newest first; with `dataset`, those that involve that scan."""
    did = req.arg("dataset")
    key = _key_of(req, did) if did else req.arg("key")
    return {"registrations": req.session.registrations.all(key)}


def link(req):
    """The transform taking scan `a`'s millimetres to scan `b`'s from what is kept: a
    registration between them either way round, or through a scan both were registered to;
    `matrix` is null when there is none (their affines alone relate them)."""
    ka, kb = _key_of(req, req.arg("a")), _key_of(req, req.arg("b"))
    hit = req.session.registrations.link(ka, kb)
    if hit is None:
        return {"matrix": None, "how": "affines", "registrations": []}
    T, how, ids = hit
    return {"matrix": [[round(float(x), 8) for x in row] for row in T], "how": how, "registrations": ids}


def one(req):
    """One transform kept, with how well the two scans agreed before and after."""
    return req.session.registrations.get(req.params["rid"])


def remove(req):
    """Forget a transform: the scans go back to being related by their affines."""
    req.session.registrations.delete(req.params["rid"])
    return {"deleted": req.params["rid"]}


def itk(req):
    """The transform as an ITK transform file (LPS, fixed to moving), for ANTs or ITK-SNAP."""
    rec = req.session.registrations.get(req.params["rid"])
    name = f"{rec['moving'].get('name') or 'moving'}_to_{rec['fixed'].get('name') or 'fixed'}"
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)[:120]
    return Response(rg.itk_text(rec).encode(), "text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{safe}.txt"'})
