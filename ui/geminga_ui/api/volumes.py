"""Volumes in scanner space: the lesions of a mask, a mask over its scan, studies of one
subject's scans, and what changed between two timepoints of a mask."""
from __future__ import annotations

from .. import volumes as vx
from ..web import HTTPError
from ._util import body, dataset, frame_response


def register(r):
    r.get("/api/datasets/{id}/volume/components")(components)
    r.get("/api/datasets/{id}/volume/overlay")(overlay)
    r.get("/api/datasets/{id}/volume/resample")(resample)
    r.get("/api/datasets/{id}/volume/lesions")(lesions)
    r.get("/api/study")(study)
    r.get("/api/study/candidates")(candidates)
    r.post("/api/study/open")(open_study)
    r.get("/api/study/changes")(changes)


def _volume(req, name="id"):
    ds = dataset(req) if name == "id" else _other(req, name)
    if ds.family != "volume":
        raise HTTPError(400, f"{ds.name} is not a volume")
    return ds


def _other(req, arg):
    did = req.arg(arg)
    if not did:
        raise HTTPError(400, f"missing {arg}: an open volume")
    try:
        return req.session.get(did)
    except KeyError:
        raise HTTPError(404, f"no open dataset {did}")


def components(req):
    """The connected pieces of a mask (26-connectivity): the voxels above `above` (default 0) or
    equal to `label`, largest first, each with its size in voxels and mm³, a voxel inside it,
    its centroid, its box and where it is in scanner millimetres."""
    ds = _volume(req)
    label = req.float("label")
    return vx.components(ds, above=req.float("above") or 0.0, label=label,
                         min_voxels=max(1, req.int("min_voxels", 1)),
                         limit=max(1, min(req.int("limit", 500), 2000)))


def overlay(req):
    """Mask `from` on one slice of this volume (`axis`, `index`), at the base slice's `stride`:
    the same grid read straight across, another grid sampled through both affines, and through
    `transform` (16 numbers, this volume's millimetres to the mask's) when given."""
    base = _volume(req)
    mask = _volume(req, "from")
    axis, index = req.int("axis", 0), req.int("index")
    if index is None:
        raise HTTPError(400, "missing index")
    meta, arrays = vx.overlay_slice(base, mask, axis, index, max(1, req.int("stride", 1)),
                                    transform=req.arg("transform"))
    return frame_response(req, meta, arrays)


def resample(req):
    """Scan `from` on one slice of this volume (`axis`, `index`, `stride`), trilinear, through
    both affines and `transform` (16 numbers, this volume's millimetres to the other's): the
    other timepoint of a flicker."""
    base = _volume(req)
    src = _volume(req, "from")
    axis, index = req.int("axis", 0), req.int("index")
    if index is None:
        raise HTTPError(400, "missing index")
    meta, arrays = vx.resample_slice(base, src, axis, index, max(1, req.int("stride", 1)),
                                     transform=req.arg("transform"))
    return frame_response(req, meta, arrays)


def lesions(req):
    """Every lesion of this mask measured, largest first: size, place, principal axes, surface,
    sphericity, the nearest other lesion, and — for each open volume in `scans` (ids, comma
    separated) — the intensity in and around it (`ring_mm`, default 2). `format=csv` gives the
    table as CSV."""
    from .. import lesions as lx
    from ..web import Response
    ds = _volume(req)
    scans = []
    for sid in [x for x in (req.arg("scans") or "").split(",") if x.strip()]:
        try:
            sd = req.session.get(sid.strip())
        except KeyError:
            raise HTTPError(404, f"no open dataset {sid}")
        if sd.family != "volume":
            raise HTTPError(400, f"{sd.name} is not a volume")
        with sd.lock:
            seq = getattr(sd.view.vol, "sequence", None) or sd.name
        if any(q == seq for q, _ in scans):
            seq = f"{seq}_{len(scans) + 1}"
        scans.append((seq, sd))
    ring = req.float("ring_mm")
    res = lx.measure(ds, scans, above=req.float("above") or 0.0, label=req.float("label"),
                     ring_mm=lx.RING_MM if ring is None else ring)
    if (req.arg("format") or "").lower() == "csv":
        stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in ds.name.split(".")[0])
        return Response(lx.lesions_csv(res).encode(), "text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{stem}_lesions.csv"'})
    return res


def study(req):
    """The study a scan or a folder belongs to: subjects, their sessions and the sequences of
    each (FLAIR, T1w, T2w, masks…), with which scans are open."""
    path = req.arg("path")
    if not path:
        raise HTTPError(400, "missing path: a scan or a folder")
    return vx.study_of(req.session, path)


def candidates(req):
    """Folders under the roots that hold a study (several subjects, or one at several
    timepoints), from the file index, shallowest first."""
    return {"studies": vx.study_candidates(req.session), "index": req.session.file_index.summary()}


def open_study(req):
    """Open one subject's scans — all of them, or the sessions and sequences named — each with
    a slice sized from its header."""
    b = body(req)
    root, subject = b.get("root"), b.get("subject")
    if not root or not subject:
        raise HTTPError(400, "give root (the study's folder) and subject")
    return vx.open_study(req.session, str(root), str(subject), b.get("sessions") or None,
                         b.get("sequences") or None)


def changes(req):
    """Lesions matched between two masks (`a` earlier, `b` later) by overlap: new, gone,
    persisting, merged or split, and enlarging, shrinking or stable by `grow_pct` (default 50)
    per cent and `grow_mm3` (default 10) mm³; on different grids, or through `transform`
    (16 numbers, a's millimetres to b's), compared both ways."""
    a = _volume(req, "a")
    b = _volume(req, "b")
    return vx.lesion_changes(a, b, transform=req.arg("transform"),
                             grow_pct=_num(req, "grow_pct", 50.0), grow_mm3=_num(req, "grow_mm3", 10.0))


def _num(req, name, default):
    v = req.float(name)
    if v is None:
        return default
    if not v >= 0:
        raise HTTPError(400, f"{name} must be zero or more")
    return float(v)
