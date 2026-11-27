"""Many datasets at once: bulk actions, slices, the remembered list, and projects."""
from __future__ import annotations

import dataclasses
import os

from ..web import HTTPError
from ._util import body, dataset, size_arg


def register(r):
    r.get("/api/workspace")(summary)
    r.post("/api/workspace/bulk")(bulk)
    r.post("/api/workspace/open")(open_many)
    r.post("/api/workspace/rebalance")(rebalance)
    r.post("/api/workspace/park-idle")(park_idle)
    r.get("/api/workspace/saved")(saved)
    r.post("/api/workspace/restore")(restore)
    r.post("/api/datasets/{id}/meta")(meta)
    r.get("/api/projects")(projects)
    r.post("/api/projects")(define_project)
    r.post("/api/projects/active")(set_active)
    r.get("/api/projects/{name}")(project)


def summary(req):
    """How many datasets are open, resident and parked; the slice a new one would get; the
    policy; what the last run left open."""
    return req.session.workspace_summary()


def _ids(req, b) -> list:
    ids = b.get("ids")
    if ids == "all":
        return list(req.session.datasets)
    if not isinstance(ids, list) or not ids:
        raise HTTPError(400, "ids must be a list of dataset ids, or \"all\"")
    return [str(i) for i in ids]


def bulk(req):
    """One action on many datasets: park, resume, close, resize (ram), project (project), pin,
    unpin. Each dataset is tried; the answer says which failed and why."""
    b = body(req)
    action = str(b.get("action") or "")
    kw = {}
    if action == "resize":
        kw["ram"] = size_arg(b.get("ram"), "ram")
    if action == "project":
        kw["project"] = str(b.get("project") or "")
    if action == "park":
        kw["release"] = bool(b.get("release", True))
    out = req.session.bulk(action, _ids(req, b), **kw)
    out["datasets"] = req.session.list()
    return out


def open_many(req):
    """Open a list of targets at once. Those there is room for are opened; the rest are listed
    parked, costing nothing until they are looked at. `parked`: true for all, false for none."""
    b = body(req)
    targets = b.get("targets")
    if not isinstance(targets, list) or not targets:
        raise HTTPError(400, "targets must be a list of paths, URLs or {target, kind, name, ram}")
    if len(targets) > 500:
        raise HTTPError(400, "at most 500 datasets in one request")
    out = req.session.open_many(targets, project=b.get("project"), parked=b.get("parked"))
    out["datasets"] = req.session.list()
    return out


def rebalance(req):
    """New slices for the resident datasets (or `ids`) in one step: `equal` shares, or `fit`
    (one and a half times each one's peak use)."""
    b = body(req)
    ids = b.get("ids") if isinstance(b.get("ids"), list) else None
    out = req.session.rebalance(str(b.get("mode") or "equal"), ids)
    out["datasets"] = req.session.list()
    return out


def park_idle(req):
    """Park every dataset not used for `minutes` (default 10). Pinned ones stay."""
    b = body(req)
    ids = req.session.park_idle(float(b.get("minutes", 10)), keep=b.get("keep") or ())
    return {"parked": ids, "datasets": req.session.list()}


def saved(req):
    """What the last run left open, and which of it can be brought back."""
    return req.session.saved_state()


def restore(req):
    """Bring back what the last run left open, every dataset parked at its place."""
    b = body(req)
    out = req.session.restore_state(b.get("targets") or None)
    out["datasets"] = req.session.list()
    return out


def meta(req):
    """Rename a dataset, change its project or note, pin it (a pinned dataset is never parked
    to make room)."""
    ds = dataset(req)
    b = body(req)
    if "name" in b and str(b["name"]).strip():
        ds.name = str(b["name"]).strip()[:200]
    if "note" in b:
        ds.note = str(b["note"])[:2000]
    if "pinned" in b:
        ds.pinned = bool(b["pinned"])
    if "project" in b:
        req.session.assign_project(ds, str(b["project"] or ""))
    req.session.bus.publish("dataset", {"event": "meta", "id": ds.id, "name": ds.name})
    req.session.save_state()
    return ds.report()


# ---- projects ----------------------------------------------------------------------------------

def _projects(s) -> dict:
    """Projects from three places, merged: defined in the catalog, read for in the journal,
    and set on a dataset that is open now."""
    out: dict = {}

    def slot(name):
        return out.setdefault(name, {"name": name, "description": "", "created": 0, "catalog": [],
                                     "datasets": [], "n": 0, "bytes": 0, "notes": 0, "first": 0,
                                     "last": 0, "open": []})
    try:
        for name, d in s.catalog.projects().items():
            p = slot(name)
            p["description"] = d.get("description", "")
            p["created"] = d.get("created", 0)
            p["catalog"] = list(d.get("datasets", []))
            p.update({k: v for k, v in d.items()
                      if k not in ("name", "description", "created", "datasets")})
    except Exception:
        pass
    try:
        for name, t in s.journal().projects().items():
            if not name:
                continue
            p = slot(name)
            d = t.to_dict()
            p.update({k: d[k] for k in ("n", "bytes", "notes", "first", "last", "sessions")})
            p["datasets"] = [{**x, "name": os.path.basename(x["path"]) or x["path"]}
                             for x in d["datasets"]]
    except Exception:
        pass
    for ds in s.datasets.values():
        if ds.project:
            slot(ds.project)["open"].append(ds.id)
    if s.settings.project:
        slot(s.settings.project)
    return out


def projects(req):
    """Every project: its description, the datasets cataloged in it, what was read for it and
    when, and which of its datasets are open now. `active` is the one reads are filed under."""
    s = req.session
    rows = sorted(_projects(s).values(), key=lambda p: (-(p["last"] or p["created"] or 0), p["name"]))
    for p in rows:
        p["n_datasets"] = len({*p["catalog"], *(d["key"] for d in p["datasets"])}) \
            if not p["datasets"] else max(len(p["datasets"]), len(p["catalog"]))
    return {"active": s.settings.project, "projects": rows}


def define_project(req):
    """Name a project and say what it is for (or change its description)."""
    b = body(req)
    name = str(b.get("name") or "").strip()
    if not name:
        raise HTTPError(400, "a project needs a name")
    if len(name) > 80 or any(c in name for c in "\n\r\t/"):
        raise HTTPError(400, "a project name is one line of at most 80 characters, without /")
    extra = {k: str(b[k]) for k in ("root", "lead") if b.get(k)}
    req.session.catalog.define_project(name, str(b.get("description") or ""), **extra)
    if b.get("activate"):
        req.session.set_project(name)
    return {"project": _projects(req.session)[name], "active": req.session.settings.project}


def set_active(req):
    """File every read from now on under this project ('' for none)."""
    b = body(req)
    return {"active": req.session.set_project(b.get("name"))}


def project(req):
    """One project, with the catalog entries in it."""
    s = req.session
    name = req.params["name"]
    all_ = _projects(s)
    if name not in all_:
        raise HTTPError(404, f"no project {name}")
    p = all_[name]
    p["entries"] = [dataclasses.asdict(e) for e in s.catalog.in_project(name)]
    return p
