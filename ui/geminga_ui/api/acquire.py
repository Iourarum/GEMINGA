"""Getting data: price every route to an accession, peek before you pay, fetch on purpose."""
from __future__ import annotations

import dataclasses

from ..web import HTTPError
from ._util import body


def register(r):
    r.get("/api/acquire/classify")(classify)
    r.get("/api/acquire/tools")(tools)
    r.post("/api/acquire/plan")(plan)
    r.post("/api/acquire/peek")(peek)
    r.post("/api/acquire/fetch")(fetch)
    r.post("/api/acquire/transfer")(transfer)


def _route(r) -> dict:
    d = dataclasses.asdict(r)
    d.update({"metered": r.metered, "cost_known": r.cost_known, "cost_usd": r.cost_usd,
              "cost_estimate": r.cost_estimate, "available": r.available})
    return d


def _plan(p) -> dict:
    best = p.best
    return {"accession": p.accession, "kind": p.kind, "files": p.files,
            "total_bytes": p.total_bytes, "streamable": p.streamable,
            "cheapest_cost": p.cheapest_cost, "explain": p.explain(),
            "best": _route(best) if best else None,
            "routes": [_route(r) for r in p.routes]}


def classify(req):
    """What kind of accession this is (SRR, GSE, PRJNA, E-MTAB, a DOI, a URL…)."""
    import geminga as g
    a = (req.arg("accession") or "").strip()
    if not a:
        raise HTTPError(400, "missing accession")
    return {"accession": a, "kind": g.classify(a)}


def tools(req):
    """Transfer tools installed here (ascp, s5cmd, prefetch, aws, aria2c, wget…) and the Aspera key."""
    from ..transfer import aspera_key, tools as all_tools
    have = all_tools()
    return {"tools": [{"name": k, **d} for k, d in have.items()], "aspera_key": aspera_key()}


def plan(req):
    """Price every route to each accession (resolving online unless offline=true), in the background."""
    import geminga as g
    s = req.session
    b = body(req)
    acc = b.get("accessions") or []
    if isinstance(acc, str):
        acc = [a for a in acc.replace(",", " ").split() if a]
    acc = list(dict.fromkeys(a.strip() for a in acc if a.strip()))
    if not acc:
        raise HTTPError(400, "give at least one accession")
    offline = bool(b.get("offline", False))

    def run(job):
        out = {}
        for i, a in enumerate(acc):
            job.step(i / len(acc), f"pricing {a}")
            p = g.plan_many([a], offline=offline)[a]
            out[a] = _plan(p)
        return {"plans": out}

    job = s.jobs.submit("acquire", f"Price {len(acc)} accession(s)", run, meta={"accessions": acc})
    return {"job": job.summary()}


def peek(req):
    """Read the first few hundred KB of a remote file and say what it looks like."""
    import geminga as g
    s = req.session
    b = body(req)
    target = str(b.get("target") or "").strip()
    if not target:
        raise HTTPError(400, "missing target (an accession or a URL)")
    n = str(b.get("n_bytes") or "512KB")

    def run(job):
        job.step(None, f"peeking at {target}")
        return g.peek(target, n_bytes=n)

    job = s.jobs.submit("peek", f"Peek {target}", run)
    return {"job": job.summary()}


def _dest(s, b) -> str:
    return s.roots.resolve(str(b.get("dest") or s.roots.roots[0]), must_exist=True)


def transfer(req):
    """Every file of one route to an accession: built and shown (the default), or moved as a
    job with progress, a stop and MD5 checks when `confirm` is true."""
    import geminga as g
    from .. import transfer as tr
    s = req.session
    b = body(req)
    acc = str(b.get("accession") or "").strip()
    if not acc:
        raise HTTPError(400, "missing accession")
    kind = str(b.get("kind") or "").strip() or None
    dest = _dest(s, b)
    threads = max(1, min(int(b.get("threads") or 4), 16))
    go = bool(b.get("confirm", False))

    def build(job):
        job.step(None, f"pricing {acc}")
        p = g.plan_many([acc])[acc]
        try:
            return tr.build(p, kind, dest, threads)
        except ValueError as e:
            raise HTTPError(400, str(e))

    if not go:
        job = s.jobs.submit("fetch", f"Plan fetch {acc}", build, meta={"accession": acc, "dest": dest, "kind": kind})
        return {"job": job.summary()}

    def move(job):
        spec = build(job)
        if spec["blockers"]:
            raise RuntimeError("; ".join(spec["blockers"]))
        job.meta.update({"folder": spec["folder"], "files": len(spec["files"]), "bytes": spec["bytes"], "kind": spec["kind"]})
        out = tr.run(job, spec)
        out["spec"] = {k: spec[k] for k in ("kind", "commands", "bytes")}
        return out

    job = s.jobs.submit("transfer", f"Fetch {acc}" + (f" by {kind}" if kind else ""), move, long=True,
                        meta={"accession": acc, "dest": dest, "kind": kind})
    return {"job": job.summary()}


def fetch(req):
    """The command that would move the bytes (dry run, the default), or run it when confirmed."""
    import geminga as g
    s = req.session
    b = body(req)
    acc = str(b.get("accession") or "").strip()
    if not acc:
        raise HTTPError(400, "missing accession")
    dest = s.roots.resolve(str(b.get("dest") or s.roots.roots[0]), must_exist=True)
    dry = not bool(b.get("confirm", False))

    def run(job):
        job.step(None, ("planning " if dry else "fetching ") + acc)
        return g.fetch(acc, dest=dest, dry_run=dry, threads=int(b.get("threads") or 4))

    job = s.jobs.submit("fetch", ("Plan fetch " if dry else "Fetch ") + acc, run,
                        meta={"accession": acc, "dest": dest, "dry_run": dry})
    return {"job": job.summary()}
