"""Look inside a dataset, the way `head` and `tail` look at a text file: its first or last
records, shaped to what it is."""
from __future__ import annotations

from ..peek import MAX_N, _looks_like_accession, peek as _peek
from ..web import HTTPError

#: what one look may hold at once: a corner's entries, a picture, a table
PEEK_LEASE = 192 << 20


def register(r):
    r.get("/api/peek")(look)


def look(req):
    """The head or tail of a dataset (path, URL or accession): cells, genes, counts, spots, rows, reads."""
    from geminga.view import _Hold
    s = req.session
    target = (req.arg("path") or req.arg("target") or "").strip()
    if not target:
        raise HTTPError(400, "missing path (a file or folder under your folders, a URL, or an accession)")
    end = (req.arg("end") or "head").lower()
    if end not in ("head", "tail"):
        raise HTTPError(400, "end is head or tail")
    n = req.int("n", 10)
    if n is None or n < 1 or n > MAX_N:
        raise HTTPError(400, f"n is a number of records from 1 to {MAX_N}")
    part = req.arg("part") or req.arg("sheet") or None
    budget = getattr(getattr(s, "ws", None), "budget", None)
    if "://" in target or _looks_like_accession(target):
        def run(job):
            job.step(None, f"reading {target} where it sits")
            with _Hold(budget, "ram", PEEK_LEASE):
                return _peek(s, target, end, n, part)
        job = s.jobs.submit("peek", f"Look inside {target}", run, meta={"target": target, "end": end})
        return {"job": job.summary()}
    with _Hold(budget, "ram", PEEK_LEASE):
        return _peek(s, target, end, n, part)
