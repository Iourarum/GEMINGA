"""Background jobs: what is running, what finished, and a way to stop one."""
from __future__ import annotations


def register(r):
    r.get("/api/jobs")(list_jobs)
    r.get("/api/jobs/{jid}")(get)
    r.delete("/api/jobs/{jid}")(cancel)


def list_jobs(req):
    """Every job this server remembers, newest first."""
    return {"jobs": req.session.jobs.list()}


def get(req):
    """One job, with its result and log."""
    return req.session.jobs.get(req.params["jid"]).summary(with_result=True)


def cancel(req):
    """Ask a job to stop at its next step (readers give their leases back cleanly)."""
    j = req.session.jobs.get(req.params["jid"])
    j.cancel()
    return j.summary()
