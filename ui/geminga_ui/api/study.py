"""A subject over time and a cohort of subjects: aligning the timepoints, measuring and following
the lesions, and the cohort's table. Opening and grouping a study are in `volumes`."""
from __future__ import annotations

from .. import study as st
from ..web import HTTPError, Response
from ._util import body


def register(r):
    r.get("/api/study/alignment")(alignment)
    r.post("/api/study/align")(align)
    r.post("/api/study/lesions")(lesions)
    r.get("/api/study/lesions/{rid}")(lesions_result)
    r.get("/api/study/lesions/{rid}/csv")(lesions_csv)
    r.get("/api/cohort")(cohort)
    r.post("/api/cohort/measure")(cohort_measure)
    r.get("/api/cohort/csv")(cohort_csv)


def _need(b, *names):
    missing = [n for n in names if not b.get(n)]
    if missing:
        raise HTTPError(400, f"missing {', '.join(missing)}")
    return [str(b[n]) for n in names]


def alignment(req):
    """How a subject's timepoints line up: for each, the matrix taking the baseline's millimetres
    to its own, from the registrations kept between their scans (null: the affines alone)."""
    root, subject = _need({"root": req.arg("root"), "subject": req.arg("subject")}, "root", "subject")
    return st.alignment(req.session, root, subject)


def align(req):
    """Register each later timepoint of a subject to the first (a job): rigid by default, by
    mutual information; timepoints with a transform kept are left alone unless `redo`."""
    b = body(req)
    root, subject = _need(b, "root", "subject")
    kind = str(b.get("kind") or "rigid")
    metric = str(b.get("metric") or "nmi")
    redo = bool(b.get("redo"))
    job = req.session.jobs.submit("align", f"Align the timepoints of {subject}",
                                  lambda job: st.align(req.session, root, subject, kind=kind,
                                                       metric=metric, redo=redo, job=job),
                                  meta={"root": root, "subject": subject})
    return {"job": job.summary()}


def _nonneg(b, name, default):
    v = b.get(name, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise HTTPError(400, f"{name} must be a number")
    if not v >= 0:
        raise HTTPError(400, f"{name} must be zero or more")
    return v


def lesions(req):
    """Measure every timepoint's lesions and follow them across timepoints (a job). Give
    `root` and `subject`, or `masks` [{session, id}], `scans` [{session, id, sequence}] and
    `transforms` {session: 16 numbers}; `aligned` (default true) uses the transforms kept,
    `grow_pct` and `grow_mm3` say what counts as enlarging, `ring_mm` how thick the ring of
    surrounding tissue is. The result's `id` gives its CSV tables."""
    b = body(req)
    kw = dict(root=b.get("root") or None, subject=b.get("subject") or None,
              masks=b.get("masks") or None, scans=b.get("scans") or None,
              transforms=b.get("transforms") or None, aligned=bool(b.get("aligned", True)),
              grow_pct=_nonneg(b, "grow_pct", 50.0), grow_mm3=_nonneg(b, "grow_mm3", 10.0),
              ring_mm=_nonneg(b, "ring_mm", st.RING_MM))
    if not (kw["root"] and kw["subject"]) and not kw["masks"]:
        raise HTTPError(400, "give root and subject, or masks")
    who = kw["subject"] or "the scans open"
    job = req.session.jobs.submit("lesions", f"Measure and follow the lesions of {who}",
                                  lambda job: st.study_lesions(req.session, job=job, **kw),
                                  meta={"subject": kw["subject"]})
    return {"job": job.summary()}


def lesions_result(req):
    """A measurement kept from a lesions job, by its id."""
    return st.result(req.params["rid"])


def lesions_csv(req):
    """A kept measurement as CSV: `table` lesions (default; one row per lesion and timepoint),
    tracks (one per track and timepoint) or load (one per timepoint)."""
    name, text = st.result_csv(req.params["rid"], req.arg("table") or "lesions")
    return Response(text.encode(), "text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


def cohort(req):
    """Every subject of a study folder (`root`): timepoints, sequences, the lesion numbers
    counted so far, a table about the subjects joined in (participants.tsv, or `table` and its
    subject `column`), and the files elsewhere that name each subject."""
    root = req.arg("root")
    if not root:
        raise HTTPError(400, "missing root: a study's folder")
    return st.cohort_table(req.session, root, req.arg("table") or None, req.arg("column") or None)


def cohort_measure(req):
    """Count the lesions of every timepoint's mask in a study folder and what changed between
    consecutive timepoints (a job; what is counted is kept for next time)."""
    b = body(req)
    (root,) = _need(b, "root")
    subjects = b.get("subjects") or None
    job = req.session.jobs.submit("cohort", f"Count the lesions under {root}",
                                  lambda job: st.measure_cohort(req.session, root, subjects, job=job),
                                  meta={"root": root})
    return {"job": job.summary()}


def cohort_csv(req):
    """The cohort as CSV, one row per subject and timepoint, with the joined table's columns."""
    root = req.arg("root")
    if not root:
        raise HTTPError(400, "missing root")
    name, text = st.cohort_csv(req.session, root, req.arg("table") or None, req.arg("column") or None)
    return Response(text.encode(), "text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})
