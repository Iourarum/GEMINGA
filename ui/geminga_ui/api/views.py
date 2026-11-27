"""Rows, images, volumes and sequences: a window of each, and the work each family offers."""
from __future__ import annotations

import os

import numpy as np

from ..web import HTTPError
from ._util import body, dataset, frame_response


def register(r):
    r.get("/api/datasets/{id}/rows")(rows)
    r.get("/api/datasets/{id}/image")(image)
    r.get("/api/datasets/{id}/volume")(volume)
    r.post("/api/datasets/{id}/search")(search)
    r.post("/api/datasets/{id}/prep")(prep)


def _family(ds, *fams):
    if ds.family not in fams:
        raise HTTPError(400, f"{ds.name} is a {ds.kind} ({ds.family}); this needs "
                             f"{' or '.join(fams)}")


def rows(req):
    """Rows [lo, hi) at a zoom (stride 2**zoom): a preview, per-column numbers, the price."""
    ds = dataset(req)
    _family(ds, "rows", "sequence")
    lo = req.int("lo", 0)
    hi = req.int("hi")
    if hi is None:
        with ds.lock:
            full = ds.view._full_window()
        hi = min(int(full[1]), lo + 1000)
    if hi <= lo:
        raise HTTPError(400, "hi must be greater than lo")
    cols = req.list("columns") or None
    return ds.rows_window(lo, hi, max(0, req.int("zoom", 0)), cols,
                          max(1, min(req.int("limit", 200), 2000)))


def image(req):
    """A window (y0,y1,x0,x1) of an image at the zoom that fits `max` pixels a side."""
    ds = dataset(req)
    _family(ds, "image")
    w = req.window("window", 4)
    meta, arrays = ds.image_tile(w, max(64, min(req.int("max", 1024), 4096)), req.int("channel"))
    return frame_response(req, meta, arrays)


def volume(req):
    """One slice of a volume along an axis (0, 1, 2), decimated to fit `max` pixels a side."""
    ds = dataset(req)
    _family(ds, "volume")
    meta, arrays = ds.volume_slice(req.int("axis", 0), req.int("index"),
                                   max(64, min(req.int("max", 768), 4096)))
    return frame_response(req, meta, arrays)


def search(req):
    """Patterns in the reads of the current window (or the whole file): hits and where they are."""
    ds = dataset(req)
    _family(ds, "sequence")
    b = body(req)
    pats = b.get("patterns") or []
    if isinstance(pats, str):
        pats = [p.strip() for p in pats.replace(",", " ").split() if p.strip()]
    if not pats:
        raise HTTPError(400, "give at least one pattern")
    if b.get("window"):
        with ds.lock:
            ds.view.select(*[int(x) for x in b["window"]])
    return ds.seq_search(pats, bool(b.get("both_strands", True)), int(b.get("max_hits") or 10000),
                         bool(b.get("within_window", True)))


def prep(req):
    """QC, filters, highly variable genes and PCA, out of core, inside the dataset's slice."""
    import geminga as g
    s = req.session
    ds = dataset(req)
    if ds.kind not in ("h5ad", "tenx"):
        raise HTTPError(400, "the prep pipeline runs on an h5ad or a 10x .h5")
    b = body(req)
    out = b.get("out")
    if out:
        out = s.roots.resolve(str(out), must_exist=False)
        if os.path.exists(out) and not b.get("overwrite"):
            raise HTTPError(409, f"{out} exists; tick overwrite to replace it")
    params = {k: b[k] for k in ("n_top", "n_comps", "min_genes", "min_counts", "max_pct_mito",
                                "min_cells") if b.get(k) not in (None, "")}

    def run(job):
        job.step(0.02, "quality control")
        p = g.prep(ds.target, budget=ds.cell.budget)
        p.qc()
        job.step(0.25, "filtering cells")
        p.filter_cells(min_counts=float(params.get("min_counts", 0)),
                       min_genes=int(params.get("min_genes", 200)),
                       max_pct_mito=float(params.get("max_pct_mito", 20.0)))
        job.step(0.4, "filtering genes")
        p.filter_genes(min_cells=int(params.get("min_cells", 3)))
        job.step(0.55, "highly variable genes")
        p.hvg(n_top=int(params.get("n_top", 2000)))
        job.step(0.7, "PCA")
        res = p.pca(n_comps=int(params.get("n_comps", 50)), out=out or None)
        job.step(0.95, "summarising")
        return _prep_summary(res, out)

    job = s.jobs.submit("prep", f"Prep {ds.name}", run, meta={"dataset": ds.id})
    return {"job": job.summary()}


def _prep_summary(res, out) -> dict:
    kept = res.kept
    var = res.var
    names = np.asarray(var.get("var_names", []))
    hvg = [str(names[i]) for i in (res.hvg_index if res.hvg_index is not None else [])[:200]]
    pcs = None
    if res.X_pca is not None and res.X_pca.shape[1] >= 2:
        X = np.asarray(res.X_pca)[kept][:, :2]
        if len(X) > 20000:
            X = X[:: max(1, len(X) // 20000)]
        pcs = {"x": X[:, 0].astype(np.float32).tolist(), "y": X[:, 1].astype(np.float32).tolist()}
    evr = None if res.explained_variance_ratio is None else \
        np.asarray(res.explained_variance_ratio, float).round(5).tolist()
    obs = res.obs
    qc = {}
    for k in ("total_counts", "n_genes", "pct_mito"):
        if k in obs:
            a = np.asarray(obs[k], float)
            h = np.histogram(a[np.isfinite(a)], bins=40)
            qc[k] = {"counts": h[0].tolist(), "edges": h[1].tolist(),
                     "median": float(np.median(a)) if a.size else None}
    return {"n_obs": int(res.n_obs), "kept": int(kept.sum()), "hvg": hvg,
            "explained_variance_ratio": evr, "pca": pcs, "qc": qc, "report": res.report,
            "params": res.params, "out": out}
