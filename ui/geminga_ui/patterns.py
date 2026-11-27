"""Genes with a spatial pattern: Moran's I of each gene's share of the reads, on a coarse raster
of the tissue.

For each candidate gene (the most widespread ones), its counts and everything's counts are
summed on the same square raster of the whole map; a pixel's value is the gene's share of that
pixel's reads (log1p of counts per ten thousand, so a dense patch of tissue does not pass for a
pattern), and Moran's I measures how much neighbouring pixels of the tissue resemble each other
— eight neighbours, equal weights, only pixels that hold reads. The z-score and p-value are the
normal approximation (Cliff and Ord); with dozens of genes tested, the q-value (Benjamini and
Hochberg) is the one to read. A raster is a summary, pixels are not independent samples, and
the ranking is the useful part: it says which genes to look at first, and where.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from .web import HTTPError

__all__ = ["morans_i", "bh", "spatially_variable"]

_SHIFTS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]


def _neighbours(a: np.ndarray) -> np.ndarray:
    """Each pixel's sum over its eight neighbours (zero beyond the edge)."""
    p = np.pad(a, 1)
    h, w = a.shape
    out = np.zeros_like(a, dtype=np.float64)
    for di, dj in _SHIFTS:
        out += p[1 + di:1 + di + h, 1 + dj:1 + dj + w]
    return out


def morans_i(x: np.ndarray, mask: np.ndarray, deg: Optional[np.ndarray] = None) -> tuple:
    """(I, z, p) of `x` among the pixels of `mask`, eight-neighbour binary weights. `deg` (each
    pixel's number of neighbours inside the mask) can be passed when many genes share a mask."""
    m = mask.astype(np.float64)
    n = int(mask.sum())
    if n < 4:
        return float("nan"), float("nan"), float("nan")
    v = x[mask].astype(np.float64)
    z = np.zeros(x.shape, np.float64)
    z[mask] = v - v.mean()
    denom = float((z * z).sum())
    if deg is None:
        deg = _neighbours(m) * m
    W = float(deg.sum())
    if denom <= 0 or W <= 0:
        return float("nan"), float("nan"), float("nan")
    S = float((z * _neighbours(z)).sum())
    I_ = (n / W) * S / denom
    # moments under the normality assumption (binary symmetric weights)
    S1 = 2.0 * W
    S2 = 4.0 * float((deg * deg).sum())
    EI = -1.0 / (n - 1)
    var = (n * n * S1 - n * S2 + 3.0 * W * W) / ((n * n - 1.0) * W * W) - EI * EI
    if var <= 0:
        return I_, float("nan"), float("nan")
    zs = (I_ - EI) / math.sqrt(var)
    return I_, zs, 0.5 * math.erfc(zs / math.sqrt(2.0))     # one-sided: neighbours alike


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg q-values (NaN stays NaN)."""
    p = np.asarray(p, np.float64)
    q = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if ok.size == 0:
        return q
    order = ok[np.argsort(p[ok])]
    m = order.size
    ranked = p[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q[order] = np.clip(ranked, 0, 1)
    return q


def _share(gene: np.ndarray, total: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """log1p of the gene's counts per ten thousand of the pixel's reads, inside the tissue."""
    out = np.zeros(gene.shape, np.float64)
    out[mask] = np.log1p(1e4 * gene[mask] / total[mask])
    return out


def spatially_variable(ds, top: int = 50, shape: int = 64, job=None) -> dict:
    """The `top` most widespread genes of a map, ranked by Moran's I of their share of the reads
    on a `shape`-square raster of the whole tissue. GEF: rasters at the coarsest bin that still
    resolves the raster; Visium: every candidate gene's counts in one pass over the matrix."""
    t0 = time.perf_counter()
    with ds.lock:
        v = ds.view
        gef = getattr(v, "gef", None)
        if gef is None and not hasattr(v, "gene_index"):
            raise HTTPError(400, f"{ds.name} is a GEM: it has no gene index to test genes with")
        w, b, side, _, total = ds._gene_raster(None, None, shape)
        if gef is not None:
            names, _, counts = gef.gene_index(gef.bins[-1])
            names = np.asarray([str(n) for n in names])
        else:
            names, counts = v.gene_index()
            names = np.asarray([str(n) for n in names])
        counts = np.asarray(counts)
        cand = [int(i) for i in np.argsort(-counts, kind="stable")[:int(top)] if counts[i] > 0]
        total = np.asarray(total, np.float64)
        mask = total > 0
        deg = _neighbours(mask.astype(np.float64)) * mask
        if job is not None:
            job.step(0.05, f"{len(cand)} genes, a {side} x {side} raster, {int(mask.sum())} pixels of tissue")
        rasters = {}
        if gef is None:
            many = v.values_many(np.asarray(cand, np.int64))
            for k, gi in enumerate(cand):
                rasters[gi] = v._raster_values(w, many[:, k], side)
                if job is not None and k % 10 == 0:
                    job.check()
        else:
            for k, gi in enumerate(cand):
                rasters[gi] = gef.rasterize(w, b, [str(names[gi])], shape=side, budget=ds.cell.budget,
                                            chunk_bytes=getattr(v, "chunk_bytes", None))
                if job is not None:
                    job.step(0.05 + 0.85 * (k + 1) / max(len(cand), 1), f"{names[gi]}")
    rows = []
    for gi in cand:
        g = np.asarray(rasters[gi], np.float64)
        I_, zs, p = morans_i(_share(g, total, mask), mask, deg)
        rows.append({"gene": str(names[gi]), "I": None if not math.isfinite(I_) else round(I_, 4),
                     "z": None if not math.isfinite(zs) else round(zs, 2), "p": p,
                     "total": float(g.sum()), "pixels": int((g > 0).sum()),
                     "spread": int(counts[gi])})
    q = bh(np.array([r["p"] if r["p"] is not None and math.isfinite(r["p"]) else np.nan for r in rows]))
    for r, qq in zip(rows, q):
        r["p"] = None if r["p"] is None or not math.isfinite(r["p"]) else float(f"{r['p']:.3g}")
        r["q"] = None if not math.isfinite(qq) else float(f"{qq:.3g}")
    rows.sort(key=lambda r: (r["I"] is None, -(r["I"] or 0)))
    return {"genes": rows, "shape": [side, side], "window": list(w), "bin": b,
            "tissue_pixels": int(mask.sum()), "tested": len(rows), "neighbours": 8,
            "unit": "spots" if gef is None else "bins", "seconds": round(time.perf_counter() - t0, 3)}
