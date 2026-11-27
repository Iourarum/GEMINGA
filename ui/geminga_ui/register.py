"""Registration: where one scan's millimetres lie in another's.

Two scans of one person at two timepoints are rarely in the same place: the head moves between
sessions, and a scanner's frame is the scanner's, not the brain's. Here a rigid transform —
three rotations and three shifts — between two scans is found by making the two images agree
as well as they can: normalised mutual information by default (it works across sequences,
FLAIR against T1w, and does not mind a lesion that appeared), or correlation for two scans of
the same sequence. Affine (adding scales and shears) is offered for scans of different people
or a template; it is not what a longitudinal study wants.

The search runs on copies a few millimetres coarse — 8 mm, then 4, then 2 — each the block
mean of the scan, read once through the scan's own view inside its slice and leased while it is
kept (about 4 MB for a 1 mm brain at 2 mm). No new dependency: sampling is trilinear in numpy and
the search is a pattern search (Hooke and Jeeves), from a seeded sample of the fixed scan's
voxels — the same two scans give the same transform.

A transform is kept with the pair (`registrations.json` under the interface's home), by both
files' journal keys, as the matrix taking the fixed scan's millimetres to the moving scan's:
`x_moving = T · x_fixed`, in RAS+. That is also the way round ITK writes its transforms, and
`itk_text` gives one ANTs and ITK-SNAP read.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from typing import Optional, Sequence

import numpy as np

from .settings import ui_home
from .web import HTTPError

__all__ = ["register", "coarse_copy", "params_matrix", "RegistrationBook", "itk_text",
           "LEVELS_MM", "KINDS", "METRICS"]

#: the coarse-to-fine ladder, in millimetres
LEVELS_MM = (8.0, 4.0, 2.0)
KINDS = ("rigid", "affine")
METRICS = ("nmi", "ncc")
_BINS = 32
#: voxels of the fixed scan sampled at each level
_SAMPLES = 40_000


# ---------------------------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------------------------

def _rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    """Rotation about x, then y, then z (degrees, right-handed, RAS+ axes)."""
    a, b, c = (math.radians(float(v)) for v in (rx, ry, rz))
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def params_matrix(p: Sequence[float], centre: Sequence[float]) -> np.ndarray:
    """The 4 x 4 matrix of parameters `p` about `centre`: x' = A (x - c) + c + t.

    p = (rx, ry, rz in degrees, tx, ty, tz in mm) for a rigid transform; an affine one adds
    (log sx, log sy, log sz, shear xy, xz, yz), with A = R · S · H."""
    p = np.asarray(p, float)
    c = np.asarray(centre, float)
    A = _rotation(*p[:3])
    if len(p) > 6:
        S = np.diag(np.exp(p[6:9]))
        H = np.array([[1.0, p[9], p[10]], [0.0, 1.0, p[11]], [0.0, 0.0, 1.0]])
        A = A @ S @ H
    T = np.eye(4)
    T[:3, :3] = A
    T[:3, 3] = c + p[3:6] - A @ c
    return T


def _angle(T: np.ndarray) -> float:
    """The rotation of a rigid matrix, in degrees (of its nearest rotation for an affine one)."""
    u, _, vt = np.linalg.svd(T[:3, :3])
    R = u @ vt
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


# ---------------------------------------------------------------------------------------------
# Coarse copies
# ---------------------------------------------------------------------------------------------

def _voxel_mm(vol) -> np.ndarray:
    vmm = getattr(vol, "voxel_mm", None) or (1.0, 1.0, 1.0)
    out = np.array([float(x) if x and np.isfinite(float(x)) and float(x) > 0 else 1.0
                    for x in list(vmm)[:3]], float)
    return out


def _scale(f: Sequence[int]) -> np.ndarray:
    """Index of a block-mean grid -> index of the grid it was made from (block centres)."""
    S = np.eye(4)
    for i in range(3):
        S[i, i] = f[i]
        S[i, 3] = (f[i] - 1) / 2.0
    return S


def _block_mean(a: np.ndarray, f: Sequence[int]) -> np.ndarray:
    n = [s // k for s, k in zip(a.shape, f)]
    a = a[:n[0] * f[0], :n[1] * f[1], :n[2] * f[2]]
    return a.reshape(n[0], f[0], n[1], f[1], n[2], f[2]).mean(axis=(1, 3, 5), dtype=np.float32)


def coarse_copy(ds, mm: float, job=None):
    """(image, index_to_world, hold): the scan's block means at about `mm` millimetres, read
    slab by slab through its view (inside its slice), whole blocks only. The hold leases what
    the copy keeps; give it back with `hold.release()`."""
    from geminga.journal import recording
    from geminga.view import _Hold
    from .volumes import _vol, index_to_world
    with ds.lock:
        v, vol = _vol(ds)
        M = index_to_world(vol)
        if M is None:
            raise HTTPError(400, f"{ds.name} has no affine: registration needs to know where its "
                                 f"voxels are in millimetres")
        shape = [int(n) for n in vol.shape[:3]]
        vmm = _voxel_mm(vol)
        f = [max(1, int(round(mm / x))) for x in vmm]
        for i in range(3):                     # at least four blocks along every axis
            while f[i] > 1 and shape[i] // f[i] < 4:
                f[i] -= 1
        n = [s // k for s, k in zip(shape, f)]
        hold = _Hold(ds.cell.budget, "ram", int(np.prod(n)) * 4 + n[1] * n[2] * 8)
        try:
            acc = np.zeros(n, np.float32)
            v.release()
            v.select(*v._full_window())
            v.set_zoom(0)
            with recording(via="geminga-ui"):
                for item in v.chunks():
                    a, w = item if isinstance(item, tuple) else (item, (0,))
                    z0 = int(w[0])
                    a = np.asarray(a)
                    if a.ndim > 3:
                        a = a[..., 0]
                    for i in range(a.shape[0]):
                        k = (z0 + i) // f[0]
                        if k >= n[0]:
                            break
                        pl = a[i, :n[1] * f[1], :n[2] * f[2]]
                        acc[k] += pl.reshape(n[1], f[1], n[2], f[2]).mean(axis=(1, 3), dtype=np.float32)
                    if job is not None:
                        job.check()
            v.release()
            acc /= f[0]
            np.nan_to_num(acc, copy=False)
        except BaseException:
            hold.release()
            v.release()
            raise
    return acc, M @ _scale(f), hold


def _ladder(img: np.ndarray, M: np.ndarray, vox: np.ndarray, levels: Sequence[float]) -> list:
    """[(mm, image, index_to_world)] from coarse to fine: the finest copy as read, each coarser
    one its block means; a level whose grid would be under six voxels along an axis is left out."""
    out = []
    for mm in sorted(set(float(x) for x in levels), reverse=True):
        f = [max(1, int(round(mm / x))) for x in vox]
        n = [s // k for s, k in zip(img.shape, f)]
        if min(n) < 6:
            continue
        if all(k == 1 for k in f):
            out.append((mm, img, M))
        else:
            out.append((mm, _block_mean(img, f), M @ _scale(f)))
    if not out or out[-1][1] is not img:
        out.append((float(np.max(vox)), img, M))
    # equal grids (a coarse scan) are searched once
    uniq, seen = [], set()
    for mm, a, m in out:
        k = a.shape
        if k in seen:
            continue
        seen.add(k)
        uniq.append((mm, a, m))
    return uniq


# ---------------------------------------------------------------------------------------------
# How well two images agree
# ---------------------------------------------------------------------------------------------

def _otsu(x: np.ndarray, bins: int = 256) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    hist, edges = np.histogram(x, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist).astype(float)
    w1 = w0[-1] - w0
    s = np.cumsum(hist * mids)
    m0 = s / np.maximum(w0, 1)
    m1 = (s[-1] - s) / np.maximum(w1, 1)
    var = w0 * w1 * (m0 - m1) ** 2
    return float(mids[int(np.argmax(var[:-1]))]) if len(var) > 1 else float(mids[0])


def _threshold(img: np.ndarray) -> float:
    """Halfway from the dark end to the Otsu threshold: the head and a margin, not the air."""
    v = img[np.isfinite(img)]
    if v.size == 0:
        return 0.0
    lo = float(np.percentile(v, 1))
    return lo + 0.5 * (_otsu(v) - lo)


def _trilinear(img: np.ndarray, ijk: np.ndarray):
    """(values, inside) of `img` at fractional indices `ijk` (3 x N)."""
    sh = np.array(img.shape)
    ok = np.all((ijk >= 0) & (ijk <= (sh - 1)[:, None]), axis=0)
    i = np.clip(ijk, 0, (sh - 1)[:, None])
    i0 = np.minimum(np.floor(i).astype(np.intp), np.maximum(sh - 2, 0)[:, None])
    f = (i - i0).astype(np.float32)
    s1, s2 = int(sh[1] * sh[2]), int(sh[2])
    flat = img.reshape(-1)
    b = i0[0] * s1 + i0[1] * s2 + i0[2]
    fx, fy, fz = f
    gx, gy, gz = 1 - fx, 1 - fy, 1 - fz
    v = (flat[b] * (gx * gy * gz) + flat[b + 1] * (gx * gy * fz) + flat[b + s2] * (gx * fy * gz)
         + flat[b + s2 + 1] * (gx * fy * fz) + flat[b + s1] * (fx * gy * gz)
         + flat[b + s1 + 1] * (fx * gy * fz) + flat[b + s1 + s2] * (fx * fy * gz)
         + flat[b + s1 + s2 + 1] * (fx * fy * fz))
    return v, ok


def _entropy(q: np.ndarray) -> float:
    q = q[q > 0]
    return -float(np.sum(q * np.log(q)))


class _Agreement:
    """The cost of a transform at one level: minus NMI or minus correlation over a seeded
    sample of the fixed scan's head, with a penalty when less than half of it lands inside the
    moving scan (so the search cannot win by sliding the scans apart)."""

    def __init__(self, fimg, fM, mimg, mM, metric: str, centre, seed: int = 0, n: int = _SAMPLES):
        thr = _threshold(fimg)
        idx = np.argwhere(fimg > thr)
        if len(idx) < 50:
            idx = np.argwhere(np.isfinite(fimg))
        rng = np.random.default_rng(seed)
        if len(idx) > n:
            idx = idx[np.sort(rng.choice(len(idx), n, replace=False))]
        self.fv = fimg[tuple(idx.T)].astype(np.float32)
        self.xw = fM @ np.vstack([idx.T.astype(float), np.ones(len(idx))])
        self.minv = np.linalg.inv(mM)
        self.mimg = np.ascontiguousarray(mimg, np.float32)
        self.metric, self.centre = metric, np.asarray(centre, float)
        self.evals = 0
        lo, hi = np.percentile(self.fv, [0.5, 99.5]) if self.fv.size else (0.0, 1.0)
        self.fb = np.clip(((self.fv - lo) / max(hi - lo, 1e-9) * _BINS).astype(np.intp), 0, _BINS - 1)
        mv = self.mimg[self.mimg > _threshold(self.mimg)] if self.mimg.size else self.mimg
        self.mlo, self.mhi = (np.percentile(mv, [0.5, 99.5]) if mv.size else (0.0, 1.0))

    def values(self, T: np.ndarray):
        ijk = (self.minv @ (T @ self.xw))[:3]
        return _trilinear(self.mimg, ijk)

    def ncc(self, mv, ok) -> float:
        a, b = self.fv[ok].astype(np.float64), mv[ok].astype(np.float64)
        if a.size < 10:
            return 0.0
        a = a - a.mean()
        b = b - b.mean()
        return float((a * b).sum() / math.sqrt(float((a * a).sum() * (b * b).sum()) + 1e-12))

    def nmi(self, mv, ok) -> float:
        if int(ok.sum()) < 10:
            return 1.0
        B = _BINS
        x = np.clip((mv[ok] - self.mlo) / max(self.mhi - self.mlo, 1e-9) * (B - 1), 0, B - 1 - 1e-6)
        b0 = np.floor(x).astype(np.intp)
        w1 = x - b0
        fb = self.fb[ok]
        j = (np.bincount(fb * B + b0, weights=1 - w1, minlength=B * B)
             + np.bincount(fb * B + b0 + 1, weights=w1, minlength=B * B))
        j = j / max(j.sum(), 1e-12)
        jj = j.reshape(B, B)
        return (_entropy(jj.sum(1)) + _entropy(jj.sum(0))) / max(_entropy(j), 1e-12)

    def __call__(self, p) -> float:
        self.evals += 1
        mv, ok = self.values(params_matrix(p, self.centre))
        frac = float(ok.mean()) if ok.size else 0.0
        if frac < 0.05:
            return 2.0 - frac
        pen = max(0.0, 0.5 - frac) * 2
        if self.metric == "ncc":
            return -self.ncc(mv, ok) + pen
        return -self.nmi(mv, ok) + pen

    def report(self, T: np.ndarray) -> dict:
        mv, ok = self.values(T)
        return {"ncc": round(self.ncc(mv, ok), 4), "nmi": round(self.nmi(mv, ok), 4),
                "overlap": round(float(ok.mean()) if ok.size else 0.0, 4)}


def _search(f, x0, step, min_step, max_evals: int = 900, job=None):
    """Hooke and Jeeves: try each parameter up and down by its step, keep going the way that
    pays, halve the steps when nothing does; stop when every step is down to its least."""
    x = np.array(x0, float)
    fx = f(x)
    step = np.array(step, float)
    least = np.array(min_step, float)
    n = 1
    while n < max_evals:
        improved = False
        for i in range(len(x)):
            for sgn in (1.0, -1.0):
                y = x.copy()
                y[i] += sgn * step[i]
                fy = f(y)
                n += 1
                if fy < fx - 1e-7:
                    x, fx, improved = y, fy, True
                    while n < max_evals:
                        y = x.copy()
                        y[i] += sgn * step[i]
                        fy = f(y)
                        n += 1
                        if fy >= fx - 1e-7:
                            break
                        x, fx = y, fy
                    break
            if job is not None:
                job.check()
        if not improved:
            if np.all(step <= least * 1.0001):
                break
            step = np.maximum(step / 2.0, least)
    return x, fx, n


#: turns tried about each axis at the coarsest level, besides none: a head tilted further than
#: the pattern search reaches from a straight start (about 30 degrees) is still found
_TURNS = (-60.0, -30.0, 30.0, 60.0)


def _starts(cost, p0, label, step, least, job=None) -> tuple:
    """(params, label): the best of a short search from the start given and from the start turned
    by each of `_TURNS` about each axis — at the coarsest level, where a search costs little."""
    best_p, best_f, best_l = None, np.inf, label
    tries = [(np.array(p0, float), label)]
    for ax in range(3):
        for turn in _TURNS:
            q = np.array(p0, float)
            q[ax] += turn
            tries.append((q, f"{label}, turned {turn:+g} degrees about {'xyz'[ax]}"))
    for q, lab in tries:
        r, f, _ = _search(cost, q, step, [x * 4 for x in least], max_evals=250, job=job)
        if f < best_f - 1e-9:
            best_p, best_f, best_l = r, f, lab
    return best_p, best_l


def _centroid(img: np.ndarray, M: np.ndarray) -> np.ndarray:
    thr = _threshold(img)
    idx = np.argwhere(img > thr)
    if not len(idx):
        idx = np.argwhere(np.ones(img.shape, bool))
    w = np.maximum(img[tuple(idx.T)].astype(np.float64), 0) + 1e-6
    c = (idx * w[:, None]).sum(0) / w.sum()
    return (M @ np.array([*c, 1.0]))[:3]


# ---------------------------------------------------------------------------------------------
# One registration
# ---------------------------------------------------------------------------------------------

def _describe(ds) -> dict:
    from geminga.selections import dataset_key
    from .volumes import _vol
    with ds.lock:
        _, vol = _vol(ds)
        seq = getattr(vol, "sequence", None)
    k = dataset_key(ds.target) if isinstance(ds.target, str) else {"key": None}
    return {"id": ds.id, "name": ds.name, "path": ds.target, "key": k.get("key"), "sequence": seq}


def register(session, fixed, moving, kind: str = "rigid", metric: str = "nmi",
             levels: Sequence[float] = LEVELS_MM, job=None, store: bool = True) -> dict:
    """Find the transform taking `fixed`'s millimetres to `moving`'s, and keep it with the pair.

    Returns the record kept: the 4 x 4 matrix (`x_moving = T · x_fixed`), the parameters, how
    well the scans agreed before (as their affines put them) and after, at the finest level,
    and how far the scans had been apart."""
    if kind not in KINDS:
        raise HTTPError(400, f"kind is one of {', '.join(KINDS)}")
    if metric not in METRICS:
        raise HTTPError(400, f"metric is one of {', '.join(METRICS)}")
    if fixed.id == moving.id:
        raise HTTPError(400, "pick two different scans")
    t0 = time.perf_counter()
    finest = min(float(x) for x in levels)
    if job is not None:
        job.step(0.02, f"reading {fixed.name} at {finest:g} mm")
    fimg, fM, fh = coarse_copy(fixed, finest, job)
    try:
        if job is not None:
            job.step(0.1, f"reading {moving.name} at {finest:g} mm")
        mimg, mM, mh = coarse_copy(moving, finest, job)
        try:
            if min(fimg.shape) < 4 or min(mimg.shape) < 4:
                raise HTTPError(400, "a scan this thin (a single slice?) cannot be registered here")
            fvox = np.sqrt((fM[:3, :3] ** 2).sum(0))
            mvox = np.sqrt((mM[:3, :3] ** 2).sum(0))
            fl = _ladder(fimg, fM, fvox, levels)
            ml = _ladder(mimg, mM, mvox, levels)
            centre = _centroid(fimg, fM)
            shift = _centroid(mimg, mM) - centre
            npar = 12 if kind == "affine" else 6
            log = []
            p = np.zeros(npar)
            # start from the affines as they are, or with the centres of the heads on each
            # other, whichever agrees better at the coarsest level
            fi0, fM0 = fl[0][1], fl[0][2]
            mi0, mM0 = _match(ml, fl[0][0])
            first = _Agreement(fi0, fM0, mi0, mM0, metric, centre)
            moved = p.copy()
            moved[3:6] = shift
            start = "affines"
            if first(moved) < first(p):
                p, start = moved, "centres"
            nlev = len(fl)
            for li, (mm, fi, fMl) in enumerate(fl):
                mi, mMl = _match(ml, mm)
                cost = _Agreement(fi, fMl, mi, mMl, metric, centre, seed=li)
                if job is not None:
                    job.step(0.15 + 0.8 * li / nlev, f"{kind} search at {mm:g} mm")
                vox = float(np.max(np.sqrt((fMl[:3, :3] ** 2).sum(0))))
                step = [vox / 2] * 3 + [vox] * 3 + ([0.04] * 3 + [0.04] * 3 if kind == "affine" else [])
                least = [vox / 40] * 3 + [vox / 20] * 3 + ([0.002] * 6 if kind == "affine" else [])
                if li > 0:                             # the coarser level got close already
                    step = [s / 2 for s in step]
                before = cost(p)
                if li == 0:
                    p, start = _starts(cost, p, start, step, least, job)
                p, after, n = _search(cost, p, step, least, job=job)
                log.append({"mm": round(mm, 3), "shape": list(fi.shape), "before": round(-before, 5),
                            "after": round(-after, 5), "evaluations": n})
            T = params_matrix(p, centre)
            # how well they agree, before and after, at the finest level
            mm_f, fi_f, fM_f = fl[-1]
            mi_f, mM_f = _match(ml, mm_f)
            fin = _Agreement(fi_f, fM_f, mi_f, mM_f, metric, centre, seed=99)
            was, now = fin.report(np.eye(4)), fin.report(T)
            pts = fin.xw[:, :: max(1, fin.xw.shape[1] // 5000)]
            disp = np.linalg.norm((T @ pts)[:3] - pts[:3], axis=0)
        finally:
            mh.release()
    finally:
        fh.release()
    warnings_ = []
    if now["overlap"] < 0.6:
        warnings_.append(f"only {now['overlap']:.0%} of the fixed scan's head lies inside the moving "
                         f"scan after alignment: check that the two show the same anatomy")
    key = "ncc" if metric == "ncc" else "nmi"
    if now[key] + 1e-6 < was[key]:
        warnings_.append("the scans agreed better as their affines put them than after the search; "
                         "the affines are probably right already")
    if metric == "ncc" and now["ncc"] < 0.5:
        warnings_.append(f"the correlation after alignment is only {now['ncc']:.2f}: for two "
                         f"different sequences, use mutual information")
    rec = {"id": "r" + uuid.uuid4().hex[:10], "version": 1, "kind": kind, "metric": metric,
           "fixed": _describe(fixed), "moving": _describe(moving),
           "matrix": np.round(T, 8).tolist(),
           "params": {"rotation_deg": [round(float(x), 4) for x in p[:3]],
                      "translation_mm": [round(float(x), 4) for x in p[3:6]],
                      "centre_mm": [round(float(x), 3) for x in centre],
                      **({"log_scale": [round(float(x), 5) for x in p[6:9]],
                          "shear": [round(float(x), 5) for x in p[9:12]]} if kind == "affine" else {})},
           "start": start, "levels": log, "before": was, "after": now,
           "rotation_deg": round(_angle(T), 3),
           "displacement_mm": {"mean": round(float(disp.mean()), 3), "max": round(float(disp.max()), 3)},
           "warnings": warnings_, "seconds": round(time.perf_counter() - t0, 3),
           "created": time.time(), "via": "geminga-ui"}
    if store:
        session.registrations.add(rec)
    return rec


def _match(ladder: list, mm: float):
    """The moving scan's copy nearest the fixed scan's level."""
    best = min(ladder, key=lambda t: abs(math.log(max(t[0], 1e-6) / max(mm, 1e-6))))
    return best[1], best[2]


# ---------------------------------------------------------------------------------------------
# The pairs kept
# ---------------------------------------------------------------------------------------------

class RegistrationBook:
    """Transforms found between pairs of scans, in `registrations.json` under the interface's
    home, by both files' journal keys (path and size), newest last."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or os.path.join(ui_home(), "registrations.json")
        self._lock = threading.Lock()
        self._items: list = []
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
            self._items = [r for r in (d.get("registrations") if isinstance(d, dict) else d) or []
                           if isinstance(r, dict) and r.get("id") and r.get("matrix")]
        except (OSError, ValueError):
            self._items = []

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "registrations": self._items}, fh, indent=1)
        os.replace(tmp, self.path)

    def add(self, rec: dict) -> dict:
        with self._lock:
            # one transform per ordered pair and kind: a new search replaces the old one
            self._items = [r for r in self._items
                           if not (r["fixed"].get("key") == rec["fixed"].get("key")
                                   and r["moving"].get("key") == rec["moving"].get("key")
                                   and r.get("kind") == rec.get("kind"))]
            self._items.append(rec)
            self._save()
        return rec

    def all(self, key: Optional[str] = None) -> list:
        with self._lock:
            items = list(self._items)
        if key:
            items = [r for r in items if key in (r["fixed"].get("key"), r["moving"].get("key"))]
        return sorted(items, key=lambda r: -float(r.get("created") or 0))

    def get(self, rid: str) -> dict:
        with self._lock:
            for r in self._items:
                if r["id"] == rid:
                    return dict(r)
        raise HTTPError(404, f"no registration {rid}")

    def delete(self, rid: str) -> None:
        with self._lock:
            n = len(self._items)
            self._items = [r for r in self._items if r["id"] != rid]
            if len(self._items) == n:
                raise HTTPError(404, f"no registration {rid}")
            self._save()

    def find(self, fixed_key: str, moving_key: str, kind: Optional[str] = None) -> Optional[dict]:
        """The newest transform kept from `fixed_key` to `moving_key`."""
        for r in self.all():
            if (r["fixed"].get("key") == fixed_key and r["moving"].get("key") == moving_key
                    and (kind is None or r.get("kind") == kind)):
                return r
        return None

    def link(self, a_key: str, b_key: str) -> Optional[tuple]:
        """(T, how, ids): the matrix taking scan a's millimetres to scan b's, from a transform
        kept between them either way round, or through a scan both were registered to."""
        if a_key == b_key:
            return np.eye(4), "same scan", []
        r = self.find(a_key, b_key)
        if r is not None:
            return np.asarray(r["matrix"], float), "registered", [r["id"]]
        r = self.find(b_key, a_key)
        if r is not None:
            return np.linalg.inv(np.asarray(r["matrix"], float)), "registered", [r["id"]]
        from_a = {x["fixed"]["key"]: x for x in self.all() if x["moving"].get("key") == a_key}
        for x in self.all():
            if x["moving"].get("key") == b_key and x["fixed"].get("key") in from_a:
                ra = from_a[x["fixed"]["key"]]
                T = np.asarray(x["matrix"], float) @ np.linalg.inv(np.asarray(ra["matrix"], float))
                return T, "registered to a common scan", [ra["id"], x["id"]]
        return None


def itk_text(rec: dict) -> str:
    """The transform as an ITK transform file (ANTs, ITK-SNAP, Slicer read it): an affine in
    LPS millimetres mapping the fixed scan's points to the moving scan's."""
    T = np.asarray(rec["matrix"], float)
    D = np.diag([-1.0, -1.0, 1.0, 1.0])
    L = D @ T @ D
    params = [*L[:3, :3].reshape(-1), *L[:3, 3]]
    fmt = " ".join(repr(float(x)) for x in params)
    return ("#Insight Transform File V1.0\n#Transform 0\n"
            "Transform: AffineTransform_double_3_3\n"
            f"Parameters: {fmt}\nFixedParameters: 0 0 0\n")
