"""Lesion measurements: for every piece of a mask, its size, shape and place, and how bright it is
in each scan of its timepoint against the tissue around it.

What is measured, per lesion (26-connected component of the mask, largest first):

* **size** — voxels and mm³;
* **place** — the centroid in millimetres, and a voxel that lies inside (a ring's centroid is in
  its hole);
* **shape** — the lengths of its three principal axes (the full axes of the solid ellipsoid with
  the same second moments, voxel extent included), their ratio, the direction of the longest,
  the surface (the voxel faces times 2/3, the mean projection factor of a smooth surface) and the
  sphericity π^(1/3) (6V)^(2/3) / A, at most 1;
* **neighbourhood** — how far the centroid of the nearest other lesion is;
* **small** — fewer than 27 voxels (3 x 3 x 3): its size and place hold, its shape is mostly the
  voxel grid's;
* **intensity** in each scan of the same timepoint — median, mean, 10th and 90th percentiles of
  the lesion, and the same of a ring of tissue around it (`ring_mm` thick, other lesions and the
  air left out), with their ratio and the lesion's mean in units of the ring's spread. A FLAIR
  lesion brighter than its surroundings has a ratio above 1; a lesion dark on T1w, below 1.

These are measurements, not judgements: nothing here says what a lesion is. The ring is the
local reference and has the local reference's faults — next to a ventricle it holds fluid, next
to the cortex, grey matter.
"""
from __future__ import annotations

import csv
import io
import math
import time
from typing import Optional, Sequence

import numpy as np

from .volumes import (_foreground, _label_held, _objects, _vol, index_to_world, MAX_LISTED)
from .web import HTTPError

__all__ = ["measure", "lesions_csv", "RING_MM"]

#: how thick the ring of surrounding tissue is, in millimetres
RING_MM = 2.0


def _dilate(m: np.ndarray, it: int) -> np.ndarray:
    """`it` steps of a 3 x 3 x 3 dilation, done axis by axis."""
    out = m.copy()
    for _ in range(max(0, int(it))):
        for ax in range(3):
            o = out.copy()
            a = [slice(None)] * 3
            b = [slice(None)] * 3
            a[ax], b[ax] = slice(1, None), slice(None, -1)
            o[tuple(a)] |= out[tuple(b)]
            o[tuple(b)] |= out[tuple(a)]
            out = o
    return out


def _surface(m: np.ndarray, spacing) -> tuple:
    """(area in mm², method) of a boolean crop padded by one voxel of background: the voxel faces
    between inside and outside, times 2/3 — the mean projection factor of a smooth surface at
    random orientation. Within about 1% of 4πr² for a digitised ball from a radius of 4 voxels;
    one method everywhere, so the numbers do not depend on what else is installed."""
    area = 0.0
    for ax in range(3):
        f = int(np.count_nonzero(np.diff(m.astype(np.int8), axis=ax)))
        others = [spacing[i] for i in range(3) if i != ax]
        area += f * others[0] * others[1]
    return area * 2.0 / 3.0, "faces"


class _Scan:
    """One scan's voxels as the measurements read them: the whole volume, read once through its
    view inside its slice, or — when that does not fit — the box each lesion needs."""

    def __init__(self, ds, sequence: str):
        self.ds, self.sequence = ds, sequence
        with ds.lock:
            _, vol = _vol(ds)
            self.shape = np.array([int(n) for n in vol.shape[:3]])
            self.M = index_to_world(vol)
            self.dtype = vol.dtype
        self.arr = None
        self.hold = None
        self.background = -np.inf

    def load(self) -> None:
        from geminga.journal import recording
        from geminga.view import _Hold
        from .register import _threshold
        ds = self.ds
        need = int(np.prod(self.shape)) * np.dtype(self.dtype).itemsize
        try:
            self.hold = _Hold(ds.cell.budget, "ram", need)
        except Exception:                   # MemoryError, CostError: box by box instead
            self.hold = None
            return
        try:
            with ds.lock:
                v, vol = _vol(ds)
                arr = np.empty(tuple(self.shape), self.dtype)
                v.release()
                v.select(*v._full_window())
                v.set_zoom(0)
                with recording(via="geminga-ui"):
                    for item in v.chunks():
                        a, w = item if isinstance(item, tuple) else (item, (0, self.shape[0]))
                        a = np.asarray(a)
                        if a.ndim > 3:
                            a = a[..., 0]
                        arr[int(w[0]):int(w[0]) + a.shape[0]] = a
                v.release()
            self.arr = arr
            step = max(1, int(round((arr.size / 2e6) ** (1 / 3))))
            self.background = float(_threshold(np.asarray(arr[::step, ::step, ::step], np.float32)))
        except Exception:
            self.release()
            self.arr = None

    def values(self, idx: np.ndarray) -> np.ndarray:
        """float32 values at integer indices (3 x N) of this scan; NaN outside it."""
        out = np.full(idx.shape[1], np.nan, np.float32)
        if idx.shape[1] == 0:
            return out
        ok = np.all((idx >= 0) & (idx < self.shape[:, None]), axis=0)
        if not ok.any():
            return out
        q = idx[:, ok]
        if self.arr is not None:
            out[ok] = self.arr[q[0], q[1], q[2]]
            return out
        from geminga.view import _Hold
        lo, hi = q.min(axis=1), q.max(axis=1) + 1
        need = int(np.prod(hi - lo)) * np.dtype(self.dtype).itemsize
        with self.ds.lock, _Hold(self.ds.cell.budget, "ram", need):
            _, vol = _vol(self.ds)
            box = vol.slab(int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))
            if box.ndim > 3:
                box = box[..., 0]
            s = q - lo[:, None]
            out[ok] = box[s[0], s[1], s[2]]
        return out

    def release(self) -> None:
        if self.hold is not None:
            self.hold.release()
        self.hold = None
        self.arr = None


def _stats(v: np.ndarray, ring: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    ring = ring[np.isfinite(ring)]
    out: dict = {"n": int(v.size), "ring_n": int(ring.size)}
    if v.size:
        p10, med, p90 = np.percentile(v, [10, 50, 90])
        out.update(median=round(float(med), 4), mean=round(float(v.mean()), 4),
                   p10=round(float(p10), 4), p90=round(float(p90), 4))
    if ring.size:
        rmed = float(np.median(ring))
        rmean, rsd = float(ring.mean()), float(ring.std())
        out.update(ring_median=round(rmed, 4), ring_mean=round(rmean, 4), ring_sd=round(rsd, 4))
        if v.size and rmed > 0:
            out["ratio"] = round(float(np.median(v)) / rmed, 4)
        if v.size and rsd > 0:
            out["z"] = round((float(v.mean()) - rmean) / rsd, 3)
    return out


def measure(mask, scans: Sequence = (), *, above: float = 0.0, label: Optional[float] = None,
            ring_mm: float = RING_MM, limit: int = MAX_LISTED, job=None) -> dict:
    """Every lesion of `mask` (an open volume: the voxels above `above`, or equal to `label`)
    measured, largest first; `scans` are (sequence, open volume) pairs of the same timepoint
    whose intensities are read in and around each lesion."""
    t0 = time.perf_counter()
    if not ring_mm >= 0:
        raise HTTPError(400, "ring_mm must be zero or more")
    with mask.lock:
        _, vol = _vol(mask)
        shape = [int(n) for n in vol.shape[:3]]
        M = index_to_world(vol)
        vmm = np.array([float(x) for x in (getattr(vol, "voxel_mm", None) or (1.0, 1.0, 1.0))][:3])
        fg, stride, _, hold = _foreground(mask, above, label)
        try:
            lab, n, method = _label_held(fg, hold)
        except BaseException:
            hold.release()
            raise
    fg = None
    readers = []
    try:
        if job is not None:
            job.step(0.15, f"{n} lesion{'s' if n != 1 else ''} in {mask.name}")
        sizes = np.bincount(lab.reshape(-1), minlength=n + 1)[1:].astype(np.int64)
        order = np.argsort(-sizes, kind="stable")
        objs = _objects(lab, n)
        Ms = M if M is not None else np.diag([*vmm, 1.0])     # no affine: the voxel size alone
        # the analysis grid: every stride-th voxel
        S = np.diag([float(stride)] * 3 + [1.0])
        Mg = Ms @ S
        spacing = np.sqrt((Mg[:3, :3] ** 2).sum(0))
        vox_mm3 = float(abs(np.linalg.det(Mg[:3, :3])))
        E = (Mg[:3, :3] @ Mg[:3, :3].T) / 12.0          # a voxel's own second moment
        it = max(1, int(round(ring_mm / float(spacing.min())))) if ring_mm > 0 else 0
        for seq, ds in scans:
            r = _Scan(ds, seq)
            if r.M is None and not (list(r.shape) == shape and M is None):
                continue                                 # no way to place its voxels
            r.load()
            readers.append(r)
        same = {id(r): (M is not None and r.M is not None and list(r.shape) == shape
                        and np.allclose(r.M, M, atol=1e-3)) or (M is None and r.M is None)
                for r in readers}
        to_scan = {id(r): (np.linalg.inv(r.M) @ Mg if r.M is not None and not same[id(r)] else None)
                   for r in readers}
        out = []
        surf_method = None
        todo = order[:min(int(limit), MAX_LISTED)]
        for rank, k0 in enumerate(todo):
            sl = objs[k0]
            if sl is None:
                continue
            k = int(k0) + 1
            lo = [max(0, s.start - it - 1) for s in sl]
            hi = [min(lab.shape[i], sl[i].stop + it + 1) for i in range(3)]
            crop = lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            m = crop == k
            cz = np.nonzero(m)
            g = np.vstack([cz[i] + lo[i] for i in range(3)]).astype(float)   # analysis grid
            w = (Mg @ np.vstack([g, np.ones(g.shape[1])]))[:3]
            cen = w.mean(axis=1)
            C = np.cov(w, bias=True) if w.shape[1] > 1 else np.zeros((3, 3))
            lam, vec = np.linalg.eigh(C + E)
            o = np.argsort(-lam)
            lam, vec = np.maximum(lam[o], 0), vec[:, o]
            axes = [2.0 * math.sqrt(5.0 * float(x)) for x in lam]
            d = vec[:, 0]
            d = d * (1 if d[int(np.argmax(np.abs(d)))] >= 0 else -1)
            area, surf_method = _surface(np.pad(m, 1), spacing)
            V = float(sizes[k0]) * vox_mm3
            sph = min(1.0, (math.pi ** (1 / 3)) * (6 * V) ** (2 / 3) / area) if area > 0 else None
            # a voxel inside, nearest the centroid
            gi = np.vstack([cz[i] + lo[i] for i in range(3)])
            c_idx = g.mean(axis=1)
            j = int(np.argmin(((gi - c_idx[:, None]) ** 2).sum(0)))
            at = [min(int(gi[i, j]) * stride, shape[i] - 1) for i in range(3)]
            rec = {"id": rank + 1, "voxels": int(sizes[k0]) * stride ** 3, "mm3": round(V, 3),
                   "world": [round(float(x), 2) for x in cen],
                   "at": at, "at_world": [round(float(x), 2) for x in (Ms @ np.array([*at, 1.0]))[:3]],
                   "bbox": [x for i in range(3) for x in (sl[i].start * stride, min(sl[i].stop * stride, shape[i]))],
                   "axes_mm": [round(x, 3) for x in axes],
                   "elongation": round(axes[0] / axes[2], 3) if axes[2] > 0 else None,
                   "direction": [round(float(x), 4) for x in d],
                   "surface_mm2": round(area, 3), "sphericity": None if sph is None else round(sph, 4),
                   # a lesion of a few voxels has a size and a place; its shape is the grid's
                   "small": int(sizes[k0]) < 27}
            if readers:
                ring = _dilate(m, it) & (crop == 0) if it else np.zeros_like(m)
                rz = np.nonzero(ring)
                rg = np.vstack([rz[i] + lo[i] for i in range(3)]).astype(float)
                inten = {}
                for r in readers:
                    if same[id(r)]:
                        li = (g * stride).astype(np.int64)
                        ri = (rg * stride).astype(np.int64)
                    else:
                        K = to_scan[id(r)]
                        li = np.rint(K[:3] @ np.vstack([g, np.ones(g.shape[1])])).astype(np.int64)
                        ri = np.rint(K[:3] @ np.vstack([rg, np.ones(rg.shape[1])])).astype(np.int64)
                    lv = r.values(li)
                    rv = r.values(ri)
                    rv = rv[rv > r.background]
                    inten[r.sequence] = _stats(lv, rv)
                rec["intensity"] = inten
            out.append(rec)
            if job is not None and rank % 25 == 0:
                job.step(0.15 + 0.8 * rank / max(len(todo), 1), f"measured {rank + 1} of {len(todo)}")
        _nearest(out)
    finally:
        for r in readers:
            r.release()
        lab = None
        hold.release()
    lens = [r["axes_mm"][0] for r in out]
    total = float(sizes.sum()) * vox_mm3
    return {"mask": {"id": mask.id, "name": mask.name}, "n": int(n), "measured": len(out),
            "mm3": round(total, 3), "voxel_mm3": round(vox_mm3 / stride ** 3, 6),
            "median_mm3": round(float(np.median([r["mm3"] for r in out])), 3) if out else None,
            "n_3mm": int(sum(1 for x in lens if x >= 3.0)),
            "sequences": [r.sequence for r in readers], "ring_mm": float(ring_mm),
            "surface": "faces x 2/3",
            "stride": stride, "approximate": stride > 1, "method": method,
            "lesions": out, "seconds": round(time.perf_counter() - t0, 4)}



def _nearest(recs: list) -> None:
    """Each lesion's distance to the centroid of the nearest other one, in mm."""
    if len(recs) < 2:
        for r in recs:
            r["nearest_mm"] = None
        return
    P = np.array([r["world"] for r in recs], float)
    best = np.full(len(P), np.inf)
    for i0 in range(0, len(P), 512):
        D = np.sqrt(((P[i0:i0 + 512, None, :] - P[None, :, :]) ** 2).sum(-1))
        for i in range(D.shape[0]):
            D[i, i0 + i] = np.inf
        best[i0:i0 + 512] = D.min(axis=1)
    for r, b in zip(recs, best):
        r["nearest_mm"] = round(float(b), 3)


# ---------------------------------------------------------------------------------------------
# Tables for statistics
# ---------------------------------------------------------------------------------------------

_BASE = ["lesion", "voxels", "mm3", "x_mm", "y_mm", "z_mm", "axis1_mm", "axis2_mm", "axis3_mm",
         "elongation", "surface_mm2", "sphericity", "nearest_mm"]
_INT = ["median", "ring_median", "ratio", "z"]


def lesion_rows(result: dict, extra: Optional[dict] = None) -> list:
    """One flat row per lesion of a `measure` result, intensity columns named by sequence."""
    rows = []
    seqs = result.get("sequences") or []
    for r in result.get("lesions", []):
        row = dict(extra or {})
        row.update({"lesion": r["id"], "voxels": r["voxels"], "mm3": r["mm3"],
                    "x_mm": r["world"][0], "y_mm": r["world"][1], "z_mm": r["world"][2],
                    "axis1_mm": r["axes_mm"][0], "axis2_mm": r["axes_mm"][1], "axis3_mm": r["axes_mm"][2],
                    "elongation": r["elongation"], "surface_mm2": r["surface_mm2"],
                    "sphericity": r["sphericity"], "nearest_mm": r.get("nearest_mm")})
        for s in seqs:
            st = (r.get("intensity") or {}).get(s) or {}
            for k in _INT:
                row[f"{s}_{k}"] = st.get(k)
        rows.append(row)
    return rows


def to_csv(rows: list, first: Sequence[str] = ()) -> str:
    """CSV text of dict rows: the columns named in `first`, then the others in the order met."""
    cols = list(first)
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow(["" if r.get(c) is None else r.get(c) for c in cols])
    return buf.getvalue()


def lesions_csv(result: dict, extra: Optional[dict] = None) -> str:
    return to_csv(lesion_rows(result, extra), list((extra or {}).keys()) + _BASE)
