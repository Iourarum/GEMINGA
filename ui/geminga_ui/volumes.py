"""Volumes in scanner space: where every voxel is in millimetres, the lesions of a mask, a mask
drawn over the scan it belongs to, the scans of one subject grouped as a study, and what changed
in a mask between two of its timepoints.

Conventions — the core's, restated once. A volume's array is (axis 0, 1, 2): for a NIfTI the
file's axes 2, 1, 0, for a DICOM series (slice, row, column). The affine the core keeps maps the
file's own index order to RAS+ millimetres. `index_to_world` here is that affine with its first
three columns put in array order, so the voxel `(a0, a1, a2)` sits at
`index_to_world @ (a0, a1, a2, 1)`; it is the only form the page is given, so no screen has to
know which way round a file was written.

Nothing here registers or resamples images for analysis. Two scans are shown "at the same point"
by their affines alone: right when they were acquired in one session or co-registered before,
and visibly wrong otherwise — the page says which frame each affine names.
"""
from __future__ import annotations

import math
import os
import re
import time
from typing import Optional, Sequence

import numpy as np

from .web import HTTPError

__all__ = ["index_to_world", "frame_of", "geometry", "same_grid", "components",
           "overlay_slice", "resample_slice", "as_transform", "study_of", "study_candidates",
           "open_study", "lesion_changes", "slice_for", "SEQ_ORDER"]

# array index (a0, a1, a2) -> file index (a2, a1, a0)
_TO_FILE = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
_XFORM = {1: "scanner", 2: "aligned", 3: "Talairach", 4: "MNI", 5: "template"}
#: the order sequences are laid out in a study, masks last
SEQ_ORDER = ("FLAIR", "T1w", "T2w", "PDw", "SWI", "DWI", "unknown", "MASK")
#: the most components whose details (centroid, a voxel inside, box) are worked out
MAX_LISTED = 2000


# ---------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------

def index_to_world(vol) -> Optional[np.ndarray]:
    """The 4 x 4 matrix taking an array index (a0, a1, a2, 1) to RAS+ millimetres, or None."""
    A = getattr(vol, "affine", None)
    if A is None:
        return None
    A = np.asarray(A, float)
    if A.shape != (4, 4) or not np.all(np.isfinite(A)):
        return None
    M = A @ _TO_FILE
    if abs(np.linalg.det(M[:3, :3])) < 1e-12:
        return None
    return M


def frame_of(vol) -> str:
    """Which space the affine puts the voxels in: the scanner's, or an aligned or standard space
    the NIfTI header names; "voxel grid" when the header names none and the affine is only
    nibabel's guess from the voxel size; "none" without an affine."""
    if index_to_world(vol) is None:
        return "none"
    hdr = getattr(vol, "header", None)
    if hdr is not None:
        try:
            s, q = int(hdr["sform_code"]), int(hdr["qform_code"])
        except Exception:
            return "scanner"
        if s > 0:
            return _XFORM.get(s, "scanner")
        if q > 0:
            return _XFORM.get(q, "scanner")
        return "voxel grid"
    return "scanner"                     # a DICOM series: patient coordinates, from its positions


def geometry(vol) -> dict:
    """What the page needs to place a voxel: both matrices, the frame, the volume's box in mm."""
    M = index_to_world(vol)
    out: dict = {"frame": frame_of(vol), "index_to_world": None, "world_to_index": None,
                 "world_bounds": None}
    if M is None:
        return out
    shape = [int(n) for n in vol.shape[:3]]
    corners = np.array([[a, b, c, 1.0] for a in (-0.5, shape[0] - 0.5)
                        for b in (-0.5, shape[1] - 0.5) for c in (-0.5, shape[2] - 0.5)])
    w = (M @ corners.T)[:3]
    out.update({"index_to_world": np.round(M, 6).tolist(),
                "world_to_index": np.round(np.linalg.inv(M), 9).tolist(),
                "world_bounds": [[round(float(w[i].min()), 3), round(float(w[i].max()), 3)]
                                 for i in range(3)]})
    return out


def same_grid(va, vb, atol: float = 1e-3) -> bool:
    """The same voxels: equal shapes, and the same affine (or neither has one)."""
    if tuple(va.shape[:3]) != tuple(vb.shape[:3]):
        return False
    a, b = index_to_world(va), index_to_world(vb)
    if a is None or b is None:
        return a is None and b is None
    return bool(np.allclose(a, b, atol=atol))


def _vol(ds):
    v = ds.view
    vol = getattr(v, "vol", None)
    if vol is None:
        raise HTTPError(400, f"{ds.name} is not a volume")
    return v, vol


# ---------------------------------------------------------------------------------------------
# Connected components: the lesions of a mask
# ---------------------------------------------------------------------------------------------

def _label(fg: np.ndarray):
    """(labels, n, method): the 26-connected components of a boolean volume."""
    try:
        from scipy import ndimage as ndi
    except Exception:                                   # the neuro extra does not bring scipy
        lab, n = _label_numpy(fg)
        return lab, n, "numpy"
    st = np.ones((3, 3, 3), bool)
    try:
        lab = np.empty(fg.shape, np.uint16)
        n = ndi.label(fg, structure=st, output=lab)
    except RuntimeError:                                # more than 65,535 components
        lab = np.empty(fg.shape, np.int32)
        n = ndi.label(fg, structure=st, output=lab)
    return lab, int(n), "scipy"


def _label_held(fg: np.ndarray, hold):
    """`_label`, with the lease grown when the labels need more than 16 bits."""
    lab, n, method = _label(fg)
    extra = int(lab.nbytes) - 2 * int(lab.size)
    if extra > 0:
        hold.add(extra)
    return lab, n, method


def _label_numpy(fg: np.ndarray, max_voxels: int = 16_000_000):
    """The same components without scipy: every voxel takes the smallest index among its
    neighbours, with pointer jumping, until nothing changes. Exact, and fine for a mask; a
    foreground box beyond `max_voxels` asks for scipy instead."""
    if not fg.any():
        return np.zeros(fg.shape, np.int32), 0
    box = []
    for ax in range(3):
        nz = np.nonzero(fg.any(axis=tuple(i for i in range(3) if i != ax)))[0]
        box.append(slice(int(nz[0]), int(nz[-1]) + 1))
    sub = fg[tuple(box)]
    if sub.size > max_voxels:
        raise HTTPError(501, f"the mask spans {sub.size:,} voxels; finding its components at "
                             f"that size needs scipy (pip install scipy)")
    n = sub.size
    lab = np.where(sub, np.arange(n, dtype=np.int64).reshape(sub.shape), n)
    sh = sub.shape
    while True:
        p = np.pad(lab, 1, constant_values=n)
        new = lab.copy()
        for dz in range(3):
            for dy in range(3):
                for dx in range(3):
                    np.minimum(new, p[dz:dz + sh[0], dy:dy + sh[1], dx:dx + sh[2]], out=new)
        new[~sub] = n
        flat = new.reshape(-1)
        fgm = flat < n
        while True:                                     # a label names a voxel: take its label
            nxt = flat.copy()
            nxt[fgm] = flat[flat[fgm]]
            if np.array_equal(nxt, flat):
                break
            flat = nxt
        new = flat.reshape(sh)
        if np.array_equal(new, lab):
            break
        lab = new
    roots, inv = np.unique(lab[sub], return_inverse=True)
    tmp = np.zeros(sh, np.int32)
    tmp[sub] = inv.reshape(-1) + 1
    out = np.zeros(fg.shape, np.int32)
    out[tuple(box)] = tmp
    return out, int(len(roots))


def _objects(lab: np.ndarray, n: int) -> list:
    """Per label 1..n, its bounding box as a tuple of slices (None for an empty label)."""
    try:
        from scipy import ndimage as ndi
        return list(ndi.find_objects(lab, max_label=n))
    except Exception:
        pass
    coords = np.nonzero(lab)
    labels = lab[coords].astype(np.int64)
    lo = np.full((3, n + 1), np.iinfo(np.int64).max)
    hi = np.full((3, n + 1), -1)
    for i in range(3):
        np.minimum.at(lo[i], labels, coords[i])
        np.maximum.at(hi[i], labels, coords[i])
    return [None if hi[0, k] < 0 else tuple(slice(int(lo[i, k]), int(hi[i, k]) + 1) for i in range(3))
            for k in range(1, n + 1)]


def _foreground(ds, above: float, label: Optional[float], stride_cap: int = 32):
    """The voxels above a threshold (or equal to one label), read chunk by chunk through the
    dataset's own view and budget, at the finest stride whose analysis fits the slice.
    Returns (fg, stride, values, hold): the hold leases what the analysis keeps."""
    from geminga.journal import recording
    from geminga.view import _Hold, CostError
    v, vol = _vol(ds)
    shape = [int(n) for n in vol.shape[:3]]
    budget = ds.cell.budget
    v.release()
    free = int(budget.available("ram")) if budget is not None else 1 << 62
    plane = shape[1] * shape[2] * np.dtype(vol.dtype).itemsize
    z, stride = 0, 1
    while True:
        dec = [math.ceil(n / stride) for n in shape]
        keep = int(np.prod(dec)) * 3                    # the mask itself and 16-bit labels
        # a quarter of what is free stays for the chunks the volume is read through
        if budget is None or keep + plane <= 0.75 * free:
            break
        if stride >= stride_cap:
            raise CostError(f"finding components needs about {keep:,} bytes but {ds.name}'s "
                            f"slice has {free:,} free; give it a larger slice")
        z, stride = z + 1, stride * 2
    hold = _Hold(budget, "ram", keep)
    try:
        fg = np.zeros(dec, bool)
        values: set = set()
        integer = np.dtype(vol.dtype).kind in "iub"
        v.select(*v._full_window())
        v.set_zoom(z)
        with recording(via="geminga-ui"):
            for item in v.chunks():
                a, w = item if isinstance(item, tuple) else (item, None)
                k0 = (int(w[0]) // stride) if w is not None else 0
                a = np.asarray(a)
                if label is not None:
                    m = a == label
                else:
                    m = a > above
                fg[k0:k0 + a.shape[0]] = m
                if integer and len(values) <= 64:
                    values.update(int(x) for x in np.unique(a[a != 0])[:65])
        v.release()
    except BaseException:
        hold.release()
        v.release()
        raise
    return fg, stride, (sorted(values) if integer and len(values) <= 64 else None), hold


def _component_list(lab, n, stride, shape, M, vox_mm3, limit) -> tuple:
    """The components, largest first: size, centroid, a voxel that lies inside (the one
    nearest the centroid — a ring's centroid is in its hole), the box, the place in mm."""
    sizes = np.bincount(lab.reshape(-1), minlength=n + 1)[1:].astype(np.int64)
    order = np.argsort(-sizes, kind="stable")
    objs = _objects(lab, n)
    out = []
    for k0 in order[:min(limit, MAX_LISTED)]:
        sl = objs[k0]
        if sl is None:
            continue
        m = lab[sl] == (k0 + 1)
        coords = np.nonzero(m)
        off = [s.start for s in sl]
        c = [float(coords[i].mean()) + off[i] for i in range(3)]
        d2 = sum((coords[i] + off[i] - c[i]) ** 2 for i in range(3))
        j = int(np.argmin(d2))
        at = [min(int(coords[i][j] + off[i]) * stride, shape[i] - 1) for i in range(3)]
        cen = [round(c[i] * stride, 2) for i in range(3)]
        vox = int(sizes[k0]) * stride ** 3
        world = None
        if M is not None:
            world = [round(float(x), 2) for x in (M @ np.array([*at, 1.0]))[:3]]
        out.append({"id": len(out) + 1, "_label": int(k0) + 1, "voxels": vox,
                    "mm3": round(vox * vox_mm3, 3), "centroid": cen, "at": at, "world": world,
                    "bbox": [x for i in range(3) for x in (sl[i].start * stride,
                                                           min(sl[i].stop * stride, shape[i]))]})
    return out, sizes


def components(ds, above: float = 0.0, label: Optional[float] = None, min_voxels: int = 1,
               limit: int = 500) -> dict:
    """The connected pieces (26-connectivity) of a mask — the voxels above `above`, or equal to
    `label` — largest first, with their size in voxels and mm³ and where each lies. Read through
    the dataset's view, inside its slice; a volume whose analysis would not fit is analysed at
    a coarser stride, and the answer says so."""
    key = (float(above), None if label is None else float(label), int(min_voxels), int(limit))
    cache = getattr(ds, "_components", None)
    if cache is None:
        cache = ds._components = {}
    if key in cache:
        return cache[key]
    t0 = time.perf_counter()
    with ds.lock:
        _, vol = _vol(ds)
        shape = [int(n) for n in vol.shape[:3]]
        M = index_to_world(vol)
        vmm = getattr(vol, "voxel_mm", None) or (1.0, 1.0, 1.0)
        vox_mm3 = float(np.prod([float(x) for x in vmm]))
        fg, stride, values, hold = _foreground(ds, above, label)
        try:
            lab, n, method = _label_held(fg, hold)
            fg = None
            comps, sizes = _component_list(lab, n, stride, shape, M, vox_mm3, max(limit, 1) * 4)
        finally:
            lab = None
            hold.release()
    keep = [c for c in comps if c["voxels"] >= min_voxels][:limit]
    for i, c in enumerate(keep):
        c["id"] = i + 1
        c.pop("_label", None)
    total = int(sizes.sum()) * stride ** 3
    out = {"components": keep, "n": int(n), "n_large": int((sizes * stride ** 3 >= min_voxels).sum()),
           "voxels": total, "mm3": round(total * vox_mm3, 3), "voxel_mm3": round(vox_mm3, 6),
           "stride": stride, "approximate": stride > 1, "above": float(above), "label": label,
           "values": values, "connectivity": 26, "method": method, "shape": shape,
           "seconds": round(time.perf_counter() - t0, 4)}
    if len(cache) >= 6:
        cache.pop(next(iter(cache)))
    cache[key] = out
    return out


# ---------------------------------------------------------------------------------------------
# A mask over the scan it belongs to
# ---------------------------------------------------------------------------------------------

def _as_labels(a: np.ndarray) -> np.ndarray:
    """Mask values as 0..255: integers clipped, floats (a probability map) rounded."""
    a = np.asarray(a)
    if a.dtype.kind == "f":
        a = np.rint(np.nan_to_num(a, nan=0.0))
    return np.clip(a, 0, 255).astype(np.uint8)


def as_transform(T) -> Optional[np.ndarray]:
    """A 4 x 4 matrix from 16 numbers (row by row, a list or "a,b,c,…") or a nested list;
    None for nothing given or the identity."""
    if T is None or (isinstance(T, str) and not T.strip()):
        return None
    try:
        if isinstance(T, str):
            vals = [float(x) for x in T.replace(";", ",").split(",") if x.strip()]
        else:
            vals = np.asarray(T, float).reshape(-1).tolist()
        M = np.asarray(vals, float).reshape(4, 4)
    except (ValueError, TypeError):
        raise HTTPError(400, "a transform is 16 numbers, a 4 x 4 matrix row by row")
    if not np.all(np.isfinite(M)) or abs(np.linalg.det(M[:3, :3])) < 1e-9 or \
            not np.allclose(M[3], [0, 0, 0, 1]):
        raise HTTPError(400, "the transform is not an invertible affine matrix")
    return None if np.allclose(M, np.eye(4), atol=1e-12) else M


def _slice_points(M: np.ndarray, shape, axis: int, index: int, stride: int):
    """(world (4, N), out_shape): the millimetres of every pixel of one slice of a grid, at the
    slice's stride, rows along the first other axis and columns along the second."""
    others = [a for a in range(3) if a != axis]
    rows = np.arange(0, shape[others[0]], stride)
    cols = np.arange(0, shape[others[1]], stride)
    R, C = np.meshgrid(rows, cols, indexing="ij")
    idx = np.empty((4, R.size))
    idx[axis] = index
    idx[others[0]] = R.ravel()
    idx[others[1]] = C.ravel()
    idx[3] = 1.0
    return M @ idx, (len(rows), len(cols))


def _sample(src, ijk: np.ndarray, linear: bool):
    """(values, inside) of the volume `src` at fractional indices `ijk` (3 x N): nearest voxel,
    or trilinear; only the box the points need is read, inside the source's slice."""
    from geminga.view import _Hold
    with src.lock:
        _, vol = _vol(src)
        shape = np.array([int(n) for n in vol.shape[:3]])
        if linear:
            ok = np.all((ijk > -0.5) & (ijk < (shape - 0.5)[:, None]), axis=0)
        else:
            m = np.rint(ijk).astype(np.int64)
            ok = np.all((m >= 0) & (m < shape[:, None]), axis=0)
        out = np.full(ijk.shape[1], np.nan if linear else 0, np.float32)
        if not ok.any():
            return out, ok
        if linear:
            q = np.clip(ijk[:, ok], 0, (shape - 1)[:, None])
            lo = np.floor(q.min(axis=1)).astype(np.int64)
            hi = np.minimum(np.floor(q.max(axis=1)).astype(np.int64) + 2, shape)
        else:
            q = m[:, ok]
            lo = q.min(axis=1)
            hi = q.max(axis=1) + 1
        need = int(np.prod(hi - lo)) * (np.dtype(vol.dtype).itemsize + (4 if linear else 0))
        with _Hold(src.cell.budget, "ram", need):
            box = vol.slab(int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))
            if box.ndim > 3:
                box = box[..., 0]
            if linear:
                from .register import _trilinear
                b = np.asarray(box, np.float32)
                if min(b.shape) < 2:                        # a one-voxel-thin box: pad to two
                    b = np.pad(b, [(0, 1 if n < 2 else 0) for n in b.shape], mode="edge")
                v, _ = _trilinear(b, q - lo[:, None])
                out[ok] = v
            else:
                sel = q - lo[:, None]
                out[ok] = np.asarray(box)[sel[0], sel[1], sel[2]]
            box = None
    return out, ok


def overlay_slice(base, mask, axis: int, index: int, stride: int, transform=None) -> tuple:
    """(meta, arrays): the mask's values on one slice of the base volume, at the base slice's
    own stride, so the two lie pixel on pixel. The same grid is read straight across; another
    grid, or the same through a `transform` (the base's millimetres to the mask's), is sampled
    through both affines, nearest voxel, reading only the box it needs."""
    from geminga.journal import recording
    axis, index, stride = int(axis), int(index), max(1, int(stride))
    T = as_transform(transform)
    if axis not in (0, 1, 2):
        raise HTTPError(400, "axis must be 0, 1 or 2")
    with base.lock:
        _, bvol = _vol(base)
        bshape = [int(n) for n in bvol.shape[:3]]
        Mb = index_to_world(bvol)
    if not 0 <= index < bshape[axis]:
        raise HTTPError(400, f"index {index} is outside 0..{bshape[axis] - 1}")
    others = [a for a in range(3) if a != axis]
    out_shape = [math.ceil(bshape[a] / stride) for a in others]
    t0 = time.perf_counter()
    with mask.lock:
        v, mvol = _vol(mask)
        mshape = [int(n) for n in mvol.shape[:3]]
        Mm = index_to_world(mvol)
        same = T is None and mshape == bshape and (
            (Mb is None and Mm is None) or
            (Mb is not None and Mm is not None and np.allclose(Mb, Mm, atol=1e-3)))
        if same:
            w = [0, mshape[0], 0, mshape[1], 0, mshape[2]]
            w[2 * axis], w[2 * axis + 1] = index, index + 1
            v.select(*w)
            v.set_zoom(int(round(math.log2(stride))))
            if int(v.stride) != stride:
                raise HTTPError(400, f"stride {stride} is not a power of two")
            with recording(via="geminga-ui"):
                a = v.load()
            try:
                a = np.asarray(a)
                a = np.take(a, 0, axis=axis) if a.ndim == 3 else a.reshape(a.shape[-2:])
                lab = _as_labels(a)
            finally:
                a = None
                v.release()
    if not same:
        if Mb is None or Mm is None:
            raise HTTPError(400, f"{mask.name} and {base.name} have different grids and no "
                                 f"affine to relate them; a mask can only be drawn over a scan "
                                 f"of the same grid, or with both affines known")
        world, out_shape = _slice_points(Mb, bshape, axis, index, stride)
        if T is not None:
            world = T @ world
        ijk = (np.linalg.inv(Mm) @ world)[:3]
        with recording(via="geminga-ui"):
            vals, _ = _sample(mask, ijk, linear=False)
        lab = _as_labels(vals).reshape(out_shape)
    vals = np.unique(lab)
    meta = {"axis": axis, "index": index, "stride": stride, "shape": list(lab.shape),
            "same_grid": bool(same), "transformed": T is not None, "mask": mask.id,
            "values": [int(x) for x in vals[vals > 0][:32]],
            "seconds": round(time.perf_counter() - t0, 4)}
    return meta, [("overlay", np.ascontiguousarray(lab))]


def resample_slice(base, src, axis: int, index: int, stride: int, transform=None) -> tuple:
    """(meta, arrays): another scan's intensities on one slice of the base volume, at the base
    slice's stride, through both affines and a `transform` (the base's millimetres to the
    source's), trilinear; NaN where the slice leaves the source. What a flicker between two
    timepoints shows."""
    from geminga.journal import recording
    from .datasets import display_range
    axis, index, stride = int(axis), int(index), max(1, int(stride))
    T = as_transform(transform)
    if axis not in (0, 1, 2):
        raise HTTPError(400, "axis must be 0, 1 or 2")
    with base.lock:
        _, bvol = _vol(base)
        bshape = [int(n) for n in bvol.shape[:3]]
        Mb = index_to_world(bvol)
    with src.lock:
        _, svol = _vol(src)
        Ms = index_to_world(svol)
    if Mb is None or Ms is None:
        raise HTTPError(400, "both scans need an affine to be drawn one over the other")
    if not 0 <= index < bshape[axis]:
        raise HTTPError(400, f"index {index} is outside 0..{bshape[axis] - 1}")
    t0 = time.perf_counter()
    world, out_shape = _slice_points(Mb, bshape, axis, index, stride)
    if T is not None:
        world = T @ world
    ijk = (np.linalg.inv(Ms) @ world)[:3]
    with recording(via="geminga-ui"):
        vals, ok = _sample(src, ijk, linear=True)
    a = vals.reshape(out_shape)
    fin = a[np.isfinite(a)]
    meta = {"axis": axis, "index": index, "stride": stride, "shape": list(a.shape),
            "source": src.id, "transformed": T is not None,
            "inside": round(float(ok.mean()) if ok.size else 0.0, 4),
            "range": list(display_range(fin, 1, 99)) if fin.size else [0.0, 1.0],
            "min": float(fin.min()) if fin.size else 0.0, "max": float(fin.max()) if fin.size else 0.0,
            "seconds": round(time.perf_counter() - t0, 4)}
    return meta, [("slice", np.ascontiguousarray(a, np.float32))]


# ---------------------------------------------------------------------------------------------
# Studies: the scans of one subject, by session and sequence
# ---------------------------------------------------------------------------------------------

_VOL_EXT = (".nii", ".nii.gz")


def _small_tree(root: str, max_entries: int = 20000, max_seconds: float = 3.0) -> Optional[int]:
    """How many volumes lie under `root`, or None when the folder is too big to group here
    (more than `max_entries` entries, or a walk longer than `max_seconds`)."""
    t0 = time.monotonic()
    seen = vols = 0
    for dp, dns, fs in os.walk(root):
        dns[:] = [d for d in dns if not d.startswith(".")]
        seen += len(dns) + len(fs)
        vols += sum(1 for f in fs if f.lower().endswith(_VOL_EXT))
        if seen > max_entries or time.monotonic() - t0 > max_seconds:
            return None
    return vols


def _seq_key(s: str):
    base = re.sub(r"_\d+$", "", s)
    i = SEQ_ORDER.index(base) if base in SEQ_ORDER else len(SEQ_ORDER) - 1.5
    return (i, s)


#: anatomical segmentations — FreeSurfer, SynthSeg, FastSurfer, BIDS dseg and probseg: label
#: volumes of the brain's structures, never a lesion mask, whatever a guess from the name says
#: (the core calls anything with "seg" in it a mask, and `T1w_aseg` a T1w)
_SEG_NAME = re.compile(r"(?<![a-z])(?:aparc|aseg|wmparc|synthseg|fastsurfer|dseg|probseg|parcellation)(?![a-z])",
                       re.I)
#: … unless the name says lesion
_LESION_WORDS = re.compile(r"lesion|wmh|plaque", re.I)


def is_segmentation(name: str) -> bool:
    """A file named as an anatomical segmentation (aseg, aparc, SynthSeg, BIDS dseg…), not a
    lesion mask."""
    stem = os.path.basename(str(name))
    return bool(_SEG_NAME.search(stem)) and not _LESION_WORDS.search(stem)


def sequence_of(name: str, guessed: Optional[str]) -> Optional[str]:
    """The core's guess at a file's sequence, with segmentations called SEG."""
    return "SEG" if is_segmentation(name) else guessed


def _cohort(root: str):
    import warnings
    from geminga.neuro import Cohort
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # duplicates are kept as FLAIR_2, said below
        c = Cohort(root)
    # segmentations out of the masks and scans: a SEG of their own, and the lesion mask that an
    # aseg pushed to MASK_2 back to MASK
    for s in c:
        for ses, seqs in list(s.sessions.items()):
            if not any(is_segmentation(p) for p in seqs.values()):
                continue
            kept = [(q, p) for q, p in seqs.items() if not is_segmentation(p)]
            segs = [p for q, p in sorted(seqs.items()) if is_segmentation(p)]
            out: dict = {}
            for q, p in kept:
                base = re.sub(r"_\d+$", "", q)
                key = base
                n = 2
                while key in out:
                    key = f"{base}_{n}"
                    n += 1
                out[key] = p
            for i, p in enumerate(segs):
                out["SEG" if i == 0 else f"SEG_{i + 1}"] = p
            s.sessions[ses] = out
    return c


def _subject_rows(session, subj, open_by_path) -> list:
    from geminga.neuro import _natural
    rows = []
    for ses in sorted(subj.sessions, key=_natural):
        vols = []
        for seq in sorted(subj.sessions[ses], key=_seq_key):
            p = subj.sessions[ses][seq]
            try:
                size = os.path.getsize(p)
            except OSError:
                size = None
            vols.append({"sequence": seq, "path": p, "name": os.path.basename(p),
                         "bytes": size, "open_as": open_by_path.get(p)})
        rows.append({"id": str(ses), "volumes": vols})
    return rows


def study_of(session, path: str) -> dict:
    """The study a scan or a folder belongs to.

    For a folder, its volumes grouped into subjects, sessions and sequences (the core's
    `Cohort`, which knows BIDS, MSLesSeg-like and directory-named layouts). For a file, the
    same for the folder above it — up to four levels, staying under the roots and stopping at a
    folder too big to walk — that holds the most scans of the file's subject (the highest such
    folder, so the study's other subjects come with it)."""
    from .fsaccess import kind_of
    p = session.roots.resolve(path)
    open_by_path = {d.target: d.id for d in session.datasets.values() if d.state != "closed"}
    if os.path.isdir(p) and kind_of(p, True) == "volume":
        return {"root": None, "subjects": [], "subject": None,
                "note": "a DICOM series is one scan; studies are grouped from NIfTI files"}
    if os.path.isdir(p):
        if _small_tree(p) is None:
            raise HTTPError(400, f"{p} holds too many files to group here; pick a subject's or "
                                 f"a study's folder")
        c = _cohort(p)
        subjects = [{"id": s.id, "n": sum(len(x) for x in s.sessions.values()),
                     "sessions": _subject_rows(session, s, open_by_path)}
                    for s in sorted(c, key=lambda s: _natural_key(s.id))]
        return {"root": c.root, "subjects": subjects, "report": c.report(),
                "unassigned": c.unassigned[:50]}
    best = None
    cand = os.path.dirname(p)
    for _ in range(4):
        if not session.roots.allowed(cand) or _small_tree(cand) is None:
            break
        c = _cohort(cand)
        for s in c:
            hit = next(((ses, seq) for ses, seqs in s.sessions.items()
                        for seq, q in seqs.items() if q == p), None)
            if hit is not None:
                n = sum(len(x) for x in s.sessions.values())
                if best is None or n >= best[0]:      # as many scans higher up: the study's
                    best = (n, c, s, hit)             # own folder, with its other subjects
                break
        parent = os.path.dirname(cand)
        if parent == cand:
            break
        cand = parent
    if best is None:
        return {"root": None, "subjects": [], "subject": None,
                "note": "no study layout recognised around this scan"}
    n, c, s, (ses, seq) = best
    return {"root": c.root, "subject": s.id, "session": str(ses), "sequence": seq,
            "subjects": [{"id": s.id, "n": n, "sessions": _subject_rows(session, s, open_by_path)}],
            "report": c.report()}


_CANDIDATES: dict = {"t": 0.0, "out": None}


def study_candidates(session, limit: int = 30, max_seconds: float = 4.0) -> list:
    """Folders under the roots that hold a study — two subjects or more, or one seen at several
    timepoints — found from the file index (no walk of the roots). The deepest such folder wins
    unless the one above it adds subjects of its own or is a BIDS dataset's folder (it holds
    participants.tsv or dataset_description.json), so a study is listed once, at its own folder,
    not at each of its subjects' nor at the folder of everything. Kept for a minute."""
    now = time.monotonic()
    if _CANDIDATES["out"] is not None and now - _CANDIDATES["t"] < 60:
        return _CANDIDATES["out"]
    vols = [f["path"] for f in session.file_index.snapshot()
            if f.get("kind") == "volume" and str(f.get("path", "")).lower().endswith(_VOL_EXT)]
    seen: set = set()
    for p in vols:
        cur = os.path.dirname(p)
        for _ in range(4):
            if not session.roots.allowed(cur):
                break
            seen.add(cur)
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    accepted: list = []
    for cand in sorted(seen, key=lambda c: (-c.count(os.sep), c))[:400]:
        if time.monotonic() - now > max_seconds:
            break
        if _small_tree(cand, max_entries=5000, max_seconds=1.0) is None:
            continue
        c = _cohort(cand)
        r = c.report()
        if r["subjects"] < 2 and r["longitudinal"] < 1:
            continue
        inner = [o for o in accepted if o["root"].startswith(c.root + os.sep)]
        # a BIDS dataset's own folder says it is the study's, even with one subject in it
        bids = any(os.path.exists(os.path.join(c.root, f))
                   for f in ("participants.tsv", "dataset_description.json"))
        if inner and r["subjects"] <= sum(o["subjects"] for o in inner) and not bids:
            continue
        accepted = [o for o in accepted if o not in inner]
        accepted.append({"root": c.root, "name": os.path.basename(c.root) or c.root, **r})
    out = sorted(accepted, key=lambda o: o["root"])[:limit]
    _CANDIDATES.update(t=now, out=out)
    return out


def _natural_key(s):
    from geminga.neuro import _natural
    return _natural(s)


def slice_for(path: str, default: int) -> int:
    """A slice that holds a volume's analyses (a whole-volume mask, the whole scan read once
    for lesion measurements, a few slabs) — sized from its header in 32 MB steps, between 32 MB
    and the default, so a study's dozen scans open side by side."""
    mb = 32 << 20
    try:
        from geminga.neuro import open_volume
        vol = open_volume(path)
        need = int(vol.nbytes) * 2 + (16 << 20)
        vol.close()
    except Exception:
        return default
    return max(mb, min(default, -(-need // mb) * mb))


def open_study(session, root: str, subject: str, sessions: Optional[Sequence[str]] = None,
               sequences: Optional[Sequence[str]] = None) -> dict:
    """Open every scan of one subject (or the sessions and sequences named), each with a slice
    sized from its header; scans already open are reused. A scan that does not fit is listed
    with the reason, and the rest still open."""
    root = session.roots.resolve(root)
    if _small_tree(root) is None:
        raise HTTPError(400, f"{root} holds too many files to group here")
    c = _cohort(root)
    try:
        s = c[subject]
    except KeyError:
        raise HTTPError(404, f"no subject {subject!r} under {root}")
    want_ses = {str(x) for x in sessions} if sessions else None
    want_seq = set(sequences) if sequences else None
    out, skipped = [], []
    for row in _subject_rows(session, s, {}):
        if want_ses is not None and row["id"] not in want_ses:
            continue
        for vrow in row["volumes"]:
            if want_seq is not None and vrow["sequence"] not in want_seq:
                continue
            p = vrow["path"]
            hit = session.find_open(p)
            if hit is not None:
                out.append({"id": hit.id, "session": row["id"], "sequence": vrow["sequence"],
                            "path": p, "job": None})
                continue
            try:
                size = slice_for(p, session.default_slice())
                ds, job = session.open(p, kind="volume", ram=f"{size}B" if size else None)
            except (MemoryError, HTTPError) as e:
                skipped.append({"path": p, "session": row["id"], "sequence": vrow["sequence"],
                                "reason": str(getattr(e, "message", "") or e)})
                continue
            except Exception as e:                       # a CostError from the workspace
                skipped.append({"path": p, "session": row["id"], "sequence": vrow["sequence"],
                                "reason": f"{type(e).__name__}: {e}"})
                continue
            out.append({"id": ds.id, "session": row["id"], "sequence": vrow["sequence"],
                        "path": p, "job": job.summary()})
    return {"root": c.root, "subject": s.id, "datasets": out, "skipped": skipped}


# ---------------------------------------------------------------------------------------------
# What changed between two timepoints of a mask
# ---------------------------------------------------------------------------------------------

def _labels_full(ds):
    """(labels, n, stride, hold, M, vox_mm3, shape) for a whole mask, inside its slice."""
    _, vol = _vol(ds)
    shape = [int(n) for n in vol.shape[:3]]
    fg, stride, _, hold = _foreground(ds, 0.0, None)
    try:
        lab, n, _ = _label_held(fg, hold)
    except BaseException:
        hold.release()
        raise
    vmm = getattr(vol, "voxel_mm", None) or (1.0, 1.0, 1.0)
    return lab, n, stride, hold, index_to_world(vol), float(np.prod([float(x) for x in vmm])), shape


def labels_onto(lb: np.ndarray, sb: int, Mb: np.ndarray, shape_a, sa: int, Ma: np.ndarray,
                T: Optional[np.ndarray], hold=None, planes: int = 0) -> np.ndarray:
    """The labels `lb` (analysed at stride `sb` on the grid `Mb`) on the grid of `Ma` analysed at
    stride `sa`, nearest voxel, through `T` (a's millimetres to b's; None for the same space).
    Done a few planes at a time; the result is leased in `hold` when one is given."""
    na = [math.ceil(int(n) / sa) for n in shape_a[:3]]
    out = np.zeros(na, lb.dtype)
    if hold is not None:
        hold.add(int(out.nbytes))
    # index on a's analysis grid -> index on b's analysis grid
    Sa = np.diag([float(sa)] * 3 + [1.0])
    Sb_inv = np.diag([1.0 / sb] * 3 + [1.0])
    K = Sb_inv @ np.linalg.inv(Mb) @ (T if T is not None else np.eye(4)) @ Ma @ Sa
    per = planes or max(1, 400_000 // max(na[1] * na[2], 1))
    J, I = np.meshgrid(np.arange(na[1]), np.arange(na[2]), indexing="ij")
    J, I = J.ravel().astype(np.float32), I.ravel().astype(np.float32)
    shb = np.array(lb.shape)[:, None]
    for z0 in range(0, na[0], per):
        z1 = min(z0 + per, na[0])
        Z = np.repeat(np.arange(z0, z1, dtype=np.float32), J.size)
        pts = np.vstack([Z, np.tile(J, z1 - z0), np.tile(I, z1 - z0), np.ones(Z.size, np.float32)])
        q = np.rint(K[:3] @ pts).astype(np.int64)
        ok = np.all((q >= 0) & (q < shb), axis=0)
        plane = np.zeros(Z.size, lb.dtype)
        plane[ok] = lb[q[0, ok], q[1, ok], q[2, ok]]
        out[z0:z1] = plane.reshape(z1 - z0, na[1], na[2])
    return out


def _pairs(la: np.ndarray, lb: np.ndarray, nb: int) -> np.ndarray:
    both = (la > 0) & (lb > 0)
    return np.unique(la[both].astype(np.int64) * (nb + 1) + lb[both].astype(np.int64))


def _trend(va: float, vb: float, grow_pct: float, grow_mm3: float) -> str:
    """enlarging, shrinking or stable: a change counts when it is both `grow_pct` per cent of
    the earlier size and `grow_mm3` cubic millimetres."""
    d = vb - va
    need = max(abs(va) * grow_pct / 100.0, grow_mm3)
    if d >= need:
        return "enlarging"
    if -d >= need:
        return "shrinking"
    return "stable"


def lesion_changes(a, b, transform=None, grow_pct: float = 50.0, grow_mm3: float = 10.0) -> dict:
    """Lesions of mask `a` (the earlier timepoint) matched to those of mask `b` (the later) by
    overlap: a lesion of `b` touching none of `a` is new, one of `a` touching none of `b` is
    gone, the rest persist (merging or splitting when one touches several), and a lasting one
    is enlarging, shrinking or stable by `grow_pct` per cent and `grow_mm3` mm³ together.

    Masks on one grid are compared voxel by voxel. Masks on different grids, or the same
    grids through a `transform` (a's millimetres to b's: a registration of their scans), are
    compared both ways — b's labels on a's grid and a's on b's, nearest voxel — so a lesion a
    coarser grid would miss is still matched. Sizes are each mask's own; nothing is judged."""
    if a.id == b.id:
        raise HTTPError(400, "pick two different masks")
    T = as_transform(transform)
    t0 = time.perf_counter()
    grids = []
    for ds in (a, b):                    # one lock at a time: two screens may ask in either order
        with ds.lock:
            _, vol = _vol(ds)
            grids.append((tuple(int(n) for n in vol.shape[:3]), index_to_world(vol)))
    (sha, ma), (shb, mb) = grids
    same = T is None and sha == shb and ((ma is None and mb is None) or (
        ma is not None and mb is not None and np.allclose(ma, mb, atol=1e-3)))
    if not same and (ma is None or mb is None):
        raise HTTPError(400, f"{a.name} and {b.name} are on different grids and one has no "
                             f"affine: there is no way to tell which voxels correspond")
    with a.lock:
        la, na, sa, ha, Ma, vox_a, shape_a = _labels_full(a)
    try:
        with b.lock:
            lb, nb, sb, hb, Mb, vox_b, shape_b = _labels_full(b)
        try:
            if same and sa != sb:
                same = False                              # analysed at different strides
            size_a = np.bincount(la.reshape(-1), minlength=na + 1).astype(np.int64)
            size_b = np.bincount(lb.reshape(-1), minlength=nb + 1).astype(np.int64)
            if same:
                pairs = _pairs(la, lb, nb)
            else:
                lb_a = labels_onto(lb, sb, Mb, shape_a, sa, Ma, T, ha)
                pairs = _pairs(la, lb_a, nb)
                lb_a = None
                Tinv = None if T is None else np.linalg.inv(T)
                la_b = labels_onto(la, sa, Ma, shape_b, sb, Mb, Tinv, hb)
                pairs = np.union1d(pairs, _pairs(la_b, lb, nb))
                la_b = None
            ia, ib = pairs // (nb + 1), pairs % (nb + 1)
            ca, _ = _component_list(la, na, sa, shape_a, Ma, vox_a, na)
            cb, _ = _component_list(lb, nb, sb, shape_b, Mb, vox_b, nb)
        finally:
            lb = None
            hb.release()
    finally:
        la = None
        ha.release()
    mm3_a = vox_a * sa ** 3
    mm3_b = vox_b * sb ** 3
    # union of the overlap graph: lesions of a and b that touch belong to one track
    parent = {("a", k): ("a", k) for k in range(1, na + 1)}
    parent.update({("b", k): ("b", k) for k in range(1, nb + 1)})

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for x, y in zip(ia.tolist(), ib.tolist()):
        rx, ry = find(("a", x)), find(("b", y))
        if rx != ry:
            parent[ry] = rx
    groups: dict = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)
    rec_a = _records_by_label(ca, na)
    rec_b = _records_by_label(cb, nb)
    tracks = []
    for nodes in groups.values():
        ka = sorted(k for s_, k in nodes if s_ == "a")
        kb = sorted(k for s_, k in nodes if s_ == "b")
        va_ = float(size_a[ka].sum()) * mm3_a if ka else 0.0
        vb_ = float(size_b[kb].sum()) * mm3_b if kb else 0.0
        status = ("new" if not ka else "gone" if not kb else
                  "merged" if len(ka) > 1 and len(kb) == 1 else
                  "split" if len(ka) == 1 and len(kb) > 1 else
                  "persisting" if len(ka) == 1 and len(kb) == 1 else "regrouped")
        lead_a = rec_a.get(max(ka, key=lambda k: size_a[k])) if ka else None
        lead_b = rec_b.get(max(kb, key=lambda k: size_b[k])) if kb else None
        place = lead_b or lead_a
        tracks.append({"status": status, "trend": _trend(va_, vb_, grow_pct, grow_mm3) if ka and kb else None,
                       "a": len(ka), "b": len(kb),
                       "ids_a": sorted(rec_a[k]["id"] for k in ka if k in rec_a),
                       "ids_b": sorted(rec_b[k]["id"] for k in kb if k in rec_b),
                       "mm3_a": round(va_, 3), "mm3_b": round(vb_, 3),
                       "change_mm3": round(vb_ - va_, 3),
                       "change_pct": None if not va_ else round(100.0 * (vb_ - va_) / va_, 1),
                       "frame": "b" if lead_b else "a",
                       "at": place["at"] if place else None,
                       "world": place["world"] if place else None,
                       "at_a": lead_a["at"] if lead_a else None, "world_a": lead_a["world"] if lead_a else None,
                       "at_b": lead_b["at"] if lead_b else None, "world_b": lead_b["world"] if lead_b else None})
    rank = {"new": 0, "split": 1, "merged": 1, "regrouped": 1, "persisting": 2, "gone": 3}
    trank = {"enlarging": 0, "shrinking": 1, "stable": 2, None: 3}
    tracks.sort(key=lambda t: (rank[t["status"]], trank[t["trend"]], -max(t["mm3_a"], t["mm3_b"])))
    counts: dict = {}
    for t in tracks:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
        if t["trend"]:
            counts[t["trend"]] = counts.get(t["trend"], 0) + 1
    return {"same_grid": bool(same), "transformed": T is not None,
            "transform": None if T is None else np.round(T, 8).tolist(),
            "stride": max(sa, sb), "approximate": sa > 1 or sb > 1,
            "grow_pct": float(grow_pct), "grow_mm3": float(grow_mm3),
            "a": {"id": a.id, "name": a.name, "lesions": na,
                  "mm3": round(float(size_a[1:].sum()) * mm3_a, 3)},
            "b": {"id": b.id, "name": b.name, "lesions": nb,
                  "mm3": round(float(size_b[1:].sum()) * mm3_b, 3)},
            "tracks": tracks, "counts": counts, "seconds": round(time.perf_counter() - t0, 4)}


def _records_by_label(comps: list, n: int) -> dict:
    """`_component_list` numbers components by size and keeps the label each came from under
    `_label`: that is how a track finds where its lesions are."""
    return {c["_label"]: c for c in comps if "_label" in c}
