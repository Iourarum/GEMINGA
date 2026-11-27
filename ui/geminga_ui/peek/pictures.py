"""Looks into pictures: TIFF and OME-TIFF (pyramids, channels), PNG and JPEG, Zarr (OME-Zarr
images, AnnData stores, SpatialData), and medical volumes (NIfTI, DICOM).

A picture's head is its first plane and the pixel values in its top-left corner; its tail, the
last plane and the bottom-right corner. The thumbnail comes from the smallest level of a pyramid
that is still large enough to be seen, so a gigapixel slide costs one small read.
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET

import numpy as np

from ..web import HTTPError
from . import Look, human, to_u8

#: the long side of a thumbnail, in pixels
SIDE = 480
#: the corner of pixel values shown
CORNER = 8
#: a level read whole when it is at most this large; larger, it is read by stride
WHOLE_BYTES = 128 << 20
#: a volume read whole for its three planes when it is at most this large
VOLUME_BYTES = 128 << 20

#: colours of up to four channels drawn together (blue, green, red, white)
_COLOURS = np.asarray([(40, 110, 255), (30, 220, 90), (255, 70, 60), (230, 230, 230)], np.float64)


# ---------------------------------------------------------------------------------------------
# TIFF and OME-TIFF
# ---------------------------------------------------------------------------------------------

def _ome(tf) -> dict:
    out = {"channels": [], "pixel_size": None}
    xml = getattr(tf, "ome_metadata", None)
    if not xml:
        return out
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return out
    pix = next((e for e in root.iter() if e.tag.endswith("}Pixels") or e.tag == "Pixels"), None)
    if pix is not None:
        for e in pix:
            if e.tag.endswith("Channel"):
                out["channels"].append(e.get("Name") or e.get("Fluor") or e.get("ID") or "")
        sx, unit = pix.get("PhysicalSizeX"), pix.get("PhysicalSizeXUnit") or "µm"
        if sx:
            out["pixel_size"] = f"{float(sx):.4g} {unit}"
    return out


def _level_index(levels, side: int) -> int:
    """The smallest level whose long side is still at least `side`."""
    best = 0
    for i, lv in enumerate(levels):
        shp = lv.shape
        ax = lv.axes
        h = shp[ax.index("Y")] if "Y" in ax else shp[-2]
        w = shp[ax.index("X")] if "X" in ax else shp[-1]
        if max(h, w) >= side:
            best = i
    return best


def _select(axes: str, shape: tuple, end: str, channel) -> tuple:
    """An index into a TIFF series: every axis but Y, X (and samples S) fixed — the first
    plane for a head, the last for a tail; the channel asked for, or all of them (None)."""
    key = []
    for ax, n in zip(axes, shape):
        if ax in "YXS":
            key.append(slice(None))
        elif ax == "C":
            key.append(slice(None) if channel is None else int(channel))
        else:                                                     # Z, T, Q, I…: first or last
            key.append(0 if end == "head" else n - 1)
    return tuple(key)


def _read(arr, key: tuple, stride: int, look: Look):
    """arr[key] with Y and X taken every `stride`th pixel."""
    k = list(key)
    out = np.asarray(arr[tuple(k)])
    if stride > 1:
        # Y and X are the two axes before S, or the last two
        sl = [slice(None)] * out.ndim
        yx = [out.ndim - 3, out.ndim - 2] if out.ndim >= 3 and out.shape[-1] in (3, 4) and out.dtype == np.uint8 \
            else [out.ndim - 2, out.ndim - 1]
        for a in yx:
            sl[a] = slice(None, None, stride)
        out = out[tuple(sl)]
    look.read(out.nbytes * stride * stride)
    return out


def _composite(planes: np.ndarray) -> np.ndarray:
    """Up to four channels (C, H, W) as one colour picture, each to its own percentiles."""
    c, h, w = planes.shape
    acc = np.zeros((h, w, 3))
    for i in range(min(c, 4)):
        acc += to_u8(planes[i], 0.5, 99.8)[..., None] / 255.0 * _COLOURS[i]
    return np.clip(acc, 0, 255).astype(np.uint8)


def _render(plane: np.ndarray, axes_left: str, channel_names: list, channel) -> tuple:
    """(picture, mode, what it shows) of what `_select` read."""
    a = np.asarray(plane)
    if a.ndim == 3 and a.shape[-1] in (3, 4) and "S" in axes_left:
        rgb = a[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.stack([to_u8(rgb[..., i], 0.5, 99.8) for i in range(3)], -1)
        return rgb, "rgb", "colour"
    if a.ndim == 3:                                               # C, Y, X
        if a.shape[0] <= 4:
            names = channel_names[:a.shape[0]] or [f"channel {i}" for i in range(a.shape[0])]
            return _composite(a), "rgb", "channels " + ", ".join(
                f"{nm or i} in {col}" for i, (nm, col) in enumerate(zip(names, ("blue", "green", "red", "white"))))
        a = a[0]
        channel = 0
    if a.ndim > 2:
        a = a.reshape(a.shape[-2:]) if np.prod(a.shape[:-2]) == 1 else a[(0,) * (a.ndim - 2)]
    nm = (channel_names[channel] if channel is not None and channel < len(channel_names) else None)
    return to_u8(a, 0.5, 99.8), "grey", (f"channel {nm}" if nm else f"channel {channel}" if channel is not None else "")


def _corner_values(arr, axes: str, shape: tuple, end: str, channel, look: Look) -> tuple:
    """The pixel values in the top-left (head) or bottom-right (tail) corner, at full
    resolution: (rows, columns, values)."""
    key = []
    ys = xs = None
    for ax, n in zip(axes, shape):
        if ax == "Y":
            ys = (0, min(CORNER, n)) if end == "head" else (max(0, n - CORNER), n)
            key.append(slice(*ys))
        elif ax == "X":
            xs = (0, min(CORNER, n)) if end == "head" else (max(0, n - CORNER), n)
            key.append(slice(*xs))
        elif ax == "S":
            key.append(0)
        elif ax == "C":
            key.append(0 if channel is None else int(channel))
        else:
            key.append(0 if end == "head" else n - 1)
    v = np.asarray(arr[tuple(key)])
    look.read(v.nbytes)
    v = v.reshape(v.shape[-2:]) if v.ndim > 2 else v
    return list(range(*ys)), list(range(*xs)), v


def tiff_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    import tifffile
    import zarr
    with tifffile.TiffFile(path) as tf:
        s = tf.series[0]
        axes, shape = s.axes, tuple(s.shape)
        ome = _ome(tf) if tf.is_ome else {"channels": [], "pixel_size": None}
        names = ome["channels"]
        nC = shape[axes.index("C")] if "C" in axes else 1
        if names and len(names) != nC:
            names = names[:nC] + [""] * max(0, nC - len(names))
        H = shape[axes.index("Y")] if "Y" in axes else shape[-2]
        W = shape[axes.index("X")] if "X" in axes else shape[-1]
        kind = "OME-TIFF" if tf.is_ome else "TIFF"
        look.fmt(kind, f"{kind}: {W:,} × {H:,} pixels" + (f", {nC} channels" if nC > 1 else ""),
                 "An image" + (" in a pyramid of levels, each half the last" if len(s.levels) > 1 else "")
                 + (", one plane per channel" if nC > 1 else "") + ".")
        look.fact("Axes", axes).fact("Pixel type", str(s.dtype)).fact("Pixel size", ome["pixel_size"])
        if len(s.levels) > 1:
            look.fact("Levels", ", ".join(f"{lv.shape[lv.axes.index('X')]:,}" if "X" in lv.axes else "?" for lv in s.levels))
        for ax, nm in (("Z", "Planes (Z)"), ("T", "Timepoints"), ("Q", "Planes")):
            if ax in axes and shape[axes.index(ax)] > 1:
                look.fact(nm, shape[axes.index(ax)])
        look.fact("Compression", str(getattr(tf.pages[0], "compression", "")).replace("COMPRESSION.", "").title())
        # which channel
        channel = None
        if nC > 1:
            opts = (["all"] if nC <= 4 else []) + [nm or f"channel {i}" for i, nm in enumerate(names or [""] * nC)]
            if part and part != "all":
                lab = [nm or f"channel {i}" for i, nm in enumerate(names or [""] * nC)]
                channel = lab.index(part) if part in lab else (int(part) if str(part).isdigit() and int(part) < nC else None)
            if channel is None and nC > 4:
                channel = 0
            look.parts("Channel", opts, "all" if channel is None else opts[(1 if nC <= 4 else 0) + channel])
        li = _level_index(s.levels, SIDE)
        lv = s.levels[li]
        lh = lv.shape[lv.axes.index("Y")] if "Y" in lv.axes else lv.shape[-2]
        lw = lv.shape[lv.axes.index("X")] if "X" in lv.axes else lv.shape[-1]
        stride = max(1, int(math.ceil(max(lh, lw) / SIDE)))
        key = _select(lv.axes, tuple(lv.shape), end, channel)
        nbytes = int(np.prod(lv.shape)) * lv.dtype.itemsize
        if look.d.get("remote") and nbytes > (32 << 20):
            look.note(f"No level of this image is small: a picture of it would take reading "
                      f"{human(nbytes)} over the network, so only its corner is shown.")
            z0 = zarr.open(s.levels[0].aszarr(), mode="r")
            rows, cols, vals = _corner_values(z0, s.levels[0].axes, tuple(s.levels[0].shape), end, channel, look)
            look.matrix(f"Pixel values, {'top-left' if end == 'head' else 'bottom-right'} corner", rows, cols, vals,
                        integers=vals.dtype.kind in "iub", row_label="row", col_label="column")
            return
        src = lv.asarray() if nbytes <= WHOLE_BYTES and stride == 1 else zarr.open(lv.aszarr(), mode="r")
        plane = _read(src, key, stride, look)
        left = "".join(ax for ax, k in zip(lv.axes, key) if isinstance(k, slice))
        pic, mode, what = _render(plane, left, names, channel)
        where = "first" if end == "head" else "last"
        multi = any(ax in axes and shape[axes.index(ax)] > 1 for ax in "ZTQ")
        look.image(f"The image{f', its {where} plane' if multi else ''}"
                   + (f" (level {li} of the pyramid)" if li else ""), pic, mode=mode,
                   caption=what or None,
                   note=f"every {stride}th pixel" if stride > 1 else None)
        z0 = zarr.open(s.levels[0].aszarr(), mode="r") if nbytes > WHOLE_BYTES or li else src
        rows, cols, vals = _corner_values(z0 if not isinstance(z0, np.ndarray) else z0, s.levels[0].axes,
                                          tuple(s.levels[0].shape), end, channel, look)
        look.matrix(f"Pixel values, {'top-left' if end == 'head' else 'bottom-right'} corner"
                    + (f" ({names[channel] or f'channel {channel}'})" if channel is not None and nC > 1 else
                       " (first channel)" if nC > 1 else ""),
                    rows, cols, vals, integers=vals.dtype.kind in "iub", row_label="row", col_label="column")
        if nC > 1:
            look.keys("Channels", [{"name": nm or f"channel {i}", "type": f"plane {i}"} for i, nm in enumerate(names or [""] * nC)])


# ---------------------------------------------------------------------------------------------
# PNG, JPEG and other pictures PIL reads
# ---------------------------------------------------------------------------------------------

def picture_file(look: Look, path: str, end: str, n: int) -> None:
    from PIL import Image
    try:
        im = Image.open(path)
    except Image.DecompressionBombError as e:
        raise HTTPError(413, f"this picture is too large to open in one piece: {e}")
    with im:
        W, H = im.size
        look.fmt(f"{im.format or 'Image'} picture", f"{im.format or 'Image'}: {W:,} × {H:,} pixels",
                 "A picture, pixel by pixel.")
        look.fact("Mode", im.mode)
        if im.format == "JPEG":
            im.draft("RGB", (SIDE, SIDE))
        im.load()
        look.read(os.path.getsize(path))
        full = np.asarray(im)
        th = im.copy()
        th.thumbnail((SIDE, SIDE))
        a = np.asarray(th.convert("RGB") if th.mode not in ("L", "I;16", "I", "F") else th)
    if a.ndim == 2:
        look.image("The picture", to_u8(a, 0.5, 99.8) if a.dtype != np.uint8 else a, mode="grey")
    else:
        look.image("The picture", a[..., :3], mode="rgb")
    sub = full[:CORNER, :CORNER] if end == "head" else full[-CORNER:, -CORNER:]
    if sub.ndim == 3:
        sub = sub[..., 0]
    r0 = 0 if end == "head" else max(0, full.shape[0] - CORNER)
    c0 = 0 if end == "head" else max(0, full.shape[1] - CORNER)
    look.matrix(f"Pixel values, {'top-left' if end == 'head' else 'bottom-right'} corner"
                + (" (first channel)" if full.ndim == 3 else ""),
                list(range(r0, r0 + sub.shape[0])), list(range(c0, c0 + sub.shape[1])), sub,
                integers=sub.dtype.kind in "iub", row_label="row", col_label="column")


def image_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    low = path.lower()
    if os.path.isdir(path):
        return zarr_dir(look, path, end, n, part)
    if low.endswith((".tif", ".tiff", ".qptiff", ".svs", ".ndpi", ".btf")):
        return tiff_file(look, path, end, n, part)
    return picture_file(look, path, end, n)


def thumbnail(path: str, side: int = SIDE):
    """(uint8 picture, pixels of it per pixel of the full image) of an image file, or None:
    for drawing a tissue under its spots."""
    low = path.lower()
    try:
        if low.endswith((".tif", ".tiff")):
            import tifffile
            import zarr
            with tifffile.TiffFile(path) as tf:
                s = tf.series[0]
                li = _level_index(s.levels, side)
                lv = s.levels[li]
                ax = lv.axes
                lw = lv.shape[ax.index("X")]
                lh = lv.shape[ax.index("Y")]
                stride = max(1, int(math.ceil(max(lh, lw) / side)))
                z = zarr.open(lv.aszarr(), mode="r")
                key = _select(ax, tuple(lv.shape), "head", 0 if "C" in ax else None)
                a = np.asarray(z[key])[::stride, ::stride]
                full_w = s.levels[0].shape[s.levels[0].axes.index("X")]
                scale = (lw / full_w) / stride
        else:
            from PIL import Image
            with Image.open(path) as im:
                full_w = im.size[0]
                im.thumbnail((side, side))
                a = np.asarray(im.convert("RGB"))
                scale = a.shape[1] / full_w
    except Exception:
        return None
    if a.ndim == 2:
        a = np.stack([to_u8(a, 0.5, 99.8)] * 3, -1)
    elif a.dtype != np.uint8:
        a = np.stack([to_u8(a[..., i], 0.5, 99.8) for i in range(3)], -1)
    return np.ascontiguousarray(a[..., :3]), scale


# ---------------------------------------------------------------------------------------------
# Zarr: OME-Zarr images, AnnData, SpatialData
# ---------------------------------------------------------------------------------------------

def _zattrs(g) -> dict:
    try:
        a = dict(g.attrs)
    except Exception:
        return {}
    return a.get("ome", a) if isinstance(a.get("ome"), dict) else a


def _ome_zarr(look: Look, g, end: str, n: int, part=None, label: str = "") -> bool:
    at = _zattrs(g)
    ms = at.get("multiscales")
    if not ms:
        return False
    m = ms[0]
    paths = [d["path"] for d in m.get("datasets", [])]
    axes = [a["name"] if isinstance(a, dict) else str(a) for a in m.get("axes", [])] or None
    full = g[paths[0]]
    if axes is None:
        axes = list("tczyx"[-len(full.shape):])
    ax = "".join(a[0].upper() for a in axes)
    chans = [c.get("label", "") for c in at.get("omero", {}).get("channels", [])]
    H, W = full.shape[ax.index("Y")], full.shape[ax.index("X")]
    nC = full.shape[ax.index("C")] if "C" in ax else 1
    if not label:
        look.fmt("OME-Zarr image", f"OME-Zarr: {W:,} × {H:,} pixels, {len(paths)} levels"
                 + (f", {nC} channels" if nC > 1 else ""),
                 "An image stored as chunks in a folder, in a pyramid of levels.")
        look.fact("Axes", ax).fact("Pixel type", str(full.dtype)).fact("Levels", len(paths))
    # the smallest level still SIDE wide
    li = 0
    for i, p in enumerate(paths):
        a = g[p]
        if max(a.shape[ax.index("Y")], a.shape[ax.index("X")]) >= SIDE:
            li = i
    lv = g[paths[li]]
    stride = max(1, int(math.ceil(max(lv.shape[ax.index("Y")], lv.shape[ax.index("X")]) / SIDE)))
    channel = None
    if nC > 1:
        opts = (["all"] if nC <= 4 else []) + [c or f"channel {i}" for i, c in enumerate(chans or [""] * nC)]
        if part and part in opts and part != "all":
            channel = opts.index(part) - (1 if nC <= 4 else 0)
        if channel is None and nC > 4:
            channel = 0
        look.parts("Channel", opts, "all" if channel is None else opts[channel + (1 if nC <= 4 else 0)])
    key = _select(ax, tuple(lv.shape), end, channel)
    plane = _read(lv, key, stride, look)
    left = "".join(a for a, k in zip(ax, key) if isinstance(k, slice))
    pic, mode, what = _render(plane, left, chans, channel)
    look.image(f"{label + ': ' if label else ''}The image (level {paths[li]})", pic, mode=mode, caption=what or None,
               note=f"every {stride}th pixel" if stride > 1 else None)
    if not label:
        rows, cols, vals = _corner_values(full, ax, tuple(full.shape), end, channel, look)
        look.matrix(f"Pixel values, {'top-left' if end == 'head' else 'bottom-right'} corner", rows, cols, vals,
                    integers=vals.dtype.kind in "iub", row_label="row", col_label="column")
    return True


def zarr_dir(look: Look, path: str, end: str, n: int, part=None) -> None:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _zarr_dir(look, path, end, n, part)


def _zarr_dir(look: Look, path: str, end: str, n: int, part=None) -> None:
    import zarr
    try:
        g = zarr.open(path, mode="r")
    except Exception as e:
        raise HTTPError(400, f"not a Zarr store: {e}")
    look.read(4096)
    if not hasattr(g, "keys"):                                   # a single array
        a = g
        look.fmt("Zarr array", f"Zarr array: {' × '.join(map(str, a.shape))} {a.dtype}")
        look.fact("Chunks", " × ".join(map(str, a.chunks)))
        total = int(a.shape[0]) if a.shape else 0
        s0, s1 = (0, min(n, total)) if end == "head" else (max(0, total - n), total)
        block = np.asarray(a[s0:s1] if a.ndim == 1 else a[s0:s1, :min(a.shape[1], 24)])
        look.read(block.nbytes)
        if block.ndim == 1:
            look.table(f"{'First' if end == 'head' else 'Last'} {len(block)}", ["value"], [[v] for v in block.tolist()], start=s0)
        else:
            flat = block.reshape(block.shape[0], -1)
            look.matrix(f"{'First' if end == 'head' else 'Last'} {len(block)} rows", list(range(s0, s1)),
                        list(range(flat.shape[1])), flat, integers=flat.dtype.kind in "iub",
                        row_label="row", col_label="column")
        return
    at = _zattrs(g)
    keys = set(g.keys())
    from . import cells
    if str(at.get("encoding-type", "")).lower() == "anndata" or {"obs", "var"} <= keys:
        look.fmt("AnnData (zarr)")
        return cells.anndata_group(look, g, end, n, part)
    if _ome_zarr(look, g, end, n, part):
        return
    sd = [k for k in ("images", "labels", "points", "shapes", "tables") if os.path.isdir(os.path.join(path, k))]
    if len(sd) >= 2 or (sd and "spatialdata_attrs" in at):
        elems = {k: sorted(e for e in os.listdir(os.path.join(path, k)) if not e.startswith(".")
                           and os.path.isdir(os.path.join(path, k, e))) for k in sd}
        look.fmt("SpatialData (zarr)", "SpatialData: " + ", ".join(f"{len(v)} {k if len(v) != 1 else k[:-1]}"
                                                                  for k, v in elems.items() if v),
                 "One sample's images, segmentation labels, points (transcripts), shapes (cells, "
                 "spots) and tables (AnnData), in one folder sharing coordinate systems.")
        look.keys("Elements", [{"name": f"{k}/{e}", "type": k[:-1]} for k, v in elems.items() for e in v])
        for name in elems.get("tables", [])[:1]:
            sub = Look(path, look.d["kind"], end, n)
            try:
                cells.anndata_group(sub, zarr.open(os.path.join(path, "tables", name), mode="r"), end, n, None)
                look.absorb(sub, prefix=f"tables/{name}", facts=True)
            except Exception as e:
                look.note(f"tables/{name} could not be read ({type(e).__name__}: {e}).")
        for name in elems.get("images", [])[:1]:
            try:
                _ome_zarr(look, zarr.open(os.path.join(path, "images", name), mode="r"), end, n, None,
                          label=f"images/{name}")
            except Exception as e:
                look.note(f"images/{name} could not be read ({type(e).__name__}: {e}).")
        for name in elems.get("points", [])[:1]:
            pq = os.path.join(path, "points", name, "points.parquet")
            if os.path.isdir(pq):
                parts = sorted(f for f in os.listdir(pq) if f.endswith(".parquet"))
                if parts:
                    from . import text
                    cols, rows, total, types, _ = text.parquet_window(os.path.join(pq, parts[0 if end == "head" else -1]), end, n, look)
                    look.table(f"points/{name}: {'first' if end == 'head' else 'last'} {len(rows)}", cols, rows, types=types)
        return
    # a plain group: its tree
    items = []

    def walk(grp, prefix, depth):
        for k in list(grp.keys())[:200]:
            node = grp[k]
            if hasattr(node, "keys"):
                items.append({"name": f"{prefix}{k}/", "type": "group", "depth": depth})
                if depth < 3 and len(items) < 400:
                    walk(node, f"{prefix}{k}/", depth + 1)
            else:
                items.append({"name": f"{prefix}{k}", "type": f"{' × '.join(map(str, node.shape))} {node.dtype}", "depth": depth})
    walk(g, "", 0)
    look.fmt("Zarr group", f"Zarr: {len(items)} entries", "Arrays stored as chunks in a folder.")
    look.tree("Inside", items)


# ---------------------------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------------------------

def _orient(plane: np.ndarray, codes: tuple, which: str) -> np.ndarray:
    """A 2-D plane (rows, cols along array axes with anatomical codes `codes`) turned so that
    superior (or anterior, in an axial plane) is up and the patient's right is on the left
    (anterior on the left in a sagittal plane)."""
    up = "S" if which != "axial" else "A"
    vert = {"S": "SI", "A": "AP"}[up]
    c0, c1 = (codes[0] if codes else "?"), (codes[1] if len(codes) > 1 else "?")
    if c1 in vert and c0 not in vert:                             # the vertical axis is the columns
        plane, c0, c1 = plane.T, c1, c0
    if c0 == up:                                                  # index grows upward: flip rows
        plane = plane[::-1]
    left = "A" if which == "sagittal" else "R"
    if c1 == left:                                                # index grows toward the left side
        plane = plane[:, ::-1]
    return plane


def _aspect(plane: np.ndarray, sp_rows: float, sp_cols: float, side: int) -> np.ndarray:
    """Nearest-neighbour resampling to square millimetres, at most `side` pixels long."""
    h_mm, w_mm = plane.shape[0] * sp_rows, plane.shape[1] * sp_cols
    s = side / max(h_mm, w_mm)
    H, W = max(2, int(round(h_mm * s))), max(2, int(round(w_mm * s)))
    ri = np.minimum((np.arange(H) / H * plane.shape[0]).astype(int), plane.shape[0] - 1)
    ci = np.minimum((np.arange(W) / W * plane.shape[1]).astype(int), plane.shape[1] - 1)
    return plane[ri][:, ci]


def _aspect_max(plane: np.ndarray, sp_rows: float, sp_cols: float, side: int) -> np.ndarray:
    """As `_aspect`, but each pixel is the largest of the voxels it covers, so a lesion of one
    voxel is not lost when a plane is drawn smaller."""
    h_mm, w_mm = plane.shape[0] * sp_rows, plane.shape[1] * sp_cols
    s = side / max(h_mm, w_mm)
    H, W = max(2, int(round(h_mm * s))), max(2, int(round(w_mm * s)))
    ri = np.minimum((np.arange(H) / H * plane.shape[0]).astype(int), plane.shape[0] - 1)
    ci = np.minimum((np.arange(W) / W * plane.shape[1]).astype(int), plane.shape[1] - 1)
    return np.maximum.reduceat(np.maximum.reduceat(plane, ri, axis=0), ci, axis=1)


def _is_labels(data: np.ndarray) -> bool:
    """A mask or a label map: mostly zeros, whole numbers, a few distinct values."""
    if data.size == 0:
        return False
    s = data.ravel()[::max(1, data.size // 4_000_000)]
    nz = s[s != 0]
    if nz.size == 0 or nz.size > 0.2 * s.size:
        return False
    if np.issubdtype(nz.dtype, np.floating):
        if not np.all(np.isfinite(nz)) or not np.all(nz == np.round(nz)):
            return False
    return np.unique(nz[:500_000]).size <= 64


def _sheet(tiles: list, gap: int = 6, bg: int = 0, boxes: list | None = None) -> np.ndarray:
    """Tiles side by side, centred on one row. `boxes`, when given, receives each tile's
    [top, bottom, left, right] in the sheet."""
    H = max(t.shape[0] for t in tiles)
    W = sum(t.shape[1] for t in tiles) + gap * (len(tiles) - 1)
    out = np.full((H, W), bg, np.uint8)
    x = 0
    for t in tiles:
        y = (H - t.shape[0]) // 2
        out[y:y + t.shape[0], x:x + t.shape[1]] = t
        if boxes is not None:
            boxes.append([y, y + t.shape[0], x, x + t.shape[1]])
        x += t.shape[1] + gap
    return out


def _window(vals: np.ndarray) -> tuple:
    v = vals[np.isfinite(vals)]
    nz = v[v != 0]
    v = nz if nz.size > v.size * 0.05 else v
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, [0.5, 99.5])
    return float(lo), float(hi if hi > lo else lo + 1)


def _u8(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((np.asarray(a, np.float64) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def volume(look: Look, path: str, end: str, n: int, part=None) -> None:
    from geminga.neuro import open_volume
    try:
        vol = open_volume(path)
    except Exception as e:
        raise HTTPError(400, f"not a volume this can read: {e}")
    try:
        d = vol.describe()
        Z, Y, X = vol.shape[:3]
        codes = tuple(getattr(vol, "axcodes", ()) or ())
        known = len(codes) == 3 and "?" not in codes
        vz, vy, vx = vol.voxel_mm
        fmt = d.get("format", "Volume")
        look.fmt(fmt, f"{fmt}: {X} × {Y} × {Z} voxels"
                 + (f", {vol.shape[3]} volumes" if len(vol.shape) > 3 else ""),
                 "A three-dimensional image: a stack of slices, each a grid of voxels with a size "
                 "in millimetres and a place in the scanner.")
        look.fact("Voxel size", f"{vx:.3g} × {vy:.3g} × {vz:.3g} mm")
        look.fact("Field of view", f"{X * vx:.0f} × {Y * vy:.0f} × {Z * vz:.0f} mm")
        look.fact("Orientation", "".join(reversed(codes)) if known else "not stated")
        look.fact("Stored as", d.get("stored_dtype")).fact("Sequence", d.get("sequence"))
        for k, lab in (("modality", "Modality"), ("description", "Series"), ("manufacturer", "Scanner"),
                       ("field_strength_T", "Field (T)"), ("study_date", "Study date"), ("n_files", "Files")):
            look.fact(lab, d.get(k))
        whole = vol.nbytes <= VOLUME_BYTES
        data = None
        if whole:
            data = np.asarray(vol.slab(0, Z))
            look.read(data.nbytes)
        k = min(n, 12)
        idx = list(range(0, min(k, Z))) if end == "head" else list(range(max(0, Z - k), Z))
        slab = data[idx[0]:idx[-1] + 1] if data is not None else np.asarray(vol.slab(idx[0], idx[-1] + 1))
        if data is None:
            look.read(slab.nbytes)
        mid = data[Z // 2] if data is not None else np.asarray(vol.slab(Z // 2, Z // 2 + 1))[0]
        lo, hi = _window(data[::max(1, Z // 32)] if data is not None else np.concatenate([slab.ravel(), mid.ravel()]))
        planes = vol.plane_axes() if known else {"axial": 0, "coronal": 1, "sagittal": 2}
        sp = (vz, vy, vx)
        tiles, names = [], []
        for which in ("axial", "coronal", "sagittal"):
            ax = planes.get(which)
            if ax is None:
                continue
            if data is None and ax != 0:
                continue
            src = data if data is not None else mid[None]
            m = src.shape[ax] // 2 if data is not None else 0
            plane = np.take(src, m, axis=ax)
            rest = [i for i in range(3) if i != ax]
            pc = tuple(codes[i] for i in rest) if known else ("?", "?")
            sr, sc = sp[rest[0]], sp[rest[1]]
            p = _orient(plane, pc, which) if known else plane
            if known and p.shape != plane.shape:                   # transposed: spacings swap
                sr, sc = sc, sr
            tiles.append(_aspect(_u8(p, lo, hi), sr, sc, 200))
            names.append(which)
        if tiles:
            boxes = []
            sheet = _sheet(tiles, boxes=boxes)
            look.image("Through the middle", sheet, mode="grey", panels=boxes,
                       caption=", ".join(names) + (" (as stored: the orientation is not stated)" if not known else ""))
        which0 = next((w for w, a in planes.items() if a == 0), "axial")
        if data is not None and _is_labels(data):
            # a mask: the middle may miss every lesion, so show them all at once
            u = np.where(np.abs(data).max(axis=0) > 0, 255, 0).astype(np.uint8)
            p = _orient(u, (codes[1], codes[2]), which0) if known else u
            sr, sc = (vy, vx) if p.shape == u.shape else (vx, vy)
            look.image(f"Every label, projected through the {which0} slices", _aspect_max(p, sr, sc, 200),
                       mode="density", thumb=True,
                       caption="marked wherever any slice has a label: every lesion at once, seen through the volume")
        thumbs = []
        for i in idx:
            s = slab[i - idx[0]]
            p = _orient(s, (codes[1], codes[2]), which0) if known else s
            sr, sc = (vy, vx) if p.shape == s.shape else (vx, vy)
            thumbs.append(_aspect(_u8(p, lo, hi), sr, sc, 96))
        look.image(f"The {'first' if end == 'head' else 'last'} {len(idx)} slices, as stored", _sheet(thumbs, gap=4),
                   mode="grey", caption=f"slices {idx[0]} to {idx[-1]} of {Z}")
        rows = []
        for i in idx:
            s = slab[i - idx[0]]
            nz = float((s != 0).mean())
            rows.append([i, float(np.min(s)), float(np.median(s)), float(np.max(s)), f"{nz:.0%}"])
        look.table(f"The {'first' if end == 'head' else 'last'} {len(idx)} slices", ["slice", "min", "median", "max", "non-zero"],
                   rows, start=None)
    finally:
        try:
            vol.close()
        except Exception:
            pass
