"""A dataset as the interface holds it: one workspace cell, plus what its screens need.

Every dataset the page opens is a `geminga.Cell` — its own slice of the workspace budget, its own
reader, parked and resumed by the library's rules. This module adds the questions a screen asks
of it, per family:

* **map** (GEF, GEM, a GEF on a server) — frames through the explorer's navigation rules, a
  what-if price for the next frame, the value under the pointer, genes, the morphology image;
* **rows** (Parquet, Arrow, h5ad, 10x) — a window of rows, a preview and per-column summaries;
* **image** (TIFF, OME-TIFF, Zarr) — a tile of the window at the zoom that fits a screen;
* **volume** (NIfTI, DICOM) — one slice along an axis, and three projections;
* **sequence** (FASTQ, FASTA) — a window of records, and pattern search.

A view is not thread-safe, so every call that touches one holds the dataset's lock; two
datasets work in parallel. Whatever a call keeps between requests (the map's last frame) is
held under the cell's budget like any read, and given back when the dataset is parked.
"""
from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Optional, Sequence

import numpy as np

from .fsaccess import FAMILY
from .web import HTTPError

__all__ = ["Dataset", "opener_for", "to_u8", "display_range"]


# ---------------------------------------------------------------------------------------------
# Opening
# ---------------------------------------------------------------------------------------------

def _remote_gef(target, budget=None, **kw):
    import geminga as g
    return g.open_remote_gef(str(target), budget, **kw)


def _visium(target, budget=None, **kw):
    from .spots import open_spots
    return open_spots(target, budget, **kw)


def opener_for(kind: str):
    """The function a cell opens its view with; None means `geminga.view` (which dispatches on
    the path)."""
    if kind == "remote-gef":
        return _remote_gef
    if kind == "visium":
        return _visium
    return None


# ---------------------------------------------------------------------------------------------
# Pixels for a screen
# ---------------------------------------------------------------------------------------------

def display_range(a: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> tuple:
    """Percentile ends for showing `a`, ignoring NaN; a flat array gets a unit range."""
    v = np.asarray(a)
    if v.size == 0:
        return (0.0, 1.0)
    if v.size > 1_000_000:                      # percentiles of a sample are as good, and cheaper
        v = v.reshape(-1)[:: max(1, v.size // 1_000_000)]
    v = v[np.isfinite(v)] if np.issubdtype(v.dtype, np.floating) else v
    if v.size == 0:
        return (0.0, 1.0)
    lo, hi = (float(x) for x in np.percentile(v, [lo_pct, hi_pct]))
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)


def to_u8(a: np.ndarray, rng: Optional[tuple] = None) -> np.ndarray:
    """An array of any numeric type as 8-bit display values — uint8 stays as it is."""
    a = np.asarray(a)
    if a.dtype == np.uint8 and rng is None:
        return np.ascontiguousarray(a)
    lo, hi = rng if rng is not None else display_range(a)
    out = (np.asarray(a, np.float32) - lo) * (255.0 / max(hi - lo, 1e-12))
    np.nan_to_num(out, copy=False, nan=0.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _zoom_for(spans: Sequence[int], max_side: int) -> int:
    """The decimation level (stride 2**z) that brings the longest span under `max_side`."""
    longest = max(int(s) for s in spans) if spans else 1
    if longest <= max_side:
        return 0
    return int(math.ceil(math.log2(longest / max(max_side, 1))))


def _short(v, n: int = 160):
    """A table cell for the page: long strings and lists cut, bytes shown as their length."""
    if isinstance(v, str):
        return v if len(v) <= n else v[: n - 1] + "…"
    if isinstance(v, (bytes, bytearray, memoryview)):
        return f"<{len(v)} bytes>"
    if isinstance(v, (list, tuple)):
        return [_short(x, n) for x in v[:16]] + (["…"] if len(v) > 16 else [])
    if isinstance(v, dict):
        return {str(k): _short(x, n) for k, x in list(v.items())[:16]}
    return v


# ---------------------------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------------------------

class Dataset:
    """One opened dataset: a cell, its lock, and per-family state."""

    def __init__(self, session, did: str, name: str, target: str, kind: str, cell,
                 image: Optional[str] = None, image_scale: float = 1.0,
                 image_origin: Sequence[float] = (0, 0), note: str = ""):
        self.session = session
        self.id = did
        self.name = name
        self.target = target
        self.kind = kind
        self.family = FAMILY.get(kind, "rows")
        self.cell = cell
        self.note = note
        self.created = time.time()
        self.lock = threading.RLock()
        # map
        self.nav = None
        self.map_hold = None
        self.map_arrays: Optional[tuple] = None
        self.map_meta: Optional[dict] = None
        self.map_seq = 0
        # morphology registered to a GEF
        self.image = image
        self.image_scale = float(image_scale)
        self.image_origin = (float(image_origin[0]), float(image_origin[1]))
        self._morph = None
        self.key: Optional[str] = None            # the journal / selection key, once known
        self.closed = False
        # management: what it is open for, when it was last used, whether it may be parked
        self.project: str = ""
        self.pinned = False
        self.touched = time.time()
        self.catalog_key: Optional[str] = None
        self.auto_parked = False                  # parked by the session to make room, not by hand
        self.trimmed_from = 0                     # the slice it had before the session trimmed it

    # ---- the view ---------------------------------------------------------------------------
    @property
    def view(self):
        """The cell's view, opened (or resumed) on first touch. A request that found the
        dataset just before it was closed is told so (404), not given a server error."""
        if self.closed:
            raise HTTPError(404, f"{self.name} was closed")
        self.touched = time.time()
        cell = self.cell
        if cell._view is None and not cell._leases:
            # parked without its slice: make room for it first (parking what was used longest
            # ago), so twenty datasets can take turns in a budget that holds five
            self.session.make_room(int(cell.caps["ram"]), keep=(self.id,))
        v = cell.view
        self.auto_parked = False
        return v

    @property
    def state(self) -> str:
        return self.cell.state

    def report(self) -> dict:
        r = self.cell.report()
        r.update({"id": self.id, "name": self.name, "kind": self.kind, "family": self.family,
                  "target": self.target, "note": self.note, "created": self.created,
                  "image": self.image, "key": self.key, "project": self.project,
                  "pinned": self.pinned, "touched": self.touched,
                  "auto_parked": self.auto_parked, "catalog_key": self.catalog_key,
                  "folder": os.path.dirname(self.target) if "://" not in self.target else ""})
        return r

    # ---- lifecycle --------------------------------------------------------------------------
    def drop_frame(self) -> None:
        """Give back what the map kept between requests."""
        if self.map_hold is not None:
            self.map_hold.release()
        self.map_hold, self.map_arrays, self.map_meta = None, None, None
        if self.nav is not None:
            self.nav.forget()

    def suspend(self, release: bool = False) -> None:
        with self.lock:
            self.drop_frame()
            self.nav = None
            if self._morph is not None:
                try:
                    self._morph.close()
                except Exception:
                    pass
                self._morph = None
            self.cell.suspend(release_reservation=release)

    def resume(self) -> None:
        with self.lock:
            _ = self.view                         # makes room first, when room is needed

    def close(self) -> None:
        with self.lock:                           # a read in progress finishes first
            self.closed = True
            self.drop_frame()
            self.nav = None
            if self._morph is not None:
                try:
                    self._morph.close()
                except Exception:
                    pass
                self._morph = None
            self.cell.close()

    # ---- what it is -------------------------------------------------------------------------
    def describe(self) -> dict:
        with self.lock:
            v = self.view
            ext = v.extent
            out = {**self.report(),
                   "extent": {"kind": ext.kind, "size": list(ext.size),
                              "unit_bytes": float(ext.unit_bytes), "n": int(ext.n)},
                   "full_window": list(v._full_window()),
                   "window": list(v.window), "zoom": int(v.zoom),
                   "view": type(v).__name__}
            out["dataset_key"] = self.learn_key(v)
            fam = getattr(self, f"_describe_{self.family}", None)
            if fam is not None:
                try:
                    out.update(fam(v))
                except Exception as e:                      # a detail missing is not an error
                    out["describe_error"] = f"{type(e).__name__}: {e}"
            return out

    def learn_key(self, v=None) -> Optional[dict]:
        """The dataset's identity in the journal and the books (path + fingerprint)."""
        try:
            from geminga.selections import dataset_key
            d = dataset_key(v if v is not None else self.view)
        except Exception:
            return None
        self.key = d.get("key")
        return d

    def _describe_map(self, v) -> dict:
        d: dict = {"point_cloud": True}
        gef = getattr(v, "gef", None)
        if gef is not None:
            levels = [{"bin": b, "observations": gef.levels[b].n_obs,
                       "genes": gef.levels[b].n_genes} for b in gef.bins]
            d.update({"pyramid": "gef", "bins": list(gef.bins), "levels": levels,
                      "resolution": gef.resolution, "chip": gef.chip,
                      "remote": bool(getattr(gef, "remote", False)),
                      "file_bytes": int(gef.file_bytes) if not getattr(gef, "remote", False)
                      else None, "genes_selected": v.genes,
                      "n_genes": max((lv["genes"] for lv in levels), default=0)})
        elif hasattr(v, "bundle"):                       # a Visium bundle: spots
            d.update({"pyramid": "spots", "zoom_levels": list(range(8)), **v.describe(),
                      "genes_selected": v.genes, "n_genes": int(v.bundle.matrix.n_features)})
        else:
            idx = getattr(v, "index", None)
            d.update({"pyramid": "gem", "zoom_levels": list(range(12)),
                      "grid": int(getattr(idx, "grid", 0) or 0)})
        d["has_image"] = bool(self.image)
        if self.image:
            d["image_scale"] = self.image_scale
            d["image_origin"] = list(self.image_origin)
        return d

    def _describe_rows(self, v) -> dict:
        d: dict = {}
        src = getattr(v, "src", None)
        if hasattr(src, "describe") and hasattr(src, "files"):
            desc = v._describe()
            d["schema"] = [str(f) for f in desc.get("schema", [])][:400]
            d["total_rows"] = int(desc.get("total_rows", 0))
            d["files"] = len(getattr(src, "files", []) or [])
            d["total_size_bytes"] = int(desc.get("total_size_bytes", 0) or 0)
            d["table"] = "parquet"
        elif hasattr(src, "var_names"):
            d["table"] = "h5ad"
            d["n_obs"] = int(src.n_obs)
            try:
                d["n_vars"] = int(len(src.var_names))
            except Exception:
                d["n_vars"] = None
            d["encoding"] = getattr(src, "encoding", None)
            d["layer"] = getattr(src, "layer", None)
        elif hasattr(v, "features"):
            d["table"] = "10x"
            try:
                feats = v.features()
                d["n_features"] = int(len(feats))
            except Exception:
                pass
        else:
            d["table"] = type(src).__name__ if src is not None else type(v).__name__
        return d

    def _describe_image(self, v) -> dict:
        a = getattr(v, "a", None)
        shape = [int(n) for n in getattr(a, "shape", ())]
        return {"shape": shape, "dtype": str(getattr(a, "dtype", "")),
                "axes": getattr(v, "axes", None),
                "tile": [int(getattr(a, "th", 0) or 0), int(getattr(a, "tw", 0) or 0)]}

    def _describe_volume(self, v) -> dict:
        vol = v.vol
        try:
            planes = {k: int(a) for k, a in vol.plane_axes().items()}
        except Exception:
            planes = {"axial": 0, "coronal": 1, "sagittal": 2}
        from .volumes import geometry, is_segmentation, sequence_of
        codes = list(getattr(vol, "axcodes", ()) or ())
        out = {"shape": [int(n) for n in vol.shape], "dtype": str(vol.dtype), "plane_axes": planes,
               "voxel_mm": [float(x) for x in (vol.voxel_mm or ())] if getattr(vol, "voxel_mm", None) else None,
               "axcodes": codes if codes and "?" not in codes else None,
               "sequence": sequence_of(self.target, getattr(vol, "sequence", None)),
               "mask": sequence_of(self.target, getattr(vol, "sequence", None)) == "MASK",
               "segmentation": is_segmentation(self.target),
               "gzipped": bool(getattr(vol, "gzipped", False)),
               "nbytes": int(getattr(vol, "nbytes", 0) or 0)}
        out.update(geometry(vol))
        return out

    def _describe_sequence(self, v) -> dict:
        idx = getattr(v, "index", None)
        size = None
        try:
            size = os.path.getsize(v.path)
        except Exception:
            pass
        return {"has_quality": bool(getattr(idx, "has_quality", False)),
                "file_bytes": size, "records": int(v.extent.n)}

    # ---- the price of a window, any family --------------------------------------------------
    def cost(self, window: Optional[Sequence[float]] = None, zoom: Optional[int] = None) -> dict:
        with self.lock:
            v = self.view
            if window is not None:
                v.select(*window)
            if zoom is not None:
                if hasattr(v, "gef"):
                    v.use_bin(int(zoom) if zoom else None)
                else:
                    v.set_zoom(int(zoom))
            return v.cost()

    def overview(self, n: int = 256, full: bool = False):
        """(meta, arrays) — an Overview split into what JSON carries and what a frame carries.
        An overview summarises the view's current window; `full` asks for the whole extent (a
        minimap, the projections of a volume) and puts the window back after."""
        with self.lock:
            v = self.view
            if full:
                old = tuple(v.window)
                v.select(*v._full_window())
            try:
                ov = v.overview(int(n))
            finally:
                if full:
                    v.select(*old)
            meta = {"kind": ov.kind, "window": list(ov.window), "cheap": bool(ov.cheap),
                    "source_bytes": int(ov.source_bytes), "series": list(ov.series)}
            arrays = [("x", np.asarray(ov.x))]
            for name, val in ov.series.items():
                arrays.append((f"series.{name}", np.asarray(val)))
            if ov.counts is not None:
                arrays.append(("counts", np.asarray(ov.counts)))
            return meta, arrays

    # =========================================================================================
    # map
    # =========================================================================================
    def _navigator(self):
        if self.family != "map":
            raise HTTPError(400, f"{self.name} is a {self.kind}, not a point-cloud map")
        if self.nav is None:
            from .mapnav import MapNavigator
            s = self.session.settings
            self.nav = MapNavigator(self.view, cap=int(s.point_cap), policy=s.policy)
        elif self.nav.view is not self.view:              # the cell was parked and reopened
            self.drop_frame()
            from .mapnav import MapNavigator
            s = self.session.settings
            self.nav = MapNavigator(self.view, cap=int(s.point_cap), policy=s.policy)
        return self.nav

    def map_estimate(self, vis, rung=None) -> dict:
        with self.lock:
            nav = self._navigator()
            try:
                est = nav.estimate(vis, rung)
            except ValueError as e:
                raise HTTPError(400, str(e))
            if est.get("empty"):
                return est
            c = est["cost"]
            from .mapnav import AGG_BYTES_PER_OBS
            free = int(self.cell.budget.available("ram"))
            held = int(self.map_hold.bytes) if self.map_hold is not None else 0
            units = int(c.get("units", 0))
            # What a frame actually holds at its peak: the rows kept, the block they are read
            # through (the planned block, not the smallest), and the scratch of summing them per
            # location — the same three things map_frame leases, so the ghost cannot promise a
            # frame the slice then refuses.
            peak = int(c.get("total_bytes", 0)) + int(c.get("block_bytes", 0) or c.get("chunk_peak_bytes", 0)) \
                + units * AGG_BYTES_PER_OBS
            peak = max(peak, int(c.get("peak_bytes", 0)))
            after = free + held          # the frame now held is given back before the next is kept
            est["price"] = {
                "peak_bytes": peak,
                "core_peak_bytes": int(c.get("peak_bytes", 0)),
                "read_bytes": int(c.get("read_bytes", c.get("total_bytes", 0))),
                "observations": units,
                "fits": peak <= after,
                "free_after_release": after,
            }
            return est

    def map_frame(self, vis, force: bool = False, rung=None) -> tuple:
        """(meta, arrays or None). Arrays only when the frame changed since `seq`. A `rung`
        holds the level the analyst chose; None lets the explorer choose."""
        from .mapnav import value_range
        from geminga.view import _Hold
        with self.lock:
            nav = self._navigator()
            try:
                p = nav.plan(vis, rung)
            except ValueError as e:
                raise HTTPError(400, str(e))
            if p is None:
                return {"empty": True}, None
            want, planned, served = p
            held = rung is not None
            if served and not force and self.map_arrays is not None:
                meta = dict(self.map_meta)
                meta.update({"reloaded": False, "held": held})
                return meta, None
            # The frame now held goes back before the next is read: a slice never holds two.
            self.drop_frame_hold_only()
            out = nav.load(want, planned)
            x, y, v = out["x"], out["y"], out["v"]
            # The raw read is done with; what the page draws stays held, and only that.
            self.view.release()
            nbytes = int(x.nbytes + y.nbytes + v.nbytes)
            self.map_hold = _Hold(self.cell.budget, "ram", nbytes)
            self.map_arrays = (x, y, v)
            self.map_seq += 1
            rung = out["rung"]
            size, cells = nav.cell_size(rung), nav.is_gef
            spot = getattr(self.view, "spot_px", None)
            if spot:                                      # Visium: a spot's own diameter; HD: a bin
                size, cells = float(spot) * (self.view.stride if self.view.hd else 1), bool(self.view.hd)
            elif size is None:                            # GEM: points, sized from their spacing
                span = max(out["window"][1] - out["window"][0], out["window"][3] - out["window"][2], 1)
                size = max(span / max(math.sqrt(max(x.size, 1)), 1.0) * 1.2, 1.0)
            lo, hi = value_range(v, log=True)
            meta = {"reloaded": True, "seq": self.map_seq, "window": out["window"], "rung": rung,
                    "cells": cells, "size": float(size), "points": int(x.size),
                    "unit": "spot" if spot and not cells else "bin" if cells else "point",
                    "value": "UMI" if spot else "MID",
                    "observations": int(out["observations"]), "bytes": nbytes,
                    "seconds": round(float(out["seconds"]), 4), "vrange": [lo, hi], "held": held,
                    "vmax": float(v.max()) if v.size else 0.0,
                    "genes": getattr(self.view, "genes", None), "rungs": list(nav.rungs),
                    "telemetry": {"reloads": nav.telemetry.reloads,
                                  "rung_changes": nav.telemetry.rung_changes,
                                  "load_seconds": round(nav.telemetry.load_seconds, 3)}}
            if "stepped" in out:
                meta["stepped"] = out["stepped"]
            self.map_meta = meta
            return meta, [("x", x), ("y", y), ("v", v)]

    def drop_frame_hold_only(self) -> None:
        if self.map_hold is not None:
            self.map_hold.release()
        self.map_hold, self.map_arrays = None, None

    def map_at(self, x: float, y: float) -> dict:
        """What is drawn at a world position: the bin (or nearest point) and its value."""
        with self.lock:
            if self.map_arrays is None or self.map_meta is None:
                return {"hit": False}
            xs, ys, vs = self.map_arrays
            if xs.size == 0:
                return {"hit": False}
            size = float(self.map_meta["size"])
            if self.map_meta.get("cells"):
                m = (xs <= x) & (x < xs + size) & (ys <= y) & (y < ys + size)
                idx = np.flatnonzero(m)
                if idx.size == 0:
                    return {"hit": False}
                i = int(idx[0])
            else:
                d2 = (xs.astype(np.float64) - x) ** 2 + (ys.astype(np.float64) - y) ** 2
                i = int(np.argmin(d2))
                if d2[i] > (size * 0.75) ** 2:
                    return {"hit": False}
            return {"hit": True, "x": float(xs[i]), "y": float(ys[i]), "value": float(vs[i]),
                    "size": size, "rung": self.map_meta["rung"], "cells": self.map_meta["cells"],
                    "genes": self.map_meta.get("genes")}

    def map_genes(self, q: str = "", limit: int = 50) -> dict:
        """Gene names matching `q` (case-insensitive substring), most widespread first."""
        with self.lock:
            v = self.view
            gef = getattr(v, "gef", None)
            if gef is None and hasattr(v, "gene_index"):          # spots: how many each is seen in
                names, cnts = v.gene_index()
                names = np.asarray([str(n) for n in names])
                b, unit = None, "spots"
            elif gef is None:
                return {"genes": [], "note": "a GEM index has no gene list to search"}
            else:
                b, unit = gef.bins[-1], "bins"
                names, offs, cnts = gef.gene_index(b)
                names = np.asarray([str(n) for n in names])
            cnts = np.asarray(cnts)
            if q:
                ql = q.lower()
                low = np.char.lower(names.astype(str))
                exact = np.flatnonzero(low == ql)
                pref = np.flatnonzero(np.char.startswith(low, ql) & (low != ql))
                sub = np.flatnonzero((np.char.find(low, ql) > 0))
                order = list(exact) + list(pref[np.argsort(-cnts[pref], kind="stable")]) + \
                    list(sub[np.argsort(-cnts[sub], kind="stable")])
            else:
                order = list(np.argsort(-cnts, kind="stable"))
            order = order[: int(limit)]
            return {"genes": [{"gene": str(names[i]), "bins": int(cnts[i]),
                               "bin": None if b is None else int(b), "unit": unit}
                              for i in order],
                    "total": int(names.size), "selected": v.genes, "unit": unit}

    def set_genes(self, genes: Optional[Sequence[str]]) -> dict:
        with self.lock:
            v = self.view
            if not hasattr(v, "select_genes"):
                raise HTTPError(400, f"{self.name} has no gene filter")
            try:
                v.select_genes(list(genes) if genes else None)
            except KeyError as e:
                raise HTTPError(404, str(e).strip("'\""))
            self.drop_frame()
            return {"genes": v.genes}

    def map_profile(self, window, k: int = 20) -> dict:
        """Top genes inside `window`, at the finest rung the point cap allows there."""
        with self.lock:
            nav = self._navigator()
            v = self.view
            w = nav.clamp(window)
            w = (int(math.floor(w[0])), int(math.ceil(w[1])), int(math.floor(w[2])), int(math.ceil(w[3])))
            if w[1] <= w[0] or w[3] <= w[2]:
                raise HTTPError(400, "the window is empty")
            rung = nav._choose_rung(w)
            v.select(*w)
            nav._set_rung(rung)
            t0 = time.perf_counter()
            try:
                if hasattr(v, "gene_profile"):
                    top = v.gene_profile(int(k))
                elif hasattr(v, "top_genes"):
                    top = v.top_genes(int(k))
                else:
                    raise HTTPError(400, "no gene profile for this view")
            finally:
                nav._restore()
            return {"window": list(w), "rung": rung, "seconds": round(time.perf_counter() - t0, 3),
                    "genes": [{"gene": str(g), "mid": int(n)} for g, n in top]}

    def map_raster(self, window=None, shape: int = 256) -> tuple:
        """A `shape`-square raster of the window (default: the whole chip) at the coarsest bin
        that still resolves it — the minimap and the coverage backdrop."""
        with self.lock:
            v = self.view
            gef = getattr(v, "gef", None)
            if gef is None:
                # the whole extent (or the window asked for), whatever the view was last showing
                old = tuple(v.window)
                v.select(*(tuple(int(t) for t in window) if window else v._full_window()))
                try:
                    ov = v.overview(int(shape))
                finally:
                    v.select(*old)
                img = np.asarray(ov.series.get("thumbnail", ov.series.get(next(iter(ov.series)))))
                return ({"window": list(ov.window), "shape": list(img.shape),
                         "vrange": list(display_range(np.log1p(np.clip(img, 0, None)), 1, 99.5))},
                        [("image", img.astype(np.float32))])
            w = tuple(int(t) for t in (window or gef.extent))
            span = max(w[1] - w[0], w[3] - w[2], 1)
            fit = [b for b in gef.bins if span / b >= min(int(shape), 32)]
            b = fit[-1] if fit else gef.bins[0]
            side = int(min(int(shape), max(1, -(-span // b))))
            img = gef.rasterize(w, b, v.genes, shape=side, budget=self.cell.budget,
                                chunk_bytes=getattr(v, "chunk_bytes", None))
            return ({"window": list(w), "bin": b, "shape": list(img.shape),
                     "vrange": list(display_range(np.log1p(np.clip(img, 0, None)), 1, 99.5))},
                    [("image", np.asarray(img, np.float32))])

    def map_hotspots(self, genes=None, k: int = 8, window=None, shape: int = 128) -> dict:
        """The `k` places where `genes` (or, with none, every gene together) are densest: a
        coarse raster of the window, smoothed over its neighbours, and its highest local maxima
        no closer than a few pixels — so a tour of them visits separate places, not one peak
        eight times. Read under the dataset's slice like any raster."""
        with self.lock:
            w, b, side, gl, img = self._gene_raster(genes, window, shape)
        img = np.asarray(img, np.float64)
        sm = _box_mean(img)
        # a peak is the highest pixel of its own neighbourhood — not the shoulder of a peak
        # already taken — stands a quarter above its wider surroundings (a ripple of noise on a
        # flat stretch does not), and is no closer than `sep` pixels to a higher one
        bg = _box_mean(img, max(3, side // 8))
        top = float(sm.max()) if sm.size else 0.0
        peak = (sm >= _local_max(sm, 2)) & (sm > 0) & (sm >= 1.25 * bg) & (sm >= 0.05 * top)
        if not peak.any() and top > 0:                 # nothing stands out: the densest pixel, alone
            peak = sm == top
        cand = np.flatnonzero(peak.ravel())
        cand = cand[np.argsort(-sm.ravel()[cand], kind="stable")]
        sep = max(2, side // 20)
        px_w, px_h = (w[1] - w[0]) / side, (w[3] - w[2]) / side
        spots, taken = [], []
        for flat in cand:
            i, j = divmod(int(flat), side)
            if any(abs(i - a) <= sep and abs(j - b2) <= sep for a, b2 in taken):
                continue
            taken.append((i, j))
            cx, cy = w[0] + (j + 0.5) * px_w, w[2] + (i + 0.5) * px_h
            half = max(px_w, px_h) * 3
            spots.append({"x": cx, "y": cy, "value": float(img[i, j]), "smoothed": float(sm[i, j]),
                          "window": [cx - half, cx + half, cy - half, cy + half]})
            if len(spots) >= int(k):
                break
        return {"genes": gl or [], "bin": None if b is None else int(b), "shape": [side, side],
                "window": list(w), "spots": spots, "total": float(img.sum()),
                "pixel": [px_w, px_h]}

    def _gene_raster(self, genes, window, shape: int) -> tuple:
        """(window, bin, side, genes, raster): where `genes` (or all of them) are, summed on a
        coarse square grid of the window — at the coarsest GEF bin that still resolves it, or
        over a Visium bundle's spots. A GEM has no gene index to do this with."""
        v = self.view
        gef = getattr(v, "gef", None)
        gl = [str(g) for g in genes] if genes else None
        if gef is None and hasattr(v, "rasterize"):
            w = tuple(int(t) for t in (window or v._full_window()))
            side = v.raster_side(w, min(int(shape), 512))
            try:
                img = v.rasterize(w, gl, side)
            except KeyError as e:
                raise HTTPError(404, str(e).strip("'\""))
            return w, None, side, gl, img
        if gef is None:
            raise HTTPError(400, f"{self.name} is a GEM: it has no gene index to rank places by")
        w = tuple(int(t) for t in (window or gef.extent))
        span = max(w[1] - w[0], w[3] - w[2], 1)
        fit = [b for b in gef.bins if span / b >= int(shape)]
        b = fit[-1] if fit else gef.bins[0]
        side = int(min(int(shape), max(8, -(-span // b))))
        try:
            img = gef.rasterize(w, b, gl, shape=side, budget=self.cell.budget,
                                chunk_bytes=getattr(v, "chunk_bytes", None))
        except KeyError as e:
            raise HTTPError(404, str(e).strip("'\""))
        return w, b, side, gl, img

    def morphology(self, window, shape: int = 512) -> tuple:
        """The registered image on the chip window's grid, as display bytes."""
        if not self.image:
            raise HTTPError(404, f"{self.name} has no image registered to it")
        with self.lock:
            if self._morph is None:
                from geminga.stereoseq import StereoSeqDataset
                self._morph = StereoSeqDataset(None, image=self.image, budget=self.cell.budget,
                                               image_scale=self.image_scale,
                                               image_origin=tuple(int(o) for o in self.image_origin))
                if not self.image.lower().endswith((".tif", ".tiff", ".btf")):
                    from .spots import ImageArray          # Space Ranger's PNG tissue images
                    self._morph._img = ImageArray(self.image, self.cell.budget)
            w = tuple(int(round(t)) for t in window)
            got = self._morph._morphology_grid(w, int(shape))
            if got is None:
                return {"window": list(w), "empty": True}, []
            img, crop = got
            img = np.asarray(img)
            _, ya, xa = self._morph._image_axes()
            img = np.moveaxis(img, (ya, xa), (0, 1))
            if img.ndim == 3 and img.shape[2] not in (1, 3, 4):
                img = img[..., 0]
            if img.ndim == 3 and img.shape[2] == 1:
                img = img[..., 0]
            rng = display_range(img, 0.5, 99.8)
            u8 = to_u8(img, rng)
            channels = 1 if u8.ndim == 2 else int(u8.shape[2])
            return ({"window": list(w), "crop": list(crop), "shape": list(u8.shape[:2]),
                     "channels": channels, "range": list(rng)}, [("image", u8)])

    # =========================================================================================
    # rows
    # =========================================================================================
    def rows_window(self, lo: int, hi: int, zoom: int = 0, columns=None, limit: int = 200) -> dict:
        """Load rows [lo, hi) at a decimation zoom (stride 2**zoom) and summarise them."""
        with self.lock:
            v = self.view
            if columns and hasattr(v, "columns"):
                v.columns = list(columns)
            v.select(int(lo), int(hi))
            v.set_zoom(int(zoom))
            c = v.cost()
            if c.get("fits_whole") is False and self.session.grow(self, int(c.get("peak_bytes") or 0)):
                # the slice was too small (it may have been trimmed while idle) and could be
                # raised: the same read again, on the reopened view
                v = self.view
                if columns and hasattr(v, "columns"):
                    v.columns = list(columns)
                v.select(int(lo), int(hi))
                v.set_zoom(int(zoom))
                c = v.cost()
            if c.get("fits_whole") is False:
                from geminga.view import CostError
                raise CostError(c.get("advice", "does not fit the budget"))
            t0 = time.perf_counter()
            from geminga.journal import recording
            with recording(via="geminga-ui"):
                data = v.load()
            try:
                out = {"window": list(v.window), "zoom": int(v.zoom), "stride": int(v.stride),
                       "cost": c, "seconds": round(time.perf_counter() - t0, 4)}
                out.update(_summarise_rows(data, v, int(limit)))
                return out
            finally:
                data = None
                v.release()

    def _table_kind(self) -> str:
        src = getattr(self.view, "src", None)
        if hasattr(src, "describe") and hasattr(src, "files"):
            return "parquet"
        if hasattr(src, "var_names"):
            return "h5ad"
        return "other"

    def find_fields(self) -> dict:
        """What rows can be found by: a Parquet table's columns (with whether its footer keeps
        min/max for each, which is what seeking needs), an h5ad's cell names and obs columns."""
        with self.lock:
            kind = self._table_kind()
            if kind == "parquet":
                fields = []
                for f in self.view._describe().get("schema", []):
                    name, _, typ = str(f).partition(":")
                    typ = typ.strip()
                    numeric = any(t in typ.lower() for t in ("int", "float", "decimal", "double"))
                    fields.append({"name": name.strip(), "type": typ, "numeric": numeric})
                return {"table": "parquet", "fields": fields, "seek": True}
            if kind == "h5ad":
                import h5py
                from geminga import formats
                fields = [{"name": "", "label": "cell name", "type": "string", "numeric": False}]
                try:
                    with h5py.File(self.target, "r") as f:
                        grp = formats.obs_group(f, "obs")
                        for c in formats.obs_column_names(grp)[:400]:
                            node = grp.get(c)
                            enc = ""
                            try:
                                enc = str(node.attrs.get("encoding-type", "")) if node is not None else ""
                            except Exception:
                                pass
                            dt = getattr(node, "dtype", None)
                            numeric = dt is not None and np.issubdtype(dt, np.number) and enc != "categorical"
                            fields.append({"name": c, "type": enc or (str(dt) if dt is not None else ""),
                                           "numeric": bool(numeric)})
                except OSError:
                    pass
                return {"table": "h5ad", "fields": fields, "seek": False}
            return {"table": kind, "fields": [], "seek": False}

    def rows_find(self, text: str = "", column: str = "", lo=None, hi=None, limit: int = 200,
                  job=None) -> dict:
        """Rows whose `column` holds `text` (any case, anywhere in the value) or lies in
        [`lo`, `hi`]. A Parquet table streams that one column through a reader of its own on this
        dataset's slice, so the screen stays free while it runs; an h5ad reads the cell names or
        the obs column, which are small, under a hold on the slice."""
        if not text and lo is None and hi is None:
            raise HTTPError(400, "give text to look for, or a range (lo, hi)")
        kind = self._table_kind()
        t0 = time.perf_counter()
        if kind == "h5ad":
            out = self._find_h5ad(text, column, lo, hi, limit)
        elif kind == "parquet":
            out = self._find_parquet(text, column, lo, hi, limit, job)
        else:
            raise HTTPError(400, f"{self.name} is a {self.kind}: finding rows needs a Parquet table or an h5ad")
        out["seconds"] = round(time.perf_counter() - t0, 3)
        out.update({"text": text, "column": column, "lo": lo, "hi": hi})
        return out

    @staticmethod
    def _match(values, text: str, lo, hi) -> np.ndarray:
        """A boolean mask: text anywhere in the value (any case), or the value in [lo, hi]."""
        a = np.asarray(values)
        if text:
            low = np.char.lower(a.astype(str))
            return np.char.find(low, text.lower()) >= 0
        with np.errstate(invalid="ignore"):
            num = np.asarray(a, dtype=np.float64) if a.dtype != object else \
                np.array([float(x) if isinstance(x, (int, float)) else np.nan for x in a])
            m = np.isfinite(num)
            if lo is not None:
                m &= num >= float(lo)
            if hi is not None:
                m &= num <= float(hi)
        return m

    def _find_h5ad(self, text, column, lo, hi, limit) -> dict:
        import h5py
        from geminga import formats
        from geminga.view import _Hold
        with h5py.File(self.target, "r") as f:
            grp = formats.obs_group(f, "obs")
            if column and column not in grp:
                raise HTTPError(404, f"no obs column {column!r}; the columns are "
                                     f"{', '.join(formats.obs_column_names(grp)[:40])}")
            node = grp.get(column) if column else grp.get(formats.obs_index_key(grp))
            n = _obs_len(node)
            with _Hold(self.cell.budget, "ram", max(n, 1) * 80):
                if column:
                    vals = formats.read_obs_column(f, column)
                else:
                    vals = formats.read_index(f, "obs")
                    if vals is None:
                        vals = np.arange(n).astype(str)
                vals = np.asarray(vals, dtype=object)
                m = self._match(vals, text, lo, hi)
                hits = np.flatnonzero(m)
                rows = [{"row": int(i), "value": _short(_py(vals[i]), 120)} for i in hits[: int(limit)]]
        return {"matches": rows, "n_matches": int(hits.size), "scanned": int(len(vals)),
                "truncated": bool(hits.size > int(limit)), "field": column or "cell name"}

    def _find_parquet(self, text, column, lo, hi, limit, job) -> dict:
        import geminga as g
        import pyarrow.compute as pc
        if not column:
            raise HTTPError(400, "choose the column to look in")
        with self.lock:
            names = [str(f).split(":", 1)[0].strip() for f in self.view._describe().get("schema", [])]
            total = int(self.view.extent.size[0])
        if column not in names:
            raise HTTPError(404, f"no column {column!r}; the columns are {', '.join(names[:40])}")
        v = g.view(self.target, budget=self.cell.budget)
        rows, n_hits, scanned = [], 0, 0
        try:
            v.columns = [column]
            v.select(0, total)
            v.set_zoom(0)
            from geminga.journal import recording
            with recording(via="geminga-ui find"):
                for t in v.chunks():
                    col = t.column(0)
                    if text:
                        m = pc.match_substring(pc.cast(col, "string"), text, ignore_case=True)
                    else:
                        num = pc.cast(col, "double", safe=False)
                        m = pc.is_valid(num)
                        if lo is not None:
                            m = pc.and_kleene(m, pc.greater_equal(num, float(lo)))
                        if hi is not None:
                            m = pc.and_kleene(m, pc.less_equal(num, float(hi)))
                    m = pc.fill_null(m, False)
                    idx = np.flatnonzero(np.asarray(m.to_numpy(zero_copy_only=False), bool))
                    n_hits += int(idx.size)
                    for i in idx[: max(0, int(limit) - len(rows))]:
                        rows.append({"row": scanned + int(i), "value": _short(_py(col[int(i)].as_py()), 120)})
                    scanned += t.num_rows
                    t = col = m = None
                    if job is not None:
                        job.step(scanned / max(total, 1), f"{scanned:,} of {total:,} rows, {n_hits:,} found")
        finally:
            v.close()
        return {"matches": rows, "n_matches": n_hits, "scanned": scanned,
                "truncated": n_hits > len(rows), "field": column}

    def rows_seek(self, column: str, lo=None, hi=None) -> dict:
        """Where a column's values lie, row group by row group, from the Parquet footers: each
        group's rows and its min and max, and which groups can hold a value in [`lo`, `hi`].
        Metadata only — nothing is decoded — so it answers for a table of any size at once."""
        import pyarrow.parquet as pq
        with self.lock:
            if self._table_kind() != "parquet":
                raise HTTPError(400, "seeking by value reads Parquet footers; this is not a Parquet table")
            v = self.view
            files = v._describe().get("files", [])
            layout = v._pq_layout()
        groups = []
        for (fi, rgs), f in zip(layout, files):
            path = f.get("file")
            if not path or "://" in str(path):
                raise HTTPError(400, "seeking reads the footers of local files; this table is remote")
            md = pq.ParquetFile(path).metadata
            ci = None
            for j in range(md.num_columns):
                if md.schema.column(j).path == column or md.schema.column(j).name == column:
                    ci = j
                    break
            if ci is None:
                raise HTTPError(404, f"no column {column!r}")
            for (rg_index, a, b) in rgs:
                st = md.row_group(rg_index).column(ci).statistics
                has = st is not None and st.has_min_max
                groups.append({"lo": int(a), "hi": int(b), "file": fi, "group": int(rg_index),
                               "min": _py(st.min) if has else None, "max": _py(st.max) if has else None,
                               "nulls": int(st.null_count) if st is not None and st.has_null_count else None})
        hit = None
        if lo is not None or hi is not None:
            hit = []
            for g_ in groups:
                if g_["min"] is None:
                    hit.append(True)                          # no statistics: it may hold one
                    continue
                try:
                    ok = (hi is None or _cmp(g_["min"]) <= _cmp(hi)) and (lo is None or _cmp(g_["max"]) >= _cmp(lo))
                except TypeError:
                    ok = True
                hit.append(bool(ok))
            for g_, h_ in zip(groups, hit):
                g_["may_hold"] = h_
        numeric = all(isinstance(g_["min"], (int, float)) for g_ in groups if g_["min"] is not None)
        return {"column": column, "groups": groups, "numeric": numeric,
                "with_stats": sum(1 for g_ in groups if g_["min"] is not None),
                "may_hold": None if hit is None else sum(1 for x in hit if x)}

    # =========================================================================================
    # image
    # =========================================================================================
    def image_tile(self, window=None, max_side: int = 1024, channel: Optional[int] = None) -> tuple:
        """The window `(y0, y1, x0, x1)` at the finest zoom that fits `max_side` pixels a side."""
        with self.lock:
            v = self.view
            full = v._full_window()
            w = tuple(int(t) for t in (window or full[:4]))
            v.select(*w, *full[4:]) if len(full) > 4 else v.select(*w)
            z = _zoom_for([w[1] - w[0], w[3] - w[2]], int(max_side))
            v.set_zoom(z)
            c = v.cost()
            while c.get("fits_whole") is False and z < 16:
                z += 1
                v.set_zoom(z)
                c = v.cost()
            from geminga.journal import recording
            t0 = time.perf_counter()
            with recording(via="geminga-ui", where=({"channel": int(channel)} if channel is not None else None)):
                a = v.load()
            try:
                a = np.asarray(a)
                if a.ndim == 3 and a.shape[2] not in (3, 4):
                    ch = 0 if channel is None else int(channel)
                    a = a[..., min(ch, a.shape[2] - 1)]
                elif a.ndim == 3 and channel is not None:
                    a = a[..., min(int(channel), a.shape[2] - 1)]
                elif a.ndim > 3:
                    a = a.reshape(a.shape[0], a.shape[1], -1)[..., 0]
                rng = display_range(a)
                u8 = to_u8(a, rng)
                meta = {"window": list(w), "zoom": int(v.zoom), "stride": int(v.stride),
                        "shape": list(u8.shape[:2]), "channels": 1 if u8.ndim == 2 else int(u8.shape[2]),
                        "range": list(rng), "dtype": str(a.dtype), "cost": c,
                        "seconds": round(time.perf_counter() - t0, 4)}
                return meta, [("image", u8)]
            finally:
                a = None
                v.release()

    # =========================================================================================
    # volume
    # =========================================================================================
    def volume_slice(self, axis: int = 0, index: Optional[int] = None, max_side: int = 768) -> tuple:
        with self.lock:
            v = self.view
            shape = [int(n) for n in v.vol.shape[:3]]
            axis = int(axis)
            if axis not in (0, 1, 2):
                raise HTTPError(400, "axis must be 0, 1 or 2")
            i = shape[axis] // 2 if index is None else int(index)
            if not 0 <= i < shape[axis]:
                raise HTTPError(400, f"index {i} is outside 0..{shape[axis] - 1}")
            w = [0, shape[0], 0, shape[1], 0, shape[2]]
            w[2 * axis], w[2 * axis + 1] = i, i + 1
            v.select(*w)
            plane = [shape[a] for a in range(3) if a != axis]
            z = _zoom_for(plane, int(max_side))
            v.set_zoom(z)
            c = v.cost()
            from geminga.journal import recording
            t0 = time.perf_counter()
            with recording(via="geminga-ui", where={"axis": int(axis), "index": int(i)}):
                a = v.load()
            try:
                a = np.asarray(a)
                a = np.take(a, 0, axis=axis) if a.ndim == 3 else a.reshape(a.shape[-2:])
                a = np.asarray(a, np.float32)
                meta = {"axis": axis, "index": i, "n": shape[axis], "zoom": int(v.zoom),
                        "stride": int(v.stride), "shape": list(a.shape),
                        "range": list(display_range(a, 1, 99)),
                        "min": float(np.nanmin(a)) if a.size else 0.0,
                        "max": float(np.nanmax(a)) if a.size else 0.0,
                        "cost": c, "seconds": round(time.perf_counter() - t0, 4)}
                return meta, [("slice", a)]
            finally:
                a = None
                v.release()

    # =========================================================================================
    # sequence
    # =========================================================================================
    def seq_search(self, patterns: Sequence[str], both_strands: bool = True,
                   max_hits: int = 10000, within_window: bool = True) -> dict:
        with self.lock:
            v = self.view
            if not hasattr(v, "search"):
                raise HTTPError(400, f"{self.name} cannot be searched")
            t0 = time.perf_counter()
            hits = v.search(list(patterns), both_strands=both_strands, max_hits=int(max_hits),
                            within_window=within_window)
            out = {"seconds": round(time.perf_counter() - t0, 4), "window": list(v.window)}
            try:
                prof = v.hit_profile(hits, 128)
                out["profile"] = {"x": np.asarray(prof.x).tolist(),
                                  "series": {k: np.asarray(s).tolist() for k, s in prof.series.items()}}
            except Exception:
                pass
            out["hits"] = _hits_summary(hits)
            return out


# ---------------------------------------------------------------------------------------------
# Small helpers for finding places
# ---------------------------------------------------------------------------------------------

def _box_mean(img: np.ndarray, r: int = 1) -> np.ndarray:
    """Each pixel's (2r+1)-square neighbourhood mean; at the edges, of the pixels there are."""
    a = np.asarray(img, np.float64)
    h, w = a.shape
    c = np.zeros((h + 1, w + 1))
    c[1:, 1:] = a.cumsum(0).cumsum(1)
    i0 = np.clip(np.arange(h) - r, 0, h)[:, None]
    i1 = np.clip(np.arange(h) + r + 1, 0, h)[:, None]
    j0 = np.clip(np.arange(w) - r, 0, w)[None, :]
    j1 = np.clip(np.arange(w) + r + 1, 0, w)[None, :]
    total = c[i1, j1] - c[i0, j1] - c[i1, j0] + c[i0, j0]
    return total / ((i1 - i0) * (j1 - j0))


def _local_max(a: np.ndarray, r: int) -> np.ndarray:
    """Each pixel's largest neighbour within `r` pixels (a square), edges padded low."""
    p = np.pad(a, r, constant_values=-np.inf)
    out = np.full_like(a, -np.inf)
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            np.maximum(out, p[r + di: r + di + a.shape[0], r + dj: r + dj + a.shape[1]], out=out)
    return out


def _py(v):
    """A footer statistic or a cell value as something JSON carries."""
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).decode("utf-8", "replace")
    if isinstance(v, np.generic):
        return v.item()
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


def _cmp(v):
    """Values compared the way a footer orders them: numbers as numbers, the rest as text."""
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def _obs_len(node) -> int:
    """Rows of an obs column or index, whatever AnnData encoding wrote it."""
    if node is None:
        return 0
    if hasattr(node, "shape"):
        return int(node.shape[0])
    for k in ("codes", "values"):
        if k in node:
            return int(node[k].shape[0])
    return 0


# ---------------------------------------------------------------------------------------------
# Summaries the screens show
# ---------------------------------------------------------------------------------------------

def _summarise_rows(data, v, limit: int) -> dict:
    """A preview and per-column numbers for whatever a row view's `load()` handed out."""
    if hasattr(data, "schema") and hasattr(data, "num_rows"):       # pyarrow Table
        return _summarise_table(data, limit)
    try:
        import scipy.sparse as sp
        is_sparse = sp.issparse(data)
    except Exception:
        is_sparse = False
    if is_sparse or (isinstance(data, np.ndarray) and data.ndim == 2):
        return _summarise_matrix(data, v, limit)
    if isinstance(data, dict):
        cols = {k: np.asarray(a) for k, a in data.items() if np.ndim(a) == 1}
        try:
            import pyarrow as pa
            return _summarise_table(pa.table(cols), limit)
        except Exception:
            pass
    return {"rows": [], "columns": [], "note": f"{type(data).__name__} has no table preview"}


def _summarise_table(t, limit: int) -> dict:
    import pyarrow as pa
    import pyarrow.compute as pc
    n = int(t.num_rows)
    cols = []
    for name in t.column_names:
        col = t.column(name)
        typ = col.type
        d: dict = {"name": name, "type": str(typ), "nulls": int(col.null_count)}
        try:
            if pa.types.is_integer(typ) or pa.types.is_floating(typ) or pa.types.is_decimal(typ):
                mm = pc.min_max(col)
                d["min"] = mm["min"].as_py()
                d["max"] = mm["max"].as_py()
                d["mean"] = pc.mean(col).as_py()
                d["numeric"] = True
            elif pa.types.is_boolean(typ):
                d["true"] = int(pc.sum(pc.cast(col, pa.int64())).as_py() or 0)
            elif pa.types.is_string(typ) or pa.types.is_large_string(typ) or pa.types.is_dictionary(typ):
                head = col.slice(0, min(n, 50_000))
                vc = pc.value_counts(head)
                top = sorted(vc.to_pylist(), key=lambda r: -r["counts"])[:5]
                d["top"] = [{"value": _short(r["values"], 60), "count": int(r["counts"])} for r in top]
                d["distinct_in_sample"] = len(vc)
            elif pa.types.is_timestamp(typ) or pa.types.is_date(typ):
                mm = pc.min_max(col)
                d["min"] = str(mm["min"].as_py())
                d["max"] = str(mm["max"].as_py())
        except Exception:
            pass
        cols.append(d)
    rows = [{k: _short(v) for k, v in r.items()} for r in t.slice(0, limit).to_pylist()]
    return {"table": "arrow", "n_rows": n, "columns": cols, "rows": rows,
            "nbytes": int(t.get_total_buffer_size())}


def _summarise_matrix(X, v, limit: int) -> dict:
    """Cells x genes: totals and detected genes per cell, the top genes of the window."""
    import scipy.sparse as sp
    n_obs = int(X.shape[0])
    if sp.issparse(X):
        X = X.tocsr()
        totals = np.asarray(X.sum(axis=1)).ravel()
        detected = np.diff(X.indptr)
        col = np.asarray(X.sum(axis=0)).ravel()
    else:
        totals = X.sum(axis=1)
        detected = (X != 0).sum(axis=1)
        col = X.sum(axis=0)
    src = getattr(v, "src", None)
    names = None
    var = None
    try:
        lo, hi = int(v.window[0]), int(v.window[1])
        obs = src.obs_names if src is not None else None
        if obs is not None:
            names = [str(s) for s in np.asarray(obs[lo:hi:v.stride])[:limit]]
    except Exception:
        names = None
    try:
        var = src.var_names if src is not None else None
    except Exception:
        var = None
    order = np.argsort(-col, kind="stable")[:25]
    top = [{"gene": str(var[i]) if var is not None and i < len(var) else f"#{i}",
            "total": float(col[i])} for i in order if col[i] > 0]
    rows = []
    for i in range(min(n_obs, limit)):
        rows.append({"cell": names[i] if names and i < len(names) else str(i),
                     "total": float(totals[i]), "genes": int(detected[i])})
    hist_t = np.histogram(totals, bins=40) if n_obs else (np.zeros(40), np.zeros(41))
    hist_g = np.histogram(detected, bins=40) if n_obs else (np.zeros(40), np.zeros(41))
    return {"table": "matrix", "n_rows": n_obs, "n_cols": int(X.shape[1]),
            "nnz": int(X.nnz) if sp.issparse(X) else int(np.count_nonzero(X)),
            "rows": rows, "top_genes": top,
            "columns": [{"name": "cell", "type": "string"}, {"name": "total", "type": "float", "numeric": True},
                        {"name": "genes", "type": "int", "numeric": True}],
            "hist": {"total": {"counts": hist_t[0].tolist(), "edges": hist_t[1].tolist()},
                     "genes": {"counts": hist_g[0].tolist(), "edges": hist_g[1].tolist()}}}


def _hits_summary(hits: Any) -> dict:
    """The search result, cut to what a screen lists."""
    if isinstance(hits, dict):
        out = {}
        for k, val in hits.items():
            if isinstance(val, (list, tuple)) or hasattr(val, "__len__") and not isinstance(val, (str, bytes)):
                arr = val
                try:
                    out[k] = {"n": len(arr), "head": [_short(x) for x in list(arr)[:200]]}
                except Exception:
                    out[k] = _short(val)
            else:
                out[k] = _short(val)
        return out
    return {"value": _short(hits)}
