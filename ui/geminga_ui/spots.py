"""Visium (Space Ranger) bundles as maps: every spot a point at its place on the tissue, coloured
by the reads it holds — every gene, or the genes chosen — over the H&E.

A Space Ranger directory is the dataset: the feature-barcode matrix, the spot positions in the
full-resolution image's pixels, and the scale factors that tie the bundled images to them.
`SpotView` puts that behind the same `View` the explorer navigates, so a Visium slide gets the
map screen as it is — the point cap and margins, the price of the next frame, the gene filter,
hotspots — with no second copy of the navigation rules. Coordinates are full-resolution image
pixels, so the hires image registers with one scale factor (`tissue_hires_scalef`).

A spot's value is a sum over the matrix's column for that spot: its total (one pass over the
matrix, kept), or the selected genes' counts (one pass per selection, the last few kept). Each
pass reads the matrix block by block, each block leased from the dataset's slice. Visium HD
bundles open at their coarsest bin; zoom levels decimate the spots on their own grid.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Optional, Sequence

import numpy as np

from geminga.view import Extent, Overview, View, _Hold

__all__ = ["SpotView", "open_spots", "is_visium"]

#: bytes a spot keeps while the bundle is open: x, y, value (float32), matrix column (int32),
#: lattice row and column (int32)
_SPOT_BYTES = 24
#: bytes a handed-out spot costs: x, y, value
_OUT_BYTES = 12


def _spacing(x: np.ndarray, y: np.ndarray, row: np.ndarray) -> tuple:
    """(along a row, between rows): the median gap between neighbouring spot centres, from the
    spot grid's own rows — a hexagonal Visium grid and a square HD one alike."""
    if x.size < 2:
        return 1.0, 1.0
    order = np.lexsort((x, row))
    xs, rs = x[order], row[order]
    same = rs[1:] == rs[:-1]
    dx = np.diff(xs)[same]
    dx = dx[dx > 0]
    sx = float(np.median(dx)) if dx.size else 1.0
    ur = np.unique(row)
    if ur.size > 1:
        ym = np.array([np.median(y[row == r]) for r in ur[:2000]])
        dy = np.abs(np.diff(ym))
        dy = dy[dy > 0]
        sy = float(np.median(dy)) if dy.size else sx
    else:
        sy = sx
    return sx, sy


def is_visium(path: str) -> bool:
    try:
        from geminga.spatial import sniff_bundle
        return sniff_bundle(path).get("platform", "").lower().startswith("visium")
    except Exception:
        from .fsaccess import kind_of
        return kind_of(path, True) == "visium"


def open_spots(target, budget=None, **kw) -> "SpotView":
    """The opener a workspace cell calls for a Visium bundle."""
    return SpotView(str(target), budget=budget, **kw)


class SpotView(View):
    """A Visium bundle as a 2-D point view: window (x0, x1, y0, y1) in full-resolution image
    pixels, one unit per spot, zoom 2**z keeping every z-th row and column of the spot grid."""

    def __init__(self, path: str, budget=None, tier: str = "ram", bin_um: Optional[int] = None,
                 in_tissue_only: bool = False, **kw):
        from geminga.spatial import VisiumBundle
        self.bundle = VisiumBundle(path, budget=budget, bin_um=bin_um)
        self.path = self.bundle.path
        self.hd = bool(self.bundle.bin_levels)
        self.genes: Optional[list] = None
        self._rows: Optional[np.ndarray] = None                  # matrix rows of the genes chosen
        self._cache: dict = {}                                    # genes -> value per spot
        self._detected: Optional[np.ndarray] = None               # spots each gene is seen in
        m = self.bundle.matrix
        pos = self.bundle.positions
        names = pos.schema.names
        bc = np.asarray(pos.column("barcode").to_pylist(), dtype=object)
        order = np.argsort(m.barcodes)
        sorted_bc = m.barcodes[order]
        at = np.searchsorted(sorted_bc, bc)
        at = np.clip(at, 0, max(len(sorted_bc) - 1, 0))
        hit = sorted_bc[at] == bc if len(sorted_bc) else np.zeros(len(bc), bool)
        if in_tissue_only and "in_tissue" in names:
            hit &= pos.column("in_tissue").to_numpy(zero_copy_only=False).astype(bool)
        keep = np.flatnonzero(hit)
        if keep.size == 0:
            raise ValueError(f"{path}: no spot of tissue_positions is a column of the matrix")
        num = lambda c: pos.column(c).to_numpy(zero_copy_only=False)      # noqa: E731
        self.x = np.asarray(num("pxl_col_in_fullres")[keep], np.float32)
        self.y = np.asarray(num("pxl_row_in_fullres")[keep], np.float32)
        self.row = np.asarray(num("array_row")[keep], np.int32) if "array_row" in names \
            else np.zeros(keep.size, np.int32)
        self.col = np.asarray(num("array_col")[keep], np.int32) if "array_col" in names \
            else np.zeros(keep.size, np.int32)
        self.in_tissue = num("in_tissue")[keep].astype(bool) if "in_tissue" in names \
            else np.ones(keep.size, bool)
        self.column = np.asarray(order[at[keep]], np.int32)       # matrix column of each spot
        scale = self.bundle.scale or {}
        # how far apart neighbours are, measured: along a row of the spot grid, and between rows
        self.spacing_x, self.spacing_y = _spacing(self.x, self.y, self.row)
        self.spot_px = float(scale.get("spot_diameter_fullres") or 0.0) or None
        self.microns_per_px = float(scale["microns_per_pixel"]) if scale.get("microns_per_pixel") else None
        if self.hd and self.bundle.bin_um:
            self.spot_px = (self.bundle.bin_um / self.microns_per_px if self.microns_per_px
                            else self.spacing_x)                   # HD bins tile
        if self.spot_px is None:                                  # Visium: 55 um spots, 100 um apart
            self.spot_px = self.spacing_x * 0.55
        if self.microns_per_px is None and not self.hd and scale.get("spot_diameter_fullres"):
            self.microns_per_px = 55.0 / float(scale["spot_diameter_fullres"])
        # the bundle names its parts: the explorer only asks whether there is an index
        self.index = SimpleNamespace(kind="visium-spots", grid=0, path=self.path)
        self._keep = _Hold(budget, tier, int(self.x.size) * _SPOT_BYTES)
        super().__init__(budget, tier, **kw)

    # ---- what it is ---------------------------------------------------------------------
    @property
    def m(self):
        """The matrix, once opened (what `View` closes and releases with the view)."""
        return self.bundle._m

    @property
    def n_spots(self) -> int:
        return int(self.x.size)

    def _extent(self) -> Extent:
        return Extent("spots", (int(self.x.size),), float(_OUT_BYTES))

    def _full_window(self) -> tuple:
        h = self.spot_px / 2
        return (int(np.floor(self.x.min() - h)), int(np.ceil(self.x.max() + h)) + 1,
                int(np.floor(self.y.min() - h)), int(np.ceil(self.y.max() + h)) + 1)

    def _journal_level(self) -> dict:
        d = {"zoom": int(self.zoom), "stride": int(self.stride)}
        if self.bundle.bin_um:
            d["bin_um"] = int(self.bundle.bin_um)
        return d

    def describe(self) -> dict:
        b = self.bundle
        return {"platform": "Visium HD" if self.hd else "Visium", "spots": self.n_spots,
                "in_tissue": int(self.in_tissue.sum()), "features": int(b.matrix.n_features),
                "bin_um": b.bin_um, "bin_levels": list(b.bin_levels), "spot_px": self.spot_px,
                "microns_per_px": self.microns_per_px, "hires": b.hires, "lowres": b.lowres,
                "resolution": None if not self.microns_per_px else self.microns_per_px * 1000.0,
                "spacing_px": [self.spacing_x, self.spacing_y],
                "fullres": b.fullres, "scale": b.scale or {}, "nnz": int(b.matrix.nnz)}

    # ---- which spots a window holds -------------------------------------------------------
    def _mask(self, w, stride: int = 1) -> np.ndarray:
        x0, x1, y0, y1 = w
        m = (self.x >= x0) & (self.x < x1) & (self.y >= y0) & (self.y < y1)
        if stride > 1:
            m &= (self.row % stride == 0) & (self.col % stride == 0)
        return m

    def _units(self, w) -> float:
        return float(np.count_nonzero(self._mask(w)))

    def _kept_units(self, w, stride) -> int:
        return int(np.count_nonzero(self._mask(w, stride)))

    def _chunk_plan(self, w, stride):
        b = int(self._kept_units(w, stride) * _OUT_BYTES)
        return 1, b

    def _load_need(self, w, stride, total: int) -> int:
        # the values: the total, or the chosen genes' — a pass over the matrix when not yet kept
        need = int(total)
        if tuple(self.genes or ()) not in self._cache:
            need += self._pass_bytes() + self.n_spots * 8
        return need

    def _chunk_need(self, w, stride, per_chunk: int) -> int:
        return self._load_need(w, stride, per_chunk)

    def _zoom_levels(self):
        return range(0, 8)

    # ---- values -------------------------------------------------------------------------------
    def select_genes(self, genes: Optional[Sequence[str]]) -> "SpotView":
        """Colour by these genes' counts (summed), or by every gene with None."""
        if not genes:
            self.genes, self._rows = None, None
            return self
        names = np.asarray(self.bundle.matrix.feature_names)
        low = np.char.lower(names.astype(str))
        rows, kept = [], []
        for g in genes:
            hit = np.flatnonzero(names == g)
            if hit.size == 0:
                hit = np.flatnonzero(low == str(g).lower())
            if hit.size == 0:
                raise KeyError(f"no gene {g!r} in {os.path.basename(self.path)}")
            rows.extend(int(i) for i in hit)
            kept.append(str(names[hit[0]]))
        self.genes, self._rows = kept, np.asarray(sorted(set(rows)), np.int64)
        return self

    def _pass_bytes(self) -> int:
        """What one pass over the matrix holds at once: a block of it."""
        m = self.bundle.matrix
        per = int(m.dtype.itemsize) + 4
        free = int(self.budget.available(self.tier)) if self.budget is not None else 64 << 20
        return int(min(max(free // 4, 1 << 20), m.nnz * per + 1))

    def _blocks(self):
        """Cell (column) ranges of the matrix whose entries fit one block."""
        m = self.bundle.matrix
        ip = np.asarray(m.indptr, np.int64)
        per = int(m.dtype.itemsize) + 4
        cap = max(self._pass_bytes() // per, 1)
        out, a, n = [], 0, m.n_cells
        while a < n:
            b = int(np.searchsorted(ip, ip[a] + cap, side="right")) - 1
            b = min(max(b, a + 1), n)
            out.append((a, b))
            a = b
        return out

    def _pass(self, fn) -> None:
        """Every block of the matrix, leased while it is read: fn(c0, c1, X) with X a CSC
        (features x cells) block."""
        m = self.bundle.matrix
        per = int(m.dtype.itemsize) + 4
        ip = np.asarray(m.indptr, np.int64)
        for a, b in self._blocks():
            nb = int(ip[b] - ip[a]) * per
            with _Hold(self.budget, self.tier, nb * 2):
                X = m.block(a, b)
                fn(a, b, X)
                X = None

    def values(self) -> np.ndarray:
        """The value of every spot (float32), for the genes chosen or for all of them."""
        key = tuple(self.genes or ())
        if key in self._cache:
            v = self._cache.pop(key)
            self._cache[key] = v                                  # most recent last
            return v
        m = self.bundle.matrix
        if not key:
            per_cell = m.per_cell_totals()
        else:
            rows = self._rows
            per_cell = np.zeros(m.n_cells, np.float64)

            def add(a, b, X):
                lut = np.zeros(X.shape[0], bool)
                lut[rows] = True
                d = np.where(lut[X.indices], X.data, 0).astype(np.float64)
                seg = X.indptr.astype(np.int64)
                nz = np.diff(seg) > 0
                if nz.any():
                    per_cell[a:b][nz] = np.add.reduceat(d, seg[:-1][nz])
            self._pass(add)
        v = np.asarray(per_cell[self.column], np.float32)
        while len(self._cache) >= 4:                              # keep the last few selections
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = v
        self._keep.resize(self.n_spots * (_SPOT_BYTES + 4 * len(self._cache)))
        return v

    def detected(self) -> np.ndarray:
        """In how many spots each gene is seen: one pass over the matrix, kept."""
        if self._detected is None:
            m = self.bundle.matrix
            cnt = np.zeros(m.n_features, np.int64)
            in_view = np.zeros(m.n_cells, bool)
            in_view[self.column] = True

            def add(a, b, X):
                ip = X.indptr.astype(np.int64)
                keep = np.repeat(in_view[a:b], np.diff(ip))
                cnt[:] += np.bincount(X.indices[keep], minlength=m.n_features)
            self._pass(add)
            self._detected = cnt
        return self._detected

    def gene_index(self):
        """(names, spots detected in) — what a gene search ranks by."""
        return np.asarray(self.bundle.matrix.feature_names), self.detected()

    # ---- data ---------------------------------------------------------------------------------
    def _load(self, w, stride):
        v = self.values()
        sel = self._mask(w, stride)
        if self.hd:                       # a bin is a square: drawn, like a GEF bin, from its corner
            h = np.float32(self.spot_px / 2)
            out = {"x": self.x[sel] - h, "y": self.y[sel] - h, "count": v[sel]}
        else:
            out = {"x": self.x[sel], "y": self.y[sel], "count": v[sel]}
        self._hold(int(sel.sum()) * _OUT_BYTES)
        return out

    def _chunks(self, w, stride):
        yield self._load(w, stride)

    def rasterize(self, w, genes: Optional[Sequence[str]] = None, shape: int = 128) -> np.ndarray:
        """Spot values summed on a `shape`-square grid over the window (rows are y): the counts
        of `genes`, or of every gene with None — the filter on show is left as it is."""
        old = (self.genes, self._rows)
        try:
            self.select_genes(genes)
            v = self.values()
        finally:
            self.genes, self._rows = old
        return self._raster_values(w, v, shape)

    def _raster_values(self, w, v: np.ndarray, shape: int) -> np.ndarray:
        sel = self._mask(w)
        x0, x1, y0, y1 = w
        side = int(shape)
        j = np.clip(((self.x[sel] - x0) / max(x1 - x0, 1e-9) * side).astype(np.int64), 0, side - 1)
        i = np.clip(((self.y[sel] - y0) / max(y1 - y0, 1e-9) * side).astype(np.int64), 0, side - 1)
        img = np.zeros(side * side, np.float64)
        np.add.at(img, i * side + j, np.asarray(v, np.float64)[sel])
        return img.reshape(side, side)

    def values_many(self, rows: np.ndarray) -> np.ndarray:
        """Every spot's counts for several genes at once, (spots, genes) float32: one pass over
        the matrix whatever their number, the result leased while it is built."""
        m = self.bundle.matrix
        rows = np.asarray(rows, np.int64)
        k = int(rows.size)
        lut = np.full(m.n_features, -1, np.int64)
        lut[rows] = np.arange(k)
        out = np.zeros((m.n_cells, k), np.float32)
        with _Hold(self.budget, self.tier, int(out.nbytes) + self.n_spots * k * 4):

            def add(a, b, X):
                ip = X.indptr.astype(np.int64)
                cols = np.repeat(np.arange(a, b, dtype=np.int64), np.diff(ip))
                g = lut[X.indices]
                sel = g >= 0
                np.add.at(out, (cols[sel], g[sel]), X.data[sel])
            self._pass(add)
            return out[self.column]

    def raster_side(self, w, cap: int) -> int:
        """A square raster no finer than the spot grid in either direction — every pixel holds
        a spot — so the tissue reads as a surface, not as stripes of spots and gaps."""
        n = min((w[1] - w[0]) / max(self.spacing_x, 1e-9), (w[3] - w[2]) / max(self.spacing_y, 1e-9))
        return int(np.clip(np.floor(n), 8, max(int(cap), 8)))

    def _overview(self, w, n) -> Overview:
        side = self.raster_side(w, min(int(n), 512))
        img = self.rasterize(w, self.genes, side)                 # the filter on show
        return Overview("spots", w, np.arange(side), {"thumbnail": img.astype(np.float32)},
                        cheap=False, source_bytes=0)

    def top_genes(self, k: int = 20) -> list:
        """The genes with the most counts in the spots of the current window: one pass over the
        matrix columns those spots are."""
        m = self.bundle.matrix
        sel = self._mask(self._win, self.stride)
        want = np.zeros(m.n_cells, bool)
        want[self.column[sel]] = True
        tot = np.zeros(m.n_features, np.float64)

        def add(a, b, X):
            cols = np.flatnonzero(want[a:b])
            if cols.size:
                tot[:] += np.asarray(X[:, cols].sum(1)).ravel()
        self._pass(add)
        order = np.argsort(-tot, kind="stable")[:int(k)]
        names = np.asarray(m.feature_names)
        return [(str(names[i]), float(tot[i])) for i in order if tot[i] > 0]

    def close(self):
        super().close()
        self._keep.release()
        self._cache.clear()
        try:
            self.bundle.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (f"SpotView({os.path.basename(self.path)}, {self.n_spots:,} spots, "
                f"window {self._win}, stride {self.stride})")


_IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def bundle_image(path: str) -> tuple:
    """(image, scale) for a Visium bundle: the hires tissue image (else the lowres) and the factor
    that takes full-resolution pixels to it — read from the file names and the scale factors,
    without opening the matrix."""
    import glob
    import json
    sp = os.path.join(path, "spatial")
    roots = [sp]
    roots += sorted(glob.glob(os.path.join(glob.escape(path), "binned_outputs", "square_*um", "spatial")),
                    reverse=True)
    for root in roots:
        try:
            with open(os.path.join(root, "scalefactors_json.json")) as fh:
                sf = json.load(fh)
        except (OSError, ValueError):
            sf = {}
        for stem, key in (("tissue_hires_image", "tissue_hires_scalef"),
                          ("tissue_lowres_image", "tissue_lowres_scalef")):
            for ext in _IMG_EXT:
                p = os.path.join(root, stem + ext)
                if os.path.exists(p) and sf.get(key):
                    return p, float(sf[key])
    return None, 1.0


class ImageArray:
    """A PNG or JPEG (as Space Ranger writes the tissue images) decoded once, shaped like the
    tiled TIFF reader for the morphology grid: `shape`, `dtype`, slicing."""

    def __init__(self, path: str, budget=None):
        from PIL import Image
        with Image.open(path) as im:
            im.load()
            a = np.asarray(im.convert("RGB") if im.mode not in ("L", "I;16", "RGB") else im)
        self._hold = _Hold(budget, "ram", int(a.nbytes))
        self.a, self.path = a, path
        self.shape, self.dtype = a.shape, a.dtype

    def __getitem__(self, key):
        return self.a[key]

    def close(self):
        self._hold.release()
        self.a = None
