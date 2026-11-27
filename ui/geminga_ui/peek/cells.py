"""Looks into single-cell files.

* AnnData (.h5ad, and .zarr through `anndata_group`): the cells (obs), the genes (var), and a
  corner of X — the genes with most counts in the cells shown, with each cell's total and the
  number of genes it has. Layers, embeddings (obsm, with a picture of `spatial` and `X_umap`),
  and uns are listed; a Visium image kept in uns is drawn with its spots on it.
* 10x Genomics HDF5 (Cell Ranger 3+ `matrix/…`, and Cell Ranger 2's genome groups): each
  feature type gets its own corner — gene expression, CITE-seq antibodies (Antibody Capture),
  CRISPR guides, ATAC peaks — because a CITE-seq file is two matrices that share their cells.
* MuData (.h5mu): every modality's corner for the same cells; one in full detail.
* Loom, and Seurat's h5Seurat.
* Any other HDF5 file: its tree, and the first or last rows of its largest dataset.

Every read is a slice: `indptr[a:b+1]` and the entries between, never the whole matrix. A matrix
stored gene by gene (CSC) has no contiguous run of cells; it is scanned gene by gene up to a
budget, and the page is told how many genes that covered.
"""
from __future__ import annotations


import numpy as np

from ..web import HTTPError
from . import Look, human, rows_window, to_u8

#: features shown in a corner of a matrix
TOP = 12
#: bytes one corner may read
READ_CAP = 64 << 20
#: columns of a table shown
MAX_COLS = 40
#: points read for a picture of an embedding
MAX_POINTS = 300_000

# ---------------------------------------------------------------------------------------------
# h5py / zarr in common
# ---------------------------------------------------------------------------------------------


def _is_group(x) -> bool:
    return hasattr(x, "keys") and not hasattr(x, "dtype")


def _s(v) -> str:
    if isinstance(v, (bytes, np.bytes_)):
        return bytes(v).decode("utf-8", "replace")
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return _s(v.item())
    return str(v)


def _attr(node, key, default=None):
    try:
        if key not in node.attrs:
            return default
        v = node.attrs[key]
    except Exception:
        return default
    if isinstance(v, (bytes, np.bytes_)):
        return _s(v)
    return v


def _attr_list(node, key) -> list:
    v = _attr(node, key, None)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    try:
        return [_s(x) for x in np.asarray(v).ravel().tolist()]
    except Exception:
        return []


def _enc(node) -> str:
    return str(_attr(node, "encoding-type", "") or "").lower()


def _strs(a) -> list:
    a = np.asarray(a)
    if a.dtype.kind == "S":
        return [x.decode("utf-8", "replace") for x in a.ravel().tolist()]
    if a.dtype.kind == "O":
        return [x.decode("utf-8", "replace") if isinstance(x, bytes) else ("" if x is None else str(x))
                for x in a.ravel().tolist()]
    if a.dtype.kind == "U":
        return a.ravel().tolist()
    return [str(x) for x in a.ravel().tolist()]


def _take(ds, idx) -> np.ndarray:
    """ds[idx] for any order of indices, reading as little as the store allows."""
    idx = np.asarray(idx, np.int64)
    if idx.size == 0:
        return np.asarray(ds[0:0])
    u, inv = np.unique(idx, return_inverse=True)
    lo, hi = int(u[0]), int(u[-1]) + 1
    if hi - lo <= max(4 * u.size, 4096):
        vals = np.asarray(ds[lo:hi])[u - lo]
    elif hasattr(ds, "oindex"):
        vals = np.asarray(ds.oindex[u])
    else:
        vals = np.asarray(ds[u.tolist()])
    return vals[inv]


def _len(node) -> int:
    if _is_group(node):
        for k in ("values", "codes", "categories"):
            if k in node:
                return int(node[k].shape[0])
        enc = _enc(node)
        if enc in ("csr_matrix", "csc_matrix"):
            return int(_attr_list_int(node, "shape")[0])
        return 0
    return int(node.shape[0]) if node.shape else 0


def _attr_list_int(node, key) -> list:
    v = _attr(node, key, None)
    if v is None:
        return []
    return [int(x) for x in np.asarray(v).ravel().tolist()]


# ---------------------------------------------------------------------------------------------
# AnnData dataframes
# ---------------------------------------------------------------------------------------------


def _column(node, a: int, b: int, root=None):
    """(values for rows a..b, a type label) of one column of an AnnData dataframe."""
    if _is_group(node):
        enc = _enc(node)
        if "codes" in node and "categories" in node:
            codes = np.asarray(node["codes"][a:b]).astype(np.int64)
            cats = node["categories"]
            ncat = int(cats.shape[0])
            ok = codes >= 0
            out = [None] * len(codes)
            if ok.any():
                names = _strs(_take(cats, codes[ok]))
                for i, v in zip(np.flatnonzero(ok), names):
                    out[i] = v
            return out, f"category ({ncat:,})"
        if "values" in node:
            vals = np.asarray(node["values"][a:b])
            mask = np.asarray(node["mask"][a:b]) if "mask" in node else np.zeros(len(vals), bool)
            if vals.dtype.kind in "SOU":
                v = _strs(vals)
                label = "text"
            else:
                v = vals.tolist()
                label = "yes/no" if vals.dtype.kind == "b" else "integer" if vals.dtype.kind in "iu" else "number"
            return [None if m else x for x, m in zip(v, mask.tolist())], label
        return [None] * (b - a), f"({enc or 'group'})"
    arr = node[a:b]
    arr = np.asarray(arr)
    if arr.ndim > 1:
        return [str(list(r[:4])) for r in arr], f"{arr.shape[1]} values"
    ref = None
    try:
        ref = node.attrs.get("categories", None)             # anndata 0.7 categoricals
    except Exception:
        ref = None
    if ref is not None and root is not None and not isinstance(ref, (str, bytes, np.ndarray)):
        try:
            cats = root[ref]
            names = _strs(cats[:])
            return [names[int(c)] if 0 <= int(c) < len(names) else None for c in arr], \
                f"category ({len(names):,})"
        except Exception:
            pass
    if arr.dtype.kind in "SOU":
        return _strs(arr), "text"
    if arr.dtype.kind == "b":
        return arr.tolist(), "yes/no"
    return arr.tolist(), ("integer" if arr.dtype.kind in "iu" else "number")


def frame(g, a: int, b: int, root=None) -> dict:
    """Rows a..b of an AnnData dataframe: {n, index_name, index, columns, types, rows, more}."""
    if not _is_group(g):                                       # anndata < 0.7: a compound array
        n = int(g.shape[0])
        rec = np.asarray(g[a:b])
        names = list(rec.dtype.names or ())
        iname = next((f for f in names if f in ("index", "_index")), None)
        cols = [f for f in names if f != iname]
        rows = [[(_s(r[c]) if isinstance(r[c], (bytes, np.bytes_)) else r[c]) for c in cols] for r in rec]
        return {"n": n, "index_name": iname, "index": _strs(rec[iname]) if iname else None,
                "columns": cols[:MAX_COLS], "types": None, "rows": [r[:MAX_COLS] for r in rows],
                "more": max(0, len(cols) - MAX_COLS)}
    iname = _attr(g, "_index", "_index")
    order = _attr_list(g, "column-order")
    extra = [k for k in g.keys() if k not in order and k != iname and not k.startswith("__")]
    cols = order + extra
    n = _len(g[iname]) if iname in g else (_len(g[cols[0]]) if cols else 0)
    a, b = max(0, min(a, n)), max(0, min(b, n))
    index = None
    if iname in g:
        index, _ = _column(g[iname], a, b, root)
    shown, types, columns = cols[:MAX_COLS], [], []
    for c in shown:
        try:
            vals, t = _column(g[c], a, b, root)
        except Exception as e:                                  # one odd column, not the table
            vals, t = [None] * (b - a), f"unreadable ({type(e).__name__})"
        columns.append(vals)
        types.append(t)
    rows = [list(r) for r in zip(*columns)] if columns else [[] for _ in range(b - a)]
    return {"n": n, "index_name": None if iname == "_index" else iname, "index": index,
            "columns": shown, "types": types, "rows": rows, "more": max(0, len(cols) - MAX_COLS)}


def _frame_block(look: Look, title: str, fr: dict, start: int, what_rows: str) -> None:
    note = f"and {fr['more']} more columns" if fr["more"] else None
    look.table(title, fr["columns"], fr["rows"], index=fr["index"], start=start, total=fr["n"],
               types=fr["types"], note=note, index_name=fr["index_name"] or what_rows)


def _symbol_column(var) -> str | None:
    if not _is_group(var):
        return None
    for c in ("gene_symbols", "gene_symbol", "feature_name", "gene_name", "gene_names", "symbol",
              "Symbol", "gene", "name"):
        if c in var:
            return c
    return None


def _names(var, cols: np.ndarray, root=None) -> list:
    """Display names of var rows `cols`: the index, or a symbol column when the index is a
    stable id (ENSG…)."""
    if len(cols) == 0:
        return []
    if not _is_group(var):
        rec = np.asarray(_take(var, cols))
        f = next((x for x in (rec.dtype.names or ()) if x in ("index", "_index")), None)
        return _strs(rec[f]) if f else [str(c) for c in cols]
    iname = _attr(var, "_index", "_index")
    idx = []
    if iname in var:
        node = var[iname]
        node = node["values"] if _is_group(node) and "values" in node else node
        idx = _strs(_take(node, cols))
    sym = _symbol_column(var)
    if sym and sym != iname and idx and sum(x.upper().startswith(("ENS", "FBGN", "WBGENE")) for x in idx) > len(idx) // 2:
        node = var[sym]
        try:
            if _is_group(node) and "codes" in node:
                codes = _take(node["codes"], cols).astype(np.int64)
                cats = node["categories"]
                names = _strs(_take(cats, np.maximum(codes, 0)))
                return [nm if c >= 0 else i for nm, c, i in zip(names, codes, idx)]
            node = node["values"] if _is_group(node) and "values" in node else node
            return _strs(_take(node, cols))
        except Exception:
            return idx
    return idx or [str(c) for c in cols]


def _types_of(var, n_vars: int):
    """The feature type of every var row (CITE-seq files read with gex_only=False), or None."""
    if not _is_group(var) or n_vars > 2_000_000:
        return None
    for c in ("feature_types", "feature_type", "feature_types-0"):
        if c in var:
            vals, _ = _column(var[c], 0, n_vars)
            return np.asarray([v or "" for v in vals], dtype=object)
    return None


# ---------------------------------------------------------------------------------------------
# Matrix corners
# ---------------------------------------------------------------------------------------------


class Entries:
    """The non-zero entries of a window of rows: row r holds idx/data[ptr[r]:ptr[r+1]]."""

    def __init__(self, ptr, idx, data, n_rows: int, covered: int | None = None, cut: bool = False):
        self.ptr = np.asarray(ptr, np.int64)
        self.idx = np.asarray(idx, np.int64)
        self.data = np.asarray(data)
        self.n = n_rows
        self.covered = covered          # columns the window covers, when not all of them
        self.cut = cut                  # the last row was cut by the read budget

    @property
    def integers(self) -> bool:
        d = self.data
        return d.size == 0 or d.dtype.kind in "iub" or bool(np.all(d == np.round(d)))


def corner(e: Entries, keep=None, top: int = TOP):
    """(columns, values rows × top, totals, detected): the `top` columns with most counts in
    these rows (among `keep` columns), most first; each row's total and number of non-zero
    columns over the kept columns."""
    rows = np.repeat(np.arange(e.n), np.diff(e.ptr))
    idx, data = e.idx, e.data.astype(np.float64, copy=False)
    if keep is not None:
        m = keep[idx]
        rows, idx, data = rows[m], idx[m], data[m]
    totals = np.bincount(rows, weights=data, minlength=e.n)
    detected = np.bincount(rows, minlength=e.n)
    if idx.size == 0:
        return np.zeros(0, np.int64), np.zeros((e.n, 0)), totals, detected
    u, inv = np.unique(idx, return_inverse=True)
    colsum = np.bincount(inv, weights=data)
    order = np.argsort(-colsum, kind="stable")[:top]
    rank = np.full(u.size, -1)
    rank[order] = np.arange(order.size)
    j = rank[inv]
    m = j >= 0
    vals = np.zeros((e.n, order.size))
    np.add.at(vals, (rows[m], j[m]), data[m])
    return u[order], vals, totals, detected


def rows_of_compressed(look: Look, g, a: int, b: int) -> Entries:
    """Rows a..b of a matrix compressed along them (CSR of cells, or 10x's CSC of barcodes):
    indptr[a:b+1] and the entries between — fewer rows when they would pass the budget."""
    ptr = np.asarray(g["indptr"][a:b + 1], np.int64)
    lo, hi = int(ptr[0]), int(ptr[-1])
    per = g["data"].dtype.itemsize + g["indices"].dtype.itemsize
    cut = False
    if (hi - lo) * per > READ_CAP:
        cap = lo + READ_CAP // per
        keep_rows = int(np.searchsorted(ptr, cap, side="right")) - 1
        if keep_rows >= 1:
            ptr = ptr[:keep_rows + 1]
        else:                                                   # one row is past the budget alone
            ptr = np.asarray([lo, cap])
            cut = True
        hi = int(ptr[-1])
        look.note(f"The cells shown hold more entries than one look reads ({human(READ_CAP)}): "
                  f"{len(ptr) - 1} cell{'s' if len(ptr) != 2 else ''} shown.")
    data = np.asarray(g["data"][lo:hi])
    idx = np.asarray(g["indices"][lo:hi])
    look.read(ptr.nbytes + data.nbytes + idx.nbytes)
    return Entries(ptr - lo, idx, data, len(ptr) - 1, cut=cut)


def rows_of_dense(look: Look, ds, a: int, b: int) -> Entries:
    ncol = int(ds.shape[1]) if len(ds.shape) > 1 else 1
    width = max(1, min(ncol, READ_CAP // max(1, (b - a) * ds.dtype.itemsize)))
    block = np.asarray(ds[a:b, :width])
    look.read(block.nbytes)
    r, c = np.nonzero(block)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(r, minlength=b - a))])
    return Entries(ptr, c, block[r, c], b - a, covered=width if width < ncol else None)


def rows_of_columns(look: Look, g, a: int, b: int, n_cols: int) -> Entries:
    """Rows a..b of a matrix compressed along its columns (CSC of genes): the columns are scanned
    in order, up to the budget, keeping the entries of these rows."""
    indptr = np.asarray(g["indptr"][:], np.int64)
    look.read(indptr.nbytes)
    per = g["data"].dtype.itemsize + g["indices"].dtype.itemsize
    total = int(indptr[-1])
    end = min(total, READ_CAP // per)
    step = 4 << 20
    rr, cc, vv = [], [], []
    for s in range(0, end, step):
        e = min(end, s + step)
        idx = np.asarray(g["indices"][s:e])
        m = (idx >= a) & (idx < b)
        if m.any():
            pos = np.flatnonzero(m)
            data = np.asarray(g["data"][s:e])
            rr.append(idx[pos] - a)
            cc.append(np.searchsorted(indptr, s + pos, side="right") - 1)
            vv.append(data[pos])
            look.read(data.nbytes)
        look.read(idx.nbytes)
    covered = int(np.searchsorted(indptr, end, side="right") - 1) if end < total else n_cols
    if rr:
        r, c, v = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv)
        o = np.lexsort((c, r))
        r, c, v = r[o], c[o], v[o]
    else:
        r = c = np.zeros(0, np.int64)
        v = np.zeros(0)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(r, minlength=b - a))])
    if covered < n_cols:
        look.note(f"This matrix is stored gene by gene, so the cells' counts are spread through "
                  f"the whole file; the first {covered:,} of {n_cols:,} genes were read "
                  f"({human(end * per)}), and the totals are over those genes.")
    return Entries(ptr, c, v, b - a, covered=covered if covered < n_cols else None)


def matrix_entries(look: Look, X, a: int, b: int):
    """(entries of rows a..b, n_rows, n_cols, a description of the storage) for an AnnData X or
    layer — sparse (CSR, CSC, the old h5sparse form) or dense."""
    if _is_group(X):
        enc = _enc(X) or str(_attr(X, "h5sparse_format", "") or "").lower() + "_matrix"
        shape = _attr_list_int(X, "shape") or _attr_list_int(X, "h5sparse_shape")
        if len(shape) != 2:
            raise HTTPError(400, "a sparse matrix without a shape")
        nr, nc = shape
        nnz = int(X["data"].shape[0])
        fill = nnz / max(nr * nc, 1)
        if enc.startswith("csr"):
            return rows_of_compressed(look, X, a, b), nr, nc, f"sparse, by cell (CSR), {fill:.1%} filled"
        if enc.startswith("csc"):
            return rows_of_columns(look, X, a, b, nc), nr, nc, f"sparse, by gene (CSC), {fill:.1%} filled"
        raise HTTPError(400, f"a matrix encoded as {enc}")
    nr, nc = (int(X.shape[0]), int(X.shape[1]) if len(X.shape) > 1 else 1)
    return rows_of_dense(look, X, a, b), nr, nc, f"dense {X.dtype}"


def _values_fact(look: Look, e: Entries) -> None:
    if e.data.size == 0:
        return
    if e.integers:
        look.fact("Values", "whole numbers: counts")
    else:
        lo, hi = float(e.data.min()), float(e.data.max())
        if lo < 0:
            look.fact("Values", f"with negatives (from {lo:.3g} to {hi:.3g}): scaled")
        else:
            look.fact("Values", f"not whole numbers (up to {hi:.3g}): normalised or log values")


def corner_block(look: Look, title: str, e: Entries, labels: list, names_of, *, keep=None,
                 start=None, col_label="gene", row_label="cell", note=None, totals=True,
                 top: int = TOP) -> None:
    cols, vals, tot, det = corner(e, keep, top)
    if len(cols) == 0 and e.n:
        note = ((note + " ") if note else "") + f"These {e.n} {row_label}s have no counts here."
    extra = {}
    if totals:
        extra = {"total": tot.tolist(), f"{col_label}s": det.tolist()}
    look.matrix(title, labels[:e.n], names_of(cols) if len(cols) else [], vals, start=start,
                extra=extra, integers=e.integers, row_label=row_label, col_label=col_label,
                note=note)


# ---------------------------------------------------------------------------------------------
# Pictures of embeddings
# ---------------------------------------------------------------------------------------------


def density(xy: np.ndarray, side: int = 320, y_down: bool = True) -> np.ndarray | None:
    """Points as a picture of how many fall in each pixel, aspect kept."""
    xy = np.asarray(xy, np.float64)
    if xy.ndim != 2 or xy.shape[1] < 2 or xy.shape[0] < 2:
        return None
    x, y = xy[:, 0], xy[:, 1]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2:
        return None
    x0, x1 = float(x.min()), float(x.max())
    y0, y1 = float(y.min()), float(y.max())
    wx, wy = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    if wx >= wy:
        W, H = side, max(8, int(round(side * wy / wx)))
    else:
        H, W = side, max(8, int(round(side * wx / wy)))
    h, _, _ = np.histogram2d(y, x, bins=(H, W), range=[[y0, y1], [x0, x1]])
    if not y_down:
        h = h[::-1]
    return to_u8(h, 0.0, 99.0, log=True)


def _embedding_pictures(look: Look, obsm, n_obs: int) -> None:
    if obsm is None or not _is_group(obsm):
        return
    if look.d.get("remote") and n_obs > 200_000:
        look.note("Its embeddings are not drawn here: over the network a picture of "
                  f"{n_obs:,} cells would read every one of them.")
        return
    drawn = 0
    for key in ("spatial", "X_spatial", "spatial_coords", "X_umap", "X_tsne"):
        if key not in obsm or drawn >= 2:
            continue
        ds = obsm[key]
        if _is_group(ds) or len(ds.shape) != 2 or ds.shape[1] < 2:
            continue
        k = max(1, int(np.ceil(n_obs / MAX_POINTS)))
        xy = np.asarray(ds[::k, :2])
        look.read(xy.nbytes)
        img = density(xy, y_down=key in ("spatial", "X_spatial", "spatial_coords"))
        if img is not None:
            where = "Where the cells are" if "spatial" in key else "The cells in their embedding"
            look.image(f"{where} (obsm/{key})", img, mode="density",
                       note=f"every {k}th cell" if k > 1 else None)
            drawn += 1


def _visium_in_uns(look: Look, g) -> None:
    """A Visium slide kept inside an h5ad (scanpy's uns['spatial'][library]['images'])."""
    try:
        sp = g["uns"]["spatial"]
        lib = next(iter(sp.keys()))
        node = sp[lib]
        imgs = node["images"]
        key = "lowres" if "lowres" in imgs else next(iter(imgs.keys()))
        img = np.asarray(imgs[key][:])
        look.read(img.nbytes)
        sf = node["scalefactors"] if "scalefactors" in node else None
        scale = None
        if sf is not None and f"tissue_{key}_scalef" in sf:
            scale = float(np.asarray(sf[f"tissue_{key}_scalef"][()]))
    except Exception:
        return
    if img.dtype.kind == "f":
        img = np.clip(img * (255 if img.max() <= 1.0 else 1), 0, 255)
    img = img.astype(np.uint8)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3].copy()
    if scale and "obsm" in g and "spatial" in g["obsm"]:
        n = int(g["obsm"]["spatial"].shape[0])
        k = max(1, int(np.ceil(n / MAX_POINTS)))
        xy = np.asarray(g["obsm"]["spatial"][::k, :2]) * scale
        _dots(img, xy)
    look.image(f"The tissue ({key} image in uns/spatial/{lib}) with the spots on it", img, mode="rgb")


def _dots(img: np.ndarray, xy: np.ndarray, color=(222, 40, 140)) -> None:
    h, w = img.shape[:2]
    x = np.round(xy[:, 0]).astype(int)
    y = np.round(xy[:, 1]).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    img[y[ok], x[ok]] = color


# ---------------------------------------------------------------------------------------------
# AnnData
# ---------------------------------------------------------------------------------------------


def _shape_of(node) -> str:
    if _is_group(node):
        sh = _attr_list_int(node, "shape")
        enc = _enc(node)
        if sh:
            return f"{' × '.join(f'{s:,}' for s in sh)} ({enc.replace('_matrix', '') or 'group'})"
        if enc == "dataframe":
            return f"table of {len(_attr_list(node, 'column-order'))} columns"
        return enc or "group"
    return " × ".join(f"{s:,}" for s in node.shape) + f" {node.dtype}"


_WORDS = {"Gene Expression": "genes", "Antibody Capture": "antibodies", "CRISPR Guide Capture": "guides",
          "Peaks": "peaks", "Multiplexing Capture": "tags"}


def _word_for(label: str) -> str:
    """What a modality's features are called, from its name (rna, prot, adt, atac…)."""
    low = (label or "").lower()
    if any(w in low for w in ("prot", "adt", "antibod", "cite")):
        return "antibodies"
    if any(w in low for w in ("atac", "peak", "chrom")):
        return "peaks"
    if any(w in low for w in ("crispr", "guide", "sgrna")):
        return "guides"
    return "genes"


def anndata_group(look: Look, g, end: str, n: int, part=None, root=None, label: str = "",
                  detail: bool = True) -> None:
    """Look inside an AnnData group (the root of an .h5ad, a modality of an .h5mu, a .zarr)."""
    root = root if root is not None else g
    obs = g["obs"] if "obs" in g else None
    var = g["var"] if "var" in g else None
    n_obs = frame(obs, 0, 0, root)["n"] if obs is not None else 0
    n_var = frame(var, 0, 0, root)["n"] if var is not None else 0
    layers = list(g["layers"].keys()) if "layers" in g and _is_group(g["layers"]) else []
    Xkey, X = None, None
    if part and part.startswith("layers/") and part[7:] in layers:
        Xkey, X = part, g["layers"][part[7:]]
    elif "X" in g:
        Xkey, X = "X", g["X"]
    elif layers:
        Xkey, X = f"layers/{layers[0]}", g["layers"][layers[0]]
    if X is not None and not n_obs:
        n_obs = _attr_list_int(X, "shape")[0] if _is_group(X) else int(X.shape[0])
    a, b = rows_window(n_obs, end, n)
    pre = f"{label}: " if label else ""
    word = _word_for(label)
    types = _types_of(var, n_var) if var is not None else None
    kinds = [] if types is None else [t for t in dict.fromkeys(types.tolist()) if t]
    if detail:
        if len(kinds) > 1:
            parts_txt = ", ".join(f"{int((types == t).sum()):,} {_WORDS.get(t, t)}" for t in kinds)
            title = f"AnnData: {n_obs:,} cells × {n_var:,} features ({parts_txt})"
        else:
            title = f"AnnData: {n_obs:,} cells × {n_var:,} {word}"
        look.fmt(look.d["format"] or "AnnData", look.d["title"] or title,
                 look.d["what"] or "A matrix of cells by genes (X), a table describing the cells "
                 "(obs) and one describing the genes (var); embeddings in obsm, layers of other "
                 "values beside X, anything else in uns."
                 + (" Its features are of several types (var['feature_types']): each type is shown "
                    "as a matrix of its own." if len(kinds) > 1 else ""))
        look.fact(f"{pre}Cells", f"{n_obs:,}").fact(f"{pre}{'Features' if len(kinds) > 1 else word.capitalize()}",
                                                     f"{n_var:,}")
        for t in kinds if len(kinds) > 1 else []:
            look.fact(t, f"{int((types == t).sum()):,}")
    labels = None
    if X is not None and n_obs:
        e, nr, nc, how = matrix_entries(look, X, a, b)
        labels = frame(obs, a, a + e.n, root)["index"] if obs is not None else None
        labels = labels or [f"cell {i}" for i in range(a, a + e.n)]
        if detail:
            look.fact(f"{pre}{Xkey} stored", how)
            _values_fact(look, e)
        names_of = (lambda cols: _names(var, cols, root)) if var is not None else (lambda cols: [str(c) for c in cols])
        which = "first" if end == "head" else "last"
        if len(kinds) > 1 and types is not None and len(types) == nc:
            for t in kinds:
                keep = np.asarray(types == t)
                w = _WORDS.get(t, "features")
                corner_block(look, f"{pre}{t}: {which} {e.n} cells, the {min(TOP, int(keep.sum()))} "
                             f"{w} with most counts in them", e, labels, names_of, keep=keep,
                             start=a, col_label="gene" if w == "genes" else "feature")
        else:
            corner_block(look, f"{pre}{Xkey}: {which} {e.n} cells, the {min(TOP, nc)} {word} with most "
                         f"counts in them", e, labels, names_of, start=a,
                         col_label="gene" if word == "genes" else "feature")
    if not detail:
        return
    if obs is not None:
        fr = frame(obs, a, b, root)
        labels = fr["index"] or labels
        _frame_block(look, f"The cells (obs), {'first' if end == 'head' else 'last'} {b - a}", fr, a, "cell")
    if var is not None and n_var:
        va, vb = rows_window(n_var, end, n)
        fr = frame(var, va, vb, root)
        _frame_block(look, f"The {word} (var), {'first' if end == 'head' else 'last'} {vb - va}", fr, va,
                     "gene" if word == "genes" else "feature")
    _cite_in_obsm(look, g, a, b, end, labels)
    items = []
    for grp in ("layers", "obsm", "varm", "obsp", "varp"):
        if grp in g and _is_group(g[grp]):
            for k in list(g[grp].keys())[:30]:
                items.append({"name": f"{grp}/{k}", "type": _shape_of(g[grp][k])})
    if "raw" in g and _is_group(g["raw"]):
        rv = g["raw"]["var"] if "var" in g["raw"] else None
        items.append({"name": "raw", "type": f"{frame(rv, 0, 0, root)['n']:,} genes before filtering"
                      if rv is not None else "group"})
    if items:
        look.keys("Also inside", items)
    uns = list(g["uns"].keys()) if "uns" in g and _is_group(g["uns"]) else []
    if uns:
        look.keys("uns", [{"name": k, "type": _shape_of(g["uns"][k])} for k in uns[:40]])
    parts = ["X"] if "X" in g else []
    parts += [f"layers/{k}" for k in layers]
    if len(parts) > 1:
        look.parts("Matrix", parts, Xkey)
    _visium_in_uns(look, g)
    _embedding_pictures(look, g["obsm"] if "obsm" in g else None, n_obs)


def _cite_in_obsm(look: Look, g, a: int, b: int, end: str, labels=None) -> None:
    """Antibody counts kept beside the genes, as scvi-tools and others do (obsm['protein_expression'])."""
    if "obsm" not in g or not _is_group(g["obsm"]):
        return
    for k in g["obsm"].keys():
        low = k.lower()
        if not any(w in low for w in ("protein", "adt", "prot", "antibod", "cite")):
            continue
        node = g["obsm"][k]
        if _is_group(node):                                      # a dataframe
            fr = frame(node, a, b)
            vals = np.asarray([[v if isinstance(v, (int, float)) else 0 for v in r] for r in fr["rows"]], float)
            names = fr["columns"]
        else:
            vals = np.asarray(node[a:b])
            look.read(vals.nbytes)
            names = None
            if "uns" in g and f"{k.replace('_expression', '')}_names" in g["uns"]:
                names = _strs(g["uns"][f"{k.replace('_expression', '')}_names"][:])
            names = names or [f"{k} {j}" for j in range(vals.shape[1] if vals.ndim > 1 else 1)]
        if vals.ndim != 2 or vals.size == 0:
            continue
        order = np.argsort(-vals.sum(0), kind="stable")[:TOP]
        look.matrix(f"Antibodies (obsm/{k}): {'first' if end == 'head' else 'last'} {vals.shape[0]} cells",
                    (labels or [f"cell {i}" for i in range(a, a + vals.shape[0])])[:vals.shape[0]],
                    [names[j] for j in order],
                    vals[:, order], start=a, integers=bool(np.all(vals == np.round(vals))),
                    col_label="antibody", extra={"total": vals.sum(1).tolist()})


def anndata_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    import h5py
    with h5py.File(path, "r") as f:
        look.fmt("AnnData (h5ad)")
        anndata_group(look, f, end, n, part)
        v = _attr(f, "encoding-version")
        look.fact("Written as", f"anndata encoding {v}" if v else "anndata (before 0.8)")


# ---------------------------------------------------------------------------------------------
# 10x Genomics HDF5
# ---------------------------------------------------------------------------------------------

_TYPE_WORDS = {"Gene Expression": "genes", "Antibody Capture": "antibodies (CITE-seq)",
               "CRISPR Guide Capture": "guides (CRISPR)", "Peaks": "peaks (ATAC)",
               "Multiplexing Capture": "cell-multiplexing tags", "Custom": "custom features"}


def _tenx(look: Look, f, m, end: str, n: int, part=None, v2: bool = False, genome: str = "") -> None:
    shape = [int(x) for x in np.asarray(m["shape"][:]).ravel()]
    n_feat, n_cells = shape[0], shape[1]
    a, b = rows_window(n_cells, end, n)
    feats = m["features"] if "features" in m else None
    if feats is not None:
        types = np.asarray(_strs(feats["feature_type"][:])) if "feature_type" in feats and n_feat <= 2_000_000 \
            else np.asarray(["Gene Expression"] * n_feat)
        name_ds = feats["name"] if "name" in feats else feats["id"]
        id_ds = feats["id"] if "id" in feats else name_ds
    else:                                                        # Cell Ranger 2
        types = np.asarray(["Gene Expression"] * n_feat)
        name_ds = m["gene_names"] if "gene_names" in m else m["genes"]
        id_ds = m["genes"] if "genes" in m else name_ds
    kinds = list(dict.fromkeys(types.tolist()))
    counts = {k: int((types == k).sum()) for k in kinds}
    nnz = int(m["data"].shape[0])
    title_bits = ", ".join(f"{counts[k]:,} {_TYPE_WORDS.get(k, k)}" for k in kinds)
    cite = "Antibody Capture" in counts
    look.fmt("10x Genomics HDF5" + (" (Cell Ranger 2)" if v2 else ""),
             f"10x matrix: {n_cells:,} cells × {title_bits}",
             "Cell Ranger's counts: one column per cell barcode, one row per feature, only the "
             "non-zero counts stored." + (" Antibody counts (CITE-seq) sit in the same matrix as "
                                          "the genes, told apart by their feature type, so each "
                                          "is shown on its own." if cite else ""))
    look.fact("Cells (barcodes)", f"{n_cells:,}")
    for k in kinds:
        look.fact(k, f"{counts[k]:,}")
    look.fact("Filled", f"{nnz / max(n_feat * n_cells, 1):.2%}")
    if genome:
        look.fact("Genome", genome)
    for key, label in (("chemistry_description", "Chemistry"), ("software_version", "Software"),
                       ("library_ids", "Library"), ("filetype", None)):
        v = _attr(f, key)
        if v is not None and label:
            look.fact(label, ", ".join(_strs(np.atleast_1d(v))) if not isinstance(v, str) else v)
    e = rows_of_compressed(look, m, a, b)
    barcodes = _strs(m["barcodes"][a:a + e.n])
    look.read(e.n * m["barcodes"].dtype.itemsize)
    _values_fact(look, e)
    which = "first" if end == "head" else "last"

    def names_of(cols):
        return _strs(_take(name_ds, cols))
    for k in kinds:
        keep = types == k if len(kinds) > 1 else None
        word = _TYPE_WORDS.get(k, k)
        top = TOP if k != "Antibody Capture" else min(max(TOP, 16), counts[k])
        corner_block(look, f"{k}: {which} {e.n} cells, the {min(top, counts[k])} {word.split(' ')[0]} "
                     f"with most counts in them", e, barcodes, names_of, keep=keep, start=a,
                     col_label="gene" if k == "Gene Expression" else "feature", top=top)
    # the feature list: genes head or tail, and every non-gene type in full up to n
    cols = ["id", "name", "type"]
    extra_cols = [c for c in ("genome", "pattern", "read", "sequence") if feats is not None and c in feats]
    for k in kinds:
        where = np.flatnonzero(types == k)
        sel = where[:n] if end == "head" else where[-n:]
        ids = _strs(_take(id_ds, sel))
        nms = _strs(_take(name_ds, sel))
        ext = [_strs(_take(feats[c], sel)) for c in extra_cols]
        rows = [[i, nm, k] + [x[j] for x in ext] for j, (i, nm) in enumerate(zip(ids, nms))]
        look.table(f"{k}: {which} {len(sel)} of {len(where):,}", cols + extra_cols, rows,
                   start=int(sel[0]) if len(sel) else 0, total=len(where))
    look.table(f"Cells: {which} {len(barcodes)} barcodes", ["barcode", "total", "features"],
               [[bc, int(t) if e.integers else float(t), int(d)] for bc, t, d in
                zip(barcodes, *corner(e)[2:])], start=a, total=n_cells)


def tenx_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    import h5py
    with h5py.File(path, "r") as f:
        if "matrix" in f and _is_group(f["matrix"]):
            return _tenx(look, f, f["matrix"], end, n, part)
        groups = [k for k in f.keys() if _is_group(f[k]) and {"barcodes", "indptr"} <= set(f[k].keys())]
        if not groups:
            raise HTTPError(400, "not a 10x matrix")
        g = part if part in groups else groups[0]
        if len(groups) > 1:
            look.parts("Genome", groups, g)
        return _tenx(look, f, f[g], end, n, part, v2=True, genome=g)


# ---------------------------------------------------------------------------------------------
# MuData, Loom, h5Seurat
# ---------------------------------------------------------------------------------------------


def mudata_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    import h5py
    with h5py.File(path, "r") as f:
        mods = list(f["mod"].keys()) if "mod" in f else []
        if not mods:
            raise HTTPError(400, "a MuData file with no modalities")
        order = _attr_list(f["mod"], "mod-order") or mods
        mods = [m for m in order if m in mods] + [m for m in mods if m not in order]
        n_obs = frame(f["obs"], 0, 0, f)["n"] if "obs" in f else 0
        shapes = {}
        for m in mods:
            g = f["mod"][m]
            shapes[m] = (frame(g["obs"], 0, 0, f)["n"] if "obs" in g else 0,
                         frame(g["var"], 0, 0, f)["n"] if "var" in g else 0)
        look.fmt("MuData (h5mu)",
                 f"MuData: {n_obs:,} cells, {len(mods)} modalities ({', '.join(mods)})",
                 "Several matrices of the same cells, one per modality (RNA, antibodies, ATAC "
                 "peaks…), each an AnnData of its own under mod/, with a table of the cells "
                 "they share.")
        look.fact("Cells", f"{n_obs:,}")
        for m in mods:
            look.fact(m, f"{shapes[m][0]:,} cells × {shapes[m][1]:,} features")
        for m in mods:                                           # every modality's corner
            anndata_group(look, f["mod"][m], end, n, None, root=f, label=m, detail=False)
        if "obs" in f:
            a, b = rows_window(n_obs, end, n)
            _frame_block(look, f"The cells, all modalities (obs), {'first' if end == 'head' else 'last'} {b - a}",
                         frame(f["obs"], a, b, f), a, "cell")
        chosen = part if part in mods else mods[0]
        look.parts("Modality", mods, chosen)
        sub = Look(path, look.d["kind"], end, n)
        anndata_group(sub, f["mod"][chosen], end, n, None, root=f, label=chosen)
        for blk in sub.d["blocks"]:
            if blk["type"] != "matrix":                          # its corner is already shown
                blk["title"] = f"{chosen}: {blk['title']}"
                look.d["blocks"].append(blk)
        look.read(sub.d["read_bytes"])


def loom_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    import h5py
    with h5py.File(path, "r") as f:
        M = f["matrix"]
        n_genes, n_cells = int(M.shape[0]), int(M.shape[1])
        a, b = rows_window(n_cells, end, n)
        look.fmt("Loom", f"Loom: {n_cells:,} cells × {n_genes:,} genes",
                 "A dense matrix of genes by cells, with attributes of the rows (genes) and of "
                 "the columns (cells), and layers of the same shape.")
        look.fact("Cells", f"{n_cells:,}").fact("Genes", f"{n_genes:,}")
        layers = list(f["layers"].keys()) if "layers" in f else []
        src = f["layers"][part] if part in layers else M
        if layers:
            look.parts("Matrix", ["matrix"] + layers, part if part in layers else "matrix")
        block = np.asarray(src[:, a:b]).T
        look.read(block.nbytes)
        r, c = np.nonzero(block)
        e = Entries(np.concatenate([[0], np.cumsum(np.bincount(r, minlength=b - a))]), c, block[r, c], b - a)
        ra = f["row_attrs"] if "row_attrs" in f else {}
        ca = f["col_attrs"] if "col_attrs" in f else {}
        gname = next((k for k in ("Gene", "gene_names", "var_names", "Accession") if k in ra), None)
        cname = next((k for k in ("CellID", "obs_names", "cell_names") if k in ca), None)
        labels = _strs(ca[cname][a:b]) if cname else [f"cell {i}" for i in range(a, b)]
        _values_fact(look, e)
        corner_block(look, f"{'First' if end == 'head' else 'Last'} {b - a} cells, the {TOP} genes with "
                     f"most counts in them", e, labels,
                     (lambda cols: _strs(_take(ra[gname], cols))) if gname else (lambda cols: [str(x) for x in cols]),
                     start=a)
        for title, attrs, (s, t), what in (("The cells (col_attrs)", ca, (a, b), "cell"),
                                           ("The genes (row_attrs)", ra, rows_window(n_genes, end, n), "gene")):
            keys = [k for k in attrs.keys() if not _is_group(attrs[k]) and len(attrs[k].shape) == 1][:MAX_COLS]
            if keys:
                cols = [_strs(attrs[k][s:t]) if attrs[k].dtype.kind in "SOU" else attrs[k][s:t].tolist() for k in keys]
                look.table(f"{title}, {'first' if end == 'head' else 'last'} {t - s}", keys,
                           [list(r) for r in zip(*cols)], start=s)
        if layers:
            look.keys("Layers", [{"name": k, "type": _shape_of(f["layers"][k])} for k in layers])


def _seurat_factor(node, a, b):
    if _is_group(node) and "levels" in node and "values" in node:
        levels = _strs(node["levels"][:])
        vals = np.asarray(node["values"][a:b]).astype(np.int64)
        return [levels[v - 1] if 0 < v <= len(levels) else None for v in vals]
    arr = np.asarray(node[a:b])
    return _strs(arr) if arr.dtype.kind in "SOU" else arr.tolist()


def seurat_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    """Seurat's h5Seurat (SeuratDisk): meta.data, and each assay's counts — stored by cell (as
    R's dgCMatrix), so a window of cells is one slice."""
    import h5py
    with h5py.File(path, "r") as f:
        cells = f["cell.names"]
        n_cells = int(cells.shape[0])
        a, b = rows_window(n_cells, end, n)
        assays = list(f["assays"].keys()) if "assays" in f else []
        active = _attr(f, "active.assay")
        active = _s(np.atleast_1d(active)[0]) if active is not None and not isinstance(active, str) else active
        look.fmt("Seurat (h5Seurat)", f"Seurat object: {n_cells:,} cells, assays {', '.join(assays)}",
                 "A Seurat object written by SeuratDisk: a table of the cells (meta.data), and for "
                 "each assay its counts and normalised data, cells by features.")
        look.fact("Cells", f"{n_cells:,}").fact("Active assay", active)
        labels = _strs(cells[a:b])
        chosen = part if part in assays else (active if active in assays else (assays[0] if assays else None))
        if len(assays) > 1:
            look.parts("Assay", assays, chosen)
        for asy in assays:
            g = f["assays"][asy]
            feats = g["features"] if "features" in g else None
            for slot in ("counts", "data"):
                if slot in g and _is_group(g[slot]) and "indptr" in g[slot]:
                    dims = _attr_list_int(g[slot], "dims")
                    e = rows_of_compressed(look, g[slot], a, b)
                    if asy == chosen:
                        look.fact(f"{asy} {slot}", f"{dims[0]:,} features × {dims[1]:,} cells" if len(dims) == 2 else slot)
                    corner_block(look, f"{asy} {slot}: {'first' if end == 'head' else 'last'} {e.n} cells",
                                 e, labels, (lambda cols, fe=feats: _strs(_take(fe, cols)) if fe is not None else [str(c) for c in cols]),
                                 start=a, col_label="feature")
                    break
        if "meta.data" in f:
            md = f["meta.data"]
            keys = list(md.keys())[:MAX_COLS]
            cols = [_seurat_factor(md[k], a, b) for k in keys]
            look.table(f"The cells (meta.data), {'first' if end == 'head' else 'last'} {b - a}", keys,
                       [list(r) for r in zip(*cols)], index=labels, start=a, total=n_cells, index_name="cell")
        if "reductions" in f:
            look.keys("Reductions", [{"name": k, "type": _shape_of(f["reductions"][k]["cell.embeddings"])
                                      if "cell.embeddings" in f["reductions"][k] else "group"}
                                     for k in f["reductions"].keys()])


# ---------------------------------------------------------------------------------------------
# Any HDF5
# ---------------------------------------------------------------------------------------------


def hdf5_auto(look: Look, path: str, end: str, n: int, part=None) -> None:
    """Which kind of HDF5 file this is, from what is inside it."""
    import h5py
    try:
        f = h5py.File(path, "r")
    except OSError as e:
        raise HTTPError(400, f"not a readable HDF5 file: {e}")
    with f:
        enc = _enc(f)
        keys = set(f.keys())
        if enc == "anndata" or ({"obs", "var"} <= keys and ("X" in keys or "layers" in keys)):
            kind = "anndata"
        elif enc == "mudata" or ("mod" in keys and _is_group(f["mod"])):
            kind = "mudata"
        elif "matrix" in keys and _is_group(f["matrix"]) and "barcodes" in f["matrix"]:
            kind = "tenx"
        elif any(_is_group(f[k]) and {"barcodes", "indptr"} <= set(f[k].keys()) for k in keys):
            kind = "tenx"
        elif "geneExp" in keys or "cellBin" in keys:
            kind = "gef"
        elif "matrix" in keys and not _is_group(f["matrix"]) and ({"row_attrs", "col_attrs"} & keys):
            kind = "loom"
        elif "cell.names" in keys and "assays" in keys:
            kind = "seurat"
        else:
            kind = "tree"
    if kind == "anndata":
        return anndata_file(look, path, end, n, part)
    if kind == "mudata":
        return mudata_file(look, path, end, n, part)
    if kind == "tenx":
        return tenx_file(look, path, end, n, part)
    if kind == "gef":
        from . import spatial
        return spatial.gef_file(look, path, end, n, part)
    if kind == "loom":
        return loom_file(look, path, end, n, part)
    if kind == "seurat":
        return seurat_file(look, path, end, n, part)
    return hdf5_tree(look, path, end, n, part)


def hdf5_tree(look: Look, path: str, end: str, n: int, part=None) -> None:
    """The groups and datasets of an HDF5 file, and the first or last rows of its largest
    dataset (or of the one named by `part`)."""
    import h5py
    with h5py.File(path, "r") as f:
        items = []
        datasets = []

        def visit(name, obj):
            if len(items) >= 400:
                return
            if isinstance(obj, h5py.Dataset):
                size = int(np.prod(obj.shape)) * obj.dtype.itemsize if obj.shape else obj.dtype.itemsize
                items.append({"name": name, "type": f"{' × '.join(map(str, obj.shape)) or 'scalar'} "
                                                    f"{obj.dtype if obj.dtype.names is None else 'records'}",
                              "size": size, "depth": name.count("/")})
                datasets.append((size, name))
            else:
                items.append({"name": name + "/", "type": f"group of {len(obj.keys())}", "depth": name.count("/")})
        f.visititems(visit)
        look.fmt(look.d["format"] or "HDF5", look.d["title"] or f"HDF5: {len(datasets)} datasets",
                 look.d["what"] or "A container of named arrays (datasets) in folders (groups).")
        look.fact("Datasets", len(datasets))
        for k, v in list(f.attrs.items())[:12]:
            try:
                look.fact(k, _s(np.atleast_1d(v)[0]) if np.ndim(v) else _s(v))
            except Exception:
                pass
        look.tree("Inside", items, note="the first 400 entries" if len(items) >= 400 else None)
        if datasets:
            names = [nm for _, nm in sorted(datasets, reverse=True)][:40]
            name = part if part in names else names[0]
            look.parts("Dataset", names, name)
            ds = f[name]
            if not ds.shape:
                look.text(name, [repr(ds[()])])
                return
            total = int(ds.shape[0])
            a, b = rows_window(total, end, n)
            block = ds[a:b] if len(ds.shape) == 1 else ds[a:b, :min(int(ds.shape[1]), 24)]
            block = np.asarray(block)
            look.read(block.nbytes)
            if block.dtype.names:
                cols = list(block.dtype.names)
                look.table(f"{name}: {'first' if end == 'head' else 'last'} {b - a} of {total:,}", cols,
                           [[_s(r[c]) if isinstance(r[c], (bytes, np.bytes_)) else r[c] for c in cols] for r in block],
                           start=a, total=total)
            elif block.ndim == 1:
                vals = _strs(block) if block.dtype.kind in "SOU" else block.tolist()
                look.table(f"{name}: {'first' if end == 'head' else 'last'} {b - a} of {total:,}", [name.split("/")[-1]],
                           [[v] for v in vals], start=a, total=total)
            else:
                flat = block.reshape(block.shape[0], -1)
                look.matrix(f"{name}: {'first' if end == 'head' else 'last'} {b - a} rows", list(range(a, b)),
                            list(range(flat.shape[1])), flat, start=a,
                            integers=flat.dtype.kind in "iub", row_label="row", col_label="column")
