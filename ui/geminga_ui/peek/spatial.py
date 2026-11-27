"""Looks into spatial transcriptomics: Stereo-seq GEF (square bins and cell bins) and GEM,
Visium and Visium HD, Xenium, CosMx and MERFISH folders — and any other folder, as a listing.

A spatial dataset is shown three ways: its records as written (a GEF's gene, x, y, count; a
Visium slide's spots; a Xenium run's transcripts and cells), its counts as a matrix where it has
one, and a picture of where the counts are — the tissue, drawn from the coarsest level or from
the spots on the slide's own image.
"""
from __future__ import annotations

import json
import os
import stat
import time

import numpy as np

from ..web import HTTPError
from . import Look, human, rows_window, to_u8
from .cells import Entries, corner_block, density, _strs

#: records read from a GEF level for its picture (about 10 MB)
PICTURE_ROWS = 1_000_000


def _decode(a) -> list:
    return _strs(a)


def _attr(holder, *names):
    for nm in names:
        if nm in holder.attrs:
            v = np.asarray(holder.attrs[nm]).ravel()
            if v.size:
                x = v[0]
                return x.decode("utf-8", "replace") if isinstance(x, (bytes, np.bytes_)) else x.item() if hasattr(x, "item") else x
    return None


# ---------------------------------------------------------------------------------------------
# Stereo-seq GEF
# ---------------------------------------------------------------------------------------------

def _gene_fields(gd) -> dict:
    fields = gd.dtype.names or ()
    low = {f.lower(): f for f in fields}

    def pick(*c):
        return next((low[x] for x in c if x in low), None)
    return {"name": pick("genename", "gene", "symbol", "geneid"), "id": pick("geneid") if pick("genename") else None,
            "offset": pick("offset", "offsets"), "count": pick("count", "counts", "cellcount")}


def _gene_of_rows(offs: np.ndarray, cnts: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The gene (index into the level's gene list) of each row, from the offsets."""
    order = np.argsort(offs, kind="stable")
    so = offs[order]
    i = np.searchsorted(so, rows, side="right") - 1
    i = np.clip(i, 0, len(so) - 1)
    g = order[i]
    ok = rows < offs[g] + cnts[g]
    return np.where(ok, g, -1)


def _grid(x: np.ndarray, b: int, x0: int, x1: int) -> tuple:
    """Bin column of each row's x, and the number of columns: GEF levels store a bin's origin in
    chip coordinates (x a multiple of b), and some writers store the bin's index instead."""
    span = max(1, x1 - x0)
    if b > 1 and x.size and int(x.max()) * b <= x1 + b and int(x.max()) < span / 2:
        return x.astype(np.int64) - x0 // b, int(np.ceil(span / b))
    return (x.astype(np.int64) - x0) // b, int(np.ceil(span / b))


def _gef_picture(look: Look, f, grp, levels: list, extent: tuple) -> None:
    x0, x1, y0, y1 = extent
    if "wholeExp" in f:
        we = f["wholeExp"]
        opts = sorted(int(k[3:]) for k in we.keys() if k.startswith("bin") and k[3:].isdigit())
        pick = next((b for b in opts if max(we[f"bin{b}"].shape[:2]) <= 1024), opts[-1] if opts else None)
        if pick is not None:
            ds = we[f"bin{pick}"]
            arr = np.asarray(ds[...])
            look.read(arr.nbytes)
            if arr.dtype.names:
                fld = next((nm for nm in arr.dtype.names if nm.lower().startswith("mid")), arr.dtype.names[0])
                arr = arr[fld]
            if arr.ndim == 2:
                look.image(f"The tissue: counts per bin {pick} (wholeExp)", to_u8(arr.T, 0.0, 99.5, log=True),
                           mode="density")
                return
    span = max(x1 - x0, y1 - y0, 1)
    fit = [x for x in levels if span / x >= 200]               # at least 200 bins across
    b = max(fit) if fit else levels[0]
    cap = PICTURE_ROWS
    if look.d.get("remote"):                                   # every row crosses the network
        b, cap = levels[-1], PICTURE_ROWS // 8
    lv = grp[f"bin{b}"]
    exp = lv["expression"]
    nrows = int(exp.shape[0])
    note = None
    if nrows <= cap:
        rec = np.asarray(exp[...])
        look.read(rec.nbytes)
    else:
        gd = np.asarray(lv["gene"][...])
        gf = _gene_fields(gd)
        offs = gd[gf["offset"]].astype(np.int64)
        cnts = gd[gf["count"]].astype(np.int64)
        order = np.argsort(-cnts, kind="stable")
        take, total = [], 0
        for g in order:
            if total + cnts[g] > cap:
                break
            take.append(g)
            total += int(cnts[g])
        parts = [np.asarray(exp[int(offs[g]):int(offs[g] + cnts[g])]) for g in sorted(take, key=lambda g: offs[g])]
        rec = np.concatenate(parts) if parts else np.asarray(exp[:cap])
        look.read(rec.nbytes)
        note = f"the {len(take):,} genes found in the most bins, of {len(gd):,}"
    names = rec.dtype.names
    cx, W = _grid(rec["x"], b, x0, x1)
    cy, H = _grid(rec["y"], b, y0, y1)
    cfield = next((nm for nm in names if nm.lower().startswith(("count", "midcount"))), None)
    w = rec[cfield].astype(np.float64) if cfield else None
    ok = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
    img = np.bincount(cy[ok] * W + cx[ok], weights=None if w is None else w[ok], minlength=H * W).reshape(H, W)
    look.image(f"The tissue: counts per bin {b}", to_u8(img, 0.0, 99.5, log=True), mode="density", note=note)


def gef_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    import h5py
    with h5py.File(path, "r") as f:
        if "cellBin" in f and ("geneExp" not in f or part == "cell bins"):
            return _cellbin(look, f, end, n, part, both="geneExp" in f)
        if "geneExp" not in f:
            raise HTTPError(400, "a GEF without geneExp or cellBin")
        grp = f["geneExp"]
        levels = sorted(int(k[3:]) for k in grp.keys()
                        if k.startswith("bin") and k[3:].isdigit() and "expression" in grp[k])
        if not levels:
            raise HTTPError(400, "a GEF with no bin levels")
        b = levels[0]
        if part and str(part).startswith("bin") and str(part)[3:].isdigit() and int(str(part)[3:]) in levels:
            b = int(str(part)[3:])
        res = _attr(grp, "resolution", "Resolution") or _attr(f, "resolution", "Resolution")
        res_nm = float(res) if res is not None else None
        chip = _attr(f, "StereoChip", "chipID", "sn", "SN") or _attr(grp, "StereoChip")
        exp0 = grp[f"bin{levels[0]}"]["expression"]
        ext = [_attr(exp0, k) for k in ("minX", "maxX", "minY", "maxY")]
        if None in ext:
            from geminga.stereoseq import GefFile
            g = GefFile(path)
            try:
                x0, x1, y0, y1 = g.extent
            finally:
                g.close()
        else:
            x0, x1, y0, y1 = int(ext[0]), int(ext[1]) + 1, int(ext[2]), int(ext[3]) + 1
        lv = grp[f"bin{b}"]
        exp, gene = lv["expression"], lv["gene"]
        N = int(exp.shape[0])
        gd = np.asarray(gene[...])
        look.read(gd.nbytes)
        gf = _gene_fields(gd)
        names = _decode(gd[gf["name"]]) if gf["name"] else [str(i) for i in range(len(gd))]
        offs = gd[gf["offset"]].astype(np.int64) if gf["offset"] else None
        cnts = gd[gf["count"]].astype(np.int64) if gf["count"] else None
        look.fmt("Stereo-seq GEF", f"Stereo-seq GEF: {len(names):,} genes, bins {', '.join(map(str, levels))}",
                 "Counts of each gene at each spot of a chip, written at several bin sizes: bin 1 is "
                 "one spot (DNA nanoball), bin 50 a square of 50 × 50 spots. Each level lists its "
                 "records gene by gene: the gene, the bin's x and y on the chip, and its count.")
        look.fact("Chip", chip).fact("Spot pitch", f"{res_nm:g} nm" if res_nm else None)
        look.fact("Chip area", f"{x1 - x0:,} × {y1 - y0:,} spots" + (f" ({(x1 - x0) * res_nm / 1e6:.2f} × "
                                                                      f"{(y1 - y0) * res_nm / 1e6:.2f} mm)" if res_nm else ""))
        look.fact("Genes", f"{len(names):,}").fact(f"Records at bin {levels[0]}", f"{int(exp0.shape[0]):,}")
        for k in ("version", "geftool_ver", "omics"):
            v = _attr(f, k)
            if v is not None:
                look.fact({"version": "GEF version", "geftool_ver": "Written by geftools", "omics": "Omics"}[k],
                          v if not isinstance(v, (list, tuple)) else ".".join(map(str, v)))
        look.parts("Bin level", [f"bin{x}" for x in levels] + (["cell bins"] if "cellBin" in f else []), f"bin{b}")
        rows = []
        for x in levels:
            e = grp[f"bin{x}"]["expression"]
            try:
                disk = e.id.get_storage_size()
            except Exception:
                disk = None
            side = f"{x * res_nm / 1000:g} µm" if res_nm else ""
            rows.append([x, side, int(e.shape[0]), int(grp[f"bin{x}"]["gene"].shape[0]) if "gene" in grp[f"bin{x}"] else None,
                         human(disk) if disk else None])
        look.table("The levels", ["bin", "side", "records", "genes", "on disk"], rows, window=False)
        a, z = rows_window(N, end, n)
        rec = np.asarray(exp[a:z])
        look.read(rec.nbytes)
        cols = list(rec.dtype.names)
        if offs is not None and cnts is not None:
            gi = _gene_of_rows(offs, cnts, np.arange(a, z))
            gcol = [names[i] if i >= 0 else None for i in gi]
        else:
            gcol = [None] * len(rec)
        table = [[gname] + [rec[c][i].item() for c in cols] for i, gname in enumerate(gcol)]
        look.table(f"Bin {b}: {'first' if end == 'head' else 'last'} {z - a} records", ["gene"] + cols, table,
                   start=a, total=N,
                   note="stored gene by gene, so these are " + ("the first gene's" if end == "head" else "the last gene's")
                        + " records" if len(set(g for g in gcol if g)) <= 2 else None)
        if cnts is not None:
            ga, gz = rows_window(len(names), end, n)
            look.table(f"The genes at bin {b}, {'first' if end == 'head' else 'last'} {gz - ga}",
                       ["gene", "first record", "records"],
                       [[names[i], int(offs[i]), int(cnts[i])] for i in range(ga, gz)], start=ga, total=len(names))
            top = np.argsort(-cnts, kind="stable")[:n]
            look.table(f"The genes in the most bins at bin {b}", ["gene", "bins"],
                       [[names[i], int(cnts[i])] for i in top], window=False)
        _gef_picture(look, f, grp, levels, (x0, x1, y0, y1))
        if "cellBin" in f:
            look.note("This GEF also holds cell bins: choose “cell bins” to look at the cells.")


def _cellbin(look: Look, f, end: str, n: int, part=None, both: bool = False) -> None:
    cb = f["cellBin"]
    cell, gene = cb["cell"], cb["gene"]
    n_cells, n_genes = int(cell.shape[0]), int(gene.shape[0])
    look.fmt("Stereo-seq cell-bin GEF", f"Stereo-seq cells: {n_cells:,} cells × {n_genes:,} genes",
             "Counts gathered into segmented cells: a table of the cells (centre, area, number of "
             "spots), a table of the genes, and each cell's counts, cell by cell.")
    look.fact("Cells", f"{n_cells:,}").fact("Genes", f"{n_genes:,}")
    if both:
        levels = sorted(int(k[3:]) for k in f["geneExp"].keys() if k.startswith("bin") and k[3:].isdigit())
        look.parts("Bin level", [f"bin{x}" for x in levels] + ["cell bins"], "cell bins")
    a, z = rows_window(n_cells, end, n)
    rec = np.asarray(cell[a:z])
    look.read(rec.nbytes)
    cols = [c for c in rec.dtype.names]
    look.table(f"The cells, {'first' if end == 'head' else 'last'} {z - a}", cols,
               [[rec[c][i].item() for c in cols] for i in range(len(rec))], start=a, total=n_cells)
    gd = np.asarray(gene[...])
    look.read(gd.nbytes)
    gf = _gene_fields(gd)
    gnames = _decode(gd[gf["name"]]) if gf["name"] else [str(i) for i in range(n_genes)]
    if "cellExp" in cb and "offset" in (rec.dtype.names or ()):
        cnt_field = next((c for c in ("geneCount", "genecount", "gene_count") if c in rec.dtype.names), None)
        if cnt_field:
            offs = rec["offset"].astype(np.int64)
            gcs = rec[cnt_field].astype(np.int64)
            lo, hi = int(offs.min()), int((offs + gcs).max())
            ce = np.asarray(cb["cellExp"][lo:hi])
            look.read(ce.nbytes)
            gid = ce[ce.dtype.names[0]].astype(np.int64)
            val = ce[next((c for c in ce.dtype.names if c.lower().startswith("count")), ce.dtype.names[-1])]
            ptr = [0]
            idx, dat = [], []
            for o, c in zip(offs, gcs):
                idx.append(gid[o - lo:o - lo + c])
                dat.append(val[o - lo:o - lo + c])
                ptr.append(ptr[-1] + int(c))
            e = Entries(np.asarray(ptr), np.concatenate(idx) if idx else np.zeros(0, np.int64),
                        np.concatenate(dat) if dat else np.zeros(0), len(offs))
            ids = rec[next((c for c in ("id", "cellID", "cell_id") if c in rec.dtype.names), cols[0])]
            corner_block(look, f"Counts: {'first' if end == 'head' else 'last'} {z - a} cells, the 12 genes with most counts in them",
                         e, [str(int(i)) if np.issubdtype(np.asarray(i).dtype, np.integer) else str(i) for i in ids],
                         lambda cc: [gnames[int(c)] if 0 <= int(c) < len(gnames) else str(c) for c in cc], start=a)
    gcols = list(gd.dtype.names)
    ga, gz = rows_window(n_genes, end, n)
    look.table(f"The genes, {'first' if end == 'head' else 'last'} {gz - ga}", gcols,
               [[(_decode([gd[c][i]])[0] if gd[c].dtype.kind in "SO" else gd[c][i].item()) for c in gcols] for i in range(ga, gz)],
               start=ga, total=n_genes)
    if {"x", "y"} <= set(cell.dtype.names or ()):
        k = max(1, n_cells // 1_000_000)
        xy = np.asarray(cell[::k])
        look.read(xy.nbytes)
        img = density(np.stack([xy["x"], xy["y"]], 1).astype(np.float64))
        if img is not None:
            look.image("Where the cells are", img, mode="density", note=f"every {k}th cell" if k > 1 else None)


# ---------------------------------------------------------------------------------------------
# GEM
# ---------------------------------------------------------------------------------------------

def gem_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    from . import text
    text.table_file(look, path, end, n)
    header, _ = text.head_lines(path, 1, skip_comments=True)
    comments = text.head_lines(path, 40)[0]
    meta = {}
    for s in comments:
        if s.startswith("#") and "=" in s:
            k, v = s[1:].split("=", 1)
            meta[k.strip()] = v.strip()
    cols = next((b["columns"] for b in look.d["blocks"] if b["type"] == "table"), [])
    look.d["format"] = "Stereo-seq GEM"
    look.d["title"] = f"Stereo-seq GEM: {', '.join(cols)}" if cols else "Stereo-seq GEM"
    look.d["what"] = ("The text form of a chip's counts: one line per gene per spot — the gene, the "
                      "spot's x and y, and its count (MIDCount). Lines starting with # describe the chip."
                      + (" A CellID column says which segmented cell each spot fell in." if "CellID" in cols else ""))
    for b in look.d["blocks"]:
        if b["type"] == "text" and b["title"].startswith("Comment"):
            b["title"] = "Header lines"
    for k, lab in (("Stereo-seqChip", "Chip"), ("StereoChip", "Chip"), ("BinSize", "Bin size"),
                   ("OffsetX", "Offset x"), ("OffsetY", "Offset y"), ("FileFormat", "Version")):
        if k in meta:
            look.fact(lab, meta[k])
    side = path + ".gemidx.json"
    try:
        if os.path.getmtime(side) >= os.path.getmtime(path) and os.path.getsize(side) < (64 << 20):
            with open(side) as fh:
                ix = json.load(fh)
            look.read(os.path.getsize(side))
            look.fact("Records", f"{int(ix['n_rows']):,}").fact("Counts in all", f"{int(ix['total_mid']):,}")
            look.fact("Genes", f"{len(ix.get('genes', [])):,}")
            look.fact("Chip area", f"{ix['max_x'] - ix['min_x']:,} × {ix['max_y'] - ix['min_y']:,} spots")
            g = int(ix.get("grid", 0))
            dens = np.asarray(ix.get("density", []), np.float64)
            if g and dens.size == g * g:
                look.image("The tissue (from the index GEMINGA keeps beside this file)",
                           to_u8(dens.reshape(g, g), 0.0, 99.5, log=True), mode="density")
            if ix.get("genes") and ix.get("gene_totals"):
                tot = np.asarray(ix["gene_totals"], np.float64)
                top = np.argsort(-tot, kind="stable")[:n]
                look.table("The genes with most counts", ["gene", "counts"],
                           [[ix["genes"][i], int(tot[i])] for i in top], window=False)
    except (OSError, ValueError, KeyError):
        look.note("Open it as a dataset once and GEMINGA indexes it: then a look also gives the "
                  "number of records, the genes and a picture of the tissue.")


# ---------------------------------------------------------------------------------------------
# Bundles: Visium, Visium HD, Xenium, CosMx, MERFISH, Cell Ranger outs
# ---------------------------------------------------------------------------------------------

def _find(d: str, *names, deep: int = 2):
    """The first file under `d` (at most `deep` folders down) whose name ends with one of
    `names`, case aside."""
    low = tuple(x.lower() for x in names)
    for dp, dns, fs in os.walk(d):
        if os.path.relpath(dp, d).count(os.sep) >= deep:
            dns[:] = []
        dns.sort()
        for f in sorted(fs):
            if f.lower().endswith(low):
                return os.path.join(dp, f)
    return None


def _spots_on(pic: np.ndarray, p: np.ndarray, r: float) -> np.ndarray:
    """Spot centres drawn on a tissue picture as small dots of the data blue with a light rim,
    so they read on pink and purple stains alike."""
    pic = pic.copy()
    h, w = pic.shape[:2]
    ri = int(np.ceil(r)) + 1
    yy, xx = np.mgrid[-ri:ri + 1, -ri:ri + 1]
    d = np.sqrt(xx ** 2 + yy ** 2)
    rim = (d <= r + 1) & (d > r)
    core = d <= r
    for (cx, cy) in np.round(p).astype(int):
        for mask, col in ((rim, (255, 255, 255)), (core, (37, 99, 168))):
            ys, xs = cy + yy[mask], cx + xx[mask]
            ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            pic[ys[ok], xs[ok]] = col
    return pic


def _tenx_corner(look: Look, h5: str, end: str, n: int, label: str = "Counts") -> None:
    from . import cells
    sub = Look(h5, "tenx", end, n)
    try:
        cells.hdf5_auto(sub, h5, end, n)
    except Exception as e:
        look.note(f"{os.path.basename(h5)} could not be read ({type(e).__name__}: {e}).")
        return
    look.absorb(sub, prefix=label, kinds=("matrix",))
    names = {"Cells (barcodes)": "Barcodes in the matrix", "Gene Expression": "Genes", "Antibody Capture": "Antibodies",
             "Filled": "Matrix filled", "Values": "Values"}
    for k, v in sub.d["facts"]:
        if k in names:
            look.fact(names[k], v)


def _read_positions(path: str):
    """(columns, all rows) of a Visium tissue_positions file, with its header (older files have
    none)."""
    if path.lower().endswith(".parquet"):
        import pyarrow.parquet as pq
        t = pq.read_table(path)
        return t.column_names, t
    import csv
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    head = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    if rows and not rows[0][1].strip().isdigit():
        head, rows = rows[0], rows[1:]
    return head, rows


def _visium(look: Look, d: str, info: dict, end: str, n: int, part=None) -> None:
    hd = info["kind"] == "visium-hd"
    root = d
    if hd:
        bins = info["extras"].get("bin_levels_um", [])
        pick = 8 if 8 in bins else (bins[0] if bins else None)
        if part and str(part).endswith("µm") and str(part)[:-3].strip().isdigit() and int(str(part)[:-3]) in bins:
            pick = int(str(part)[:-3])
        look.parts("Bin size", [f"{b} µm" for b in bins], f"{pick} µm")
        root = os.path.join(d, "binned_outputs", f"square_{pick:03d}um") if pick else d
    sf_path = _find(root, "scalefactors_json.json")
    sf = {}
    if sf_path:
        with open(sf_path) as fh:
            sf = json.load(fh)
    pos_path = _find(root, "tissue_positions.parquet", "tissue_positions.csv", "tissue_positions_list.csv")
    look.fmt("Visium HD" if hd else "Visium", ("Visium HD" if hd else "Visium") + " slide",
             "Spots on a slide, each with a barcode, a place on the slide's grid and in the tissue "
             "image, and its counts; the image of the tissue it was laid on.")
    if hd:
        look.d["title"] = f"Visium HD slide, {pick} µm bins"
    if sf:
        if "spot_diameter_fullres" in sf:
            look.fact("Spot diameter", f"{sf['spot_diameter_fullres']:.1f} pixels of the full image")
        if "microns_per_pixel" in sf:
            look.fact("Microns per pixel", f"{sf['microns_per_pixel']:.3g}")
        if "bin_size_um" in sf:
            look.fact("Bin size", f"{sf['bin_size_um']:g} µm")
    xy, in_t = None, None
    if pos_path:
        head, rows = _read_positions(pos_path)
        look.read(os.path.getsize(pos_path))
        if hasattr(rows, "num_rows"):                       # a parquet table (Visium HD)
            total = rows.num_rows
            a, z = rows_window(total, end, n)
            sl = rows.slice(a, z - a).to_pylist()
            look.table(f"The spots ({os.path.basename(pos_path)}), {'first' if end == 'head' else 'last'} {z - a}",
                       head, [[r.get(c) for c in head] for r in sl], start=a, total=total)
            if "in_tissue" in head:
                in_t = np.asarray(rows.column("in_tissue")).astype(bool)
            if {"pxl_row_in_fullres", "pxl_col_in_fullres"} <= set(head):
                xy = np.stack([np.asarray(rows.column("pxl_col_in_fullres"), float),
                               np.asarray(rows.column("pxl_row_in_fullres"), float)], 1)
        else:
            total = len(rows)
            a, z = rows_window(total, end, n)
            from .text import _as_cells
            look.table(f"The spots ({os.path.basename(pos_path)}), {'first' if end == 'head' else 'last'} {z - a}",
                       head, _as_cells(rows[a:z]), start=a, total=total)
            try:
                ci = head.index("in_tissue")
                in_t = np.asarray([r[ci] == "1" for r in rows])
                xr, xc = head.index("pxl_row_in_fullres"), head.index("pxl_col_in_fullres")
                xy = np.asarray([[float(r[xc]), float(r[xr])] for r in rows])
            except (ValueError, IndexError):
                pass
        look.fact("Spots", f"{total:,}")
        if in_t is not None:
            look.fact("Under the tissue", f"{int(in_t.sum()):,}")
    img_path = None
    for nm, key in (("tissue_lowres_image.png", "tissue_lowres_scalef"), ("tissue_hires_image.png", "tissue_hires_scalef"),
                    ("tissue_hires_image.tif", "tissue_hires_scalef"), ("tissue_lowres_image.tif", "tissue_lowres_scalef")):
        p = _find(root, nm) or _find(d, nm)
        if p:
            img_path, scalef = p, float(sf.get(key, 1.0))
            break
    if img_path:
        from .pictures import thumbnail
        th = thumbnail(img_path)
        if th is not None:
            pic, s = th
            look.read(min(os.path.getsize(img_path), 32 << 20))
            if xy is not None:
                k = max(1, len(xy) // 300_000)
                sel = np.arange(0, len(xy), k)
                if in_t is not None:
                    sel = sel[in_t[sel]]
                p = xy[sel] * scalef * s
                diam = float(sf.get("spot_diameter_fullres", 0)) * scalef * s
                pic = _spots_on(pic, p, max(1.0, diam * 0.35))
            look.image(f"The tissue ({os.path.basename(img_path)})"
                       + (" with the spots under it" if xy is not None else ""), pic, mode="rgb")
    h5 = info.get("matrix") if not hd else (_find(root, "filtered_feature_bc_matrix.h5") or info.get("matrix"))
    if h5 and os.path.isfile(h5):
        _tenx_corner(look, h5, end, n, "Counts")
    elif h5 and os.path.isdir(h5):
        from . import text
        sub = Look(h5, "mtx", end, n)
        text.mtx(sub, h5, end, n)
        look.absorb(sub, prefix="Counts", kinds=("matrix",))


def _xenium(look: Look, d: str, info: dict, end: str, n: int, part=None) -> None:
    from . import text
    exp_path = _find(d, "experiment.xenium", deep=1)
    meta = {}
    if exp_path:
        try:
            with open(exp_path) as fh:
                meta = json.load(fh)
        except ValueError:
            meta = {}
    look.fmt("Xenium", "Xenium run" + (f": {meta['panel_name']}" if meta.get("panel_name") else ""),
             "Each transcript detected, with the gene, its place in the tissue (µm) and its quality; "
             "the cells segmented from the morphology image; and the counts of each gene in each cell.")
    for k, lab in (("run_name", "Run"), ("region_name", "Region"), ("panel_name", "Panel"),
                   ("panel_num_targets_predesigned", "Genes in the panel"), ("num_cells", "Cells"),
                   ("pixel_size", "Pixel size (µm)"), ("analysis_sw_version", "Software"),
                   ("instrument_sn", "Instrument")):
        if meta.get(k) is not None:
            look.fact(lab, meta[k])
    tx = _find(d, "transcripts.parquet", deep=1)
    if tx:
        cols, rows, total, types, start = text.parquet_window(tx, end, n, look)
        look.fact("Transcripts", f"{total:,}")
        look.table(f"Transcripts, {'first' if end == 'head' else 'last'} {len(rows)}", cols, rows,
                   start=start, total=total, types=types)
    cp = _find(d, "cells.parquet", deep=1)
    if cp:
        cols, rows, total, types, start = text.parquet_window(cp, end, n, look)
        look.table(f"Cells, {'first' if end == 'head' else 'last'} {len(rows)}", cols, rows,
                   start=start, total=total, types=types)
        import pyarrow.parquet as pq
        want = [c for c in ("x_centroid", "y_centroid") if c in cols]
        if len(want) == 2:
            t = pq.read_table(cp, columns=want)
            look.read(t.nbytes)
            img = density(np.stack([np.asarray(t.column(want[0]), float), np.asarray(t.column(want[1]), float)], 1))
            if img is not None:
                look.image("Where the cells are", img, mode="density")
    h5 = _find(d, "cell_feature_matrix.h5", deep=1)
    if h5:
        _tenx_corner(look, h5, end, n, "Counts per cell")
    morph = _find(d, "morphology_focus.ome.tif", "morphology_mip.ome.tif", "morphology.ome.tif", deep=2)
    if morph:
        from .pictures import thumbnail
        th = thumbnail(morph)
        if th is not None:
            look.image(f"Morphology ({os.path.basename(morph)})", th[0][..., 0], mode="grey")


def _flat_csv_bundle(look: Look, d: str, info: dict, end: str, n: int) -> None:
    from . import text
    if info["kind"] == "cosmx":
        look.fmt("CosMx", "CosMx run", "Flat files of transcripts (one line each, with the cell and "
                 "field of view it fell in), of counts per cell, and of the cells' metadata.")
        files = [("Transcripts", "_tx_file.csv", "_tx_file.csv.gz"), ("Counts per cell", "_exprmat_file.csv", "_exprmat_file.csv.gz"),
                 ("Cells", "_metadata_file.csv", "_metadata_file.csv.gz")]
    else:
        look.fmt("MERFISH (Vizgen)", "MERFISH run", "Flat files of the detected transcripts (gene, place "
                 "in µm, z plane), of counts per cell, and of the cells' metadata.")
        files = [("Transcripts", "detected_transcripts.csv", "detected_transcripts.csv.gz"),
                 ("Counts per cell", "cell_by_gene.csv", "cell_by_gene.csv.gz"), ("Cells", "cell_metadata.csv", "cell_metadata.csv.gz")]
    for label, *names in files:
        p = _find(d, *names)
        if p:
            sub = Look(p, "table", end, n)
            try:
                text.table_file(sub, p, end, n)
            except HTTPError as e:
                look.note(f"{label}: {e}")
                continue
            look.absorb(sub, prefix=label, kinds=("table",))
            look.fact(label, f"{os.path.basename(p)} ({human(os.path.getsize(p))})")


_BUNDLES = ("visium", "visium-hd", "xenium", "cosmx", "merfish", "cellranger")


def bundle(look: Look, path: str, end: str, n: int, part=None, info=None) -> None:
    from geminga.spatial import sniff_bundle
    info = info or sniff_bundle(path)
    kind = info.get("kind")
    if kind in ("visium", "visium-hd"):
        _visium(look, path, info, end, n, part)
    elif kind == "xenium":
        _xenium(look, path, info, end, n, part)
    elif kind in ("cosmx", "merfish"):
        _flat_csv_bundle(look, path, info, end, n)
    elif kind == "cellranger" and info.get("matrix"):
        from . import cells
        cells.hdf5_auto(look, info["matrix"], end, n, part)
        look.d["title"] = f"Cell Ranger output: {look.d['title']}"
    else:
        return folder(look, path, end, n, part, sniffed=True)
    for a in info.get("advice", [])[:3]:
        look.note(a)
    _listing(look, path, end, 30, title="The files")


# ---------------------------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------------------------

def _listing(look: Look, path: str, end: str, n: int, title: str = "Inside") -> int:
    from ..fsaccess import kind_of
    try:
        names = os.listdir(path)
    except OSError as e:
        raise HTTPError(403, f"cannot list {path}: {e}")
    ents = []
    for nm in names:
        if nm.startswith("."):
            continue
        p = os.path.join(path, nm)
        try:
            st = os.stat(p)
        except OSError:
            continue
        is_dir = stat.S_ISDIR(st.st_mode)
        ents.append({"name": nm + ("/" if is_dir else ""), "kind": kind_of(p, is_dir), "size": None if is_dir else st.st_size,
                     "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)), "dir": is_dir, "path": p})
    ents.sort(key=lambda e: (not e["dir"], e["name"].lower()))
    sel = ents[:n] if end == "head" else ents[-n:]
    look.files(f"{title}: {'first' if end == 'head' else 'last'} {len(sel)} of {len(ents):,}", sel)
    return len(ents)


def folder(look: Look, path: str, end: str, n: int, part=None, sniffed: bool = False) -> None:
    from geminga.spatial import sniff_bundle
    info = {"kind": "directory"}
    if not sniffed:
        try:
            info = sniff_bundle(path)
        except Exception:
            info = {"kind": "directory"}
        if info.get("kind") in _BUNDLES and not (info["kind"] == "cellranger" and _many_datasets(path)):
            return bundle(look, path, end, n, part, info=info)
    look.fmt("Folder", f"Folder: {os.path.basename(path.rstrip(os.sep)) or path}", "A folder of files.")
    total = _listing(look, path, end, n)
    look.d["title"] = f"Folder of {total:,} entries"
    if info.get("kind") not in (None, "directory"):
        look.fact("Looks like", info["kind"])
        for a in info.get("advice", [])[:3]:
            look.note(a)


def _many_datasets(path: str) -> bool:
    """A folder holding several datasets side by side, not one Cell Ranger output."""
    from ..fsaccess import OPENABLE, kind_of
    try:
        names = os.listdir(path)[:400]
    except OSError:
        return False
    return sum(1 for nm in names if kind_of(os.path.join(path, nm)) in OPENABLE) > 3
