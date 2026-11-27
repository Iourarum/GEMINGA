"""Look inside a dataset: its first or last few records, the way `head` and `tail` show a text
file — shaped to what the dataset is.

A single-cell file shows its cells (the obs table), its genes (var) and a corner of the counts
matrix, the genes with the most counts in the cells shown; a CITE-seq file shows its antibodies
in a matrix of their own; a Stereo-seq GEF its bins, its first records and the tissue as a
picture; a Visium slide its spots and the tissue image; a Xenium run its transcripts and cells;
a table its schema and rows; reads their records; an image a thumbnail; an HDF5 file its tree.

Everything here reads only what it shows — a slice of rows, a few hundred kilobytes of text,
the smallest level of a pyramid — and says how much it read. The one exception is the end of a
gzipped text file, which can only be reached by reading the whole stream: that is done up to
`TAIL_GZ_LIMIT` bytes and said so; beyond it, the page is told what it would cost.

`peek(session, target, end="head", n=10)` gives a JSON-ready dict: a title, a sentence on what
the data is, facts, and blocks (tables, matrices, text, records, trees, keys, images) for the
page to draw.
"""
from __future__ import annotations

import base64
import inspect
import math
import os
import threading
import time
from typing import Optional

import numpy as np

from ..fsaccess import OPENABLE, kind_of
from ..web import HTTPError

__all__ = ["peek", "Look", "MAX_N", "TAIL_GZ_LIMIT"]

#: the most rows a look shows
MAX_N = 200
#: the most compressed bytes read to reach the end of a gzipped text file
TAIL_GZ_LIMIT = 512 << 20
#: the longest text a cell of a table keeps
CELL_CHARS = 120


def _val(v):
    """A value as JSON can carry it: numpy scalars unwrapped, bytes decoded, NaN as None,
    long text cut."""
    if v is None:
        return None
    if isinstance(v, (bytes, np.bytes_)):
        v = bytes(v).decode("utf-8", "replace")
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        return float(f"{v:.6g}")
    if isinstance(v, (int, bool)):
        return v
    s = str(v)
    return s if len(s) <= CELL_CHARS else s[:CELL_CHARS - 1] + "…"


def _rchar():
    """Bytes this thread has read through the operating system so far (Linux), or None."""
    try:
        with open(f"/proc/self/task/{threading.get_native_id()}/io", "rb") as fh:
            for line in fh:
                if line.startswith(b"rchar:"):
                    return int(line.split()[1])
    except (OSError, AttributeError, ValueError):
        return None
    return None


class Look:
    """What a peek found, built up block by block.

    `read_bytes` is what the readers say they read; on Linux it is checked against what the
    thread actually read from files (`/proc/self/task/<id>/io`), and the larger is kept."""

    def __init__(self, target: str, kind: str, end: str, n: int):
        self.t0 = time.perf_counter()
        self._io0 = _rchar()
        name = os.path.basename(str(target).rstrip("/\\")) or str(target)
        self.d = {"path": target, "name": name, "kind": kind, "format": None, "title": None,
                  "what": None, "facts": [], "blocks": [], "notes": [], "end": end, "n": n,
                  "read_bytes": 0, "openable": kind in OPENABLE, "open_kind": kind}

    # ---- what it is ------------------------------------------------------------------------
    def fmt(self, name: str, title: Optional[str] = None, what: Optional[str] = None) -> "Look":
        self.d["format"] = name
        if title:
            self.d["title"] = title
        if what:
            self.d["what"] = what
        return self

    def fact(self, label: str, value) -> "Look":
        if value is not None and value != "":
            self.d["facts"].append([label, _val(value) if not isinstance(value, str) else value])
        return self

    def note(self, text: str) -> "Look":
        self.d["notes"].append(text)
        return self

    def read(self, nbytes) -> "Look":
        try:
            self.d["read_bytes"] += int(nbytes)
        except (TypeError, ValueError):
            pass
        return self

    # ---- blocks -----------------------------------------------------------------------------
    def table(self, title: str, columns: list, rows: list, *, index: Optional[list] = None,
              start: Optional[int] = None, total: Optional[int] = None, types: Optional[list] = None,
              note: Optional[str] = None, index_name: Optional[str] = None,
              window: bool = True) -> "Look":
        """Rows of a table. `window` says they are a stretch of the dataset's own rows (numbered
        by position, or from the end when only the end is known); a summary is not numbered."""
        self.d["blocks"].append({
            "type": "table", "title": title, "note": note, "window": window,
            "columns": [str(c) for c in columns], "types": types,
            "rows": [[_val(v) for v in r] for r in rows],
            "index": None if index is None else [_val(v) for v in index], "index_name": index_name,
            "start": start, "total": total})
        return self

    def matrix(self, title: str, rows: list, cols: list, values, *, start: Optional[int] = None,
               note: Optional[str] = None, extra: Optional[dict] = None, integers: bool = True,
               row_label: str = "cell", col_label: str = "gene") -> "Look":
        """A corner of a matrix, rows by columns, zeros kept as zeros (the page draws them as
        dots). `extra` adds labelled columns after it (per-row totals)."""
        v = np.asarray(values)
        out = [[(int(x) if integers else _val(float(x))) for x in row] for row in v.tolist()] if v.size else []
        self.d["blocks"].append({
            "type": "matrix", "title": title, "note": note, "rows": [_val(r) for r in rows],
            "cols": [_val(c) for c in cols], "values": out, "start": start,
            "extra": {k: [_val(x) for x in vals] for k, vals in (extra or {}).items()},
            "row_label": row_label, "col_label": col_label})
        return self

    def text(self, title: str, lines: list, *, first: Optional[int] = None,
             note: Optional[str] = None) -> "Look":
        self.d["blocks"].append({"type": "text", "title": title, "note": note, "first": first,
                                 "lines": [l if len(l) <= 4000 else l[:3999] + "…" for l in lines]})
        return self

    def records(self, title: str, records: list, *, note: Optional[str] = None,
                start: Optional[int] = None) -> "Look":
        self.d["blocks"].append({"type": "records", "title": title, "note": note, "start": start,
                                 "records": records})
        return self

    def tree(self, title: str, items: list, *, note: Optional[str] = None) -> "Look":
        self.d["blocks"].append({"type": "tree", "title": title, "note": note, "items": items})
        return self

    def keys(self, title: str, items: list, *, note: Optional[str] = None) -> "Look":
        self.d["blocks"].append({"type": "keys", "title": title, "note": note, "items": items})
        return self

    def image(self, title: str, arr, *, note: Optional[str] = None, mode: Optional[str] = None,
              caption: Optional[str] = None, panels: Optional[list] = None,
              thumb: bool = False) -> "Look":
        """A small picture, uint8: H x W, or H x W x 3 (colour). `mode` says how the page draws
        it: "grey" (the default for H x W), "rgb" (for H x W x 3), or "density" — how many
        things fall in each pixel, drawn in the page's own ink so it reads in either theme.
        `panels`: for a sheet of pictures side by side, each one's [top, bottom, left, right].
        `thumb`: this, rather than the first picture, is what the dataset's plate shows."""
        a = np.ascontiguousarray(np.asarray(arr, np.uint8))
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[..., 0]
        if a.ndim == 3 and a.shape[2] == 4:
            a = np.ascontiguousarray(a[..., :3])
        mode = mode or ("rgb" if a.ndim == 3 else "grey")
        blk = {"type": "image", "title": title, "note": note, "mode": mode,
               "caption": caption, "shape": list(a.shape),
               "data": base64.b64encode(a.tobytes()).decode()}
        if panels:
            blk["panels"] = [[int(v) for v in p] for p in panels]
        if thumb:
            blk["thumb"] = True
        self.d["blocks"].append(blk)
        return self

    def parts(self, label: str, options: list, value) -> "Look":
        """The parts of the dataset a look can be pointed at (a bin level, a modality, a sheet,
        a channel); the page offers them as a choice, sent back as `part`."""
        opts = [str(o) for o in options]
        if len(opts) > 1:
            self.d["parts"] = {"label": label, "options": opts[:200], "value": str(value)}
        return self

    def files(self, title: str, entries: list, *, note: Optional[str] = None) -> "Look":
        self.d["blocks"].append({"type": "files", "title": title, "note": note, "entries": entries})
        return self

    def absorb(self, sub: "Look", prefix: str = "", kinds=None, facts: bool = False) -> "Look":
        """Take in what another look found (a part of this dataset looked at on its own): its
        blocks, titled with `prefix`, its notes and what it read."""
        for b in sub.d["blocks"]:
            if kinds is None or b["type"] in kinds:
                if prefix:
                    b["title"] = f"{prefix}: {b['title']}"
                self.d["blocks"].append(b)
        if facts:
            for k, v in sub.d["facts"]:
                self.d["facts"].append([f"{prefix} {k}".strip(), v])
        self.d["notes"].extend(sub.d["notes"])
        self.read(sub.d["read_bytes"])
        return self

    def done(self) -> dict:
        self.d["seconds"] = round(time.perf_counter() - self.t0, 4)
        if self._io0 is not None and not self.d.get("remote"):
            now = _rchar()
            if now is not None:
                self.d["read_bytes"] = max(int(self.d["read_bytes"]), now - self._io0)
        if not self.d["title"]:
            self.d["title"] = self.d["format"] or self.d["name"]
        return self.d


# ---------------------------------------------------------------------------------------------
# Helpers the readers share
# ---------------------------------------------------------------------------------------------

def to_u8(a, lo_pct: float = 1.0, hi_pct: float = 99.5, log: bool = False) -> np.ndarray:
    """A numeric picture as 8 bits: percentile ends (of the non-zero values when most are zero),
    log1p first when asked."""
    a = np.asarray(a, np.float64)
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    if log:
        a = np.log1p(np.maximum(a, 0))
    v = a[a > 0] if (a > 0).mean() < 0.5 and (a > 0).any() else a.reshape(-1)
    if v.size == 0:
        return np.zeros(a.shape, np.uint8)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def shrink(a: np.ndarray, side: int = 384) -> np.ndarray:
    """At most `side` pixels on the long side, by striding (a thumbnail, not a resampling)."""
    h, w = a.shape[:2]
    k = max(1, int(math.ceil(max(h, w) / side)))
    return a[::k, ::k]


def human(n) -> str:
    n = float(n or 0)
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def rows_window(total: int, end: str, n: int) -> tuple:
    """(start, stop) of the rows a head or a tail shows."""
    n = max(0, min(int(n), total))
    return (0, n) if end == "head" else (total - n, total)


# ---------------------------------------------------------------------------------------------
# The door
# ---------------------------------------------------------------------------------------------

def _bgzf(path: str) -> bool:
    try:
        from geminga.genomics import is_bgzf
        return is_bgzf(path)
    except Exception:
        return False


def _refine(path: str, kind: str) -> str:
    """The cheap guess from the name, made sharper by a look at the first bytes."""
    low = path.lower()
    from .genome import GENOMIC_SUFFIXES
    if not os.path.isdir(path) and low.endswith(GENOMIC_SUFFIXES) and _bgzf(path):
        return "genomic"                           # VCF, BED, GFF, BAM: by region, through the core
    if os.path.isdir(path):
        if low.rstrip("/").endswith(".zarr"):
            return "zarr"
        return kind
    if low.endswith(".h5mu"):
        return "h5mu"
    if low.endswith(".loom"):
        return "loom"
    if low.endswith((".h5seurat", ".h5Seurat".lower())):
        return "hdf5"
    if low.endswith((".vcf", ".vcf.gz", ".bcf")):
        return "vcf"
    if low.endswith((".bed", ".bed.gz", ".narrowpeak", ".broadpeak", ".gtf", ".gtf.gz", ".gff",
                     ".gff3", ".gff.gz", ".gff3.gz", ".tsv.gz", ".csv.gz", ".txt", ".txt.gz",
                     ".tab", ".fragments.tsv.gz")):
        return "table" if kind in ("file", "table") else kind
    if low.endswith((".png", ".jpg", ".jpeg")):
        return "picture"
    if low.endswith(".json") or low.endswith(".xenium"):
        return "json"
    if low.endswith((".rds", ".rdata", ".rda")):
        return "rds"
    if low.endswith((".npy", ".npz")):
        return "npy"
    if low.endswith((".bam", ".cram")):
        return "bam"
    if low.endswith((".sam", ".sam.gz")):
        return "table"
    if low.endswith(".zip"):
        return "zip"
    if low.endswith((".h5", ".hdf5", ".he5")) or kind == "tenx":
        return "hdf5-auto"
    if kind == "file":
        try:
            with open(path, "rb") as fh:
                head = fh.read(16)
        except OSError:
            return kind
        if head.startswith(b"\x89HDF\r\n\x1a\n"):
            return "hdf5-auto"
        if head.startswith(b"PAR1"):
            return "parquet"
        if head.startswith(b"\x89PNG") or head.startswith(b"\xff\xd8\xff"):
            return "picture"
    return kind


def _call(fn, look: Look, path: str, end: str, n: int, part):
    try:
        takes = "part" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        takes = False
    return fn(look, path, end, n, part=part) if takes else fn(look, path, end, n)


def reader_for(path: str):
    """(refined kind, the function that looks inside it)."""
    from . import cells, genome, pictures, spatial, text
    kind = _refine(path, kind_of(path))
    if kind == "table" and path.lower().endswith((".xlsx", ".xlsm")):
        return "excel", text.excel_file
    readers = {
        "h5ad": cells.anndata_file, "h5mu": cells.mudata_file, "loom": cells.loom_file,
        "hdf5-auto": cells.hdf5_auto, "tenx": cells.hdf5_auto, "hdf5": cells.hdf5_auto,
        "gef": spatial.gef_file, "gem": spatial.gem_file,
        "visium": spatial.bundle, "xenium": spatial.bundle, "mtx": text.mtx,
        "parquet": text.parquet_file, "arrow": text.arrow_file,
        "table": text.table_file, "fastx": text.fastx_file, "vcf": text.vcf_file,
        "json": text.json_file, "log": text.jsonl_file, "zip": text.zip_file,
        "image": pictures.image_file, "picture": pictures.image_file, "zarr": pictures.zarr_dir,
        "volume": pictures.volume, "rds": text.rds_file, "folder": spatial.folder,
        "npy": text.npy_file, "bam": text.bam_file, "genomic": genome.local,
        "variants": text.vcf_file, "alignments": text.bam_file, "intervals": text.table_file,
    }
    return kind, readers.get(kind, text.plain_or_binary)


#: what each reader imports: imported before a look starts counting, so that the first look at
#: a kind does not report the library's own files as data read
_WARM = {
    "h5ad": ("h5py",), "h5mu": ("h5py",), "loom": ("h5py",), "hdf5-auto": ("h5py",), "tenx": ("h5py",),
    "hdf5": ("h5py",), "gef": ("h5py", "geminga.stereoseq"),
    "visium": ("h5py", "PIL.Image", "tifffile", "zarr", "pyarrow.parquet", "geminga.spatial"),
    "xenium": ("h5py", "tifffile", "zarr", "pyarrow.parquet", "geminga.spatial"),
    "folder": ("geminga.spatial",), "parquet": ("pyarrow.parquet",), "arrow": ("pyarrow.ipc",),
    "excel": ("openpyxl",), "image": ("tifffile", "zarr", "PIL.Image"), "picture": ("PIL.Image",),
    "zarr": ("zarr", "h5py"), "volume": ("geminga.neuro", "nibabel", "pydicom"), "bam": ("geminga.acquire",),
    "genomic": ("geminga.genomics",),
}


def _warm(kind: str) -> None:
    import importlib
    for m in _WARM.get(kind, ()):
        try:
            importlib.import_module(m)
        except Exception:
            pass


def peek(session, target: str, end: str = "head", n: int = 10, part: Optional[str] = None,
         sheet: Optional[str] = None) -> dict:
    """The first (`end="head"`) or last (`"tail"`) `n` records of a dataset, shaped to it.
    `part` points the look at one part of it: a bin level, a modality, a sheet, a channel."""
    if end not in ("head", "tail"):
        raise HTTPError(400, "end is head or tail")
    n = max(1, min(int(n or 10), MAX_N))
    part = part or sheet or None
    t = str(target or "").strip()
    if not t:
        raise HTTPError(400, "nothing to look inside: give a path, a URL or an accession")
    if "://" in t or _looks_like_accession(t):
        from .remote import peek_remote
        return peek_remote(session, t, end, n, part)
    path = session.roots.resolve(t)
    from . import text
    kind, fn = reader_for(path)
    _warm(kind)
    look = Look(path, kind_of(path), end, n)
    try:
        st = os.stat(path)
        if not os.path.isdir(path):
            look.fact("Size", human(st.st_size))
    except OSError:
        pass
    try:
        _call(fn, look, path, end, n, part)
    except HTTPError:
        raise
    except MemoryError as e:
        raise HTTPError(409, f"looking inside {os.path.basename(path)} would not fit: {e}")
    except Exception as e:                           # a reader that fails still says something
        look.note(f"The {kind} reader could not read this ({type(e).__name__}: {e}); what follows "
                  f"is the raw start of the file.")
        if not look.d["blocks"] and not os.path.isdir(path):
            try:
                text.plain_or_binary(look, path, end, n)
            except Exception:
                pass
    out = look.done()
    out["open_kind"] = kind_of(path)
    out["openable"] = kind_of(path) in OPENABLE
    return out


_ACCESSION_PREFIXES = ("SRR", "ERR", "DRR", "SRX", "ERX", "DRX", "SRP", "ERP", "DRP", "SRS", "ERS",
                       "PRJNA", "PRJEB", "PRJDB", "GSE", "GSM", "E-MTAB", "E-GEOD", "CNP", "CNX",
                       "CNR", "CNS")


def _looks_like_accession(t: str) -> bool:
    if os.sep in t or "/" in t or "." in t.split(":")[-1][-6:]:
        return False
    u = t.upper()
    return any(u.startswith(p) and len(u) > len(p) and u[len(p):].replace("-", "").isalnum()
               for p in _ACCESSION_PREFIXES)
