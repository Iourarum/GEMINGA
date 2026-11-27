"""A picture of every dataset — what it looks like, small — for the gallery, the plates on Home
and the sky's detail card.

Each picture is the data itself, drawn the way Look inside draws it:

* a **map** (GEF, GEM, Visium, Xenium) — the tissue: counts per bin at a coarse level;
* **cells** (h5ad, 10x, Loom, MuData) — the embedding as a density, or, without one, a corner of
  the counts, cells by genes, darker where the count is larger;
* an **image** or a **volume** — a small level of the pyramid, the middle slice;
* **reads** (FASTQ, FASTA, BAM without an index) — the first reads, base by base in four colours;
* a **table** — every value of the first rows as a cell, darker where it is larger within its
  column, so sorted, constant and empty columns show at a glance;
* **variants, alignments and intervals** with an index — where along each contig the records lie,
  from the index alone (the bytes each 16 kb window takes): a karyogram, read in milliseconds.

Pictures are PNG, written without any imaging library, cached under the interface's home and
keyed by the file's path, size and modification time — a changed file gets a new picture. A
density is drawn in the theme's blue over transparent pixels, so the page's paper (and its graph
lines) shows through; the dark theme asks for its own. Drawing one leases memory from the
workspace like a look does, and at most two are drawn at once.
"""
from __future__ import annotations

import base64
import hashlib
import os
import struct
import threading
import time
import zlib
from typing import Optional

import numpy as np

from .settings import ui_home
from .web import HTTPError

__all__ = ["thumbnail", "png", "VERSION", "SIDE", "BLANK"]

#: bumped when pictures are drawn differently, so old ones are not served
VERSION = 8
#: the longest side of a picture, in pixels
SIDE = 320
#: what drawing one may lease from the workspace's RAM
LEASE = 96 << 20
#: pictures kept on disk before the oldest are dropped
KEEP = 4000

_DRAWING = threading.BoundedSemaphore(2)
_THEMES = {"light": {"blue": (46, 119, 196), "ink": (11, 37, 69)},
           "dark": {"blue": (91, 155, 224), "ink": (232, 236, 242)}}
#: A, C, G, T, N — three of them the interface's own red, yellow and blue
_BASES = {"A": (58, 157, 93), "C": (46, 119, 196), "G": (245, 197, 24), "T": (232, 65, 47)}
_N = (150, 160, 175)


# ---------------------------------------------------------------------------------------------
# PNG, without an imaging library
# ---------------------------------------------------------------------------------------------

def png(a: np.ndarray) -> bytes:
    """8-bit grey (H×W), grey+alpha (H×W×2), RGB (H×W×3) or RGBA (H×W×4) as a PNG file."""
    a = np.ascontiguousarray(np.asarray(a, np.uint8))
    if a.ndim == 2:
        a = a[..., None]
    h, w, ch = a.shape
    ctype = {1: 0, 2: 4, 3: 2, 4: 6}[ch]
    rows = np.zeros((h, 1 + w * ch), np.uint8)              # filter type 0 on every row
    rows[:, 1:] = a.reshape(h, w * ch)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6)) + chunk(b"IEND", b""))


#: a transparent pixel: "nothing to draw", for a page that shows an icon instead
BLANK = png(np.zeros((1, 1, 4), np.uint8))


# ---------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------

def _fit(a: np.ndarray, side: int = SIDE) -> np.ndarray:
    """At most `side` pixels on the long side (striding); small pictures enlarged by whole
    pixels, so a 20 × 30 corner is not a smudge."""
    h, w = a.shape[:2]
    if max(h, w) > side:
        k = int(np.ceil(max(h, w) / side))
        return a[::k, ::k]
    k = max(1, side // max(h, w, 1))
    if k > 1:
        a = np.repeat(np.repeat(a, k, axis=0), k, axis=1)
    return a


def _box(a: np.ndarray, w: int = 288, h: int = 216) -> np.ndarray:
    """A grid of cells (rows × columns) stretched to fill a w × h plate, each cell a block of
    whole pixels — a table of 48 rows and 6 columns becomes a wide texture, not a sliver."""
    r, c = a.shape[:2]
    ys = (np.arange(h) * r // h).clip(0, r - 1)
    xs = (np.arange(w) * c // w).clip(0, c - 1)
    return a[ys][:, xs]


def _density(v: np.ndarray, theme: str) -> np.ndarray:
    """Values 0–255 as the theme's blue over transparent: zero is no ink at all."""
    r, g, b = _THEMES[theme]["blue"]
    out = np.zeros(v.shape + (4,), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = r, g, b
    out[..., 3] = np.where(v > 0, 40 + v.astype(np.uint16) * 215 // 255, 0).astype(np.uint8)
    return out


def _scale(x: np.ndarray, log: bool = True) -> np.ndarray:
    """Numbers as 0–255 between the 1st and 99th percentile of the non-zero ones."""
    x = np.nan_to_num(np.asarray(x, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if log:
        x = np.log1p(np.maximum(x, 0))
    nz = x[x > 0]
    if not nz.size:
        return np.zeros(x.shape, np.uint8)
    lo, hi = np.percentile(nz, [1, 99])
    if hi <= lo:
        lo, hi = 0.0, float(nz.max()) or 1.0
    return np.where(x > 0, np.clip((x - lo) / (hi - lo) * 230 + 25, 1, 255), 0).astype(np.uint8)


def _first_panel(a: np.ndarray, panels: Optional[list] = None) -> np.ndarray:
    """The first picture of a row of them (a scan's three planes side by side, separated by
    black): a plate shows one, large, rather than three in a strip. Where the look says where
    each picture lies (`panels`), that is used; otherwise the panels are found by their content,
    which a sparse mask does not have."""
    if panels:
        y0, y1, x0, x1 = (int(v) for v in panels[0])
        if 0 <= y0 < y1 <= a.shape[0] and 0 <= x0 < x1 <= a.shape[1]:
            return a[y0:y1, x0:x1]
    if a.ndim != 2 or a.shape[1] < 3 * a.shape[0] // 2:
        return a
    cols = (a > 8).any(axis=0)
    runs, start = [], None
    for j, c in enumerate(cols.tolist() + [False]):
        if c and start is None:
            start = j
        elif not c and start is not None:
            runs.append((start, j))
            start = None
    runs = [r for r in runs if r[1] - r[0] >= a.shape[1] // 10]
    if len(runs) < 2:
        return a
    x0, x1 = runs[0]
    rows = np.flatnonzero((a[:, x0:x1] > 8).any(axis=1))
    y0, y1 = (int(rows[0]), int(rows[-1]) + 1) if rows.size else (0, a.shape[0])
    m = 4
    return a[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]


def _from_image(b: dict, theme: str) -> np.ndarray:
    shape = tuple(b["shape"])
    a = np.frombuffer(base64.b64decode(b["data"]), np.uint8).reshape(shape)
    a = _first_panel(a, b.get("panels"))
    if b.get("mode") == "density" or (a.ndim == 2 and (a == 0).mean() > 0.7):
        if a.ndim == 2 and 0 < (a > 0).mean() < 0.03:  # a mask with a few lesions: closer to them
            ys, xs = np.nonzero(a)
            cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
            half = max(24, int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.75))
            a = a[max(0, int(cy) - half):int(cy) + half, max(0, int(cx) - half):int(cx) + half]
            a = _swell(a, max(0, round(max(a.shape) / 96)))  # a lesion of a few voxels stays seen
        return _fit(_density(a, theme))                 # counts, cells — and masks: ink on paper
    return _fit(a)


def _swell(a: np.ndarray, r: int) -> np.ndarray:
    """Each non-zero pixel spread over its neighbours within `r` (a square maximum filter), so
    small things survive being shrunk onto a plate."""
    if r <= 0:
        return a
    h, w = a.shape[:2]
    p = np.pad(a, r)
    out = a.copy()
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            np.maximum(out, p[dy:dy + h, dx:dx + w], out=out)
    return out


def _from_matrix(b: dict, theme: str) -> Optional[np.ndarray]:
    vals = np.asarray(b.get("values") or [], np.float64)
    if vals.ndim != 2 or not vals.size or not (vals > 0).any():
        return None
    return _box(_density(_scale(vals), theme))


def _from_records(b: dict, theme: str) -> Optional[np.ndarray]:
    seqs = [str(r.get("seq") or "").rstrip("…") for r in b.get("records") or []]
    return _pile(seqs)


def _pile(seqs: list) -> Optional[np.ndarray]:
    """Reads base by base: 48 of them, 64 bases each, a plate's 4:3."""
    seqs = [s for s in seqs if s][:48]
    if not seqs:
        return None
    width = min(max(len(s) for s in seqs), 64)
    out = np.zeros((len(seqs), width, 4), np.uint8)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s[:width].upper()):
            r, g, bl = _BASES.get(c, _N)
            out[i, j] = (r, g, bl, 255)
    return _fit(out, 288)


def _from_table(b: dict, theme: str) -> Optional[np.ndarray]:
    """Every value of the rows shown, as a cell darker where it is larger within its column;
    words take one of five steps by their order of appearance; empty cells stay paper."""
    rows = b.get("rows") or []
    if len(rows) < 2:
        return None
    ncol = min(max(len(r) for r in rows), 24)
    cells = np.zeros((len(rows), ncol), np.uint8)
    for j in range(ncol):
        col = [r[j] if j < len(r) else None for r in rows]
        nums = [v for v in col if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if nums and len(nums) >= 0.6 * sum(v is not None for v in col):
            x = np.array([float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
                          for v in col])
            lo, hi = np.nanmin(x), np.nanmax(x)
            span = (hi - lo) or 1.0
            cells[:, j] = np.where(np.isnan(x), 0, 40 + (x - lo) / span * 215).astype(np.uint8)
        else:
            seen: dict = {}
            for i, v in enumerate(col):
                if v is None or v == "":
                    continue
                k = seen.setdefault(v, len(seen))
                cells[i, j] = 60 + (k % 5) * 45
    return _box(_density(cells, theme))


def _block_ratio(f) -> float:
    """Uncompressed bytes per compressed byte, from the file's first BGZF blocks (their sizes are
    in their headers): what turns a virtual offset into a position in the decompressed stream."""
    from geminga.genomics import _parse_block
    fh = f._fh
    fh.seek(0)
    buf = fh.read(1 << 18)
    fh.seek(0)
    p, sizes = 0, []
    while len(sizes) < 64:
        hb = _parse_block(buf, p)
        if hb is None or p + hb[1] > len(buf):
            break
        isize = int.from_bytes(buf[p + hb[1] - 4:p + hb[1]], "little")
        if isize:
            sizes.append((hb[1], isize))
        p += hb[1]
    if not sizes:
        return 3.0
    return sum(u for _, u in sizes) / sum(c for c, _ in sizes)


def _genome(path: str, theme: str) -> Optional[np.ndarray]:
    """Where along each contig the records lie, from the index alone: the decompressed bytes
    each 16 kb window's records take (virtual offsets turned into stream positions), contigs as
    rows, longest first."""
    from geminga.genomics import open_genomic
    try:
        f = open_genomic(path, journal=False)
    except Exception:
        return None
    try:
        if not f.has_index:
            return None
        idx = f.index
        ratio = _block_ratio(f)
        rows = []
        for r in idx.refs:
            lin = r.linear
            if lin is None or len(lin) < 2:
                continue
            v = np.asarray(lin, np.uint64)
            u = (v >> np.uint64(16)).astype(np.float64) * ratio + (v & np.uint64(0xFFFF)).astype(np.float64)
            d = np.maximum(np.diff(u), 0)
            if d.sum() > 0:
                rows.append(d)
        if not rows:
            return None
        rows.sort(key=len, reverse=True)
        rows = rows[:28]
        W = SIDE
        longest = len(rows[0])
        gap = 4 if len(rows) > 6 else 8
        band = int(np.clip(220 // len(rows) - gap, 5, 30))      # few contigs: broad bands
        H = len(rows) * (band + gap)
        img = np.zeros((H, W), np.float64)
        for i, d in enumerate(rows):
            x = (np.arange(len(d)) * W // max(longest, 1)).astype(np.int64)
            prof = np.bincount(np.minimum(x, W - 1), weights=d, minlength=W)
            used = int(np.ceil(len(d) * W / max(longest, 1)))
            prof[:used] = np.maximum(prof[:used], 1e-9)            # the contig's own length shows
            img[i * (band + gap):i * (band + gap) + band] = prof[None, :]
        return _density(_scale(img, log=True), theme)
    finally:
        f.close()


_GENOME_SUFFIXES = (".vcf.gz", ".vcf.bgz", ".bam", ".bed.gz", ".gff.gz", ".gff3.gz", ".gtf.gz",
                    ".bedgraph.gz", ".narrowpeak.gz", ".broadpeak.gz", "fragments.tsv.gz", ".sam.gz")


def _reads_of_bam(path: str) -> Optional[np.ndarray]:
    from geminga.genomics import BamFile
    try:
        with BamFile(path, journal=False) as b:
            return _pile([r.seq for r in b.head(48)])
    except Exception:
        return None


def _draw(session, path: str, theme: str) -> tuple:
    """(picture, what it shows) or (None, why not)."""
    low = path.lower()
    if low.endswith(".bam"):                       # alignments look like their reads
        a = _reads_of_bam(path)
        if a is not None:
            return a, "the first reads, base by base"
    if low.endswith(_GENOME_SUFFIXES):
        a = _genome(path, theme)
        if a is not None:
            return a, "where the records lie along each contig"
    from .peek import peek
    d = peek(session, path, "head", 48)
    blocks = d.get("blocks") or []
    # a block the look marks as the dataset's picture (a mask's labels projected) comes first
    blocks = sorted(blocks, key=lambda b: not b.get("thumb"))
    for kind, fn in (("image", _from_image), ("matrix", _from_matrix), ("records", _from_records),
                     ("table", _from_table)):
        for b in blocks:
            if b.get("type") == kind:
                try:
                    a = fn(b, theme)
                except Exception:
                    a = None
                if a is not None:
                    return a, b.get("title") or kind
    return None, "nothing in it to draw"


# ---------------------------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------------------------

def _folder() -> str:
    d = os.path.join(ui_home(), "thumbs")
    os.makedirs(d, exist_ok=True)
    return d


def _key(path: str, st, theme: str) -> str:
    raw = f"{VERSION}|{path}|{st.st_size}|{st.st_mtime_ns}|{theme}".encode()
    return hashlib.sha1(raw).hexdigest()[:24]


def _tidy(folder: str) -> None:
    try:
        names = os.listdir(folder)
        if len(names) <= KEEP:
            return
        files = sorted((os.path.getmtime(os.path.join(folder, n)), n) for n in names)
        for _, n in files[:len(files) - KEEP]:
            os.remove(os.path.join(folder, n))
    except OSError:
        pass


def _room(budget) -> int:
    """What a picture may lease: a picture is drawn in the background, so it yields — it takes
    room only while 40 % of the ceiling stays free for what you are doing (opening a dataset,
    looking inside one), half its usual lease when that is all there is, else nothing yet."""
    if budget is None:
        return LEASE
    try:
        cap = int(budget.stats()["ram"]["capacity"])
        spare = int(budget.available("ram")) - int(cap * 0.4)
    except Exception:
        return LEASE
    if spare >= LEASE:
        return LEASE
    if spare >= LEASE // 2:
        return LEASE // 2
    return 0


def thumbnail(session, target: str, theme: str = "light") -> tuple:
    """(PNG bytes, key) for a dataset under the roots; HTTPError 404 when it has nothing to draw.
    Drawn once per version of the file, then read from the cache."""
    if theme not in _THEMES:
        raise HTTPError(400, "theme is light or dark")
    if "://" in str(target):
        raise HTTPError(404, "no pictures of files on servers: Look inside reads them where they sit")
    path = session.roots.resolve(target)
    st = os.stat(path)
    key = _key(path, st, theme)
    folder = _folder()
    hit = os.path.join(folder, key + ".png")
    none = os.path.join(folder, key + ".none")
    if os.path.exists(hit):
        with open(hit, "rb") as fh:
            return fh.read(), key
    if os.path.exists(none):
        raise HTTPError(404, "nothing in it to draw")
    from geminga.view import _Hold
    budget = getattr(getattr(session, "ws", None), "budget", None)
    t0 = time.perf_counter()
    with _DRAWING:
        if os.path.exists(hit):                          # drawn by another request meanwhile
            with open(hit, "rb") as fh:
                return fh.read(), key
        try:
            room = _room(budget)
            if not room:
                raise HTTPError(409, "the workspace is busy: pictures wait for room")
            with _Hold(budget, "ram", room):
                a, why = _draw(session, path, theme)
        except HTTPError as e:
            if e.status in (409, 503):                   # no room right now: try again later
                raise
            a, why = None, e.message
        except MemoryError:
            raise HTTPError(409, "no room in the workspace to draw it now")
        except Exception as e:
            a, why = None, f"{type(e).__name__}: {e}"
    if a is None:
        with open(none, "w", encoding="utf-8") as fh:
            fh.write(why)
        raise HTTPError(404, why)
    data = png(a)
    tmp = hit + f".{os.getpid()}.{threading.get_ident()}.part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, hit)
    _tidy(folder)
    session.thumb_seconds = getattr(session, "thumb_seconds", 0.0) + (time.perf_counter() - t0)
    return data, key
