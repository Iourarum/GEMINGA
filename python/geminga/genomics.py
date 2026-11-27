"""Genomic files by region — BGZF, tabix, CSI and BAI — without htslib.

VCF, BED, GFF and fragment files are kept block-gzipped (BGZF) with a tabix index beside them,
BAM files with a BAI or a CSI. The index says which compressed blocks can hold the records of a
region, so a region costs a few blocks wherever the file sits: on this disk, or on a server that
answers Range requests. This module reads those indexes and files in plain Python — no htslib,
pysam or samtools — which matters on Windows, where pysam does not install, and on any machine
where nobody has an afternoon to build htslib.

    f = g.open_genomic("calls.vcf.gz")              # or an https:// or ftp:// URL
    f.contigs                                       # from the index
    f.counts()                                      # records per contig, from the index alone
    f.cost("chr7:55,019,017-55,211,628")            # chunks and bytes, before reading any
    for line in f.fetch("chr7:55,019,017-55,211,628"): ...
    f.tail(5)                                       # the last records: the last blocks only

    b = g.open_genomic("sample.bam")
    for r in b.fetch("chr7", 55_019_016, 55_211_628):    # 0-based, half-open, as in pysam
        r.qname, r.pos, r.cigarstring, r.tags
    b.tail(5)                                       # without an index: records re-synchronised
    b.idxstats()                                    # mapped and unmapped per reference

    g.bgzip("peaks.bed")                            # -> peaks.bed.gz, BGZF
    g.index_tabix("peaks.bed.gz")                   # -> peaks.bed.gz.tbi, preset from the name
    g.index_bam("sample.bam")                       # -> sample.bam.bai

**What a region reads** follows htslib's own iterator, step for step: the bins that can hold the
region, chunks ending before the linear index's lower bound or starting after the first bin to
the right dropped, contained and adjacent chunks merged. Records are then kept by htslib's
overlap rules: a VCF record spans its REF allele (or INFO END), a BAM record its CIGAR's
reference length (one base when unmapped), a BED line is 0-based and half-open, GFF 1-based and
closed. The tests compare every region with pysam's answer for the same file and index.

**Indexes written here** are read by htslib, and hold what htslib's would: the same bins,
chunks, linear index and per-contig counts (compared field by field in the tests; the byte
order of bins differs, because htslib writes them in hash-table order).

**Coordinates.** Region strings are read as genome browsers and samtools print them — 1-based,
inclusive: ``"chr1:1,001-2,000"`` is bases 1000 to 1999 counted from 0. Numbers passed as
arguments are 0-based and half-open, as in pysam and BED.

**Not here:** CRAM (it needs the reference genome) and BCF records (binary VCF; its index is a
CSI, which is read, but its records are not decoded). Both are refused with the reason.
"""
from __future__ import annotations

import gzip
import io
import os
import re
import struct
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import numpy as np

__all__ = [
    "BgzfReader", "BgzfWriter", "BgzfError", "GenomicIndex", "TabixConf", "PRESETS",
    "TabixFile", "BamFile", "BamRecord", "GenomicRegion", "open_genomic", "read_index",
    "parse_region", "bgzip", "is_bgzf", "index_tabix", "index_bam", "reg2bin", "reg2bins",
]

#: the first four bytes of every BGZF block
BGZF_MAGIC = b"\x1f\x8b\x08\x04"
#: the empty block that ends a BGZF file
EOF_BLOCK = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")
#: uncompressed bytes per block, as bgzip and samtools write them
BLOCK_DATA = 0xFF00
#: the end of a whole-contig region
WHOLE = 1 << 62
#: compressed distance under which htslib folds a bin into its parent
_MIN_MARKER_DIST = 0x10000
_U64 = (1 << 64) - 1


class BgzfError(IOError):
    """A file that is not BGZF, or a block that does not decode."""


# ---------------------------------------------------------------------------
# Bins: the UCSC binning scheme, generalised by CSI
# ---------------------------------------------------------------------------

def _bin_first(level: int) -> int:
    """The first bin of a level (0 is the root)."""
    return ((1 << (3 * level)) - 1) // 7


def _n_bins(depth: int) -> int:
    return ((1 << (3 * depth + 3)) - 1) // 7


def _bin_parent(b: int) -> int:
    return (b - 1) >> 3


def _bin_bot(b: int, depth: int) -> int:
    """The first bottom-level window of a bin (htslib's hts_bin_bot)."""
    level, x = 0, b
    while x:
        x = _bin_parent(x)
        level += 1
    return (b - _bin_first(level)) << ((depth - level) * 3)


def reg2bin(beg: int, end: int, min_shift: int = 14, depth: int = 5) -> int:
    """The smallest bin that holds [beg, end): where an index files a record."""
    end -= 1
    s, t = min_shift, _bin_first(depth)
    for level in range(depth, 0, -1):
        if beg >> s == end >> s:
            return t + (beg >> s)
        s += 3
        t -= 1 << (3 * (level - 1))
    return 0


def reg2bins(beg: int, end: int, min_shift: int = 14, depth: int = 5) -> list:
    """Every bin that can hold a record overlapping [beg, end)."""
    if beg >= end:
        return []
    s = min_shift + depth * 3
    end = min(end, 1 << s) - 1
    out, t = [], 0
    for level in range(depth + 1):
        out.extend(range(t + (beg >> s), t + (end >> s) + 1))
        s -= 3
        t += 1 << (3 * level)
    return out


# ---------------------------------------------------------------------------
# BGZF: reading by virtual offset, and writing
# ---------------------------------------------------------------------------

def _parse_block(buf, p: int):
    """(header length, block size) of the BGZF block at `buf[p:]`, or None."""
    if len(buf) - p < 18 or buf[p:p + 4] != BGZF_MAGIC:
        return None
    xlen = buf[p + 10] | (buf[p + 11] << 8)
    q, end = p + 12, p + 12 + xlen
    if end > len(buf):
        return None
    while q + 4 <= end:
        slen = buf[q + 2] | (buf[q + 3] << 8)
        if buf[q] == 66 and buf[q + 1] == 67 and slen == 2 and q + 6 <= end:
            return 12 + xlen, (buf[q + 4] | (buf[q + 5] << 8)) + 1
        q += 4 + slen
    return None


def _inflate(body: bytes, where) -> bytes:
    """The data of one block from its body (deflate stream, CRC32, ISIZE), checked."""
    crc, isize = struct.unpack_from("<II", body, len(body) - 8)
    try:
        data = zlib.decompress(body[:-8], -15) if isize else b""
    except zlib.error as e:
        raise BgzfError(f"{where}: the block does not inflate ({e})") from None
    if len(data) != isize or zlib.crc32(data) != crc:
        raise BgzfError(f"{where}: the block's length or CRC does not match its data")
    return data


class BgzfReader:
    """Random access into a BGZF file by virtual offset: (block's file offset << 16) | offset
    in its data. Over any seekable binary file — a local file or a `RemoteFile`.

    `tell()` spells offsets as htslib does: once a block is used up, the position is the start
    of the next one, so the virtual offsets this reader hands out are the ones an index holds.
    Decoded blocks are kept in a small cache (`cache_blocks` of at most 64 KiB each)."""

    def __init__(self, fh, *, cache_blocks: int = 64, name: str = ""):
        self._fh = fh
        self.name = name or getattr(fh, "name", "") or getattr(fh, "url", "") or "BGZF"
        self._cache: OrderedDict = OrderedDict()
        self._cap = max(2, int(cache_blocks))
        self.blocks = 0                  # blocks inflated (cache misses)
        self.compressed = 0              # compressed bytes read for them
        # nothing is read until asked: the first read loads the first block
        self._coff, self._data, self._next, self._within = -1, b"", 0, 0

    def _load(self, coff: int):
        hit = self._cache.get(coff)
        if hit is not None:
            self._cache.move_to_end(coff)
            return hit
        fh = self._fh
        fh.seek(coff)
        head = fh.read(18)
        if not head:
            return b"", coff                                      # the end of the file
        hb = _parse_block(head, 0)
        if hb is None and len(head) == 18 and head[:4] == BGZF_MAGIC:
            xlen = head[10] | (head[11] << 8)                     # extra subfields before BC
            head += fh.read(xlen - 6) if xlen > 6 else b""
            hb = _parse_block(head, 0)
        if hb is None:
            raise BgzfError(f"{self.name}: no BGZF block at offset {coff:,}"
                            + (" — the file is gzip, not BGZF: recompress it with bgzip"
                               if head[:3] == b"\x1f\x8b\x08" else ""))
        hlen, bsize = hb
        body = head[hlen:] + fh.read(bsize - len(head))
        if len(body) != bsize - hlen:
            raise BgzfError(f"{self.name}: the block at {coff:,} is cut short")
        data = _inflate(body, f"{self.name} at {coff:,}")
        self.blocks += 1
        self.compressed += bsize
        ent = (data, coff + bsize)
        self._cache[coff] = ent
        while len(self._cache) > self._cap:
            self._cache.popitem(last=False)
        return ent

    def seek(self, voff: int) -> None:
        coff, uoff = voff >> 16, voff & 0xFFFF
        data, nxt = self._load(coff)
        if uoff > len(data):
            raise BgzfError(f"{self.name}: virtual offset {coff}:{uoff} is past its block's "
                            f"{len(data)} bytes")
        self._coff, self._data, self._next, self._within = coff, data, nxt, uoff

    def tell(self) -> int:
        if self._data and self._within >= len(self._data):
            return self._next << 16
        if self._coff < 0:
            return 0
        return (self._coff << 16) | self._within

    def _step(self) -> bool:
        """On to the next block with data; False at the end of the file. Empty blocks inside a
        file (the end markers of concatenated files) are passed over, but at the end the
        position stays where the end marker starts — where htslib's tell() stays too."""
        nxt = self._next
        while True:
            data, after = self._load(nxt)
            if data:
                self._coff, self._data, self._next, self._within = nxt, data, after, 0
                return True
            if after == nxt:                       # nothing at this offset: the end of the file
                return False
            nxt = after

    def readline(self) -> Optional[bytes]:
        """The next line without its newline (or a CR before it); None at the end."""
        parts = []
        while True:
            if self._within >= len(self._data) and not self._step():
                if not parts:
                    return None
                line = b"".join(parts)
                return line[:-1] if line.endswith(b"\r") else line
            d, w = self._data, self._within
            i = d.find(b"\n", w)
            if i >= 0:
                self._within = i + 1
                line = d[w:i] if not parts else b"".join(parts) + d[w:i]
                return line[:-1] if line.endswith(b"\r") else line
            parts.append(d[w:])
            self._within = len(d)

    def read(self, n: int) -> bytes:
        """Up to `n` bytes; fewer only at the end of the file."""
        if self._within + n <= len(self._data):                    # the common case: one block
            w = self._within
            self._within = w + n
            return self._data[w:w + n]
        parts, need = [], n
        while need > 0:
            if self._within >= len(self._data) and not self._step():
                break
            d, w = self._data, self._within
            take = min(need, len(d) - w)
            parts.append(d[w:w + take])
            self._within = w + take
            need -= take
        return b"".join(parts)

    def stats(self) -> dict:
        return {"blocks_inflated": self.blocks, "compressed_bytes": self.compressed}


def is_bgzf(source) -> bool:
    """Is this file (a path, or a seekable binary file) BGZF — block-gzipped?"""
    if isinstance(source, (str, os.PathLike)):
        try:
            with open(source, "rb") as fh:
                head = fh.read(64)
        except OSError:
            return False
    else:
        pos = source.tell()
        source.seek(0)
        head = source.read(64)
        source.seek(pos)
    return _parse_block(head, 0) is not None


def _deflate_block(data: bytes, level: int) -> bytes:
    c = zlib.compressobj(level, zlib.DEFLATED, -15)
    cdata = c.compress(data) + c.flush()
    bsize = 18 + len(cdata) + 8
    return (BGZF_MAGIC + b"\x00\x00\x00\x00\x00\xff\x06\x00BC\x02\x00"
            + struct.pack("<H", bsize - 1) + cdata + struct.pack("<II", zlib.crc32(data), len(data)))


class BgzfWriter:
    """Writes BGZF: blocks of `BLOCK_DATA` bytes, each a gzip member with its size in the
    header, and the empty end-of-file block on `close()`. `tell()` is the virtual offset of the
    next byte written."""

    def __init__(self, fh, level: int = 6):
        self._fh = fh
        self.level = level
        self._buf = bytearray()
        self._coff = 0

    def write(self, data: bytes) -> int:
        self._buf += data
        while len(self._buf) >= BLOCK_DATA:
            self._flush_block(bytes(self._buf[:BLOCK_DATA]))
            del self._buf[:BLOCK_DATA]
        return len(data)

    def _flush_block(self, chunk: bytes) -> None:
        blk = _deflate_block(chunk, self.level)
        self._fh.write(blk)
        self._coff += len(blk)

    def tell(self) -> int:
        return (self._coff << 16) | len(self._buf)

    def flush(self) -> None:
        if self._buf:
            self._flush_block(bytes(self._buf))
            self._buf.clear()

    def close(self) -> None:
        self.flush()
        self._fh.write(EOF_BLOCK)
        self._coff += len(EOF_BLOCK)


def _bgzf_bytes(data: bytes, level: int = 6) -> bytes:
    out = io.BytesIO()
    w = BgzfWriter(out, level)
    w.write(data)
    w.close()
    return out.getvalue()


def bgzip(src: str, dst: Optional[str] = None, *, level: int = 6, force: bool = False) -> str:
    """Compress a text file to BGZF, the form tabix indexes: `peaks.bed` -> `peaks.bed.gz`.

    A plain-gzipped file is recompressed (gzip cannot be read from the middle, BGZF can); give
    `dst`, or it is written beside it as `<name>.bgz`. An existing `dst` is kept unless `force`.
    Written to a temporary name first, so an interrupted run leaves no half file behind."""
    src = os.fspath(src)
    with open(src, "rb") as fh:
        head = fh.read(64)
    if _parse_block(head, 0) is not None:
        raise ValueError(f"{src} is BGZF already")
    gz = head[:2] == b"\x1f\x8b"
    if dst is None:
        dst = (src[:-3] if src.endswith(".gz") else src) + ".bgz" if gz else src + ".gz"
    if os.path.exists(dst) and not force:
        raise FileExistsError(f"{dst} exists; pass force=True to replace it")
    tmp = dst + ".part"
    with (gzip.open(src, "rb") if gz else open(src, "rb")) as fin, open(tmp, "wb") as fout:
        w = BgzfWriter(fout, level)
        while True:
            chunk = fin.read(BLOCK_DATA * 64)
            if not chunk:
                break
            w.write(chunk)
        w.close()
    os.replace(tmp, dst)
    return dst


# ---------------------------------------------------------------------------
# Indexes: TBI, CSI, BAI
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TabixConf:
    """How tabix reads a line: which columns hold the contig, start and end (1-based column
    numbers; end 0 when there is none), what a comment starts with, and how many header lines
    to skip. `preset` is htslib's: 0 generic, 1 SAM, 2 VCF, | 0x10000 for 0-based starts."""
    preset: int
    sc: int
    bc: int
    ec: int
    meta: int = ord("#")
    skip: int = 0

    @property
    def zero_based(self) -> bool:
        return bool(self.preset & 0x10000)

    @property
    def kind(self) -> str:
        return {0: "generic", 1: "sam", 2: "vcf"}.get(self.preset & 0xFFFF, "generic")


PRESETS = {
    "vcf": TabixConf(2, 1, 2, 0, ord("#"), 0),
    "bed": TabixConf(0x10000, 1, 2, 3, ord("#"), 0),
    "gff": TabixConf(0, 1, 4, 5, ord("#"), 0),
    "sam": TabixConf(1, 3, 4, 0, ord("@"), 0),
}
PRESETS["gtf"] = PRESETS["gff"]
PRESETS["gff3"] = PRESETS["gff"]


def preset_for(name: str) -> Optional[str]:
    """The tabix preset a file name implies: vcf, bed, gff or sam (None when it says nothing)."""
    low = os.path.basename(str(name)).lower()
    for z in (".gz", ".bgz", ".bgzf"):
        if low.endswith(z):
            low = low[:-len(z)]
            break
    if low.endswith(".vcf"):
        return "vcf"
    if low.endswith((".gff", ".gff3", ".gtf")):
        return "gff"
    if low.endswith(".sam"):
        return "sam"
    if low.endswith((".bed", ".bedgraph", ".bdg", ".narrowpeak", ".broadpeak", ".bedpe")) \
            or "fragments" in low or low.endswith((".pairs", ".tsv")) and "fragment" in low:
        return "bed"
    return None


class _Ref:
    """One reference sequence's part of an index."""
    __slots__ = ("bins", "loff", "linear", "meta")

    def __init__(self):
        self.bins: dict = {}             # bin -> (n, 2) uint64 chunk array [beg, end)
        self.loff: dict = {}             # bin -> lowest virtual offset of its records
        self.linear = None               # TBI/BAI: lowest offset per 16 kb window
        self.meta = None                 # (first offset, last offset, mapped, unmapped)


class GenomicIndex:
    """A TBI, CSI or BAI index, parsed: per reference, its bins and their chunks, the linear
    index (TBI, BAI) or the per-bin lower bounds (CSI), and the pseudo-bin's counts."""

    def __init__(self, kind: str, min_shift: int, depth: int, refs: list, *,
                 names: Optional[list] = None, conf: Optional[TabixConf] = None,
                 n_no_coor: Optional[int] = None, aux: bytes = b""):
        self.kind = kind
        self.min_shift, self.depth = min_shift, depth
        self.refs = refs
        self.names = names
        self.conf = conf
        self.n_no_coor = n_no_coor
        self.aux = aux
        self.n_bins = _n_bins(depth)
        self.meta_bin = self.n_bins + 1
        self.nbytes = 0
        self._tid = {n: i for i, n in enumerate(names)} if names else {}

    def __repr__(self) -> str:
        return (f"GenomicIndex({self.kind}, {len(self.refs)} references, min_shift "
                f"{self.min_shift}, depth {self.depth})")

    def tid(self, name: str) -> int:
        return self._tid.get(name, -1)

    def counts(self, tid: int) -> tuple:
        """(records, unmapped records) the index holds for a reference — from its pseudo-bin."""
        m = self.refs[tid].meta if 0 <= tid < len(self.refs) else None
        return (int(m[2]), int(m[3])) if m else (0, 0)

    def span(self, tid: int):
        """(first, last) virtual offsets of a reference's records, or None."""
        m = self.refs[tid].meta if 0 <= tid < len(self.refs) else None
        return (int(m[0]), int(m[1])) if m else None

    def chunks(self, tid: int, beg: int, end: int) -> list:
        """The [start, end) virtual-offset ranges to read for records overlapping [beg, end) on
        reference `tid`: htslib's hts_itr_query, step for step."""
        if tid < 0 or tid >= len(self.refs):
            return []
        ref = self.refs[tid]
        if not ref.bins:
            return []
        beg = max(beg, 0)
        if end <= beg:
            return []
        ms, nl = self.min_shift, self.depth
        rel = beg >> ms
        b = _bin_first(nl) + rel                  # the bottom bin at beg, else one to its left
        while b not in ref.bins:
            first = (_bin_parent(b) << 3) + 1
            b = b - 1 if b > first else _bin_parent(b)
            if b == 0:
                break
        min_off = ref.loff.get(b, 0) if b in ref.bins else 0
        if ref.linear is not None and rel < len(ref.linear):
            min_off = max(min_off, int(ref.linear[rel]))
        b = _bin_first(nl) + ((min(end, 1 << (ms + 3 * nl)) - 1) >> ms) + 1
        if b >= self.n_bins:                      # the first bin to the right of the region
            b = 0
        while True:
            while b % 8 == 1:
                b = _bin_parent(b)
            if b == 0:
                max_off = _U64
                break
            ch = ref.bins.get(b)
            if ch is not None and len(ch):
                max_off = int(ch[0, 0])
                break
            b += 1
        offs = []
        for b in reg2bins(beg, end, ms, nl):
            ch = ref.bins.get(b)
            if ch is None:
                continue
            for u, v in ch.tolist():
                if v > min_off and u < max_off:
                    offs.append((max(u, min_off), min(v, max_off)))
        if not offs:
            return []
        offs.sort()
        kept = [offs[0]]                          # drop chunks inside the one before
        for c in offs[1:]:
            if kept[-1][1] < c[1]:
                kept.append(c)
        for i in range(1, len(kept)):             # overlaps left by indexing's merges
            if kept[i - 1][1] >= kept[i][0]:
                kept[i - 1] = (kept[i - 1][0], kept[i][0])
        out = [kept[0]]
        for u, v in kept[1:]:                     # chunks meeting in one block become one
            if out[-1][1] >> 16 == u >> 16:
                out[-1] = (out[-1][0], v)
            else:
                out.append((u, v))
        return out

    def summary(self) -> dict:
        """What is filed where: comparable between two indexes of the same file."""
        out = []
        for r in self.refs:
            out.append({"bins": {b: [tuple(map(int, c)) for c in ch.tolist()] for b, ch in sorted(r.bins.items())},
                        "linear": None if r.linear is None else [int(x) for x in r.linear],
                        "loff": dict(sorted(r.loff.items())) if self.kind == "csi" else None,
                        "meta": None if r.meta is None else tuple(int(x) for x in r.meta)})
        return {"kind": self.kind, "min_shift": self.min_shift, "depth": self.depth,
                "names": self.names, "conf": self.conf, "refs": out}


def _read_bytes(source) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    s = os.fspath(source) if isinstance(source, os.PathLike) else str(source)
    if "://" in s:
        from .remote import RemoteFile
        rf = RemoteFile(s, block="1MB", cache="64MB", readahead=8)
        try:
            return rf.read(rf.size)
        finally:
            rf.close()
    with open(s, "rb") as fh:
        return fh.read()


def read_index(source, *, names: Optional[Sequence[str]] = None) -> GenomicIndex:
    """Parse a .tbi, .csi or .bai (a path, a URL, or its bytes). A BAI has no reference names:
    pass `names` (a BAM header's) to look references up by name."""
    raw = _read_bytes(source)
    size = len(raw)
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)                # TBI and CSI are BGZF themselves
    magic = raw[:4]
    if magic == b"BAI\x01":
        idx = _parse_linear(raw, "bai", names)
    elif magic == b"TBI\x01":
        idx = _parse_linear(raw, "tbi", None)
    elif magic == b"CSI\x01":
        idx = _parse_csi(raw, names)
    else:
        raise ValueError(f"not a TBI, CSI or BAI index (it starts {magic!r})")
    idx.nbytes = size                             # what reading it took
    return idx


def _tabix_aux(raw: bytes, p: int):
    """(TabixConf, names, bytes used) from tabix's header block."""
    preset, sc, bc, ec, meta, skip, l_nm = struct.unpack_from("<7i", raw, p)
    nm = raw[p + 28:p + 28 + l_nm]
    names = [s.decode("utf-8", "surrogateescape") for s in nm.split(b"\x00")[:-1]] if l_nm else []
    return TabixConf(preset, sc, bc, ec, meta, skip), names, 28 + l_nm


def _chunks_at(raw: bytes, p: int, n: int):
    arr = np.frombuffer(raw, dtype="<u8", count=2 * n, offset=p).reshape(n, 2).astype(np.uint64)
    return arr, p + 16 * n


def _parse_linear(raw: bytes, kind: str, names) -> GenomicIndex:
    (n_ref,) = struct.unpack_from("<i", raw, 4)
    p, conf = 8, None
    if kind == "tbi":
        conf, names, used = _tabix_aux(raw, p)
        p += used
    meta_bin = _n_bins(5) + 1
    refs = []
    for _ in range(n_ref):
        r = _Ref()
        (n_bin,) = struct.unpack_from("<i", raw, p)
        p += 4
        for _ in range(n_bin):
            b, n_chunk = struct.unpack_from("<Ii", raw, p)
            p += 8
            ch, p = _chunks_at(raw, p, n_chunk)
            if b == meta_bin:
                if n_chunk == 2:
                    r.meta = (int(ch[0, 0]), int(ch[0, 1]), int(ch[1, 0]), int(ch[1, 1]))
            else:
                r.bins[b] = ch
        (n_intv,) = struct.unpack_from("<i", raw, p)
        p += 4
        lin = np.frombuffer(raw, dtype="<u8", count=n_intv, offset=p).astype(np.uint64)
        p += 8 * n_intv
        if n_intv:
            # zeros (older writers) take the value before them, as htslib fills them on load
            pos = np.where(lin != 0, np.arange(n_intv), 0)
            lin = lin[np.maximum.accumulate(pos)]
        r.linear = lin
        for b in r.bins:                          # each bin's lower bound, from the linear index
            bot = _bin_bot(b, 5)
            r.loff[b] = int(lin[bot]) if bot < n_intv else 0
        refs.append(r)
    n_no_coor = struct.unpack_from("<Q", raw, p)[0] if p + 8 <= len(raw) else None
    return GenomicIndex(kind, 14, 5, refs, names=list(names) if names else None, conf=conf,
                        n_no_coor=n_no_coor)


def _parse_csi(raw: bytes, names) -> GenomicIndex:
    min_shift, depth, l_aux = struct.unpack_from("<iii", raw, 4)
    aux = raw[16:16 + l_aux]
    p = 16 + l_aux
    conf = None
    if l_aux >= 28:
        try:
            conf, nm, used = _tabix_aux(aux, 0)
            if used == l_aux:
                names = nm
            else:
                conf = None
        except struct.error:
            conf = None
    (n_ref,) = struct.unpack_from("<i", raw, p)
    p += 4
    meta_bin = _n_bins(depth) + 1
    refs = []
    for _ in range(n_ref):
        r = _Ref()
        (n_bin,) = struct.unpack_from("<i", raw, p)
        p += 4
        for _ in range(n_bin):
            b, loff, n_chunk = struct.unpack_from("<IQi", raw, p)
            p += 16
            ch, p = _chunks_at(raw, p, n_chunk)
            if b == meta_bin:
                if n_chunk == 2:
                    r.meta = (int(ch[0, 0]), int(ch[0, 1]), int(ch[1, 0]), int(ch[1, 1]))
            else:
                r.bins[b] = ch
                r.loff[b] = int(loff)
        refs.append(r)
    n_no_coor = struct.unpack_from("<Q", raw, p)[0] if p + 8 <= len(raw) else None
    return GenomicIndex("csi", min_shift, depth, refs, names=list(names) if names else None,
                        conf=conf, n_no_coor=n_no_coor, aux=aux)


class _IndexBuilder:
    """What htslib's hts_idx_push / hts_idx_finish do, record by record."""

    def __init__(self, kind: str, min_shift: int, depth: int, offset0: int, n_ref: int = 0):
        self.kind = kind
        self.ms, self.nl = min_shift, depth
        self.n_bins = _n_bins(depth)
        self.meta_bin = self.n_bins + 1
        self.n = n_ref
        self.bidx: dict = {}
        self.lidx: dict = {}
        self.loff: dict = {}
        self.n_no_coor = 0
        self.save_tid = self.last_tid = -1
        self.save_bin = self.last_bin = -1
        self.save_off = self.last_off = self.off_beg = self.off_end = offset0
        self.last_coor = -1
        self.n_mapped = self.n_unmapped = 0
        self.lines = 0

    def _bins(self, tid: int, b: int, u: int, v: int) -> None:
        self.bidx[tid].setdefault(b, []).append([u, v])

    def push(self, tid: int, beg: int, end: int, offset: int, mapped: bool) -> None:
        self.lines += 1
        if tid < 0:
            beg, end = -1, 0
        limit = 1 << (self.ms + 3 * self.nl)
        if tid >= 0 and end > limit:
            raise ValueError(f"a record ends at {end:,}, past the {limit:,} a "
                             f"{self.kind.upper()} index can hold: use a CSI index (csi=True)")
        if tid >= self.n:
            self.n = tid + 1
        if self.last_tid != tid or (self.last_tid >= 0 and tid < 0):
            if tid >= 0 and self.n_no_coor:
                raise ValueError("records without a position are not all at the end of the file")
            if tid >= 0 and tid in self.bidx:
                raise ValueError(f"record {self.lines:,}: reference #{tid} comes back after "
                                 f"another one — the file is not sorted by position")
            self.last_tid, self.last_bin = tid, -1
        elif tid >= 0 and self.last_coor > beg:
            raise ValueError(f"record {self.lines:,}: position {beg + 1:,} after {self.last_coor + 1:,} "
                             f"on reference #{tid} — the file is not sorted by position")
        if end < beg:
            raise ValueError(f"record {self.lines:,}: it ends ({end:,}) before it starts ({beg:,})")
        if tid >= 0:
            self.bidx.setdefault(tid, {})
            beg, end = max(beg, 0), max(end, 1)
            lin = self.lidx.setdefault(tid, [])
            w0, w1 = beg >> self.ms, (end - 1) >> self.ms
            if len(lin) < w1 + 1:
                lin.extend([-1] * (w1 + 1 - len(lin)))
            for w in range(w0, w1 + 1):
                if lin[w] == -1:
                    lin[w] = self.last_off
        else:
            self.n_no_coor += 1
        b = reg2bin(beg, end, self.ms, self.nl) if tid >= 0 else _bin_first(self.nl) - 1
        if self.last_bin != b:
            if self.save_bin != -1:
                self._bins(self.save_tid, self.save_bin, self.save_off, self.last_off)
            if self.last_bin == -1 and self.save_bin != -1:      # a new reference: the old one's counts
                self.off_end = self.last_off
                self._bins(self.save_tid, self.meta_bin, self.off_beg, self.off_end)
                self._bins(self.save_tid, self.meta_bin, self.n_mapped, self.n_unmapped)
                self.n_mapped = self.n_unmapped = 0
                self.off_beg = self.off_end
            self.save_off = self.last_off
            self.save_bin = self.last_bin = b
            self.save_tid = tid
        if mapped:
            self.n_mapped += 1
        else:
            self.n_unmapped += 1
        self.last_off = offset
        self.last_coor = beg

    def finish(self, final_offset: int) -> None:
        if self.save_tid >= 0:
            self._bins(self.save_tid, self.save_bin, self.save_off, final_offset)
            self._bins(self.save_tid, self.meta_bin, self.off_beg, final_offset)
            self._bins(self.save_tid, self.meta_bin, self.n_mapped, self.n_unmapped)
        for tid in range(self.n):
            self._update_loff(tid)
            self._compress(tid)

    def _update_loff(self, tid: int) -> None:
        bidx = self.bidx.get(tid)
        lin = self.lidx.get(tid, [])
        # a window no record touches takes the offset of the next one that does (the last
        # window always has a record): the tightest lower bound, and htslib's choice
        for j in range(len(lin) - 2, -1, -1):
            if lin[j] == -1:
                lin[j] = lin[j + 1]
        if bidx is None:
            return
        lo = self.loff.setdefault(tid, {})
        for b in bidx:
            if b < self.n_bins:
                bot = _bin_bot(b, self.nl)
                lo[b] = lin[bot] if bot < len(lin) else 0
            else:
                lo[b] = 0

    def _compress(self, tid: int) -> None:
        bidx = self.bidx.get(tid)
        if not bidx:
            return
        for level in range(self.nl, 0, -1):          # small bins fold into their parents
            start = _bin_first(level)
            for b in list(bidx):
                if b >= self.n_bins or b < start or b not in bidx:
                    continue
                p = bidx[b]
                if level < self.nl and len(p) > 1:
                    p.sort(key=lambda c: c[0])
                if (p[-1][1] >> 16) - (p[0][0] >> 16) < _MIN_MARKER_DIST:
                    q = bidx.get(_bin_parent(b))
                    if q is None:
                        continue
                    q.extend(p)
                    del bidx[b]
        for b, p in bidx.items():                     # chunks starting in one block become one
            if b >= self.n_bins:
                continue
            p.sort(key=lambda c: c[0])
            m = 0
            for c in p[1:]:
                if p[m][1] >> 16 >= c[0] >> 16:
                    if p[m][1] < c[1]:
                        p[m][1] = c[1]
                else:
                    m += 1
                    p[m] = c
            del p[m + 1:]

    def serialize(self, *, conf: Optional[TabixConf] = None, names: Sequence[bytes] = ()) -> bytes:
        out = bytearray()
        aux = b""
        if conf is not None:
            nm = b"".join(n + b"\x00" for n in names)
            aux = struct.pack("<7i", conf.preset, conf.sc, conf.bc, conf.ec, conf.meta,
                              conf.skip, len(nm)) + nm
        if self.kind == "tbi":
            out += b"TBI\x01" + struct.pack("<i", self.n) + aux
        elif self.kind == "bai":
            out += b"BAI\x01" + struct.pack("<i", self.n)
        else:
            out += b"CSI\x01" + struct.pack("<iii", self.ms, self.nl, len(aux)) + aux
            out += struct.pack("<i", self.n)
        csi = self.kind == "csi"
        for tid in range(self.n):
            bidx = self.bidx.get(tid) or {}
            lo = self.loff.get(tid, {})
            out += struct.pack("<i", len(bidx))
            for b in sorted(bidx):
                ch = bidx[b]
                out += struct.pack("<I", b)
                if csi:
                    out += struct.pack("<Q", lo.get(b, 0))
                out += struct.pack("<i", len(ch))
                for u, v in ch:
                    out += struct.pack("<QQ", u, v)
            if not csi:
                lin = self.lidx.get(tid, [])
                out += struct.pack("<i", len(lin))
                if lin:
                    out += struct.pack(f"<{len(lin)}Q", *lin)
        out += struct.pack("<Q", self.n_no_coor)
        return bytes(out)


# ---------------------------------------------------------------------------
# Records: where a tabix line or a BAM record lies
# ---------------------------------------------------------------------------

_INT = re.compile(rb"\s*([+-]?\d+)")


def _lead_int(b: bytes) -> Optional[int]:
    m = _INT.match(b)
    return int(m.group(1)) if m else None


def _tbx_intv(conf: TabixConf, line: bytes):
    """(contig, beg, end) of a tabix-indexed line, 0-based half-open, as htslib's tbx_parse1
    reads it; None when it cannot be read."""
    kind = conf.preset & 0xFFFF
    need = max(conf.sc, conf.bc, conf.ec, 8 if kind == 2 else 6 if kind == 1 else 0)
    cols = line.split(b"\t", need)
    if len(cols) < max(conf.sc, conf.bc):
        return None
    raw = _lead_int(cols[conf.bc - 1])
    if raw is None:
        return None
    ucsc = conf.preset & 0x10000
    beg = raw if ucsc else raw - 1
    end = -1
    if conf.bc <= conf.ec:
        end = raw + 1 if ucsc else raw
    beg = max(beg, 0)
    if end < 1:
        end = 1
    if kind == 0:
        if conf.ec and conf.ec != conf.bc and conf.ec <= len(cols):
            v = _lead_int(cols[conf.ec - 1])
            if v is None:
                return None
            end = v if conf.ec > conf.bc else max(v, 1)
    elif kind == 1:
        if len(cols) >= 6:
            ln = sum(int(n) for n, op in re.findall(rb"(\d+)([MDNmdn])", cols[5]))
            end = beg + (ln or 1)
    elif kind == 2:
        if len(cols) >= 4 and cols[3]:
            end = beg + len(cols[3])
        if len(cols) >= 8:
            info = cols[7]
            if info.startswith(b"END="):
                s = 4
            else:
                s = info.find(b";END=")
                s = s + 5 if s >= 0 else -1
            if s >= 0 and info[s:s + 1] != b".":
                v = _lead_int(info[s:]) or 0
                if v > beg:
                    end = v
    if end < 0:
        return None
    return cols[conf.sc - 1], beg, end


_HEX2BASE = str.maketrans("0123456789abcdef", "=ACMGRSVTWYHKDBN")
_QUAL33 = bytes((i + 33) & 0xFF for i in range(256))
_CIGAR_OPS = "MIDNSHP=X"
_CORE = struct.Struct("<iiBBHHHiiii")
_REF_OPS = 0x18D                                   # M D N = X consume the reference
_TAG_FMT = {ord("c"): ("b", 1), ord("C"): ("B", 1), ord("s"): ("h", 2), ord("S"): ("H", 2),
            ord("i"): ("i", 4), ord("I"): ("I", 4), ord("f"): ("f", 4)}


def _ref_len(cig) -> int:
    return sum(c >> 4 for c in cig if (_REF_OPS >> (c & 15)) & 1)


class BamRecord:
    """One alignment, decoded from its BAM record. Positions are 0-based, as in pysam;
    `to_sam()` writes the SAM line (1-based) samtools would print."""
    __slots__ = ("qname", "flag", "tid", "pos", "mapq", "cigar", "next_tid", "next_pos", "tlen",
                 "_raw", "_p_seq", "l_seq", "_tags", "_refs", "end")

    def __init__(self, raw: bytes, refs: Sequence[str]):
        tid, pos, l_rn, mapq, _bin, n_cig, flag, l_seq, ntid, npos, tlen = _CORE.unpack_from(raw, 0)
        p = 32
        self.qname = raw[p:p + l_rn - 1].decode("ascii", "replace")
        p += l_rn
        cig = struct.unpack_from(f"<{n_cig}I", raw, p) if n_cig else ()
        p += 4 * n_cig
        self.tid, self.pos, self.mapq, self.flag = tid, pos, mapq, flag
        self.next_tid, self.next_pos, self.tlen = ntid, npos, tlen
        self.l_seq, self._p_seq, self._raw, self._refs, self._tags = l_seq, p, raw, refs, None
        if n_cig == 2 and cig[0] == ((l_seq << 4) | 4) and (cig[1] & 15) == 3:
            cg = self.tags.get("CG")                       # a CIGAR too long for the record
            if isinstance(cg, list):
                cig = tuple(cg)
        self.cigar = [(c & 15, c >> 4) for c in cig]
        rlen = 0 if flag & 4 else _ref_len(cig)
        self.end = pos + (rlen or 1)

    @property
    def reference_name(self) -> str:
        return self._refs[self.tid] if 0 <= self.tid < len(self._refs) else "*"

    rname = reference_name

    @property
    def next_reference_name(self) -> str:
        return self._refs[self.next_tid] if 0 <= self.next_tid < len(self._refs) else "*"

    @property
    def cigarstring(self) -> str:
        return "".join(f"{n}{_CIGAR_OPS[op] if op < 9 else '?'}" for op, n in self.cigar) or "*"

    @property
    def reference_length(self) -> int:
        return self.end - self.pos

    @property
    def is_unmapped(self) -> bool:
        return bool(self.flag & 4)

    @property
    def is_reverse(self) -> bool:
        return bool(self.flag & 16)

    @property
    def seq(self) -> str:
        n = self.l_seq
        if not n:
            return ""
        return self._raw[self._p_seq:self._p_seq + (n + 1) // 2].hex().translate(_HEX2BASE)[:n]

    @property
    def qual(self) -> Optional[str]:
        """Phred+33 qualities, or None when the record has none."""
        n = self.l_seq
        p = self._p_seq + (n + 1) // 2
        q = self._raw[p:p + n]
        if not n or q[:1] == b"\xff":
            return None
        return q.translate(_QUAL33).decode("ascii")

    @property
    def tags(self) -> dict:
        if self._tags is None:
            self._tags = dict((t, v) for t, _, v in self._tag_list())
        return self._tags

    def _tag_list(self) -> list:
        raw = self._raw
        p = self._p_seq + (self.l_seq + 1) // 2 + self.l_seq
        out = []
        while p + 3 <= len(raw):
            tag = raw[p:p + 2].decode("ascii", "replace")
            t = raw[p + 2]
            p += 3
            if t == 65:                                          # A
                out.append((tag, "A", chr(raw[p])))
                p += 1
            elif t in _TAG_FMT:
                fmt, size = _TAG_FMT[t]
                out.append((tag, chr(t), struct.unpack_from("<" + fmt, raw, p)[0]))
                p += size
            elif t == 100:                                       # d (htslib extension)
                out.append((tag, "d", struct.unpack_from("<d", raw, p)[0]))
                p += 8
            elif t in (90, 72):                                  # Z, H
                z = raw.index(b"\x00", p)
                out.append((tag, chr(t), raw[p:z].decode("utf-8", "replace")))
                p = z + 1
            elif t == 66:                                        # B
                sub = raw[p]
                (n,) = struct.unpack_from("<i", raw, p + 1)
                fmt, size = _TAG_FMT[sub]
                vals = list(struct.unpack_from(f"<{n}{fmt}", raw, p + 5))
                out.append((tag, "B" + chr(sub), vals))
                p += 5 + n * size
            else:
                break                                            # unknown type: stop rather than guess
        return out

    def to_sam(self) -> str:
        """The SAM line for this record."""
        parts = [self.qname, str(self.flag), self.reference_name, str(self.pos + 1), str(self.mapq),
                 self.cigarstring,
                 "=" if self.next_tid == self.tid and self.tid >= 0 else self.next_reference_name,
                 str(self.next_pos + 1), str(self.tlen), self.seq or "*", self.qual or "*"]
        for tag, t, v in self._tag_list():
            if t in ("c", "C", "s", "S", "i", "I"):
                parts.append(f"{tag}:i:{v}")
            elif t in ("f", "d"):
                parts.append(f"{tag}:f:{v:g}")
            elif t.startswith("B"):
                sub = t[1]
                body = ",".join(f"{x:g}" if sub == "f" else str(x) for x in v)
                parts.append(f"{tag}:B:{sub}" + ("," + body if body else ""))
            else:
                parts.append(f"{tag}:{t}:{v}")
        return "\t".join(parts)

    def __repr__(self) -> str:
        return (f"BamRecord({self.qname} {self.reference_name}:{self.pos + 1} {self.cigarstring} "
                f"flag {self.flag} mapq {self.mapq})")


def _bam_next(bg: BgzfReader) -> Optional[bytes]:
    head = bg.read(4)
    if not head:
        return None
    if len(head) < 4:
        raise BgzfError(f"{bg.name}: a record is cut short at the end of the file")
    (bs,) = struct.unpack("<i", head)
    if bs < 32:
        raise BgzfError(f"{bg.name}: a record of {bs} bytes cannot be a BAM record")
    body = bg.read(bs)
    if len(body) < bs:
        raise BgzfError(f"{bg.name}: a record is cut short at the end of the file")
    return body


def _bam_place(body: bytes):
    """(tid, beg, end, mapped) of a BAM record, without decoding the rest of it."""
    tid, pos, l_rn, _mq, _bin, n_cig, flag, l_seq = struct.unpack_from("<iiBBHHHi", body, 0)
    if flag & 4:
        return tid, pos, pos + 1, False
    rlen = _ref_len(struct.unpack_from(f"<{n_cig}I", body, 32 + l_rn)) if n_cig else 0
    if n_cig == 2 and rlen and l_seq:
        c0 = struct.unpack_from("<I", body, 32 + l_rn)[0]
        if c0 == ((l_seq << 4) | 4):                              # a placeholder CIGAR: CG holds it
            rlen = BamRecord(body, ()).reference_length
    return tid, pos, pos + (rlen or 1), True


def _bam_header(bg: BgzfReader):
    """(header text, [(name, length)]) of a BAM file; the reader is left at its first record."""
    magic = bg.read(4)
    if magic != b"BAM\x01":
        raise BgzfError(f"{bg.name} is not a BAM file (it starts {magic!r} once inflated)")
    (l_text,) = struct.unpack("<i", bg.read(4))
    text = bg.read(l_text).rstrip(b"\x00").decode("utf-8", "replace")
    (n_ref,) = struct.unpack("<i", bg.read(4))
    refs = []
    for _ in range(n_ref):
        (l_name,) = struct.unpack("<i", bg.read(4))
        name = bg.read(l_name).rstrip(b"\x00").decode("utf-8", "replace")
        (l_ref,) = struct.unpack("<i", bg.read(4))
        refs.append((name, l_ref))
    return text, refs


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------

_NUM = re.compile(r"^\s*([\d,_]+)\s*$")


def _pos(s: str) -> int:
    m = _NUM.match(s)
    if not m:
        raise ValueError(f"not a position: {s!r}")
    return int(m.group(1).replace(",", "").replace("_", ""))


def parse_region(region: str, contigs: Optional[Sequence[str]] = None) -> tuple:
    """`chr1`, `chr1:1,001`, `chr1:1,001-2,000` or `chr1:1001-` -> (contig, beg, end), 0-based
    and half-open. Positions are read 1-based and inclusive, as samtools and genome browsers
    print them. A contig whose name holds a colon (HLA alleles) is matched whole first; braces
    (`{HLA-A*01:01}:1-100`) name such a contig explicitly."""
    region = region.strip()
    known = set(contigs) if contigs else None
    if region.startswith("{") and "}" in region:
        name, rest = region[1:].split("}", 1)
        if not rest:
            return name, 0, WHOLE
        if not rest.startswith(":"):
            raise ValueError(f"not a region: {region!r}")
        return (name,) + _span(rest[1:], region)
    if known is not None and region in known:
        return region, 0, WHOLE
    if ":" not in region:
        return region, 0, WHOLE
    name, rest = region.rsplit(":", 1)
    if known is not None and name not in known and region in known:
        return region, 0, WHOLE
    return (name,) + _span(rest, region)


def _span(rest: str, region: str) -> tuple:
    if "-" in rest:
        a, b = rest.split("-", 1)
        beg = _pos(a) - 1 if a.strip() else 0
        end = _pos(b) if b.strip() else WHOLE
    else:
        beg, end = _pos(rest) - 1, WHOLE
    beg = max(beg, 0)
    if end < beg:
        raise ValueError(f"the region ends before it starts: {region!r}")
    return beg, end


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _open_source(source: str, budget=None):
    if "://" in source:
        from .remote import RemoteFile
        rf = RemoteFile(source, block="32KB", cache="16MB", readahead=4, budget=budget, timeout=60)
        return rf, rf.size
    fh = open(source, "rb")
    fh.seek(0, 2)
    size = fh.tell()
    fh.seek(0)
    return fh, size


def _exists(source: str) -> bool:
    if "://" not in source:
        return os.path.exists(source)
    try:
        from .remote import RemoteFile
        rf = RemoteFile(source, block="64KB", cache="128KB", readahead=1, timeout=20)
        rf.close()
        return True
    except Exception:
        return False


def _decode_chain(buf: bytes, p: int):
    """Data of the blocks from buf[p:] to the end of buf, or None if they do not chain exactly
    to its end."""
    out = []
    while p < len(buf):
        hb = _parse_block(buf, p)
        if hb is None or p + hb[1] > len(buf):
            return None
        hlen, bsize = hb
        try:
            out.append(_inflate(buf[p + hlen:p + bsize], "tail"))
        except BgzfError:
            return None
        p += bsize
    return b"".join(out)


class _GenomicFile:
    kind = "genomic"
    _index_suffixes: tuple = ()

    def __init__(self, source, index=None, *, budget=None, journal: bool = True):
        source = os.fspath(source) if isinstance(source, os.PathLike) else str(source)
        self.remote = "://" in source
        self.path = source if self.remote else os.path.abspath(source)
        self.name = os.path.basename(source.split("?", 1)[0].rstrip("/"))
        self._fh, self.size = _open_source(self.path, budget)
        self._journal = journal
        self._index_arg = index
        self._index = None
        self._index_path = None
        self._opened = time.time()
        self._sniffed = None
        self._bg = None

    # ---- what the file is: asked only when needed, so a remote region reads only its blocks ----
    def _sniff(self) -> tuple:
        if self._sniffed is None:
            self._fh.seek(0)
            head = self._fh.read(64)
            self._fh.seek(0)
            self._sniffed = (_parse_block(head, 0) is not None, head[:2] == b"\x1f\x8b")
        return self._sniffed

    @property
    def bgzf(self) -> bool:
        """Is the file block-gzipped (BGZF)?"""
        return self._sniff()[0]

    @property
    def gzip(self) -> bool:
        """Is it gzip of any kind (BGZF included)?"""
        return self._sniff()[1]

    @property
    def bg(self) -> BgzfReader:
        """The BGZF reader over the file (a file that is not BGZF fails on its first block)."""
        if self._bg is None:
            self._bg = BgzfReader(self._fh, name=self.name)
        return self._bg

    def _stop(self, tid: int, end: int, chunks: list) -> Optional[int]:
        """Where reading a region will most likely stop, from the linear index: the lowest
        offset of the records overlapping the window after the region. None without one."""
        idx = self.index
        lin = idx.refs[tid].linear if 0 <= tid < len(idx.refs) else None
        if not chunks or lin is None or not len(lin) or end >= WHOLE:
            return None
        w = ((end - 1) >> idx.min_shift) + 1
        return int(lin[w]) if w < len(lin) else chunks[-1][1]

    # ---- the index ----
    def _index_candidates(self) -> list:
        return [self.path + s for s in self._index_suffixes]

    @property
    def index_path(self) -> Optional[str]:
        if self._index_path is None:
            if self._index_arg is not None and not isinstance(self._index_arg, GenomicIndex):
                self._index_path = os.fspath(self._index_arg)
            else:
                self._index_path = next((c for c in self._index_candidates() if _exists(c)), "")
        return self._index_path or None

    @property
    def has_index(self) -> bool:
        return isinstance(self._index_arg, GenomicIndex) or self.index_path is not None

    def _names_for_index(self):
        return None

    @property
    def index(self) -> GenomicIndex:
        if self._index is None:
            if isinstance(self._index_arg, GenomicIndex):
                self._index = self._index_arg
            else:
                p = self.index_path
                if p is None:
                    raise FileNotFoundError(self._no_index())
                self._index = read_index(p, names=self._names_for_index())
                if self._journal:
                    self._record("open", unit="contigs", units=len(self.contigs))
        return self._index

    def _no_index(self) -> str:
        return f"{self.name} has no index beside it"

    # ---- regions ----
    @property
    def contigs(self) -> list:
        raise NotImplementedError

    def _region(self, region=None, start=None, end=None, contig=None) -> tuple:
        if region is not None and (start is not None or end is not None):
            contig, region = region, None              # fetch("chr1", 100, 200), as in pysam
        if region is not None:
            return parse_region(str(region), self.contigs)
        if contig is None:
            raise ValueError("name a region: 'chr1:1,001-2,000', or a contig with start and end")
        return str(contig), max(int(start or 0), 0), WHOLE if end is None else int(end)

    def tid(self, contig: str) -> int:
        try:
            return self.contigs.index(contig)
        except ValueError:
            return -1

    def cost(self, region=None, start=None, end=None, *, contig=None) -> dict:
        """What reading a region would cost, from the index alone.

        `at_most_bytes` is a bound: the compressed bytes the planned chunks span (each chunk's
        last block counted whole, at most 64 KiB). Reading usually stops well before it — at
        the first record that starts past the region — and `estimate_bytes` says where, from
        the linear index (TBI and BAI; a CSI has none, and its estimate is the bound)."""
        contig, beg, end = self._region(region, start, end, contig)
        tid = self.tid(contig)
        idx = self.index
        ch = idx.chunks(tid, beg, end)
        span = sum((v >> 16) - (u >> 16) for u, v in ch)
        most = min(span + 65536 * len(ch), self.size)
        estimate = most
        stop = self._stop(tid, end, ch)
        if stop is not None:
            est = sum(max(0, (min(v, stop) >> 16) - (u >> 16)) for u, v in ch if u < stop)
            estimate = min(most, est + 65536)
        return {"region": _fmt_region(contig, beg, end), "contig": contig, "beg": beg,
                "end": end, "chunks": len(ch), "bytes": span, "at_most_bytes": most,
                "estimate_bytes": estimate, "fraction_of_file": most / max(self.size, 1)}

    def region(self, region=None, start=None, end=None, *, contig=None) -> "GenomicRegion":
        contig, beg, end = self._region(region, start, end, contig)
        return GenomicRegion(self, contig, beg, end)

    def _iter_region(self, contig: str, beg: int, end: int, readrec, limit=None):
        """Records overlapping [beg, end), read as htslib's hts_itr_next reads them."""
        tid = self.tid(contig)
        if tid < 0:
            raise KeyError(f"{contig!r} is not a contig of {self.name}; it has "
                           + ", ".join(self.contigs[:12]) + (" …" if len(self.contigs) > 12 else ""))
        chunks = self.index.chunks(tid, beg, end)
        bg = self.bg
        t0, b0 = time.time(), bg.compressed
        if self.remote and chunks and hasattr(self._fh, "prefetch"):
            # the chunks' blocks at once, several requests in flight — up to where reading will
            # most likely stop, and no further than the cache goes
            room = (self._fh.cache_cap - 1) * self._fh.block
            stop = self._stop(tid, end, chunks)
            ranges, total = [], 0
            for u, v in chunks:
                if stop is not None:
                    if u >= stop:
                        break
                    v = min(v, stop)
                # a chunk ending inside a block needs that block too: about half of the most a
                # block can be (what is short is read on demand); one ending at a block's start
                # needs nothing more
                a, n = u >> 16, (v >> 16) - (u >> 16) + (32768 if v & 0xFFFF else 1)
                if total + n > room:
                    break
                ranges.append((a, n))
                total += n
            try:
                self._fh.prefetch(ranges)
            except Exception:
                pass                                  # the reads below fetch (and report) what failed
        n, nbytes, seen_end, complete = 0, 0, beg, False
        try:
            i, curr = -1, 0
            while True:
                if curr == 0 or curr >= chunks[i][1]:
                    if i == len(chunks) - 1:
                        complete = True
                        return
                    if i < 0 or chunks[i][1] != chunks[i + 1][0]:
                        bg.seek(chunks[i + 1][0])
                        curr = bg.tell()
                    i += 1
                rec = readrec(bg)
                if rec is None:
                    complete = True
                    return
                curr = bg.tell()
                rtid, rbeg, rend, item, size = rec
                if rtid != tid or rbeg >= end:
                    complete = True
                    return
                if rend > beg and end > rbeg:
                    n += 1
                    nbytes += size
                    seen_end = max(seen_end, rend)
                    yield item
                    if limit is not None and n >= limit:
                        return
        finally:
            self.records_read = getattr(self, "records_read", 0) + n
            if self._journal:
                w_end = end if end < WHOLE else max(seen_end, beg)
                self._record("load", window=[beg, w_end], level={"contig": contig},
                             unit="bases", units=n, nbytes=nbytes, seconds=time.time() - t0,
                             note="" if complete else "stopped before the end of the region",
                             compressed=bg.compressed - b0)

    # ---- the journal ----
    def _dataset(self) -> dict:
        from .selections import _hash
        return {"path": self.path, "kind": self.kind, "fingerprint": {"size": self.size},
                "key": _hash(self.path, self.size)}

    def _record(self, op: str, **kw) -> None:
        from .journal import record
        extra = {}
        if "compressed" in kw:
            extra["compressed"] = kw.pop("compressed")
        record(op, self._dataset(), via=kw.pop("via", "genomics"), **kw, **extra)

    # ---- the end of the file ----
    def _tail_data(self, enough, *, start_span: int = 256 << 10, limit: int = 64 << 20):
        """Decoded bytes from a block boundary near the end of the file to its end, growing the
        span read until `enough(data)` says it is enough (or the whole file is read)."""
        span = start_span
        while True:
            start = max(0, self.size - span)
            self._fh.seek(start)
            buf = self._fh.read(self.size - start)
            data, p = None, 0
            while True:
                p = buf.find(BGZF_MAGIC, p)
                if p < 0:
                    break
                data = _decode_chain(buf, p)
                if data is not None:
                    break
                p += 1
            if data is not None and (enough(data) or start == 0):
                return data, start == 0 and p == 0, len(buf)
            if start == 0:
                raise BgzfError(f"{self.name}: no BGZF block chain reaches the end of the file")
            if span >= limit:
                raise BgzfError(f"{self.name}: the last {span >> 20} MB do not hold enough "
                                f"records for this tail")
            span *= 4

    def stats(self) -> dict:
        s = {"size": self.size}
        if self.bg is not None:
            s.update(self.bg.stats())
        if self.remote:
            s.update(requests=self._fh.requests, bytes_transferred=self._fh.bytes_transferred)
        return s

    def close(self) -> None:
        fh = getattr(self, "_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
        self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _fmt_region(contig: str, beg: int, end: int) -> str:
    if beg == 0 and end >= WHOLE:
        return contig
    if end >= WHOLE:
        return f"{contig}:{beg + 1:,}-"
    return f"{contig}:{beg + 1:,}-{end:,}"


class TabixFile(_GenomicFile):
    """A block-gzipped text file of positions (VCF, BED, GFF, fragments, SAM text) and its
    tabix index (.tbi or .csi). Lines come back as `str`, without their newline."""

    kind = "tabix"
    _index_suffixes = (".tbi", ".csi")

    def __init__(self, source, index=None, *, preset: Optional[str] = None, budget=None,
                 journal: bool = True):
        super().__init__(source, index, budget=budget, journal=journal)
        self._preset = preset
        self._header = None
        self._tids = None

    def _no_index(self) -> str:
        if not self.bgzf:
            return (f"{self.name} is not block-gzipped, so it cannot be indexed: "
                    f"g.bgzip(path) compresses it, then g.index_tabix(...) indexes it")
        return (f"{self.name} has no .tbi or .csi beside it: g.index_tabix(path"
                + (f", preset='{preset_for(self.name)}'" if preset_for(self.name) else ", preset=...")
                + ") writes one")

    @property
    def conf(self) -> TabixConf:
        if self.has_index and self.index.conf is not None:
            return self.index.conf
        p = self._preset or preset_for(self.name) or "bed"
        return PRESETS[p] if isinstance(p, str) else p

    @property
    def contigs(self) -> list:
        return list(self.index.names or [])

    def tid(self, contig: str) -> int:
        if self._tids is None:
            self._tids = {n: i for i, n in enumerate(self.contigs)}
        return self._tids.get(contig, -1)

    def counts(self) -> dict:
        """Records per contig, from the index's pseudo-bins: nothing of the file is read."""
        return {n: self.index.counts(i)[0] for i, n in enumerate(self.contigs)}

    @property
    def header(self) -> list:
        """The header lines (those starting with the comment character, and any skipped
        lines), read from the start of the file."""
        if self._header is None:
            meta, skip, out = self.conf.meta, self.conf.skip, []
            for i, line in enumerate(self._lines_from_start()):
                if i < skip or (line[:1] and line[0] == meta):
                    out.append(line.decode("utf-8", "replace"))
                    if len(out) >= 200_000:
                        break
                    continue
                break
            self._header = out
        return self._header

    def _lines_from_start(self):
        if self.bg is not None:
            self.bg.seek(0)
            while True:
                line = self.bg.readline()
                if line is None:
                    return
                yield line
        else:
            self._fh.seek(0)
            fh = gzip.GzipFile(fileobj=self._fh) if self.gzip else self._fh
            for raw in fh:
                yield raw.rstrip(b"\r\n")

    def fetch(self, region=None, start=None, end=None, *, contig=None,
              limit: Optional[int] = None) -> Iterator[str]:
        """Lines overlapping a region: `fetch("chr1:1,001-2,000")`, `fetch("chr1", 1000, 2000)`
        (0-based, half-open) or `fetch("chr1")` for a whole contig."""
        contig, beg, end = self._region(region, start, end, contig)
        if not self.has_index and not self.bgzf:
            raise ValueError(self._no_index())
        _ = self.index
        conf, tids = self.conf, {n.encode("utf-8", "surrogateescape"): i for i, n in enumerate(self.contigs)}
        meta = conf.meta

        def readrec(bg):
            while True:
                line = bg.readline()
                if line is None:
                    return None
                if line[:1] and line[0] == meta:
                    continue
                iv = _tbx_intv(conf, line)
                if iv is None:
                    raise ValueError(f"{self.name}: a line without a readable position: {line[:120]!r}")
                name, b, e = iv
                return tids.get(name, -2), b, e, line.decode("utf-8", "replace"), len(line) + 1

        return self._iter_region(contig, beg, end, readrec, limit)

    def head(self, n: int = 10) -> list:
        """The first `n` records (header lines apart)."""
        meta, skip, out = self.conf.meta, self.conf.skip, []
        for i, line in enumerate(self._lines_from_start()):
            if i < skip or (line[:1] and line[0] == meta):
                continue
            out.append(line.decode("utf-8", "replace"))
            if len(out) >= n:
                break
        return out

    def tail(self, n: int = 10) -> list:
        """The last `n` records, read from the last blocks of the file — what `tail` shows,
        without decompressing what comes before."""
        meta = self.conf.meta
        if not self.bgzf:
            if self.gzip:
                raise ValueError(f"{self.name} is gzip, not BGZF: its end can only be reached by "
                                 f"reading all of it. g.bgzip() makes it seekable")
            return _plain_tail(self._fh, self.size, n, meta)

        def records(data, whole):
            lines = data.split(b"\n")
            if lines and not lines[-1]:
                lines.pop()
            if not whole and lines:
                lines = lines[1:]                          # the first may begin mid-line
            return [ln.rstrip(b"\r") for ln in lines if not (ln[:1] and ln[0] == meta)]

        data, whole, nread = self._tail_data(lambda d: d.count(b"\n") > n + 1)
        recs = records(data, whole)[-n:]
        return [r.decode("utf-8", "replace") for r in recs]

    def __repr__(self) -> str:
        idx = os.path.basename(self.index_path) if self.has_index else "no index"
        return f"TabixFile({self.name}, {self.conf.kind}, {idx})"


def _plain_tail(fh, size: int, n: int, meta: int) -> list:
    block, data, pos = 1 << 16, b"", size
    while pos > 0 and data.count(b"\n") <= n + 1:
        step = min(block, pos)
        pos -= step
        fh.seek(pos)
        data = fh.read(step) + data
        block *= 2
    lines = data.split(b"\n")
    if lines and not lines[-1]:
        lines.pop()
    if pos > 0 and lines:
        lines = lines[1:]
    return [ln.rstrip(b"\r").decode("utf-8", "replace") for ln in lines
            if not (ln[:1] and ln[0] == meta)][-n:]


class BamFile(_GenomicFile):
    """A BAM file and, when there is one, its BAI or CSI index. Records come back as
    `BamRecord`s, positions 0-based as in pysam."""

    kind = "bam"

    def __init__(self, source, index=None, *, budget=None, journal: bool = True):
        super().__init__(source, index, budget=budget, journal=journal)
        if not self.bgzf:
            self.close()
            raise BgzfError(f"{self.name} is not BGZF, so it is not a BAM file"
                            + (" (CRAM needs samtools and the reference genome)"
                               if self.name.lower().endswith(".cram") else ""))
        try:
            self.header_text, self.references = _bam_header(self.bg)
            self._first = self.bg.tell()
        except BaseException:
            self.close()
            raise
        self._names = [r[0] for r in self.references]
        self._tids = {n: i for i, n in enumerate(self._names)}

    def _index_candidates(self) -> list:
        out = [self.path + ".bai"]
        if self.path.lower().endswith(".bam"):
            out.append(self.path[:-4] + ".bai")
        out.append(self.path + ".csi")
        return out

    def _names_for_index(self):
        return self._names

    def _no_index(self) -> str:
        return (f"{self.name} has no .bai or .csi beside it: g.index_bam(path) writes one (the "
                f"file must be sorted by position)")

    @property
    def contigs(self) -> list:
        return self._names

    @property
    def lengths(self) -> list:
        return [r[1] for r in self.references]

    def tid(self, contig: str) -> int:
        return self._tids.get(contig, -1)

    @property
    def header(self) -> list:
        return [s for s in self.header_text.split("\n") if s]

    @property
    def sort_order(self) -> Optional[str]:
        for s in self.header:
            if s.startswith("@HD"):
                for f in s.split("\t"):
                    if f.startswith("SO:"):
                        return f[3:]
        return None

    def idxstats(self) -> list:
        """(name, length, mapped, unmapped) per reference — `samtools idxstats`, from the
        index alone; the last row ("*") counts the records with no position."""
        idx = self.index
        out = []
        for i, (name, length) in enumerate(self.references):
            m, u = idx.counts(i) if i < len(idx.refs) else (0, 0)
            out.append((name, length, m, u))
        out.append(("*", 0, 0, int(idx.n_no_coor or 0)))
        return out

    def counts(self) -> dict:
        return {name: m + u for name, _l, m, u in self.idxstats()[:-1]}

    def fetch(self, region=None, start=None, end=None, *, contig=None,
              limit: Optional[int] = None) -> Iterator[BamRecord]:
        """Alignments overlapping a region: `fetch("chr1:1,001-2,000")`, `fetch("chr1", 1000,
        2000)` (0-based, half-open) or `fetch("chr1")`."""
        contig, beg, end = self._region(region, start, end, contig)
        _ = self.index
        refs = self._names

        def readrec(bg):
            body = _bam_next(bg)
            if body is None:
                return None
            tid, b, e, _m = _bam_place(body)
            return tid, b, e, _Lazy(body, refs), len(body) + 4

        return (x.get() for x in self._iter_region(contig, beg, end, readrec, limit))

    def count(self, region=None, start=None, end=None, *, contig=None) -> int:
        contig, beg, end = self._region(region, start, end, contig)
        _ = self.index
        n = 0
        for _ in self._iter_region(contig, beg, end, _place_only):
            n += 1
        return n

    def head(self, n: int = 10) -> list:
        """The first `n` records after the header."""
        self.bg.seek(self._first)
        out = []
        while len(out) < n:
            body = _bam_next(self.bg)
            if body is None:
                break
            out.append(BamRecord(body, self._names))
        return out

    def tail(self, n: int = 10) -> list:
        """The last `n` records, without an index and without reading the file through: the last
        blocks are inflated and the records re-synchronised — the first offset from which
        well-formed records follow one another to exactly the end of the file."""
        n_ref = len(self._names)

        def chain(data):
            return _bam_resync(data, n_ref)

        def enough(data):
            hit = chain(data)
            return hit is not None and len(hit) > n

        data, whole, _ = self._tail_data(enough)
        if whole:
            starts = []
            p = self._first_data_offset(data)
            while p is not None and p < len(data):
                starts.append(p)
                (bs,) = struct.unpack_from("<i", data, p)
                p += 4 + bs
        else:
            starts = chain(data) or []
            starts = starts[1:] if len(starts) > n else starts      # the first could be a false start
        return [BamRecord(data[p + 4:p + 4 + struct.unpack_from("<i", data, p)[0]], self._names)
                for p in starts[-n:]]

    def _first_data_offset(self, data: bytes) -> Optional[int]:
        """Where records begin in the whole file's data: after the header."""
        p = 4
        (l_text,) = struct.unpack_from("<i", data, p)
        p += 4 + l_text
        (n_ref,) = struct.unpack_from("<i", data, p)
        p += 4
        for _ in range(n_ref):
            (l_name,) = struct.unpack_from("<i", data, p)
            p += 4 + l_name + 4
        return p if p < len(data) else None

    def __repr__(self) -> str:
        idx = os.path.basename(self.index_path) if self.has_index else "no index"
        return f"BamFile({self.name}, {len(self.references):,} references, {idx})"


class _Lazy:
    __slots__ = ("body", "refs")

    def __init__(self, body, refs):
        self.body, self.refs = body, refs

    def get(self) -> BamRecord:
        return BamRecord(self.body, self.refs)


def _place_only(bg):
    body = _bam_next(bg)
    if body is None:
        return None
    tid, b, e, _m = _bam_place(body)
    return tid, b, e, None, len(body) + 4


def _bam_resync(data: bytes, n_ref: int) -> Optional[list]:
    """Offsets of the records in `data` — decoded BAM from some block boundary to the end of
    the file — found by trying each offset until well-formed records chain from it to exactly
    the end. None when no offset does."""
    n = len(data)
    if n < 36:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    m = n - 35
    # vectorised first checks on every candidate offset: the block size, the reference ids, the
    # name length and its terminating NUL; the survivors are walked to the end
    def i32(k):
        return (arr[k:k + m].astype(np.int64) | (arr[k + 1:k + 1 + m].astype(np.int64) << 8)
                | (arr[k + 2:k + 2 + m].astype(np.int64) << 16)
                | (arr[k + 3:k + 3 + m].astype(np.int64) << 24)).astype(np.int32)
    bs = i32(0)
    tid = i32(4)
    pos = i32(8)
    l_rn = arr[12:12 + m].astype(np.int64)
    n_cig = arr[16:16 + m].astype(np.int64) | (arr[17:17 + m].astype(np.int64) << 8)
    l_seq = i32(20)
    ntid = i32(24)
    offs = np.arange(m)
    fixed = 32 + l_rn + 4 * n_cig + (l_seq.astype(np.int64) + 1) // 2 + l_seq
    ok = ((bs >= 32) & (offs + 4 + bs.astype(np.int64) <= n) & (tid >= -1) & (tid < n_ref)
          & (pos >= -1) & (ntid >= -1) & (ntid < n_ref) & (l_rn >= 1) & (l_seq >= 0)
          & (fixed <= bs))
    for o in np.flatnonzero(ok).tolist():
        if data[o + 36 + int(l_rn[o]) - 1] != 0:
            continue
        starts, p = [], o
        while p < n:
            if p + 36 > n:
                break
            b, t, ps, lr, _mq, _bn, nc, _fl, ls, nt = struct.unpack_from("<iiiBBHHHii", data, p)
            if b < 32 or p + 4 + b > n or not (-1 <= t < n_ref) or not (-1 <= nt < n_ref) or lr < 1 \
                    or ls < 0 or 32 + lr + 4 * nc + (ls + 1) // 2 + ls > b or data[p + 36 + lr - 1] != 0:
                break
            name = data[p + 36:p + 36 + lr - 1]
            if not name or any(c < 33 or c > 126 for c in name):
                break
            starts.append(p)
            p += 4 + b
        if p == n and starts:
            return starts
    return None


class GenomicRegion:
    """One region of one file — what `f.region(...)` hands out and the journal's `replay()`
    reopens. Iterating it reads the records; `load()` lists them; `cost()` prices them first."""

    def __init__(self, f: _GenomicFile, contig: str, beg: int, end: int):
        self.f, self.contig, self.beg, self.end = f, contig, beg, end

    def __iter__(self):
        return self.f.fetch(contig=self.contig, start=self.beg, end=self.end)

    def load(self, limit: Optional[int] = None) -> list:
        return list(self.f.fetch(contig=self.contig, start=self.beg, end=self.end, limit=limit))

    def cost(self) -> dict:
        return self.f.cost(contig=self.contig, start=self.beg, end=self.end)

    def __repr__(self) -> str:
        return f"GenomicRegion({self.f.name} {_fmt_region(self.contig, self.beg, self.end)})"


def open_genomic(source, index=None, *, preset: Optional[str] = None, budget=None,
                 journal: bool = True):
    """A BAM file (`BamFile`) or a block-gzipped text file of positions (`TabixFile`), local or
    at an http(s):// or ftp:// URL. The index is found beside it (`.tbi`, `.csi`, `.bai`) unless
    one is given. CRAM and BCF are refused with the reason."""
    s = os.fspath(source) if isinstance(source, os.PathLike) else str(source)
    low = s.split("?", 1)[0].lower()
    if low.endswith(".cram"):
        raise ValueError(f"{os.path.basename(s)} is CRAM: its reads are compressed against the "
                         f"reference genome, which reading them needs (samtools view -T ref.fa)")
    if low.endswith(".bcf"):
        raise ValueError(f"{os.path.basename(s)} is BCF, binary VCF: its records are not decoded "
                         f"here. bcftools view -Oz -o x.vcf.gz makes a VCF this reads")
    if low.endswith(".bam"):
        return BamFile(s, index, budget=budget, journal=journal)
    f = TabixFile(s, index, preset=preset, budget=budget, journal=journal)
    if preset is None and preset_for(s) is None and f.bgzf:   # a name that says nothing: look
        f.bg.seek(0)
        magic = f.bg.read(4)
        f.bg.seek(0)
        if magic == b"BAM\x01":
            f.close()
            return BamFile(s, index, budget=budget, journal=journal)
        if magic[:3] == b"BCF":
            f.close()
            raise ValueError(f"{os.path.basename(s)} is BCF, binary VCF: its records are not "
                             f"decoded here")
    return f


# ---------------------------------------------------------------------------
# Writing indexes
# ---------------------------------------------------------------------------

def _levels_for(min_shift: int, depth: int, max_len: int) -> int:
    """Levels a CSI needs to hold positions up to `max_len` (htslib's adjust_n_lvls)."""
    s = 1 << (min_shift + depth * 3)
    max_len += 256
    while max_len > s:
        depth += 1
        s <<= 3
    return depth


def _header_length(conf: TabixConf, line: bytes) -> int:
    """A contig length a header line declares: VCF ##contig=<…length=…>, SAM @SQ LN:."""
    kind = conf.preset & 0xFFFF
    if kind == 2 and line.startswith(b"##contig"):
        i = line.find(b"length", 8)
        if i >= 0:
            m = re.match(rb"[ =]*(\d+)", line[i + 6:])
            return int(m.group(1)) if m else 0
    elif kind == 1 and line.startswith(b"@SQ"):
        i = line.find(b"\tLN:", 3)
        if i >= 0:
            m = re.match(rb"(\d+)", line[i + 4:])
            return int(m.group(1)) if m else 0
    return 0


def _write_atomic(path: str, data: bytes) -> None:
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def index_tabix(path, preset=None, *, csi: bool = False, min_shift: int = 14,
                out: Optional[str] = None, force: bool = True) -> str:
    """Index a block-gzipped, position-sorted text file as `tabix` does: `.tbi` (or `.csi` with
    `csi=True`). `preset` is "vcf", "bed", "gff" or "sam" (from the file name when not given),
    or a `TabixConf` for other layouts. Returns the index's path."""
    path = os.fspath(path)
    if preset is None:
        preset = preset_for(path)
        if preset is None:
            raise ValueError(f"cannot tell from its name how {os.path.basename(path)} is laid "
                             f"out: pass preset='vcf', 'bed', 'gff' or 'sam', or a TabixConf")
    conf = PRESETS[preset.lower()] if isinstance(preset, str) else preset
    out = out or path + (".csi" if csi else ".tbi")
    if os.path.exists(out) and not force:
        raise FileExistsError(out)
    if not is_bgzf(path):
        raise ValueError(f"{os.path.basename(path)} is not block-gzipped: g.bgzip(path) first")
    if csi:
        kind, ms = "csi", min_shift
        nl = (31 - min_shift + 2) // 3                       # htslib's TBX_MAX_SHIFT is 31
    else:
        kind, ms, nl = "tbi", 14, 5
    names: dict = {}
    max_len = 0
    with open(path, "rb") as fh:
        bg = BgzfReader(fh, name=os.path.basename(path), cache_blocks=4)
        last_off, lineno, b = 0, 0, None
        meta, skip = conf.meta, conf.skip
        while True:
            line = bg.readline()
            if line is None:
                break
            lineno += 1
            if csi and line[:1] and line[0] == meta:
                max_len = max(max_len, _header_length(conf, line))
            if lineno <= skip or (line[:1] and line[0] == meta):
                last_off = bg.tell()
                continue
            if b is None:
                if csi:                      # deep enough for the longest contig (100 G unless told)
                    nl = _levels_for(ms, nl, max_len or 100 << 30)
                b = _IndexBuilder(kind, ms, nl, last_off)
            iv = _tbx_intv(conf, line)
            if iv is None:
                raise ValueError(f"{os.path.basename(path)} line {lineno:,}: no readable position "
                                 f"in it for the {conf.kind} layout: {line[:120]!r}")
            name, beg, end = iv
            tid = names.setdefault(name, len(names))
            try:
                b.push(tid, beg, end, bg.tell(), True)
            except ValueError as e:
                raise ValueError(f"{os.path.basename(path)} line {lineno:,}: {e}") from None
        if b is None:
            b = _IndexBuilder(kind, ms, nl, last_off)
        b.finish(bg.tell())
    data = b.serialize(conf=conf, names=list(names))
    _write_atomic(out, _bgzf_bytes(data))
    return out


def index_bam(path, *, csi: bool = False, min_shift: int = 14, out: Optional[str] = None,
              force: bool = True) -> str:
    """Index a position-sorted BAM file as `samtools index` does: `.bai` (or `.csi`)."""
    path = os.fspath(path)
    out = out or path + (".csi" if csi else ".bai")
    if os.path.exists(out) and not force:
        raise FileExistsError(out)
    with open(path, "rb") as fh:
        bg = BgzfReader(fh, name=os.path.basename(path), cache_blocks=4)
        _text, refs = _bam_header(bg)
        if csi:
            max_len = max((r[1] for r in refs), default=0) + 256
            nl, s = 0, 1 << min_shift
            while max_len > s:
                nl += 1
                s <<= 3
            kind, ms = "csi", min_shift
        else:
            kind, ms, nl = "bai", 14, 5
        b = _IndexBuilder(kind, ms, nl, bg.tell(), n_ref=len(refs))
        while True:
            body = _bam_next(bg)
            if body is None:
                break
            tid, beg, end, mapped = _bam_place(body)
            try:
                b.push(tid, beg, end, bg.tell(), mapped)
            except ValueError as e:
                raise ValueError(f"{os.path.basename(path)}: {e}") from None
        b.finish(bg.tell())
    data = b.serialize()
    _write_atomic(out, _bgzf_bytes(data) if csi else data)
    return out
