"""Looks into text and tables: delimited files (CSV, TSV, BED, GTF, fragments), reads (FASTQ,
FASTA), variants (VCF), Matrix Market triples, Parquet, Arrow, Excel, JSON, zip listings, and —
for anything else — the first lines, or the first bytes in hex."""
from __future__ import annotations

import collections
import csv
import gzip
import io
import json
import os
import zlib

import numpy as np

from ..web import HTTPError
from . import TAIL_GZ_LIMIT, Look, human

# ---------------------------------------------------------------------------------------------
# Lines from the start or the end of a file, plain or gzipped
# ---------------------------------------------------------------------------------------------


def _is_gz(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def head_lines(path: str, n: int, max_bytes: int = 4 << 20, look: Look = None,
               skip_comments: bool = False, comment: str = "#") -> tuple:
    """(lines, comments): the first `n` lines (without their newline) of a plain or gzipped text
    file, reading at most `max_bytes` of text; leading comment lines (`#`, or `comment`) apart
    when asked."""
    lines, comments, got = [], [], 0
    gz = _is_gz(path)
    with (gzip.open(path, "rb") if gz else open(path, "rb")) as fh:
        for raw in fh:
            got += len(raw)
            s = raw.decode("utf-8", "replace").rstrip("\r\n")
            if skip_comments and not lines and s.startswith(comment):
                comments.append(s)
                if len(comments) > 2000:
                    break
                continue
            lines.append(s)
            if len(lines) >= n or got >= max_bytes:
                break
        if look is not None:
            raw_fh = getattr(fh, "fileobj", None)
            look.read(raw_fh.tell() if gz and raw_fh is not None else got)
    return lines, comments


def _bgzf_tail(path: str, size: int, span: int = 1 << 20):
    """The decoded end of a block-gzipped (BGZF) file — VCF.gz, fragments.tsv.gz, BAM — found by
    starting at a block boundary near the end, without reading what comes before. None when the
    file is not BGZF."""
    start = max(0, size - span)
    with open(path, "rb") as fh:
        fh.seek(start)
        buf = fh.read()
    return bgzf_tail_bytes(buf)


def bgzf_tail_bytes(buf: bytes):
    """(decoded bytes, bytes used) from the first BGZF block boundary in `buf` (the end of a
    block-gzipped file) to its end; None when no block starts in it."""
    pos = 0
    while True:
        i = buf.find(b"\x1f\x8b\x08\x04", pos)
        if i < 0 or i + 18 > len(buf):
            return None
        # the extra field of a BGZF block: SI1 'B', SI2 'C'
        if buf[i + 12:i + 14] == b"BC":
            out, rest = [], buf[i:]
            try:
                while rest:
                    d = zlib.decompressobj(31)
                    out.append(d.decompress(rest))
                    if not d.eof:
                        break
                    rest = d.unused_data
            except zlib.error:
                pos = i + 1
                continue
            return b"".join(out), len(buf) - i
        pos = i + 1


def tail_lines(path: str, n: int, look: Look = None) -> list:
    """The last `n` lines of a plain or gzipped text file. Plain: read backwards from the end.
    Block-gzipped: from a block boundary near the end. Gzipped: the whole stream, up to
    `TAIL_GZ_LIMIT`; past that the page is told what reading it would take."""
    size = os.path.getsize(path)
    if _is_gz(path):
        hit = _bgzf_tail(path, size)
        if hit is not None:
            data, nread = hit
            if look is not None:
                look.read(nread).note("The end of a block-gzipped file, read from its last blocks.")
            lines = data.decode("utf-8", "replace").splitlines()
            return lines[1:][-n:] if len(lines) > n else lines[-n:]
        if size > TAIL_GZ_LIMIT:
            raise HTTPError(413, f"the end of a gzipped file can only be reached by reading all of it "
                                 f"from the start: {human(size)} compressed. Look at its head, or "
                                 f"open it as a dataset (its reader keeps an index)")
        q = collections.deque(maxlen=n)
        with gzip.open(path, "rb") as fh:
            for raw in fh:
                q.append(raw.decode("utf-8", "replace").rstrip("\r\n"))
        if look is not None:
            look.read(size).note(f"The end of a gzipped file means reading it all: {human(size)} read.")
        return list(q)
    block, data, pos = 1 << 16, b"", size
    with open(path, "rb") as fh:
        while pos > 0 and data.count(b"\n") <= n:
            step = min(block, pos)
            pos -= step
            fh.seek(pos)
            data = fh.read(step) + data
            block *= 2
    if look is not None:
        look.read(len(data))
    lines = data.decode("utf-8", "replace").splitlines()
    if pos > 0 and lines:
        lines = lines[1:]                           # the first may be cut
    return lines[-n:]


# ---------------------------------------------------------------------------------------------
# Delimited tables
# ---------------------------------------------------------------------------------------------

#: headerless formats and their columns
_NO_HEADER = {
    ".gtf": ["seqname", "source", "feature", "start", "end", "score", "strand", "frame", "attributes"],
    ".gff": ["seqid", "source", "type", "start", "end", "score", "strand", "phase", "attributes"],
    ".gff3": ["seqid", "source", "type", "start", "end", "score", "strand", "phase", "attributes"],
    ".bed": ["chrom", "start", "end", "name", "score", "strand", "thickStart", "thickEnd", "itemRgb",
             "blockCount", "blockSizes", "blockStarts"],
    ".narrowpeak": ["chrom", "start", "end", "name", "score", "strand", "signal", "p", "q", "peak"],
    ".broadpeak": ["chrom", "start", "end", "name", "score", "strand", "signal", "p", "q"],
    "fragments.tsv": ["chrom", "start", "end", "barcode", "count"],
    ".sam": ["qname", "flag", "rname", "pos", "mapq", "cigar", "rnext", "pnext", "tlen", "seq", "qual",
             "tags"],
}


def _stem_ext(path: str) -> str:
    low = path.lower()
    if low.endswith(".gz"):
        low = low[:-3]
    if low.endswith("fragments.tsv"):
        return "fragments.tsv"
    return os.path.splitext(low)[1]


def _delimiter(path: str, sample: list) -> str:
    ext = _stem_ext(path)
    if ext in (".tsv", ".tab", ".gtf", ".gff", ".gff3", ".bed", ".narrowpeak", ".broadpeak",
               "fragments.tsv", ".vcf", ".gem", ".sam"):
        return "\t"
    if ext == ".csv":
        return ","
    tabs = sum(s.count("\t") for s in sample)
    commas = sum(s.count(",") for s in sample)
    return "\t" if tabs >= commas and tabs > 0 else ","


def _split(lines: list, delim: str) -> list:
    return list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)) if lines else []


def _numberish(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _column_types(rows: list, ncol: int) -> list:
    out = []
    for j in range(ncol):
        vals = [r[j] for r in rows if j < len(r) and r[j] not in ("", "NA", "nan", "NaN", "n/a")]
        if not vals:
            out.append("")
        elif all(v.lstrip("-").isdigit() for v in vals):
            out.append("integer")
        elif all(_numberish(v) for v in vals):
            out.append("number")
        else:
            out.append("text")
    return out


def _as_cells(rows: list) -> list:
    out = []
    for r in rows:
        row = []
        for v in r:
            if v.lstrip("-").isdigit() and len(v) < 16:
                row.append(int(v))
            elif _numberish(v) and v.strip().lower() not in ("nan", "inf", "-inf", "infinity"):
                row.append(float(v))
            else:
                row.append(v)
        out.append(row)
    return out


def table_file(look: Look, path: str, end: str, n: int, title: str = None, what: str = None) -> None:
    """A delimited text file: the header, then the first or last rows, typed by a look at them."""
    ext = _stem_ext(path)
    headerless = _NO_HEADER.get(ext)
    mark = "@" if ext == ".sam" else "#"
    lines, comments = head_lines(path, max(n, 20) + 1, look=look, skip_comments=True, comment=mark)
    delim = _delimiter(path, lines[:20])
    rows = _split(lines, delim)
    if not rows:
        look.fmt("Text table", f"{os.path.basename(path)}: empty")
        if comments:
            look.text("Comment lines", comments[:50])
        return
    if headerless:
        header = headerless[:max(len(r) for r in rows)]
        while len(header) < max(len(r) for r in rows):
            header.append(f"col{len(header) + 1}")
        data_rows = rows
    else:
        first = rows[0]
        # a header names columns: it is not mostly numbers
        if sum(_numberish(x) for x in first) <= len(first) // 2:
            header, data_rows = first, rows[1:]
        else:
            header, data_rows = [f"col{i + 1}" for i in range(len(first))], rows
    if end == "tail":
        tail = tail_lines(path, n, look)
        data_rows = [r for r in _split([t for t in tail if not t.startswith(mark)], delim)]
        start = None
    else:
        data_rows = data_rows[:n]
        start = 0
    wide = len(header)
    if wide > 60:                                               # a wide matrix written as text
        header = header[:60]
        data_rows = [r[:60] for r in data_rows]
        look.note(f"{wide:,} columns: the first 60 are shown.")
    ncol = len(header)
    types = _column_types(data_rows, ncol)
    name = {"\t": "Tab-separated", ",": "Comma-separated"}.get(delim, "Delimited")
    kinds = {".gtf": "GTF annotation", ".gff": "GFF annotation", ".gff3": "GFF3 annotation",
             ".sam": "SAM alignments",
             ".bed": "BED intervals", ".narrowpeak": "narrowPeak peaks", ".broadpeak": "broadPeak peaks",
             "fragments.tsv": "ATAC fragments (10x)"}
    fmt = kinds.get(ext, f"{name} table")
    look.fmt(fmt, title or f"{fmt}: {ncol} columns",
             what or ("One record per line, one field per column." if headerless else
                      f"The first line names the columns; then one record per line, separated by "
                      f"{'tabs' if delim == chr(9) else 'commas'}."))
    look.fact("Columns", f"{wide:,}")
    if comments:
        look.text("Comment lines at the top", comments[:40],
                  note=f"{len(comments)} lines starting with #" if len(comments) > 40 else None)
    look.table(f"{'Last' if end == 'tail' else 'First'} {len(data_rows)} rows", header,
               [r + [None] * (ncol - len(r)) if len(r) < ncol else r[:ncol] for r in _as_cells(data_rows)],
               start=start, types=types)


def gem_like(look: Look, path: str, end: str, n: int) -> None:
    table_file(look, path, end, n)


# ---------------------------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------------------------

def _fastq_records(lines: list) -> list:
    """FASTQ records from lines that may start mid-record: aligned on an @ line whose third line
    after it starts with +."""
    i = 0
    while i + 2 < len(lines) and not (lines[i].startswith("@") and lines[i + 2].startswith("+")):
        i += 1
    out = []
    while i + 3 < len(lines):
        name, seq, plus, qual = lines[i:i + 4]
        if not name.startswith("@") or not plus.startswith("+"):
            i += 1
            continue
        out.append({"name": name[1:], "seq": seq, "qual": qual})
        i += 4
    return out


def _fasta_records(lines: list) -> list:
    out, cur = [], None
    for s in lines:
        if s.startswith(">"):
            if cur is not None:
                out.append(cur)
            cur = {"name": s[1:], "seq": ""}
        elif cur is not None:
            if len(cur["seq"]) < 2000:
                cur["seq"] += s.strip()
            cur["length"] = cur.get("length", 0) + len(s.strip())
    if cur is not None:
        out.append(cur)
    for r in out:
        r.setdefault("length", len(r["seq"]))
    return out


def fastx_file(look: Look, path: str, end: str, n: int) -> None:
    """FASTQ or FASTA records: name, sequence (and quality), with their length and GC."""
    first, _ = head_lines(path, 4, look=None)
    is_fq = bool(first) and first[0].startswith("@")
    if is_fq:
        lines = (head_lines(path, 4 * n, look=look)[0] if end == "head"
                 else tail_lines(path, 4 * n + 8, look))
        recs = _fastq_records(lines)[-n:] if end == "tail" else _fastq_records(lines)[:n]
    else:
        if end == "head":
            lines, _ = head_lines(path, 40 * n + 200, look=look)
            recs = _fasta_records(lines)[:n]
        else:
            lines = tail_lines(path, 40 * n + 200, look)
            k = next((i for i, s in enumerate(lines) if s.startswith(">")), len(lines))
            recs = _fasta_records(lines[k:])[-n:]
    for r in recs:
        s = r["seq"].upper()
        r["length"] = r.get("length", len(r["seq"]))
        r["gc"] = round((s.count("G") + s.count("C")) / max(len(s), 1), 3)
        if len(r["seq"]) > 400:
            r["seq"] = r["seq"][:400] + "…"
            r["qual"] = (r.get("qual") or "")[:400] + ("…" if r.get("qual") else "")
    fmt = "FASTQ reads" if is_fq else "FASTA sequences"
    lens = [r["length"] for r in recs]
    span = (f", {min(lens)} bases" if min(lens) == max(lens) else f", {min(lens)}–{max(lens)} bases") if lens else ""
    look.fmt(fmt, f"{fmt}{span}",
             "Each read is four lines: its name, its bases, a +, and a quality letter per base."
             if is_fq else "Each sequence is a > line naming it, then its bases.")
    if recs:
        look.fact("GC in these", f"{np.mean([r['gc'] for r in recs]):.0%}")
    look.records(f"{'Last' if end == 'tail' else 'First'} {len(recs)} {'reads' if is_fq else 'sequences'}",
                 recs, start=0 if end == "head" else None)


# ---------------------------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------------------------

def vcf_file(look: Look, path: str, end: str, n: int) -> None:
    """A VCF: its meta lines counted, the samples named, the first or last variants."""
    if path.lower().endswith(".bcf"):
        look.fmt("BCF (binary VCF)", what="Binary VCF: it needs bcftools or pysam to read.")
        return plain_or_binary(look, path, end, n)
    meta, header, rows = [], None, []
    gz = _is_gz(path)
    got = 0
    with (gzip.open(path, "rb") if gz else open(path, "rb")) as fh:
        for raw in fh:
            got += len(raw)
            s = raw.decode("utf-8", "replace").rstrip("\r\n")
            if s.startswith("##"):
                if len(meta) < 5000:
                    meta.append(s)
                continue
            if s.startswith("#CHROM"):
                header = s[1:].split("\t")
                if end == "tail":
                    break
                continue
            rows.append(s.split("\t"))
            if len(rows) >= n or got > (8 << 20):
                break
    look.read(got)
    if end == "tail":
        rows = [t.split("\t") for t in tail_lines(path, n, look) if not t.startswith("#")]
    header = header or ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"]
    samples = header[9:]
    contigs = sum(1 for m in meta if m.startswith("##contig"))
    look.fmt("VCF variants", f"VCF: {len(samples)} sample{'s' if len(samples) != 1 else ''}",
             "Meta lines (##) describe the fields; then one variant per line: chromosome, "
             "position, alleles, quality, filters, INFO, and a genotype column per sample.")
    look.fact("Meta lines", len(meta)).fact("Contigs", contigs or None)
    if samples:
        look.fact("Samples", ", ".join(samples[:8]) + (f" … ({len(samples)})" if len(samples) > 8 else ""))
    fileformat = next((m.split("=", 1)[1] for m in meta if m.startswith("##fileformat")), None)
    look.fact("Version", fileformat)
    cols = header[:9] + samples[:6]
    look.table(f"{'Last' if end == 'tail' else 'First'} {len(rows)} variants", cols,
               [_as_cells([r[:len(cols)]])[0] for r in rows], start=0 if end == "head" else None)
    if meta:
        look.text("Meta lines", meta[:30], note=f"the first 30 of {len(meta)}" if len(meta) > 30 else None)


# ---------------------------------------------------------------------------------------------
# Matrix Market (10x mtx triples)
# ---------------------------------------------------------------------------------------------

def _mtx_files(path: str) -> dict:
    if os.path.isfile(path):
        d = os.path.dirname(path)
        out = {"matrix": path}
    else:
        d, out = path, {}
    for f in sorted(os.listdir(d)):
        low = f.lower()
        if low.startswith("matrix.mtx") and "matrix" not in out:
            out["matrix"] = os.path.join(d, f)
        elif low.startswith("barcodes"):
            out["barcodes"] = os.path.join(d, f)
        elif low.startswith(("features", "genes")):
            out["features"] = os.path.join(d, f)
    return out


def mtx(look: Look, path: str, end: str, n: int) -> None:
    """Matrix Market: the dimensions, the barcodes and features, and the first or last cells'
    counts as a corner of the matrix."""
    fs = _mtx_files(path)
    m = fs.get("matrix")
    if not m:
        raise HTTPError(404, "no matrix.mtx here")
    lines, comments = head_lines(m, 2, look=look, skip_comments=False)
    banner = lines[0] if lines else ""
    # dims: the first line that is not a comment
    dims = None
    body_head, _ = head_lines(m, 4 + 50, look=None)
    for s in body_head:
        if not s.startswith("%"):
            dims = [int(x) for x in s.split()[:3]]
            break
    if not dims:
        raise HTTPError(400, "no dimension line in this Matrix Market file")
    n_feat, n_cells, nnz = dims
    look.fmt("Matrix Market (10x)", f"Matrix Market: {n_cells:,} cells × {n_feat:,} features",
             "Only the non-zero counts are written, one per line as feature, cell, count; the "
             "cells' barcodes and the features' names are in their own files.")
    look.fact("Cells", f"{n_cells:,}").fact("Features", f"{n_feat:,}").fact("Non-zero", f"{nnz:,}")
    look.fact("Filled", f"{nnz / max(n_feat * n_cells, 1):.2%}").fact("Banner", banner[2:] if banner.startswith("%%") else banner)
    barcodes = features = None
    if fs.get("barcodes"):
        bl, _ = head_lines(fs["barcodes"], n, look=look) if end == "head" else (tail_lines(fs["barcodes"], n, look), None)
        barcodes = bl
    if fs.get("features"):
        fl, _ = head_lines(fs["features"], 50000, max_bytes=8 << 20, look=look)
        features = [x.split("\t") for x in fl]
    # entries: the first (or last) cells' non-zero counts
    want = set(range(1, n + 1)) if end == "head" else set(range(n_cells - n + 1, n_cells + 1))
    trip = []
    if end == "head":
        got = 0
        gz = _is_gz(m)
        with (gzip.open(m, "rb") if gz else open(m, "rb")) as fh:
            past_dims = False
            for raw in fh:
                got += len(raw)
                s = raw.decode("ascii", "replace")
                if s.startswith("%"):
                    continue
                if not past_dims:
                    past_dims = True
                    continue
                p = s.split()
                if len(p) < 2:
                    continue
                f_, c_ = int(p[0]), int(p[1])
                if c_ in want:
                    trip.append((f_, c_, float(p[2]) if len(p) > 2 else 1.0))
                elif trip and c_ > max(want):
                    break                         # entries are written cell by cell
                if got > (64 << 20):
                    look.note("Stopped after 64 MB of entries: the cells may not be written in order.")
                    break
        look.read(got)
    else:
        for s in tail_lines(m, 20000, look):
            p = s.split()
            if len(p) >= 2 and not s.startswith("%"):
                if int(p[1]) in want:
                    trip.append((int(p[0]), int(p[1]), float(p[2]) if len(p) > 2 else 1.0))
    if trip:
        cells = sorted(want)
        ci = {c: i for i, c in enumerate(cells)}
        fsum: dict = collections.Counter()
        for f_, c_, v in trip:
            fsum[f_] += v
        top = sorted(fsum, key=lambda k: -fsum[k])[:12]
        fi = {f_: j for j, f_ in enumerate(top)}
        vals = np.zeros((len(cells), len(top)))
        tot = np.zeros(len(cells))
        det = np.zeros(len(cells), int)
        for f_, c_, v in trip:
            tot[ci[c_]] += v
            det[ci[c_]] += 1
            if f_ in fi:
                vals[ci[c_], fi[f_]] = v
        names = [(features[f_ - 1][1] if features and f_ - 1 < len(features) and len(features[f_ - 1]) > 1
                  else features[f_ - 1][0] if features and f_ - 1 < len(features) else f"feature {f_}")
                 for f_ in top]
        labels = [(barcodes[i] if barcodes and i < len(barcodes) else f"cell {c}") for i, c in enumerate(cells)]
        look.matrix(f"Counts: {'first' if end == 'head' else 'last'} {len(cells)} cells, the {len(top)} "
                    f"features with most counts in them", labels, names, vals,
                    start=cells[0] - 1, extra={"total": tot.tolist(), "features": det.tolist()},
                    integers=bool(np.all(vals == np.round(vals))))
    if features:
        rows = features[:n] if end == "head" else features[-n:]
        width = max(len(r) for r in rows) if rows else 0
        look.table(f"Features, {'first' if end == 'head' else 'last'} {len(rows)}",
                   ["id", "name", "type"][:width] + [f"col{i}" for i in range(4, width + 1)],
                   [r + [None] * (width - len(r)) for r in rows],
                   start=0 if end == "head" else len(features) - len(rows))
        types = collections.Counter(r[2] for r in features if len(r) > 2)
        if len(types) > 1 or (types and "Gene Expression" not in types):
            look.fact("Feature types", ", ".join(f"{k}: {v:,}" for k, v in types.items()))


# ---------------------------------------------------------------------------------------------
# Parquet, Arrow, Excel
# ---------------------------------------------------------------------------------------------

def _arrow_rows(tbl) -> tuple:
    cols = tbl.column_names
    data = tbl.to_pylist()
    return cols, [[r.get(c) for c in cols] for r in data]


def _rg_bytes(md, rg: int) -> int:
    """The bytes a row group takes in the file (compressed), as its footer says."""
    g = md.row_group(rg)
    try:
        return sum(g.column(i).total_compressed_size for i in range(g.num_columns))
    except Exception:
        return g.total_byte_size


def parquet_window(path: str, end: str, n: int, look: Look = None, columns=None) -> tuple:
    """(columns, rows, total, types, start) of the first or last `n` rows of a Parquet file,
    read from its first or last row groups only."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    md = pf.metadata
    total = md.num_rows
    schema = pf.schema_arrow
    cols = [c for c in (columns or schema.names) if c in schema.names]
    types = [str(schema.field(c).type) for c in cols]
    if total == 0 or md.num_row_groups == 0:
        return cols, [], total, types, 0
    if end == "head":
        rows = []
        for rg in range(md.num_row_groups):
            for b in pf.iter_batches(batch_size=n, row_groups=[rg], columns=cols, use_threads=False):
                rows.extend(b.to_pylist()[:n - len(rows)])
                if len(rows) >= n:
                    break
            if look is not None:
                look.read(_rg_bytes(md, rg))
            if len(rows) >= n:
                break
        start = 0
    else:
        q = collections.deque(maxlen=n)
        got = 0
        for rg in range(md.num_row_groups - 1, -1, -1):
            part = []
            for b in pf.iter_batches(batch_size=max(n, 1024), row_groups=[rg], columns=cols, use_threads=False):
                part.extend(b.to_pylist())
            if look is not None:
                look.read(_rg_bytes(md, rg))
            for r in reversed(part):
                q.appendleft(r)
                if len(q) >= n:
                    break
            got += len(part)
            if len(q) >= n:
                break
        rows, start = list(q), total - len(q)
    return cols, [[r.get(c) for c in cols] for r in rows], total, types, start


def parquet_file(look: Look, path: str, end: str, n: int) -> None:
    """Parquet: schema, rows and row groups from the footer; the first rows from the first row
    group, the last from the last."""
    import pyarrow.parquet as pq
    if os.path.isdir(path):                                      # a dataset of part files
        parts = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(path) for f in fs if f.endswith(".parquet"))
        if not parts:
            raise HTTPError(404, "no Parquet files in this folder")
        look.fact("Part files", len(parts))
        path = parts[0] if end == "head" else parts[-1]
    md = pq.ParquetFile(path).metadata
    total = md.num_rows
    look.fmt("Parquet table", f"Parquet: {total:,} rows × {md.num_columns} columns",
             "A table stored by column, in row groups; its footer says what each holds, so the "
             "first and last rows are read without the rest.")
    look.fact("Rows", f"{total:,}").fact("Columns", md.num_columns).fact("Row groups", md.num_row_groups)
    created = md.created_by
    look.fact("Written by", created.split(" (")[0] if created else None)
    cols, rows, total, types, start = parquet_window(path, end, n, look)
    look.table(f"{'First' if end == 'head' else 'Last'} {len(rows)} rows", cols, rows, start=start,
               total=total, types=types)


def arrow_file(look: Look, path: str, end: str, n: int) -> None:
    import pyarrow as pa
    import pyarrow.ipc as ipc
    try:
        rd = ipc.open_file(path)
        nb = rd.num_record_batches
        look.fmt("Arrow IPC (file)", f"Arrow IPC: {nb} record batches",
                 "Columns in record batches, read without conversion.")
        if nb == 0:
            return
        if end == "head":
            b = rd.get_batch(0).slice(0, n)
            start = 0
        else:
            b = rd.get_batch(nb - 1)
            b = b.slice(max(0, b.num_rows - n))
            start = None
        look.read(b.nbytes)
    except pa.ArrowInvalid:
        with open(path, "rb") as fh:
            rd = ipc.open_stream(fh)
            look.fmt("Arrow IPC (stream)", "Arrow IPC stream", "Columns in record batches, as a stream.")
            q = collections.deque(maxlen=n)
            for b in rd:
                for r in b.to_pylist():
                    q.append(r)
                if end == "head" and len(q) >= n:
                    break
            rows = list(q)[:n] if end == "head" else list(q)
            cols = list(rows[0].keys()) if rows else []
            look.table(f"{'First' if end == 'head' else 'Last'} {len(rows)} rows", cols,
                       [[r.get(c) for c in cols] for r in rows])
            return
    cols = b.schema.names
    look.fact("Columns", len(cols))
    look.table(f"{'First' if end == 'head' else 'Last'} {b.num_rows} rows", cols,
               [[r.get(c) for c in cols] for r in b.to_pylist()], start=start,
               types=[str(b.schema.field(i).type) for i in range(len(cols))])


def excel_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    """A workbook: its sheets with their size, and the first or last rows of one."""
    try:
        import openpyxl
    except ImportError:
        raise HTTPError(501, "reading Excel needs openpyxl (pip install openpyxl)")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        names = wb.sheetnames
        ws = wb[part] if part and part in names else wb[names[0]]
        look.fmt("Excel workbook", f"Excel: {len(names)} sheet{'s' if len(names) != 1 else ''}",
                 "Sheets of rows and columns; the first row of a sheet usually names its columns.")
        look.parts("Sheet", names, ws.title)
        look.keys("Sheets", [{"name": s, "type": f"{wb[s].max_row or 0:,} rows × {wb[s].max_column or 0} columns"}
                             for s in names[:50]])
        it = ws.iter_rows(values_only=True)
        header = next(it, None) or ()
        header = [str(h) if h is not None else f"column {i + 1}" for i, h in enumerate(header)]
        if end == "head":
            rows = []
            for r in it:
                rows.append(list(r))
                if len(rows) >= n:
                    break
            start = 0
        else:
            q = collections.deque(maxlen=n)
            for r in it:
                q.append(list(r))
            rows, start = list(q), None
        look.fact("Sheet shown", ws.title)
        width = len(header)
        look.table(f"{ws.title}: {'first' if end == 'head' else 'last'} {len(rows)} rows", header,
                   [r[:width] + [None] * (width - len(r)) for r in rows], start=start)
    finally:
        wb.close()
    look.read(os.path.getsize(path))


# ---------------------------------------------------------------------------------------------
# Everything else
# ---------------------------------------------------------------------------------------------

def jsonl_file(look: Look, path: str, end: str, n: int) -> None:
    """One JSON record per line (a journal, a log): the records as a table of their keys."""
    lines = head_lines(path, n, look=look)[0] if end == "head" else tail_lines(path, n, look)
    recs, bad = [], 0
    for s in lines:
        if not s.strip():
            continue
        try:
            r = json.loads(s)
        except ValueError:
            bad += 1
            continue
        recs.append(r if isinstance(r, dict) else {"value": r})
    if not recs:
        return plain_or_binary(look, path, end, n)
    cols = list(dict.fromkeys(k for r in recs for k in r))[:40]
    look.fmt("JSON lines", f"JSON lines: {len(cols)} fields", "One JSON record per line.")
    look.table(f"{'First' if end == 'head' else 'Last'} {len(recs)} records", cols,
               [[(json.dumps(r.get(c), default=str) if isinstance(r.get(c), (dict, list)) else r.get(c))
                 for c in cols] for r in recs], start=0 if end == "head" else None)
    if bad:
        look.note(f"{bad} line{'s' if bad != 1 else ''} were not JSON.")


def json_file(look: Look, path: str, end: str, n: int) -> None:
    size = os.path.getsize(path)
    if size <= (4 << 20):
        with open(path, "rb") as fh:
            raw = fh.read()
        look.read(len(raw))
        try:
            obj = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            return plain_or_binary(look, path, end, n)
        text = json.dumps(obj, indent=2, ensure_ascii=False, default=str).splitlines()
        look.fmt("JSON", f"JSON: {type(obj).__name__}{f' of {len(obj):,}' if hasattr(obj, '__len__') else ''}",
                 "Nested names and values.")
        if isinstance(obj, dict):
            look.keys("Keys", [{"name": k, "type": type(v).__name__,
                                "value": v if isinstance(v, (int, float, str, bool)) or v is None else None}
                               for k, v in list(obj.items())[:60]])
        shown = text[:max(n * 4, 40)] if end == "head" else text[-max(n * 4, 40):]
        look.text("As written" if end == "head" else "The end", shown,
                  first=1 if end == "head" else len(text) - len(shown) + 1)
        return
    plain_or_binary(look, path, end, n)


def zip_file(look: Look, path: str, end: str, n: int) -> None:
    import zipfile
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
    look.read(min(os.path.getsize(path), 1 << 20))
    look.fmt("Zip archive", f"Zip: {len(infos):,} entries", "Files packed together; the listing is read "
                                                            "from the end of the archive.")
    sel = infos[:n] if end == "head" else infos[-n:]
    look.files("Entries", [{"name": i.filename, "size": i.file_size, "packed": i.compress_size}
                           for i in sel])




def bam_file(look: Look, path: str, end: str, n: int, part=None) -> None:
    """A BAM through GEMINGA's own reader (header, references, head, tail from the last blocks,
    regions with an index); CRAM is named and left alone — it needs the reference genome."""
    if path.lower().endswith(".cram"):
        look.fmt("CRAM alignments", what="Alignments compressed against a reference genome: reading "
                 "them needs samtools or pysam and the reference.")
        return
    from . import genome
    genome.local(look, path, end, n, part)


def _npy_header(fh):
    """(shape, dtype, fortran order, header length) of a .npy stream, without reading its data."""
    v = np.lib.format.read_magic(fh)
    if v == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
    else:
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
    return shape, dtype, fortran, fh.tell()


def npy_file(look: Look, path: str, end: str, n: int) -> None:
    """A NumPy array: its shape and type from the header, and its first or last rows — read
    through a memory map, never unpickled."""
    import zipfile
    if path.lower().endswith(".npz"):
        with zipfile.ZipFile(path) as z:
            items = []
            for info in z.infolist()[:200]:
                try:
                    with z.open(info) as fh:
                        shape, dtype, _, _ = _npy_header(fh)
                    items.append({"name": info.filename.removesuffix(".npy"),
                                  "type": f"{' × '.join(map(str, shape)) or 'scalar'} {dtype}"})
                except Exception:
                    items.append({"name": info.filename, "type": "not an array"})
        look.read(min(os.path.getsize(path), 1 << 20))
        look.fmt("NumPy arrays (npz)", f"NumPy npz: {len(items)} arrays", "Several named arrays, zipped.")
        look.keys("Arrays", items)
        return
    with open(path, "rb") as fh:
        shape, dtype, fortran, off = _npy_header(fh)
    look.read(off)
    look.fmt("NumPy array", f"NumPy array: {' × '.join(f'{s:,}' for s in shape) or 'scalar'} {dtype}",
             "One array of numbers, as NumPy writes it.")
    look.fact("Shape", " × ".join(map(str, shape)) or "scalar").fact("Type", str(dtype))
    if dtype.hasobject:
        look.note("This array holds Python objects, which only unpickling can read — and unpickling "
                  "a file runs whatever code it carries, so it is not opened here.")
        return
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.ndim == 0:
        look.text("Value", [repr(a[()])])
        return
    total = a.shape[0]
    s0, s1 = (0, min(n, total)) if end == "head" else (max(0, total - n), total)
    block = np.asarray(a[s0:s1])
    look.read(block.nbytes)
    if block.dtype.names:
        cols = list(block.dtype.names)
        look.table(f"{'First' if end == 'head' else 'Last'} {len(block)} of {total:,}", cols,
                   [[r[c] for c in cols] for r in block], start=s0, total=total)
    elif block.ndim == 1:
        look.table(f"{'First' if end == 'head' else 'Last'} {len(block)} of {total:,}", ["value"],
                   [[v] for v in block.tolist()], start=s0, total=total)
    else:
        flat = block.reshape(block.shape[0], -1)[:, :24]
        look.matrix(f"{'First' if end == 'head' else 'Last'} {len(block)} rows of {total:,}",
                    list(range(s0, s1)), list(range(flat.shape[1])), flat, start=s0,
                    integers=flat.dtype.kind in "iub", row_label="row", col_label="column")


def rds_file(look: Look, path: str, end: str, n: int) -> None:
    look.fmt("R object (RDS / RData)", what="An R object, serialised: only R reads it. For a "
             "Seurat object, convert it once — SeuratDisk::Convert(…, dest = \"h5ad\") or "
             "zellkonverter — and look inside the h5ad.")
    with open(path, "rb") as fh:
        head = fh.read(16)
    look.read(16)
    look.fact("Compressed", {b"\x1f\x8b": "gzip", b"BZ": "bzip2", b"\xfd7": "xz"}.get(head[:2], "no"))


def plain_or_binary(look: Look, path: str, end: str, n: int) -> None:
    """The first or last lines of text; for binary, the first or last bytes in hex."""
    size = os.path.getsize(path)
    gz = _is_gz(path)
    with (gzip.open(path, "rb") if gz else open(path, "rb")) as fh:
        sample = fh.read(8192)
    textual = bool(sample) and sample.count(b"\x00") == 0 and \
        sum(32 <= b < 127 or b in (9, 10, 13) for b in sample[:4096]) > 0.9 * min(len(sample), 4096)
    if textual:
        if end == "head":
            lines, _ = head_lines(path, n, look=look)
            first = 1
        else:
            lines = tail_lines(path, n, look)
            first = None
        look.fmt(look.d["format"] or "Text", look.d["title"] or f"Text{' (gzipped)' if gz else ''}",
                 look.d["what"] or "Lines of text.")
        look.text(f"{'First' if end == 'head' else 'Last'} {len(lines)} lines", lines, first=first)
        return
    with open(path, "rb") as fh:
        if end == "tail":
            fh.seek(max(0, size - 512))
        raw = fh.read(512)
    look.read(len(raw))
    off = 0 if end == "head" else max(0, size - 512)
    hexl = []
    for i in range(0, len(raw), 16):
        chunk = raw[i:i + 16]
        hexl.append(f"{off + i:08x}  {' '.join(f'{b:02x}' for b in chunk):<47}  "
                    f"{''.join(chr(b) if 32 <= b < 127 else '.' for b in chunk)}")
    look.fmt(look.d["format"] or "Binary", look.d["title"] or "Binary data",
             look.d["what"] or "Not text: its bytes, in hexadecimal and as characters.")
    look.text(f"{'First' if end == 'head' else 'Last'} {len(raw)} bytes", hexl)
