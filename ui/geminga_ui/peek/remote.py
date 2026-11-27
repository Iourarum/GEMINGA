"""Looks inside a dataset where it sits: a URL (HTTP, HTTPS or FTP), or an accession that ENA,
SRA or GEO resolves to files. Only the bytes a look needs are read, with Range requests (FTP's
REST): the HDF5 metadata and the slices a single-cell or GEF look reads, a Parquet footer and
one row group, the first megabyte of a text file and, for its tail, the last half megabyte.

Nothing is downloaded. The end of a gzipped text file cannot be reached without reading all of
it — unless it is block-gzipped (BGZF, as VCF and fragment files are), whose last blocks decode
on their own.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import urllib.parse

from ..web import HTTPError
from . import Look, _call, human, reader_for

#: bytes read from the start of a text file
HEAD_BYTES = 1 << 20
#: bytes read from its end, for a tail
TAIL_BYTES = 512 << 10
#: decoded text kept from a gzipped head
GZ_TEXT = 8 << 20

_HDF5 = (".h5ad", ".h5", ".hdf5", ".gef", ".loom", ".h5mu", ".h5seurat", ".he5")
_PARQUET = (".parquet", ".pq")
_TIFF = (".ome.tiff", ".ome.tif", ".tiff", ".tif")
#: binary files whose first megabytes say what they hold
_HEAD_ONLY = (".bam", ".cram", ".npy", ".rds", ".rda", ".rdata")
#: zip-based files, whose directory is at the end: read whole, when small enough
_WHOLE = (".xlsx", ".xlsm", ".zip", ".npz")
#: the largest file read whole to look inside it
WHOLE_LIMIT = 32 << 20


def _name(url: str) -> tuple:
    """(file name, its extension without .gz, gzipped?) of a URL."""
    p = urllib.parse.urlparse(url).path
    name = os.path.basename(p.rstrip("/")) or p
    low = name.lower()
    gz = low.endswith((".gz", ".bgz"))
    if gz:
        low = low.rsplit(".", 1)[0]
    for ext in _TIFF + (".fastq", ".fasta"):
        if low.endswith(ext):
            return name, ext, gz
    return name, os.path.splitext(low)[1], gz


def _resolve(look: Look, acc: str, part) -> str:
    """The URL of one file of an accession (the one named by `part`, else the first), with the
    accession's files listed for the page to choose from."""
    from geminga import acquire
    try:
        plan = acquire.plan(acc, timeout=20)
    except Exception as e:
        raise HTTPError(502, f"could not resolve {acc}: {type(e).__name__}: {e}")
    files: dict = {}
    for r in plan.routes:
        scheme = r.url.split("://", 1)[0].lower() if "://" in r.url else ""
        if scheme not in ("http", "https", "ftp") or r.needs_auth:
            continue
        name = r.filename or os.path.basename(urllib.parse.urlparse(r.url).path)
        have = files.get(name)
        if have is None or (scheme == "https" and not have.url.startswith("https")):
            files[name] = r
    look.fact("Accession", acc).fact("Kind", plan.kind)
    if not files:
        look.fmt("Remote dataset", f"{acc}: nothing to read in place",
                 "None of the ways to reach these files can be read a slice at a time.")
        look.table("Routes", ["route", "file", "size", "needs"],
                   [[r.kind, r.filename or r.url, human(r.bytes) if r.bytes else None, r.tool or None]
                    for r in plan.routes], window=False)
        return ""
    names = sorted(files)
    chosen = part if part in files else names[0]
    look.parts("File", names, chosen)
    look.table(f"Files of {acc}", ["file", "size", "route"],
               [[nm, human(files[nm].bytes) if files[nm].bytes else None, files[nm].kind] for nm in names], window=False)
    return files[chosen].url


def check_url(url: str) -> None:
    """Refuse what a look must not read from the server's place on the network: anything but
    HTTP, HTTPS and FTP, and link-local addresses — where cloud machines keep their credentials
    (169.254.169.254) — however the name resolves."""
    import ipaddress
    import socket
    u = urllib.parse.urlparse(url)
    if u.scheme.lower() not in ("http", "https", "ftp"):
        raise HTTPError(400, f"only http, https and ftp addresses can be read in place, not {u.scheme or 'this'}")
    host = u.hostname or ""
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except OSError:
        return                                               # the read itself will say it cannot connect
    for a in addrs:
        try:
            ip = ipaddress.ip_address(a.split("%")[0])
        except ValueError:
            continue
        if ip.is_link_local:
            raise HTTPError(403, f"{host} is a link-local address, where machines keep their own "
                                 f"credentials: it is not read")


def peek_remote(session, target: str, end: str, n: int, part=None) -> dict:
    look = Look(target, "remote", end, n)
    look.d["remote"] = True
    url = target
    if "://" not in target:
        url = _resolve(look, target.strip().upper() if not target.lower().startswith("e-") else target, part)
        if not url:
            out = look.done()
            out.update(openable=False, remote=True)
            return out
        part = None
    check_url(url)
    from .genome import is_genomic
    if is_genomic(url):
        out = _genomic(look, url, end, n, part)
        if out is not None:
            return out
    from geminga.remote import RemoteFile
    try:
        rf = RemoteFile(url, block="256KB", cache="64MB", readahead=1, timeout=30)
    except Exception as e:
        raise HTTPError(502, f"cannot read {url} in place: {type(e).__name__}: {e}")
    name, ext, gz = _name(url)
    look.d["name"] = name
    look.d["url"] = url
    tmp = None
    try:
        look.fact("Size", human(rf.size)).fact("Server", urllib.parse.urlparse(url).netloc)
        head = rf.read(16)
        rf.seek(0)
        if head.startswith(b"\x89HDF\r\n\x1a\n") or (ext in _HDF5 and not gz):
            from . import cells
            cells.hdf5_auto(look, rf, end, n, part)
        elif head.startswith(b"PAR1") or ext in _PARQUET:
            from . import text
            cols, rows, total, types, start = text.parquet_window(rf, end, n)
            look.fmt("Parquet table", f"Parquet: {total:,} rows × {len(cols)} columns",
                     "A table stored by column; its footer says where each part is, so the first and "
                     "last rows are read without the rest.")
            look.table(f"{'First' if end == 'head' else 'Last'} {len(rows)} rows", cols, rows, start=start,
                       total=total, types=types)
        elif head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
            from . import pictures
            pictures.tiff_file(look, rf, end, n, part)
        elif gz and ext in _HDF5:
            look.fmt("Gzipped HDF5", f"{name}: compressed whole",
                     "An HDF5 file gzipped as one stream: nothing inside it can be reached without "
                     "unpacking it from the start, so it has to be downloaded first.")
        elif ext in _HEAD_ONLY or ext in _WHOLE:
            tmp = tempfile.mkdtemp(prefix="geminga-peek-")
            _binary(look, rf, tmp, ext, end, n, part)
        else:
            tmp = tempfile.mkdtemp(prefix="geminga-peek-")
            _text(look, rf, tmp, name, ext, gz, end, n, part)
    finally:
        look.d["read_bytes"] = rf.bytes_transferred
        rf.close()
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    look.note(f"Read where it sits with Range requests: {human(look.d['read_bytes'])} of "
              f"{human(rf.size)}, nothing downloaded.")
    out = look.done()
    out.update(openable=False, remote=True)
    return out


def _genomic(look: Look, url: str, end: str, n: int, part):
    """A VCF, BED, GFF or BAM where it sits, through GEMINGA's genomic readers: its index (found
    beside it) read whole, then only the blocks a region or a head or tail needs. None when it is
    not BGZF after all (the plain-text path takes it then)."""
    from geminga.genomics import BgzfError, open_genomic
    from . import genome
    try:
        f = open_genomic(url, journal=False)
    except ValueError as e:
        look.fmt("Genomic file", os.path.basename(url), str(e))
        out = look.done()
        out.update(openable=False, remote=True)
        return out
    except Exception as e:
        raise HTTPError(502, f"cannot read {url} in place: {type(e).__name__}: {e}")
    try:
        if f.__class__.__name__ != "BamFile" and not f.bgzf:
            return None
        name = os.path.basename(urllib.parse.urlparse(url).path)
        look.d["name"], look.d["url"] = name, url
        look.fact("Size", human(f.size)).fact("Server", urllib.parse.urlparse(url).netloc)
        genome.look_at(look, f, end, n, part)
        idx = f.index.nbytes if f.has_index and f._index is not None else 0
        look.d["read_bytes"] = f.stats().get("bytes_transferred", 0) + idx
        look.note(f"Read where it sits with Range requests: {human(look.d['read_bytes'])} of "
                  f"{human(f.size)}" + (f" (its index, {human(idx)}, included)" if idx else "")
                  + ", nothing downloaded.")
    except BgzfError as e:
        raise HTTPError(415, str(e))
    finally:
        f.close()
    out = look.done()
    out.update(openable=False, remote=True)
    return out


def _binary(look: Look, rf, tmp: str, ext: str, end: str, n: int, part) -> None:
    """A binary file looked at from a scratch copy of its head (BAM, NumPy, RDS) or of all of
    it (zip-based files, up to WHOLE_LIMIT)."""
    size = rf.size
    if ext in _WHOLE:
        if size > WHOLE_LIMIT:
            raise HTTPError(413, f"a {ext} file keeps its table of contents at its end, so looking "
                                 f"inside means reading it all ({human(size)}); GEMINGA does that only "
                                 f"up to {human(WHOLE_LIMIT)}. Fetch it first")
        data = rf.read(size)
    else:
        data = rf.read(min(size, 8 << 20))
    p = os.path.join(tmp, "peek" + ext)
    with open(p, "wb") as fh:
        fh.write(data)
    kind, fn = reader_for(p)
    _call(fn, look, p, end, n, part)


def _text(look: Look, rf, tmp: str, name: str, ext: str, gz: bool, end: str, n: int, part) -> None:
    """A text file's head (and tail) fetched by range, written to a scratch file the local
    readers then read as they would any other."""
    from geminga.acquire import _gunzip_prefix
    from . import text
    size = rf.size
    raw = rf.read(min(size, HEAD_BYTES))
    complete = len(raw) >= size
    if gz:
        data, done = _gunzip_prefix(raw, GZ_TEXT)
        complete = complete and done
    else:
        data = raw
    lines = data.decode("utf-8", "replace").split("\n")
    if not complete and len(lines) > 1:
        lines = lines[:-1]                                     # the last one is cut
    body = lines
    if end == "tail" and not complete:
        rf.seek(max(0, size - TAIL_BYTES))
        tail = rf.read(TAIL_BYTES)
        if gz:
            hit = text.bgzf_tail_bytes(tail)
            if hit is None:
                raise HTTPError(413, f"the end of a gzipped file can only be reached by reading all "
                                     f"of it from the start ({human(size)} compressed): look at its "
                                     f"head, or fetch it")
            tail = hit[0]
            look.note("The end of a block-gzipped file, read from its last blocks.")
        tl = tail.decode("utf-8", "replace").split("\n")
        tl = tl[1:]                                              # the first may be cut
        # the head's leading lines carry the header (column names, ## meta, the first read);
        # the reader then takes its tail from the end of this scratch file
        lead = 0
        while lead < len(lines) and lines[lead].startswith(("#", "%")):
            lead += 1
        keep = 4 if ext in (".fastq", ".fq") else lead + 1        # comments, then the column names
        body = lines[:keep] + tl
    elif not complete:
        look.note("A head read from the first megabyte" + (" of the decompressed stream." if gz else "."))
    local_ext = ext if ext else ".txt"
    p = os.path.join(tmp, "peek" + local_ext)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(body))
    kind, fn = reader_for(p)
    _call(fn, look, p, end, n, part)
    look.d["kind"] = kind
