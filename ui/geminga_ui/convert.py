"""Tables GEMINGA cannot navigate, made into one it can: CSV, TSV and Arrow IPC to Parquet.

A delimited text file has no row groups, no footer statistics and no types; an Arrow IPC file
streams but cannot be windowed. Written once as Parquet beside the source — streamed block by
block, inside a lease, never holding the table — either becomes a dataset the rows screen pages
through, finds values in by row group, and prices before it reads.

Types are inferred from the first block. When a later block disagrees (a column of integers
that turns out to hold `1.5`, or `NA`), the conversion starts again with that column widened —
to a float when the values are numbers, to text otherwise — and the result says which columns
were widened. The output is written under a temporary name and moved into place at the end, so
a cancelled or failed conversion leaves nothing half-written behind.
"""
from __future__ import annotations

import gzip
import os
import re
import time
from typing import Optional

from .web import HTTPError

__all__ = ["CONVERTIBLE", "convertible", "target_for", "to_parquet", "plan"]

#: what can be converted, by how its name ends
CONVERTIBLE = (".csv", ".tsv", ".tab", ".csv.gz", ".tsv.gz", ".arrow", ".feather", ".ipc")
_TEXT = (".csv", ".tsv", ".tab", ".csv.gz", ".tsv.gz")
_ERR_COL = re.compile(r"In CSV column #(\d+): .*?conversion error to (\w+)", re.I | re.S)


def convertible(path: str) -> bool:
    return str(path).lower().endswith(CONVERTIBLE)


def _stem(path: str) -> str:
    low = path.lower()
    for ext in sorted(CONVERTIBLE, key=len, reverse=True):
        if low.endswith(ext):
            return path[: -len(ext)]
    return os.path.splitext(path)[0]


def target_for(path: str) -> str:
    """The Parquet file beside the source: `cells.csv.gz` -> `cells.parquet`."""
    return _stem(path) + ".parquet"


def plan(session, path: str, out: Optional[str] = None, block: Optional[int] = None) -> dict:
    """What a conversion would do: the source, the target and whether it exists already, the
    delimiter, and the memory one block of it takes."""
    src = session.roots.resolve(path)
    if not convertible(src):
        raise HTTPError(400, f"{os.path.basename(src)} is not a CSV, TSV or Arrow IPC file")
    dst = session.roots.resolve(out, must_exist=False) if out else target_for(src)
    if not session.roots.allowed(os.path.realpath(os.path.dirname(dst) or ".")):
        raise HTTPError(403, f"{dst} is outside the folders this interface may write to")
    block = int(min(max(int(block), 64 << 10), 64 << 20)) if block else _block_bytes(session)
    return {"source": src, "out": dst, "exists": os.path.exists(dst), "bytes": os.path.getsize(src),
            "kind": "text" if src.lower().endswith(_TEXT) else "arrow",
            "delimiter": _delimiter(src) if src.lower().endswith(_TEXT) else None,
            "block_bytes": block, "peak_bytes": block * 4}


def _block_bytes(session) -> int:
    """A block a quarter of what the workspace has free, between 1 MB and 64 MB."""
    free = int(session.ws.budget.available("ram"))
    return int(max(1 << 20, min(64 << 20, free // 16)))


def _delimiter(path: str) -> str:
    low = path.lower()
    if low.endswith((".tsv", ".tsv.gz", ".tab")):
        return "\t"
    opener = gzip.open if low.endswith(".gz") else open
    try:
        with opener(path, "rt", errors="replace") as fh:
            head = fh.readline()
    except OSError:
        return ","
    counts = {d: head.count(d) for d in (",", "\t", ";", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] else ","


class _Counting:
    """A binary file that counts what has been read from it (for progress)."""

    def __init__(self, fh):
        self.fh, self.n = fh, 0

    def read(self, size=-1):
        b = self.fh.read(size)
        self.n += len(b)
        return b

    def __getattr__(self, name):
        return getattr(self.fh, name)


def to_parquet(session, path: str, out: Optional[str] = None, overwrite: bool = False,
               job=None, block: Optional[int] = None) -> dict:
    """Write `path` as Parquet (default: beside it), streamed in blocks inside a lease of the
    workspace's free memory. Returns what was written."""
    import pyarrow as pa
    from geminga.formats import ParquetSink
    from geminga.view import _Hold
    p = plan(session, path, out, block)
    src, dst = p["source"], p["out"]
    if os.path.exists(dst) and not overwrite:
        raise HTTPError(409, f"{dst} exists; tick overwrite to replace it")
    tmp = dst + ".partial"
    block = p["block_bytes"]
    t0 = time.perf_counter()
    widened: dict = {}
    names: list = []                                       # the header, once read
    total = max(int(p["bytes"]), 1)
    with _Hold(session.ws.budget, "ram", p["peak_bytes"]):
        for attempt in range(12):
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
                sink = ParquetSink(tmp, compression="zstd")
                rows = groups = 0
                try:
                    if p["kind"] == "text":
                        batches = _csv_batches(src, p["delimiter"], block, widened, names)
                    else:
                        batches = _ipc_batches(src, block, session)
                    for b, done in batches:
                        if job is not None:
                            job.check()                   # a cancel stops between blocks
                        sink.write(b)
                        rows += b.num_rows
                        groups += 1
                        if job is not None:
                            job.step(min(0.99, done / total), f"{rows:,} rows written")
                finally:
                    sink.close()
                break
            except pa.ArrowInvalid as e:
                m = _ERR_COL.search(str(e))
                if not m or attempt == 11:
                    _drop(tmp)
                    raise HTTPError(422, f"{os.path.basename(src)} could not be read as a table: {e}")
                col, typ = int(m.group(1)), m.group(2).lower()
                widened[col] = "float64" if typ.startswith(("int", "uint")) and _numeric(str(e)) else "string"
                if job is not None:
                    job.step(None, f"a column needs a wider type; starting again ({len(widened)} widened)")
            except BaseException:
                _drop(tmp)
                raise
    os.replace(tmp, dst)
    import pyarrow.parquet as pq
    meta = pq.read_metadata(dst)
    names = [meta.schema.column(i).name for i in range(meta.num_columns)]
    return {"source": src, "out": dst, "rows": int(meta.num_rows), "row_groups": int(meta.num_row_groups),
            "columns": names, "bytes": os.path.getsize(dst), "source_bytes": int(p["bytes"]),
            "widened": {names[c] if c < len(names) else str(c): t for c, t in widened.items()},
            "seconds": round(time.perf_counter() - t0, 3)}


def _drop(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _numeric(msg: str) -> bool:
    """Whether the value a conversion stumbled on is a number (so a float column holds it)."""
    m = re.search(r"invalid value '([^']*)'", msg)
    if not m:
        return False
    try:
        float(m.group(1))
        return True
    except ValueError:
        return False


def _csv_batches(src: str, delimiter: str, block: int, widened: dict, names: list):
    """(batch, bytes read so far) for a delimited text file, with the widened columns' types;
    `names` is filled with the header once it is read."""
    import pyarrow as pa
    import pyarrow.csv as pacsv
    raw = open(src, "rb")
    counting = _Counting(raw)
    fh = gzip.GzipFile(fileobj=counting) if src.lower().endswith(".gz") else counting
    try:
        types = {names[c]: getattr(pa, t)() for c, t in widened.items() if c < len(names)}
        reader = pacsv.open_csv(fh, read_options=pacsv.ReadOptions(block_size=int(block)),
                                parse_options=pacsv.ParseOptions(delimiter=delimiter),
                                convert_options=pacsv.ConvertOptions(column_types=types or None,
                                                                     strings_can_be_null=True))
        if not names:
            names.extend(reader.schema.names)
        for b in reader:
            yield b, counting.n
    finally:
        try:
            fh.close()
        finally:
            raw.close()


def _ipc_batches(src: str, block: int, session):
    """(batch, bytes so far) from an Arrow IPC file, pieces at most `block` bytes."""
    import geminga as g
    rd = g.ArrowIPCReader(src, chunk_bytes=int(block))
    done = 0
    try:
        for b in rd:
            done += int(b.nbytes)
            yield b, done
    finally:
        rd.close()
