"""`geminga-peek` — head and tail for datasets, in the terminal.

    geminga-peek sample.h5ad                 the first 10 cells: obs, var, a corner of X
    geminga-peek -t -n 5 chip.gef            the last 5 records of a Stereo-seq chip
    geminga-peek --part prot pbmc.h5mu       one modality of a MuData file
    geminga-peek https://host/x/file.h5ad    a file on a server, read where it sits
    geminga-peek SRR1234567                  the first file of an accession
    geminga-peek --json file                 what the web page gets, as JSON

The same looks as the interface's Look inside screen, without a server: pictures are left out
(their size is said), everything else is printed as text, sized to the terminal.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import textwrap


class _Here:
    """Any path this user can read: the terminal has no folder roots."""

    class roots:  # noqa: N801 - mimics Session.roots
        roots = [os.path.abspath(os.sep)]

        @staticmethod
        def resolve(path, must_exist=True):
            p = os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))
            if must_exist and not os.path.exists(p):
                from ..web import HTTPError
                raise HTTPError(404, f"{path} does not exist")
            return p

        @staticmethod
        def allowed(real):
            return True


def _cell(v, width: int) -> str:
    if v is None:
        s = "—"
    elif isinstance(v, float):
        s = f"{v:.6g}"
    else:
        s = str(v)
    s = s.replace("\n", " ")
    return s if len(s) <= width else s[:width - 1] + "…"


def _grid(header: list, rows: list, width: int, numeric=None, keep_last: int = 0) -> list:
    """Rows of text, columns aligned, as many columns as fit the terminal; the last `keep_last`
    columns (a matrix's totals) are kept whatever is dropped before them."""
    cols = [[_cell(h, 24)] + [_cell(r[j] if j < len(r) else None, 24) for r in rows] for j, h in enumerate(header)]
    widths = [max(len(x) for x in c) for c in cols]
    n = len(header)
    tail = list(range(n - keep_last, n)) if keep_last else []
    budget = width - sum(widths[j] + 2 for j in tail)
    keep, used = [], 0
    for j in range(n - keep_last):
        if used + widths[j] + 2 > budget and keep:
            break
        used += widths[j] + 2
        keep.append(j)
    dropped = n - keep_last - len(keep)
    order = keep + tail
    out = []
    for i in range(len(rows) + 1):
        parts = []
        for j in order:
            x = cols[j][i]
            right = numeric[j] if numeric else (i > 0 and _isnum(rows[i - 1][j] if j < len(rows[i - 1]) else None))
            parts.append(x.rjust(widths[j]) if right else x.ljust(widths[j]))
        out.append("  ".join(parts).rstrip())
    if dropped:
        out.append(f"  ({dropped} more column{'s' if dropped != 1 else ''} not shown: widen the terminal, or --json)")
    return out


def _isnum(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def render(d: dict, width: int = 100) -> str:
    out = [d.get("title") or d.get("name", ""), "=" * min(width, len(d.get("title") or "") or 10)]
    if d.get("what"):
        out += textwrap.wrap(d["what"], width)
    src = d.get("url") or d.get("path")
    read = d.get("read_bytes")
    from . import human
    out.append(f"{src}  ({human(read)} read in {d.get('seconds', 0):.2f} s)" if read is not None else str(src))
    facts = d.get("facts") or []
    if facts:
        out.append("")
        lw = max(len(k) for k, _ in facts)
        out += [f"  {k.ljust(lw)}  {v}" for k, v in facts]
    if d.get("parts"):
        p = d["parts"]
        out.append(f"\n  {p['label']}: {', '.join(('[' + o + ']') if o == p['value'] else o for o in p['options'])}"
                   f"   (--part to choose)")
    for n in d.get("notes") or []:
        out += [""] + textwrap.wrap(n, width, initial_indent="  note: ", subsequent_indent="        ")
    for b in d.get("blocks") or []:
        t = b["type"]
        out += ["", f"── {b['title']}" + (f"  ({b['note']})" if b.get("note") else "")]
        if t == "table":
            hdr = list(b["columns"])
            rows = [list(r) for r in b["rows"]]
            if b.get("index"):
                hdr = [b.get("index_name") or "name"] + hdr
                rows = [[ix] + r for ix, r in zip(b["index"], rows)]
            if b.get("window", True):
                start = b.get("start")
                hdr = ["#"] + hdr
                rows = [[(start + i) if start is not None else f"-{len(rows) - i}"] + r for i, r in enumerate(rows)]
            out += _grid(hdr, rows, width)
        elif t == "matrix":
            extras = list((b.get("extra") or {}).items())
            hdr = [f"{b.get('row_label', 'row')} × {b.get('col_label', 'col')}"] + [_cell(c, 14) for c in b["cols"]] + [k for k, _ in extras]
            rows = []
            for i, lab in enumerate(b["rows"]):
                vals = ["·" if not v else v for v in (b["values"][i] if i < len(b["values"]) else [])]
                rows.append([lab] + vals + [x[i] for _, x in extras])
            out += _grid(hdr, rows, width, numeric=[False] + [True] * (len(hdr) - 1), keep_last=len(extras))
        elif t == "text":
            first = b.get("first")
            n = len(b["lines"])
            for i, line in enumerate(b["lines"]):
                no = str(first + i) if first else f"-{n - i}"
                out.append(f"{no.rjust(6)}  {line[:width - 8]}")
        elif t == "records":
            for r in b["records"]:
                out.append(f"  {r['name']}  ({r.get('length')} bases, GC {round(100 * r.get('gc', 0))}%)")
                out += textwrap.wrap(r["seq"], width - 4, initial_indent="    ", subsequent_indent="    ")
                q = r.get("qual")
                if q and q != "*":
                    vals = [ord(c) - 33 for c in q.rstrip("…")]
                    if vals:
                        out.append(f"    quality: mean {sum(vals) / len(vals):.0f}, min {min(vals)}")
        elif t in ("keys", "tree"):
            for it in b["items"]:
                pad = "  " * int(it.get("depth", 0) or 0)
                val = it.get("value") if it.get("value") is not None else it.get("type", "")
                out.append(f"  {pad}{it['name']}  {val}")
        elif t == "files":
            out += _grid(["name", "kind", "size", "modified"],
                         [[e["name"], e.get("kind"), human(e["size"]) if e.get("size") is not None else "", e.get("modified", "")]
                          for e in b["entries"]], width)
        elif t == "image":
            shape = b.get("shape") or []
            out.append(f"  (a picture, {' × '.join(map(str, shape[:2][::-1]))} pixels: open it on the Look inside screen)")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="geminga-peek", description="The first or last records of a dataset, "
                                 "shaped to what it is: single-cell, CITE-seq, spatial, tables, reads, images.",
                                 epilog=__doc__.split("\n\n", 1)[1].split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="a file or folder, an http(s):// or ftp:// URL, or an accession")
    ap.add_argument("-t", "--tail", action="store_true", help="the last records instead of the first")
    ap.add_argument("-n", type=int, default=10, help="how many records (1 to 200; default 10)")
    ap.add_argument("--part", help="a part to look at: a bin level (bin50), a modality (prot), a sheet, a channel")
    ap.add_argument("--json", action="store_true", help="print what the web page gets, as JSON")
    a = ap.parse_args(argv)
    from . import peek
    from ..web import HTTPError
    try:
        d = peek(_Here(), a.target, "tail" if a.tail else "head", a.n, a.part)
    except HTTPError as e:
        print(f"geminga-peek: {e.message}", file=sys.stderr)
        return 1
    try:
        if a.json:
            print(json.dumps(d))
        else:
            width = max(60, min(shutil.get_terminal_size((120, 40)).columns, 200))
            print(render(d, width))
        sys.stdout.flush()
    except BrokenPipeError:                 # `geminga-peek x | head`: the reader had enough
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
    return 0


if __name__ == "__main__":
    sys.exit(main())
