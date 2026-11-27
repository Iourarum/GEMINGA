"""GEMINGA for language models: a small set of tools any model can call, with nothing else to
install and no server to run.

A model cannot read a 40 GB matrix, and should not try. What it can do well is *ask*: what is in
this folder, what does this file hold, show me ten rows, where did we look in it last week, does
this accession exist. This module is those questions as tools, in the three shapes the model
APIs take, plus the loop glue.

    import geminga as g
    box = g.llm.ToolBox(roots=["~/data"])            # the only folders a model may look in

    # OpenAI-compatible APIs (OpenAI, Gemini, Mistral, OpenRouter, Ollama, LM Studio, vLLM)
    r = client.chat.completions.create(model=..., messages=msgs, tools=box.tools("openai"))
    for call in r.choices[0].message.tool_calls or []:
        msgs.append(box.answer_openai(call))         # runs it, returns the tool message

    # Anthropic
    r = client.messages.create(model=..., system=box.system_prompt(), messages=msgs,
                               tools=box.tools("anthropic"), max_tokens=2000)
    msgs.append({"role": "user", "content": [box.answer_anthropic(b) for b in r.content
                                             if b.type == "tool_use"]})

    # Any app that speaks the Model Context Protocol (Claude Desktop, Claude Code, Cursor, Zed)
    #   python -m geminga.llm mcp --root ~/data

Four rules shape every tool, because the caller is a model and not a person:

1. **A tool never raises.** A failure is an answer: `{"error": "...", "hint": "what to do
   instead"}`. A model reads the hint and tries again; a traceback ends the conversation.
2. **Every answer is small.** Lists are capped and say how many were left out; long strings are
   cut; the whole answer is cut to `max_chars` with a note. No tool can return a file's data,
   only its description or a few records.
3. **A model sees only what you allow.** Paths are resolved (symlinks followed) and must lie
   under `roots`. Tools that write (notes, catalog edits) are left out unless `allow_write`;
   tools that use the network unless `allow_network`. What is left out is not listed at all, so
   a model is never tempted by a tool it may not call.
4. **Reading costs no memory worth counting.** `describe_file` and `list_datasets` read headers;
   `peek` reads the first records and is capped in rows and cells.

`python -m geminga.llm tools` prints the schemas, `prompt` the system prompt, `call NAME JSON`
runs one tool, `mcp` serves them over stdio. The interface (`geminga-ui`) offers the same tools
and more through its Console, HTTP, Arrow Flight and its own MCP door; this module is for when
there is no interface, only a script and a model.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

__all__ = ["ToolBox", "Tool", "Refusal", "tools", "call", "system_prompt", "toolbox", "MCP_VERSIONS"]

MCP_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

#: The most rows `peek` returns, and the most cells (rows x columns).
MAX_ROWS = 50
MAX_CELLS = 600


@dataclass
class Tool:
    """One tool: what a model is told about it, and the function behind it."""
    name: str
    description: str
    parameters: dict                    # JSON Schema of the arguments
    fn: Callable                        # (box, args) -> dict
    writes: bool = False                # changes the journal or the catalog
    network: bool = False               # asks an archive on the internet


class Refusal(Exception):
    """A failure with advice: becomes {"error", "hint"}."""

    def __init__(self, error: str, hint: str = ""):
        super().__init__(error)
        self.hint = hint


def _clip(v: Any, n: int = 300) -> Any:
    if isinstance(v, str) and len(v) > n:
        return v[:n] + "…"
    return v


def _human(n) -> str:
    n = float(n or 0)
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def _when(t) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(t))) if t else ""


# ---------------------------------------------------------------------------
# The tools
# ---------------------------------------------------------------------------

def _describe(box: "ToolBox", a: dict) -> dict:
    from .metadata import compact, extract_metadata, summary_line
    path = box.resolve(a["path"])
    m = extract_metadata(path)
    out = compact(m, columns=int(a.get("columns") or 60), categories=8, text=200)
    out["path"] = path
    out["holds"] = summary_line(m)
    out["size"] = _human(m.get("bytes"))
    out["modified"] = _when(m.get("modified"))
    out.pop("schema", None)
    out.pop("seconds", None)
    e = box.entry_for(path)
    if e is not None:                                # what people have said about it
        out["catalog"] = {"key": e.key, "facets": e.facets, "projects": e.projects,
                          "note": _clip(e.note), "tags": e.tags}
    return out


def _list(box: "ToolBox", a: dict) -> dict:
    from .catalog import _BUNDLES, _NOT_DATASETS
    from .metadata import container_of, extract_metadata, summary_line
    folder = box.resolve(a.get("folder") or box.roots[0])
    if not os.path.isdir(folder):
        raise Refusal(f"{folder} is a file, not a folder", "use describe_file on it")
    limit = max(1, min(int(a.get("limit") or 40), 200))
    recursive = bool(a.get("recursive", True))
    found, more, folders = [], 0, []

    def walk(d: str, depth: int) -> None:
        nonlocal more
        try:
            names = sorted(os.listdir(d))
        except OSError:
            return
        for name in names:
            if name.startswith("."):
                continue
            p = os.path.join(d, name)
            if os.path.isdir(p):
                kind = container_of(p)
                if kind in _BUNDLES:
                    (found.append((p, kind)) if len(found) < limit else None) or (
                        len(found) >= limit and _bump())
                elif recursive and depth < 6 and not os.path.islink(p):
                    walk(p, depth + 1)
                elif depth == 0:
                    folders.append(name)
                continue
            low = name.lower()
            if low.endswith(_NOT_DATASETS) or low.startswith("readme"):
                continue
            kind = container_of(p)
            if kind in ("unknown", "text"):
                continue
            if len(found) < limit:
                found.append((p, kind))
            else:
                more += 1

    def _bump():
        nonlocal more
        more += 1
        return True

    walk(folder, 0)
    rows = []
    for p, kind in found:
        row = {"path": p, "format": kind}
        try:
            m = extract_metadata(p, sidecars=False)
            row["size"] = _human(m["bytes"])
            row["holds"] = summary_line(m)
        except Exception as e:                         # a file that vanished mid-walk
            row["note"] = str(e)[:80]
        rows.append(row)
    out = {"folder": folder, "datasets": rows, "shown": len(rows), "not_shown": more}
    if folders:
        out["subfolders_not_entered"] = folders[:40]
    if more:
        out["hint"] = "narrow it: call list_datasets on a subfolder, or raise limit (at most 200)"
    return out


def _peek_table(path: str, kind: str, n: int, columns: Sequence[str]) -> dict:
    """The first `n` records of a file, as rows a model can read."""
    if kind == "parquet":
        import pyarrow.parquet as pq
        f = path
        if os.path.isdir(path):
            parts = sorted(os.path.join(dp, x) for dp, _, xs in os.walk(path) for x in xs
                           if x.endswith((".parquet", ".pq")))
            if not parts:
                raise Refusal("the folder holds no Parquet file")
            f = parts[0]
        pf = pq.ParquetFile(f)
        names = list(pf.schema_arrow.names)
        cols = [c for c in columns if c in names] or names
        cols = cols[:max(1, MAX_CELLS // max(n, 1))]
        batch = next(pf.iter_batches(batch_size=n, columns=cols), None)
        rows = batch.to_pylist() if batch is not None else []
        return {"columns": cols, "rows": rows, "all_columns": len(names),
                "total_rows": pf.metadata.num_rows}
    if kind == "h5ad":
        import h5py

        from .metadata import h5_len, h5_take
        with h5py.File(path, "r") as fh:
            obs = fh["obs"]
            idx = str(obs.attrs.get("_index", "_index"))
            order = obs.attrs.get("column-order")
            names = [x.decode() if isinstance(x, bytes) else str(x) for x in order] \
                if order is not None else [k for k in obs.keys() if k != idx]
            cols = [c for c in columns if c in names] or names
            cols = cols[:max(1, MAX_CELLS // max(n, 1) - 1)]
            total = h5_len(obs.get(idx))
            data = {"cell": h5_take(obs.get(idx), n)} if idx in obs else {}
            for c in cols:
                try:
                    data[c] = h5_take(obs[c], n)
                except Exception:
                    data[c] = [None] * len(next(iter(data.values()), []))
            k = len(next(iter(data.values()), []))
            rows = [{c: v[i] for c, v in data.items()} for i in range(k)]
            var = fh.get("var")
            genes = []
            if var is not None:
                vi = str(var.attrs.get("_index", "_index"))
                genes = [str(x) for x in h5_take(var.get(vi), min(n, 20))]
        return {"what": "the first cells with their annotations (obs); the counts are not shown",
                "columns": list(data), "rows": rows, "all_columns": len(names),
                "total_rows": total, "first_features": genes}
    if kind in ("csv", "bed", "gff", "gem", "vcf", "fastq", "fasta", "text"):
        import gzip
        opener = gzip.open if path.lower().endswith((".gz", ".bgz")) else open
        lines, header = [], []
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            per = 4 if kind == "fastq" else 1
            for line in fh:
                line = line.rstrip("\r\n")
                if kind in ("vcf", "gff", "bed", "gem") and line.startswith("##"):
                    if len(header) < 8:
                        header.append(_clip(line, 160))
                    continue
                lines.append(_clip(line, 400))
                if len(lines) >= n * per + (1 if kind in ("csv", "vcf", "gem") else 0):
                    break
        out: dict = {"lines": lines}
        if header:
            out["header_comments"] = header
        if kind == "csv" and lines:
            d = "\t" if lines[0].count("\t") >= lines[0].count(",") and "\t" in lines[0] else ","
            out["columns"] = [c.strip('"') for c in lines[0].split(d)][:80]
        return out
    if kind == "unknown" and os.path.isfile(path):       # a README, a sidecar, a sample sheet
        with open(path, "rb") as fh:
            head = fh.read(64 << 10)
        if b"\0" not in head:
            lines = head.decode("utf-8", "replace").splitlines()
            return {"lines": [_clip(x, 400) for x in lines[:n * 4]],
                    "what": "the start of a text file"}
    raise Refusal(f"peek shows records of tables and text; this is {kind} and has none to list",
                   "use describe_file for its shape, voxel size, levels and channels")


def _s(v) -> str:
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)


def _plain(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    item = getattr(v, "item", None)
    if callable(item):
        try:
            v = item()
        except Exception:
            return str(v)
    if isinstance(v, float) and v != v:
        return None
    return v if isinstance(v, (str, int, float, bool)) or v is None else str(v)


def _peek(box: "ToolBox", a: dict) -> dict:
    from .metadata import container_of
    path = box.resolve(a["path"])
    n = max(1, min(int(a.get("n") or 10), MAX_ROWS))
    kind = container_of(path)
    out = _peek_table(path, kind, n, [str(c) for c in (a.get("columns") or [])])
    out = {"path": path, "format": kind, **out}
    for row in out.get("rows", []):
        for k, v in list(row.items()):
            row[k] = _clip(_plain(v), 120)
    if out.get("all_columns", 0) > len(out.get("columns", [])):
        out["hint"] = "more columns exist: name the ones you want in `columns` (describe_file lists them)"
    return out


def _entry_row(e, full: bool = False) -> dict:
    d = {"key": e.key, "path": e.target, "format": e.kind, "holds": e.summary,
         "size": _human(e.size_bytes) if e.size_bytes else "",
         "assay": e.assay or e.facets.get("assay", ""), "facets": e.facets,
         "projects": e.projects, "accessions": e.accessions}
    if e.note:
        d["note"] = _clip(e.note, 300 if full else 120)
    if e.tags:
        d["tags"] = e.tags
    return {k: v for k, v in d.items() if v not in ("", [], {}, None)}


def _catalog_search(box: "ToolBox", a: dict) -> dict:
    c = box.catalog
    rows = c.find(str(a["query"])) if a.get("query") else list(c.entries().values())
    if a.get("project"):
        rows = [e for e in rows if a["project"] in e.projects]
    for k, v in (a.get("facets") or {}).items():
        v = str(v).lower()
        rows = [e for e in rows if v in str(e.facets.get(k, "")).lower()]
    rows.sort(key=lambda e: -e.last_seen)
    limit = max(1, min(int(a.get("limit") or 25), 100))
    out = {"n": len(rows), "datasets": [_entry_row(e) for e in rows[:limit]],
           "projects": sorted(c.projects())}
    if not rows:
        out["hint"] = ("nothing matches. The catalog only knows files that were scanned or opened: "
                       "list_datasets looks at a folder directly" +
                       (", and catalog_scan adds a folder to the catalog" if box.allow_write else ""))
    elif len(rows) > limit:
        out["hint"] = f"{len(rows) - limit} more: add a query, a project or a facet to narrow it"
    return out


def _catalog_scan(box: "ToolBox", a: dict) -> dict:
    folder = box.resolve(a["folder"])
    rep = box.catalog.scan(folder, project=a.get("project") or None, limit=5000)
    return {"folder": folder, "found": rep.found, "added": len(rep.added),
            "updated": len(rep.updated), "unchanged": len(rep.unchanged), "kinds": rep.kinds,
            "problems": rep.errors[:10], "seconds": rep.seconds,
            "new_keys": rep.added[:40]}


def _catalog_annotate(box: "ToolBox", a: dict) -> dict:
    from .catalog import FACETS
    e = box.entry(a["dataset"], make=True)
    bad = [k for k in (a.get("facets") or {}) if k not in FACETS]
    if bad:
        raise Refusal(f"unknown facet {bad[0]!r}", f"the facets are: {', '.join(FACETS)}")
    kw = {}
    if a.get("note") is not None:
        kw["note"] = str(a["note"])
    if a.get("tags") is not None:
        kw["tags"] = sorted(set(e.tags) | {str(t) for t in a["tags"]})
    if a.get("facets") or kw:
        box.catalog.annotate(e.key, facets=a.get("facets") or None, **kw)
    if a.get("project"):
        box.catalog.link(e.key, str(a["project"]))
    return {"saved": True, "entry": _entry_row(box.catalog.get(e.key), full=True)}


def _trail(box: "ToolBox", a: dict) -> dict:
    target = box.dataset(a["dataset"])
    t = box.journal.trail(target, project=a.get("project") or None)
    if not t.n:
        return {"dataset": t.name, "path": t.path, "records": 0,
                "hint": "nothing was read from it through GEMINGA yet (or under this project)"}
    d = t.to_dict(places=max(1, min(int(a.get("places") or 12), 60)))
    lp = d["last_place"]
    return {"dataset": t.name, "path": t.path, "records": t.n, "read": _human(t.bytes),
            "first": _when(t.first), "last": _when(t.last), "projects": t.projects,
            "last_place": ({"where": lp["text"], "window": lp["window"], "level": lp["level"],
                            "coordinates": lp["where"], "when": _when(lp["t"]),
                            "project": lp["project"]} if lp else None),
            "visits": [{"when": _when(v["start"]), "minutes": round(v["seconds"] / 60, 1),
                        "project": v["project"], "reads": v["reads"], "places": v["places"],
                        "read": _human(v["bytes"]), "ended_at": (v["last"] or {}).get("text", "")}
                       for v in d["visits"][:8]],
            "places": [{"where": p["text"], "window": p["window"], "level": p["level"],
                        "coordinates": p["where"], "times_read": p["n"], "last": _when(p["last"]),
                        "projects": p["projects"], "notes": [n["text"] for n in p["notes"]]}
                       for p in d["places"]],
            "places_not_shown": max(0, d["n_places"] - len(d["places"])),
            "notes": [{"when": _when(n["t"]), "text": _clip(n["text"], 400),
                       "project": n["project"], "at": n["place"]} for n in d["notes"][:25]]}


def _journal_search(box: "ToolBox", a: dict) -> dict:
    kw: dict = {}
    if a.get("dataset"):
        kw["dataset"] = box.dataset(a["dataset"])
    for k in ("text", "op", "project"):
        if a.get(k):
            kw[k] = a[k]
    if a.get("since_days"):
        kw["since"] = time.time() - float(a["since_days"]) * 86400
    hits = box.journal.search(**kw)
    hits.sort(key=lambda e: -e.t)
    limit = max(1, min(int(a.get("limit") or 25), 100))
    return {"n": len(hits), "records": [
        {k: v for k, v in {
            "when": _when(e.t), "op": e.op, "dataset": os.path.basename(e.path) or e.path,
            "window": e.window, "level": e.level or None, "coordinates": e.where or None,
            "genes": (list(e.genes)[:8] if e.genes and e.op != "open" else None),
            "read": _human(e.bytes) if e.bytes else None, "project": e.project or None,
            "note": _clip(e.note, 300) or None, "id": e.id}.items() if v is not None}
        for e in hits[:limit]],
        **({"hint": f"{len(hits) - limit} older records not shown: narrow by dataset, project, "
                    f"op or since_days"} if len(hits) > limit else {})}


def _note(box: "ToolBox", a: dict) -> dict:
    from .selections import dataset_key
    e0 = box.entry(a["dataset"], make=False)
    path = e0.target if e0 is not None else box.resolve(a["dataset"])
    kw = {"via": "geminga.llm"}
    if a.get("project"):
        kw["project"] = str(a["project"])
    if a.get("about_record"):
        try:
            e = box.journal.annotate(str(a["about_record"]), str(a["text"]), **kw)
        except KeyError:
            raise Refusal(f"no journal record with id {a['about_record']!r}",
                           "ids come from journal_search; leave about_record out for a note "
                           "on the dataset or at a window")
    else:
        e = box.journal.note(dataset_key(path), str(a["text"]), window=a.get("window"),
                             level=a.get("level") or None, where=a.get("where") or None, **kw)
    if e is None:
        raise Refusal("the journal is not being written (recording is off)",
                       "unset GEMINGA_NO_JOURNAL")
    return {"written": True, "id": e.id, "project": e.project, "dataset": os.path.basename(path)}


def _look_up(box: "ToolBox", a: dict) -> dict:
    from .lookup import look_up
    accs = [str(x) for x in (a.get("accessions") or [])][:12]
    if not accs:
        raise Refusal("no accession given", 'pass {"accessions": ["GSE131928"]}')
    out = []
    for acc in accs:
        try:
            r = look_up(acc, timeout=12.0)
        except Exception as e:
            r = {"accession": acc, "state": "unknown", "error": str(e)}
        out.append({k: _clip(v, 300) for k, v in r.items() if v not in (None, "", [], {})})
    return {"checked": out,
            "reading": "found = the archive has it; missing = it does not exist (do not cite it); "
                       "private = real but not public yet; unknown = the archive could not be asked"}


def _in_text(box: "ToolBox", a: dict) -> dict:
    from .mentions import datasets_in
    leads = datasets_in(str(a["text"]))
    rows = []
    for lead in leads[:40]:
        d = lead.to_dict()
        rows.append({k: _clip(v, 200) for k, v in d.items()
                     if v not in (None, "", [], {}) and k in (
                         "accessions", "title", "organism", "tissue", "assay", "disease",
                         "platform", "cells", "samples", "year", "doi", "pmid", "url")})
    return {"n": len(leads), "datasets": rows}


_PATH = {"type": "string", "description": "A file or folder under the allowed folders. "
                                           "A catalog key works too."}
_DATASET = {"type": "string", "description": "A path under the allowed folders, or a catalog key."}

TOOLS: list = [
    Tool("list_datasets",
         "List the datasets in a folder with what each holds (cells x genes, rows x columns, "
         "voxels, reads), read from file headers. Start here to learn what data exists. "
         "Without `folder`, lists the first allowed folder.",
         {"type": "object", "properties": {
             "folder": {"type": "string", "description": "A folder under the allowed folders."},
             "recursive": {"type": "boolean", "description": "Look in subfolders (default true)."},
             "limit": {"type": "integer", "minimum": 1, "maximum": 200}},
          "additionalProperties": False}, _list),
    Tool("describe_file",
         "Everything one dataset states about itself, from its headers and sidecar files: "
         "counts, every column with its type and categories, voxel size, pyramid levels, "
         "reference genome, instrument, accessions named in its path, plus what the catalog "
         "says of it (organism, tissue, donor, projects, notes). Never reads the data itself, "
         "so it is instant on a file of any size. Use before peek.",
         {"type": "object", "properties": {
             "path": _PATH,
             "columns": {"type": "integer", "minimum": 1, "maximum": 300,
                         "description": "How many columns to describe (default 60)."}},
          "required": ["path"], "additionalProperties": False}, _describe),
    Tool("peek",
         f"The first records of a table-like file: rows of a Parquet or CSV/TSV, the first "
         f"cells of an h5ad with their annotations, the first lines of a VCF, BED, GFF or "
         f"FASTQ. At most {MAX_ROWS} rows. For images and volumes use describe_file.",
         {"type": "object", "properties": {
             "path": _PATH,
             "n": {"type": "integer", "minimum": 1, "maximum": MAX_ROWS,
                   "description": "How many records (default 10)."},
             "columns": {"type": "array", "items": {"type": "string"},
                         "description": "Only these columns (default: the first ones)."}},
          "required": ["path"], "additionalProperties": False}, _peek),
    Tool("catalog_search",
         "Search the catalog of datasets already known on this machine by name, path, assay, "
         "accession, project or facet (organism, tissue, assay, disease, sample, donor, "
         "condition, platform). Use to answer 'do we have ...' before suggesting a download.",
         {"type": "object", "properties": {
             "query": {"type": "string"}, "project": {"type": "string"},
             "facets": {"type": "object", "additionalProperties": {"type": "string"},
                        "description": 'For example {"organism": "Homo sapiens", "tissue": "brain"}.'},
             "limit": {"type": "integer", "minimum": 1, "maximum": 100}},
          "additionalProperties": False}, _catalog_search),
    Tool("dataset_trail",
         "Where and when one dataset was read through GEMINGA: its visits (time, project, how "
         "much), the distinct places read (exact window, resolution, other coordinates such "
         "as a volume plane or a locus) with the notes written there, and the last place. "
         "Use to answer 'where did we look in this' and 'what did we note about it'.",
         {"type": "object", "properties": {
             "dataset": _DATASET, "project": {"type": "string"},
             "places": {"type": "integer", "minimum": 1, "maximum": 60}},
          "required": ["dataset"], "additionalProperties": False}, _trail),
    Tool("journal_search",
         "Search the journal of every piece read: by dataset, project, operation (open, load, "
         "read_window, rasterize, note ...), free text, or how recently. Newest first.",
         {"type": "object", "properties": {
             "dataset": _DATASET, "project": {"type": "string"}, "op": {"type": "string"},
             "text": {"type": "string"},
             "since_days": {"type": "number", "minimum": 0,
                            "description": "Only records from the last N days."},
             "limit": {"type": "integer", "minimum": 1, "maximum": 100}},
          "additionalProperties": False}, _journal_search),
    Tool("datasets_in_text",
         "Pick out every dataset named in a piece of text (an abstract, a chat, a methods "
         "section): accessions (GEO, SRA/ENA, ArrayExpress, Zenodo and other DOIs, CELLxGENE, "
         "HCA ...) with the organism, tissue, assay and counts the text gives for each.",
         {"type": "object", "properties": {"text": {"type": "string", "minLength": 1}},
          "required": ["text"], "additionalProperties": False}, _in_text),
    Tool("look_up_accessions",
         "Ask the archives themselves (GEO, ENA, BioStudies, DataCite, CELLxGENE, HCA) whether "
         "accessions exist and what they are. Always check an accession you are not certain "
         "of before giving it to a person: models invent them.",
         {"type": "object", "properties": {
             "accessions": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                            "maxItems": 12}},
          "required": ["accessions"], "additionalProperties": False}, _look_up, network=True),
    Tool("write_note",
         "Write a note into the journal against a dataset, so the finding is kept with the "
         "data. Optionally at a place: `window` in the dataset's own coordinates, `level` "
         'its resolution, `where` for other coordinates such as {"locus": '
         '"chr7:55019017-55211628"} or {"axis": 2, "index": 88}; or `about_record`, the id '
         "of a journal record from journal_search.",
         {"type": "object", "properties": {
             "dataset": _DATASET, "text": {"type": "string", "minLength": 1, "maxLength": 4000},
             "window": {"type": "array", "items": {"type": "number"}, "minItems": 2,
                        "maxItems": 6},
             "level": {"type": "object"}, "where": {"type": "object"},
             "about_record": {"type": "string"}, "project": {"type": "string"}},
          "required": ["dataset", "text"], "additionalProperties": False}, _note, writes=True),
    Tool("catalog_annotate",
         "Record what a dataset is in the catalog: facets (organism, tissue, assay, disease, "
         "sample, donor, condition, platform), tags, a note, a project. Only state what you "
         "know from the file or from the person; never guess a facet.",
         {"type": "object", "properties": {
             "dataset": _DATASET,
             "facets": {"type": "object", "additionalProperties": {"type": "string"}},
             "tags": {"type": "array", "items": {"type": "string"}},
             "note": {"type": "string"}, "project": {"type": "string"}},
          "required": ["dataset"], "additionalProperties": False}, _catalog_annotate, writes=True),
    Tool("catalog_scan",
         "Add every dataset under a folder to the catalog, from file headers (fast: no data "
         "is read). Optionally file them all under a project.",
         {"type": "object", "properties": {
             "folder": {"type": "string"}, "project": {"type": "string"}},
          "required": ["folder"], "additionalProperties": False}, _catalog_scan, writes=True),
]


# ---------------------------------------------------------------------------
# The box: what a model may reach, and the glue for each API
# ---------------------------------------------------------------------------

class ToolBox:
    """The tools a model may call, confined to `roots`.

    `roots` — the folders a model may look in (default: `GEMINGA_ROOTS`, split on the path
    separator, else the current folder). `allow_write` adds the tools that write to the journal
    and the catalog; `allow_network` the one that asks archives. `catalog` and `journal` default
    to yours (`~/.geminga`). `max_chars` bounds every answer. `extra` adds tools of your own.
    """

    def __init__(self, roots: Optional[Sequence[str]] = None, *, allow_write: bool = False,
                 allow_network: bool = False, catalog=None, journal=None,
                 max_chars: int = 12000, extra: Sequence[Tool] = ()):
        if roots is None:
            env = os.environ.get("GEMINGA_ROOTS", "")
            roots = [r for r in env.split(os.pathsep) if r] or [os.getcwd()]
        if isinstance(roots, (str, os.PathLike)):
            roots = [roots]
        self.roots = [os.path.realpath(os.path.expanduser(str(r))) for r in roots]
        self.allow_write = bool(allow_write)
        self.allow_network = bool(allow_network)
        self.max_chars = int(max_chars)
        self._catalog = catalog
        self._journal = journal
        self._tools = {t.name: t for t in list(TOOLS) + list(extra)
                       if (self.allow_write or not t.writes)
                       and (self.allow_network or not t.network)}

    # ---- what the tools use ----
    @property
    def catalog(self):
        if self._catalog is None:
            from .catalog import catalog
            self._catalog = catalog()
        elif isinstance(self._catalog, str):
            from .catalog import Catalog
            self._catalog = Catalog(self._catalog)
        return self._catalog

    @property
    def journal(self):
        if self._journal is None:
            from .journal import journal
            self._journal = journal()
        elif isinstance(self._journal, str):
            from .journal import Journal
            self._journal = Journal(self._journal)
        return self._journal

    def resolve(self, path: Any) -> str:
        """A path (or a catalog key) as an absolute path under the allowed folders, or a
        refusal a model can act on. Symlinks are followed before the check, so a link out of
        the allowed folders does not lead out."""
        raw = str(path or "").strip()
        if not raw:
            raise Refusal("no path given", f"paths lie under: {', '.join(self.roots)}")
        if "://" in raw:
            raise Refusal("these tools read local files, not URLs",
                           "download it first, or use look_up_accessions for an accession")
        cand = os.path.expanduser(raw)
        if not os.path.isabs(cand):
            for root in self.roots:                   # relative to an allowed folder
                if os.path.exists(os.path.join(root, cand)):
                    cand = os.path.join(root, cand)
                    break
            else:
                e = self._safe(lambda: self.catalog.get(raw))
                if e is not None and "://" not in e.target:
                    cand = e.target
                else:
                    cand = os.path.join(self.roots[0], cand)
        real = os.path.realpath(cand)
        if not any(real == r or real.startswith(r.rstrip(os.sep) + os.sep) for r in self.roots):
            raise Refusal(f"{raw} is outside the allowed folders",
                           f"only paths under these may be read: {', '.join(self.roots)}")
        if not os.path.exists(real):
            parent = os.path.dirname(real)
            near = []
            if os.path.isdir(parent):
                stem = os.path.basename(real).lower()[:4]
                near = [n for n in sorted(os.listdir(parent)) if n.lower().startswith(stem)][:5] \
                    or sorted(os.listdir(parent))[:8]
            raise Refusal(f"{raw} does not exist",
                           (f"in that folder: {', '.join(near)}" if near else
                            "call list_datasets to see what is there"))
        return real

    @staticmethod
    def _safe(fn):
        try:
            return fn()
        except Exception:
            return None

    def entry_for(self, path: str):
        return self._safe(lambda: (lambda k: self.catalog.get(k) if k else None)(
            self.catalog.key_for(path)))

    def entry(self, name: Any, make: bool = False):
        """The catalog entry a model means by a key or a path (made from the file when `make`)."""
        raw = str(name or "").strip()
        e = self._safe(lambda: self.catalog.get(raw))
        if e is not None:
            return e
        path = self.resolve(raw)
        e = self.entry_for(path)
        if e is None and make:
            e = self.catalog.ensure(path)
        return e

    def dataset(self, name: Any):
        """What the journal takes for a key or a path: the entry's journal key, else the path."""
        e = self.entry(name)
        if e is not None:
            return e.dataset_key or e.target
        return self.resolve(name)

    # ---- for a model ----
    def names(self) -> list:
        return list(self._tools)

    def tools(self, format: str = "openai") -> list:
        """The tool definitions in the shape an API takes: `openai` (also Gemini's
        OpenAI-compatible endpoint, Mistral, OpenRouter, Ollama, LM Studio, vLLM), `anthropic`,
        `mcp`, or `json` (name, description, parameters, writes, network)."""
        out = []
        for t in self._tools.values():
            if format == "openai":
                out.append({"type": "function", "function": {
                    "name": t.name, "description": t.description, "parameters": t.parameters}})
            elif format == "anthropic":
                out.append({"name": t.name, "description": t.description,
                            "input_schema": t.parameters})
            elif format == "mcp":
                out.append({"name": t.name, "description": t.description,
                            "inputSchema": t.parameters,
                            "annotations": {"readOnlyHint": not t.writes,
                                            "openWorldHint": t.network}})
            elif format == "json":
                out.append({"name": t.name, "description": t.description,
                            "parameters": t.parameters, "writes": t.writes,
                            "network": t.network})
            else:
                raise ValueError("format is 'openai', 'anthropic', 'mcp' or 'json'")
        return out

    def call(self, name: str, arguments: Any = None) -> dict:
        """Run a tool. Never raises: a failure is `{"error": ..., "hint": ...}`. `arguments`
        is a dict, or the JSON text a model sent."""
        tool = self._tools.get(str(name))
        if tool is None:
            known = TOOLS_BY_NAME.get(str(name))
            why = "it writes, and this box is read-only" if known is not None and known.writes \
                else "it uses the network, which this box does not allow" if known is not None \
                else "there is no such tool"
            return {"error": f"cannot call {name}: {why}",
                    "hint": f"the tools are: {', '.join(self._tools)}"}
        if isinstance(arguments, (str, bytes)):
            try:
                arguments = json.loads(arguments or "{}")
            except ValueError as e:
                return {"error": f"the arguments are not JSON: {e}",
                        "hint": f"send an object like {_example(tool)}"}
        args = dict(arguments or {})
        problem = _check(tool.parameters, args)
        if problem:
            return {"error": problem, "hint": f"for example {_example(tool)}"}
        try:
            return tool.fn(self, args)
        except Refusal as e:
            return {"error": str(e), **({"hint": e.hint} if e.hint else {})}
        except FileNotFoundError as e:
            return {"error": f"not found: {e}", "hint": "call list_datasets to see what exists"}
        except ImportError as e:
            return {"error": f"this needs the Python package {e.name}, which is not installed",
                    "hint": "tell the person; describe_file still works on other formats"}
        except MemoryError as e:
            return {"error": f"that would not fit the memory budget: {e}",
                    "hint": "ask for fewer rows or columns"}
        except Exception as e:                          # never a traceback into a conversation
            return {"error": f"{type(e).__name__}: {e}"[:400],
                    "hint": "try describe_file on the same path to see what the file is"}

    def call_json(self, name: str, arguments: Any = None) -> str:
        """`call`, as the text handed back to a model: compact JSON, cut to `max_chars`."""
        text = json.dumps(self.call(name, arguments), default=str, ensure_ascii=False,
                          separators=(",", ":"))
        if len(text) > self.max_chars:
            text = text[:self.max_chars] + ('…"  [cut: the answer was %d characters; ask for less '
                                            '(a smaller limit, fewer columns)]' % len(text))
        return text

    def answer_openai(self, tool_call) -> dict:
        """The `{"role": "tool", ...}` message for one tool call of an OpenAI-style response
        (an SDK object or a dict)."""
        fn = _get(tool_call, "function") or {}
        return {"role": "tool", "tool_call_id": _get(tool_call, "id"),
                "content": self.call_json(_get(fn, "name"), _get(fn, "arguments"))}

    def answer_anthropic(self, block) -> dict:
        """The `tool_result` block for one `tool_use` block of an Anthropic response."""
        res = self.call(_get(block, "name"), _get(block, "input"))
        text = json.dumps(res, default=str, ensure_ascii=False, separators=(",", ":"))
        if len(text) > self.max_chars:
            text = text[:self.max_chars] + "… [cut: ask for less]"
        out = {"type": "tool_result", "tool_use_id": _get(block, "id"), "content": text}
        if "error" in res:
            out["is_error"] = True
        return out

    def system_prompt(self) -> str:
        """What to tell a model about these tools: short, and true of this box."""
        lines = [
            "You can look at research datasets on this machine through GEMINGA's tools.",
            f"You may only read under: {', '.join(self.roots)}.",
            "",
            "How to work:",
            "- To learn what data exists, call list_datasets (a folder) or catalog_search "
            "(what is already known, by organism, tissue, assay, project, accession).",
            "- To learn what one file holds, call describe_file. It reads only headers, so "
            "it is instant on any size. Call it before peek.",
            "- peek shows the first records of tables and text files, never a whole file. "
            "You cannot load data; reason from descriptions and samples, and give the person "
            "code to run when they need a computation.",
            "- dataset_trail and journal_search say where a dataset was read before, when, "
            "for which project, and what was noted. Use them for 'where were we'.",
            "- A place in a dataset is a `window` in its own coordinates (x0, x1, y0, y1 for a "
            "map; first, last row for a table; z, y, x ranges for a volume), a `level` (its "
            "resolution, such as {\"bin\": 50}) and optionally `where` (a volume plane, a "
            "locus, a channel).",
        ]
        if "look_up_accessions" in self._tools:
            lines.append("- Never give a person an accession you have not verified: call "
                         "look_up_accessions first. 'missing' means it does not exist.")
        else:
            lines.append("- You cannot check accessions against the archives here. Say so "
                         "when you name one from memory.")
        if self.allow_write:
            lines.append("- write_note keeps a finding with the data; catalog_annotate records "
                         "what a dataset is. State only what the file or the person told you; "
                         "never guess a facet.")
        lines += ["- A tool answer with \"error\" also has a \"hint\": follow it.",
                  "- Answers are capped. When one says how many were not shown, narrow the "
                  "question instead of assuming there is nothing more.",
                  "", "The code a person would run is `import geminga as g`: g.view(path) to "
                  "stream a file under a memory budget, g.extract_metadata(path), g.catalog(), "
                  "g.journal().trail(path)."]
        return "\n".join(lines)

    def run(self, complete: Callable, messages: list, *, api: str = "openai",
            max_turns: int = 8) -> list:
        """A whole tool loop, for when you do not want to write one. `complete(messages,
        tools)` calls your model and returns its response (the SDK's object or a dict);
        this runs every tool it asks for and calls again, until it answers in words or
        `max_turns` is reached. Returns the messages, the answer last."""
        tools = self.tools(api)
        for _ in range(max_turns):
            r = complete(messages, tools)
            if api == "anthropic":
                content = _get(r, "content") or []
                messages.append({"role": "assistant", "content": content})
                uses = [b for b in content if _get(b, "type") == "tool_use"]
                if not uses:
                    break
                messages.append({"role": "user",
                                 "content": [self.answer_anthropic(b) for b in uses]})
            else:
                choice = (_get(r, "choices") or [r])[0]
                msg = _get(choice, "message") or choice
                messages.append(msg)
                calls = _get(msg, "tool_calls") or []
                if not calls:
                    break
                messages.extend(self.answer_openai(c) for c in calls)
        return messages


TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def _get(obj, key):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _example(tool: Tool) -> str:
    props = tool.parameters.get("properties", {})
    need = tool.parameters.get("required", [])
    ex = {}
    for k in need or list(props)[:1]:
        t = props.get(k, {}).get("type")
        ex[k] = {"string": "…", "integer": 10, "number": 1.0, "boolean": True, "array": ["…"],
                 "object": {}}.get(t, "…")
    return json.dumps(ex, ensure_ascii=False)


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list,
          "object": dict}


def _check(schema: dict, args: dict) -> str:
    """The first thing wrong with the arguments, in words; '' when they fit. Covers what the
    schemas here use: required, unknown names, types, numeric bounds, array lengths. Numbers a
    model sent as text ("10") are accepted and converted in place."""
    props = schema.get("properties", {})
    for k in schema.get("required", []):
        if k not in args or args[k] in (None, ""):
            return f"missing argument {k!r}"
    for k in list(args):
        if k not in props:
            close = [p for p in props if p.startswith(k[:3]) or k.startswith(p[:3])]
            return f"unknown argument {k!r}" + (f" (did you mean {close[0]!r}?)" if close else
                                                f"; the arguments are: {', '.join(props)}")
        if args[k] is None:
            del args[k]
            continue
        spec = props[k]
        t = spec.get("type")
        v = args[k]
        if t in ("integer", "number") and isinstance(v, str):
            try:
                v = args[k] = int(v) if t == "integer" else float(v)
            except ValueError:
                return f"{k} must be a number, not {v!r}"
        if t == "boolean" and isinstance(v, str):
            v = args[k] = v.strip().lower() in ("true", "1", "yes")
        if t == "integer" and isinstance(v, float) and v.is_integer():
            v = args[k] = int(v)
        if t == "array" and isinstance(v, str):
            v = args[k] = [v]
        py = _TYPES.get(t)
        if py and (not isinstance(v, py) or (t in ("integer", "number") and isinstance(v, bool))):
            return f"{k} must be {'an' if t[0] in 'aio' else 'a'} {t}"
        if t in ("integer", "number"):
            if "minimum" in spec and v < spec["minimum"]:
                return f"{k} must be at least {spec['minimum']}"
            if "maximum" in spec and v > spec["maximum"]:
                return f"{k} must be at most {spec['maximum']}"
        if t == "array":
            if len(v) < spec.get("minItems", 0):
                return f"{k} needs at least {spec['minItems']} items"
            if len(v) > spec.get("maxItems", 10 ** 9):
                return f"{k} takes at most {spec['maxItems']} items"
        if t == "string" and len(v) > spec.get("maxLength", 10 ** 9):
            return f"{k} is longer than {spec['maxLength']} characters"
    return ""


# ---- module-level conveniences: one default box ----

_DEFAULT: Optional[ToolBox] = None


def toolbox(**kw) -> ToolBox:
    """The default box (roots from `GEMINGA_ROOTS` or the current folder, read-only); with
    arguments, a new one."""
    global _DEFAULT
    if kw:
        return ToolBox(**kw)
    if _DEFAULT is None:
        _DEFAULT = ToolBox()
    return _DEFAULT


def tools(format: str = "openai") -> list:
    """The default box's tool definitions. See `ToolBox.tools`."""
    return toolbox().tools(format)


def call(name: str, arguments: Any = None) -> dict:
    """Run a tool in the default box. See `ToolBox.call`."""
    return toolbox().call(name, arguments)


def system_prompt() -> str:
    return toolbox().system_prompt()


# ---------------------------------------------------------------------------
# The Model Context Protocol over stdio, and the command line
# ---------------------------------------------------------------------------

def _mcp_handle(box: ToolBox, msg: dict, state: dict):
    mid, method = msg.get("id"), msg.get("method")
    if method is None:
        return None

    def ok(result):
        return None if mid is None else {"jsonrpc": "2.0", "id": mid, "result": result}

    def err(code, text):
        return None if mid is None else {"jsonrpc": "2.0", "id": mid,
                                         "error": {"code": code, "message": text}}
    params = msg.get("params") or {}
    if method == "initialize":
        asked = str(params.get("protocolVersion") or "")
        state["protocol"] = asked if asked in MCP_VERSIONS else MCP_VERSIONS[0]
        from . import __version__
        return ok({"protocolVersion": state["protocol"],
                   "capabilities": {"tools": {"listChanged": False}},
                   "serverInfo": {"name": "geminga", "title": "GEMINGA", "version": __version__},
                   "instructions": box.system_prompt()})
    if method.startswith("notifications/"):
        return None
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": box.tools("mcp")})
    if method == "tools/call":
        name = params.get("name")
        res = box.call(name, params.get("arguments") or {})
        text = json.dumps(res, default=str, ensure_ascii=False, separators=(",", ":"))
        if len(text) > box.max_chars:
            text = text[:box.max_chars] + "… [cut: ask for less]"
        return ok({"content": [{"type": "text", "text": text}], "isError": "error" in res})
    if method in ("resources/list", "prompts/list"):
        return ok({method.split("/")[0]: []})
    return err(-32601, f"unknown method {method}")


def serve_mcp(box: ToolBox, stdin=None, stdout=None) -> None:
    """Serve the box over the Model Context Protocol's stdio transport: JSON-RPC 2.0, one
    message per line. Only protocol goes to standard output."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    state: dict = {}
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None,
                     "error": {"code": -32700, "message": "not JSON"}}
        else:
            if isinstance(msg, list):
                reply = [r for r in (_mcp_handle(box, m, state) for m in msg) if r] or None
            elif not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                reply = {"jsonrpc": "2.0", "id": None,
                         "error": {"code": -32600, "message": "not a JSON-RPC 2.0 message"}}
            else:
                reply = _mcp_handle(box, msg, state)
        if reply is not None:
            stdout.write(json.dumps(reply, default=str, ensure_ascii=False) + "\n")
            stdout.flush()


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m geminga.llm",
        description="GEMINGA's tools for language models: print them, try them, serve them.")
    ap.add_argument("--root", action="append", default=None,
                    help="a folder a model may look in (repeatable; default: GEMINGA_ROOTS or "
                         "the current folder)")
    ap.add_argument("--write", action="store_true",
                    help="also offer the tools that write notes and catalog entries")
    ap.add_argument("--network", action="store_true",
                    help="also offer the tool that asks the archives about accessions")
    ap.add_argument("--catalog", default=None, help="the catalog file (default: yours)")
    ap.add_argument("--journal", default=None, help="the journal file (default: yours)")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("tools", help="the tool definitions as JSON")
    p.add_argument("--format", default="openai", choices=["openai", "anthropic", "mcp", "json"])
    sub.add_parser("prompt", help="the system prompt that goes with the tools")
    p = sub.add_parser("call", help="run one tool: call NAME '{\"path\": \"...\"}'")
    p.add_argument("name")
    p.add_argument("arguments", nargs="?", default="{}")
    sub.add_parser("mcp", help="serve the tools over the Model Context Protocol (stdio)")
    sub.add_parser("list", help="one line per tool")
    a = ap.parse_args(argv)
    box = ToolBox(a.root, allow_write=a.write, allow_network=a.network, catalog=a.catalog,
                  journal=a.journal)
    if a.cmd == "tools":
        print(json.dumps(box.tools(a.format), indent=1, ensure_ascii=False))
    elif a.cmd == "prompt":
        print(box.system_prompt())
    elif a.cmd == "call":
        res = box.call(a.name, a.arguments)
        print(json.dumps(res, indent=1, default=str, ensure_ascii=False))
        return 1 if "error" in res else 0
    elif a.cmd == "mcp":
        print(f"geminga: serving {len(box.names())} tools over MCP; a model may read under "
              f"{', '.join(box.roots)}", file=sys.stderr)
        serve_mcp(box)
    else:
        for t in box._tools.values():
            flag = " [writes]" if t.writes else " [network]" if t.network else ""
            print(f"{t.name:<20}{flag:<10} {t.description.split('. ')[0].rstrip('.')}.")
        off = [t.name for t in TOOLS if t.name not in box._tools]
        if off:
            print(f"\nnot offered: {', '.join(off)} (add --write / --network)")
    return 0


if __name__ == "__main__":                    # pragma: no cover
    sys.exit(_main())
