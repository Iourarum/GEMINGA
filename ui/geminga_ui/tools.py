"""GEMINGA's tools, for a model or an agent — one registry, four doors.

The Console's model calls them by function calling; any program calls them over HTTP
(``GET /api/tools``, ``POST /api/tools/<name>``, described by ``/api/openapi.json``); over
Arrow Flight (``DoAction``, with tables by ``DoGet``); and an agent app over MCP
(``geminga-ui --mcp``). Each tool takes a JSON object and gives one back, small enough for a
model's context: a look inside is its facts and first rows, not the file.

What an agent keeps (``keep_datasets``) lands in a Console conversation — the one the model is
talking in, or "From agents" for callers from outside — so it can be looked through, checked
and sent to the Inventory like anything picked up from a chat.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

__all__ = ["Tool", "ToolError", "Context", "TOOLS", "call", "get", "schemas", "openapi", "compact_lead"]


class ToolError(Exception):
    """A tool could not do what it was asked; the message says why, for the caller to read."""


@dataclass
class Context:
    """Where a tool runs: the server's session, and the conversation it is serving (if any)."""
    session: Any
    conversation: Any = None
    caller: str = "agent"                     # "model" (the Console's), "http", "flight", "mcp"


@dataclass
class Tool:
    name: str
    title: str
    description: str
    parameters: dict
    fn: Callable[[Context, dict], Any]
    read_only: bool = True
    examples: list = field(default_factory=list)

    def schema(self) -> dict:
        return {"name": self.name, "title": self.title, "description": self.description,
                "parameters": self.parameters, "read_only": self.read_only}


# ---------------------------------------------------------------------------------------------
# What a tool returns: small, flat, readable
# ---------------------------------------------------------------------------------------------

def _clip(v, n: int = 160):
    s = str(v)
    return s if len(s) <= n else s[: n - 1] + "…"


def compact_lead(d: dict) -> dict:
    """A picked-up dataset as a model or agent should see it."""
    keep = ("id", "title", "repository", "organism", "tissue", "assay", "disease", "platform", "n_cells",
            "n_samples", "year", "authors", "doi", "sources", "topic")
    out = {k: d.get(k) for k in keep if d.get(k) not in (None, "", [], {})}
    acc = [a["id"] if isinstance(a, dict) else str(a) for a in d.get("accessions") or []]
    if acc[1:]:
        out["other_accessions"] = acc[1:]
    chk = d.get("check") or {}
    if chk.get("state"):
        out["check"] = {k: chk[k] for k in ("state", "title", "organism", "note") if chk.get(k)}
    return out


def _find(ctx: Context, a: dict):
    from . import navigation as nav
    q = str(a.get("query") or "").strip()
    limit = max(1, min(int(a.get("limit") or 10), 50))
    res = nav.find(ctx.session, q, limit)
    items = []
    for it in res.get("results") or []:
        items.append({k: it.get(k) for k in ("type", "title", "sub", "kind", "family", "state", "id")
                      if it.get(k) not in (None, "")})
    return {"query": q, "found": items}


def _cell(v, n=60):
    if isinstance(v, dict):
        v = v.get("v", v.get("text", ""))
    return _clip("" if v is None else v, n)


def _look(ctx: Context, a: dict):
    from .peek import peek
    target = str(a.get("target") or "").strip()
    if not target:
        raise ToolError("give target: a path under the folders, a URL, or an accession")
    end = "tail" if str(a.get("end") or "head") == "tail" else "head"
    n = max(1, min(int(a.get("n") or 8), 30))
    d = peek(ctx.session, target, end, n, a.get("region") or None)
    out = {"target": target, "format": d.get("format") or "", "title": d.get("title") or "",
           "what_it_is": _clip(d.get("what") or "", 600),
           "facts": [[_clip(k, 40), _clip(v, 120)] for k, v in (d.get("facts") or [])][:24],
           "read_bytes": d.get("read_bytes"), "notes": [_clip(x, 300) for x in (d.get("notes") or [])][:4]}
    blocks = []
    for b in d.get("blocks") or []:
        t = b.get("type")
        if t == "table":
            blocks.append({"type": t, "title": b.get("title"), "columns": [str(c) for c in b.get("columns") or []][:16],
                           "rows": [[_cell(c) for c in list(r)[:16]] for r in (b.get("rows") or [])[:n]]})
        elif t == "records":
            recs = []
            for r in (b.get("records") or [])[:n]:
                recs.append({_clip(k, 30): _cell(v) for k, v in list(r.items())[:12]} if isinstance(r, dict) else _cell(r, 200))
            blocks.append({"type": t, "title": b.get("title"), "records": recs})
        elif t == "matrix":
            blocks.append({"type": t, "title": b.get("title"), "rows": [str(x) for x in (b.get("rows") or [])][:n],
                           "columns": [str(x) for x in (b.get("cols") or [])][:12],
                           "values": [[x for x in row[:12]] for row in (b.get("values") or [])[:n]]})
        elif t == "text":
            blocks.append({"type": t, "title": b.get("title"), "lines": [_clip(x, 200) for x in (b.get("lines") or [])[:n]]})
        elif t in ("image", "bars", "tree", "keys", "files"):
            blocks.append({"type": t, "title": b.get("title"), "note": _clip(b.get("note") or b.get("caption") or "", 200)})
        if len(json.dumps(blocks, default=str)) > 9000:
            blocks.pop()
            break
    out["blocks"] = blocks
    if d.get("region"):
        out["contigs"] = (d["region"].get("contigs") or [])[:40]
    return out


def _touched(ctx: Context, conv, ids: list) -> None:
    """A basket changed by a caller from outside: write it down and tell the page."""
    if ctx.caller == "model":
        return                                   # the Console's turn saves and tells when it ends
    conv.save()
    ctx.session.bus.publish("console", {"cid": conv.id, "type": "basket", "ids": ids, "by": ctx.caller})


def _pick(ctx: Context, a: dict):
    from geminga.mentions import datasets_in
    text = str(a.get("text") or "")
    if not text.strip():
        raise ToolError("give text: a chat, a list or a paragraph that names datasets")
    leads = datasets_in(text)
    out = {"datasets": [compact_lead(lead.to_dict()) for lead in leads], "n": len(leads)}
    if a.get("keep", True) and leads:
        conv = _conversation(ctx, a)
        out["kept"] = conv.add_leads(leads, "tool" if ctx.caller == "model" else ctx.caller)
        out["conversation"] = conv.id
        _touched(ctx, conv, out["kept"])
    return out


def _plan(ctx: Context, a: dict):
    import geminga as g
    acc = str(a.get("accession") or "").strip()
    if not acc:
        raise ToolError("give accession: GSE…, SRR…, PRJNA…, E-MTAB-…, a Zenodo DOI …")
    p = g.plan_many([acc], offline=bool(a.get("offline", False)))[acc]
    best = p.best
    return {"accession": p.accession, "kind": p.kind, "files": p.files, "total_bytes": p.total_bytes,
            "streamable": p.streamable, "cheapest_cost_usd": p.cheapest_cost,
            "best_route": ({"kind": best.kind, "url": best.url, "bytes": best.bytes, "tool": best.tool,
                            "needs_auth": best.needs_auth} if best else None),
            "routes": len(p.routes), "explain": _clip(p.explain(), 1200)}


def _conversation(ctx: Context, a: dict):
    from .console import console_of
    cid = str(a.get("conversation") or "").strip()
    con = console_of(ctx.session)
    if cid:
        return con.get(cid)
    if ctx.conversation is not None:
        return ctx.conversation
    return con.agents()


def _keep(ctx: Context, a: dict):
    items = a.get("datasets")
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list) or not items:
        raise ToolError("give datasets: a list of {accession, title, organism, tissue, assay, disease, n_cells, notes}")
    conv = _conversation(ctx, a)
    kept = conv.keep(items, source="model" if ctx.caller == "model" else ctx.caller)
    _touched(ctx, conv, kept)
    return {"kept": kept, "conversation": conv.id, "in_basket": len(conv.basket)}


def _kept(ctx: Context, a: dict):
    conv = _conversation(ctx, a)
    return {"conversation": conv.id, "title": conv.title,
            "datasets": [compact_lead(d) for d in conv.basket.values()]}


def _topics(ctx: Context, a: dict):
    conv = _conversation(ctx, a)
    k = a.get("n_topics")
    d = conv.topics(int(k) if k else None)
    return {"conversation": conv.id, "n_topics": d.get("n_topics"),
            "topics": [{"label": t["label"], "share": t["share"], "words": [w for w, _ in t["words"]][:8],
                        "datasets": t["docs"],
                        "features": {f: [v for v, _ in vs[:3]] for f, vs in (t.get("features") or {}).items()}}
                       for t in d.get("topics") or []],
            "keywords": d.get("keywords", [])[:15]}


def _open(ctx: Context, a: dict):
    s = ctx.session
    snap = s.budget_snapshot()
    paths = {ds.id: ds.target for ds in list(s.datasets.values())}
    out = [{"id": d["id"], "name": d["name"], "kind": d["kind"], "family": d["family"], "state": d["state"],
            "path": paths.get(d["id"], ""), "slice_bytes": d["slice"], "used_bytes": d["used"]}
           for d in snap.get("datasets") or []]
    ram = (snap.get("tiers") or {}).get("ram") or {}
    return {"datasets": out, "ceiling_bytes": ram.get("capacity"), "free_bytes": ram.get("free")}


def _resolve_dataset(ctx: Context, name: str):
    """An open dataset's id, a catalog key, or a path -> (what the journal takes, the catalog entry)."""
    s = ctx.session
    if name in s.datasets:
        d = s.datasets[name]
        e = s.catalog.get(d.catalog_key) if d.catalog_key else None
        if e is None:                            # not cataloged yet, or its entry was forgotten
            k = s.note_in_catalog(d)
            e = s.catalog.get(k) if k else None
        return (d.key or d.target), e
    e = s.catalog.get(name)
    if e is None:
        k = s.catalog.key_for(name)
        e = s.catalog.get(k) if k else None
    if e is not None:
        return (e.dataset_key or e.target), e
    return name, None


def _trail(ctx: Context, a: dict):
    target, e = _resolve_dataset(ctx, str(a["dataset"]))
    t = ctx.session.journal().trail(target, project=a.get("project") or None)
    d = t.to_dict(places=int(a.get("places") or 15))
    return {"dataset": t.name, "path": t.path, "records": t.n, "bytes_read": t.bytes,
            "first": t.first, "last": t.last, "projects": t.projects,
            "last_place": {k: d["last_place"][k] for k in ("text", "window", "level", "where", "t", "project")}
            if d["last_place"] else None,
            "visits": [{"start": v["start"], "end": v["end"], "project": v["project"], "reads": v["reads"],
                        "places": v["places"], "bytes": v["bytes"],
                        "ended_at": (v["last"] or {}).get("text", "")} for v in d["visits"][:10]],
            "places": [{"where": p["text"], "window": p["window"], "level": p["level"], "coordinates": p["where"],
                        "times_read": p["n"], "last": p["last"], "projects": p["projects"],
                        "notes": [n["text"] for n in p["notes"]]} for p in d["places"]],
            "n_places": d["n_places"],
            "notes": [{"t": n["t"], "text": _clip(n["text"], 400), "project": n["project"], "at": n["place"]}
                      for n in d["notes"][:30]]}


def _note(ctx: Context, a: dict):
    name = str(a["dataset"])
    target, e0 = _resolve_dataset(ctx, name)
    # a record needs the dataset itself (path and key), not just the key a search takes
    from geminga.selections import dataset_key
    s = ctx.session
    path = s.datasets[name].target if name in s.datasets else (e0.target if e0 is not None else name)
    dk = dataset_key(path)
    if name in s.datasets and s.datasets[name].key:
        dk["key"] = s.datasets[name].key
    target = dk
    j = ctx.session.journal()
    kw = {"via": f"geminga-ui/{ctx.caller}"}
    if a.get("project"):
        kw["project"] = str(a["project"])
    e = j.note(target, str(a["text"]), window=a.get("window"), level=a.get("level") or None,
               where=a.get("where") or None, **kw)
    return {"written": e is not None, "id": e.id if e else None, "project": e.project if e else None}


def _catalog(ctx: Context, a: dict):
    c = ctx.session.catalog
    if a.get("dataset"):
        _t, e = _resolve_dataset(ctx, str(a["dataset"]))
        rows = [e] if e is not None else []
    else:
        rows = c.find(str(a.get("query") or "")) if a.get("query") else list(c.entries().values())
        if a.get("project"):
            rows = [e for e in rows if a["project"] in e.projects]
    one = len(rows) == 1
    out = []
    for e in rows[: int(a.get("limit") or 25)]:
        d = {"key": e.key, "path": e.target, "format": e.kind, "holds": e.summary, "bytes": e.size_bytes,
             "assay": e.assay or e.facets.get("assay", ""), "facets": e.facets, "projects": e.projects,
             "accessions": e.accessions, "note": _clip(e.note, 300)}
        if one:                                  # one entry: also what its headers say
            x = (e.metadata or {}).get("extracted") or {}
            d["shape"] = x.get("shape")
            cols = (x.get("fields") or {}).get("obs_columns") or (x.get("fields") or {}).get("columns")
            if isinstance(cols, dict):
                d["columns"] = {k: (v.get("categories") or v.get("type")) for k, v in list(cols.items())[:40]
                                if isinstance(v, dict)}
        out.append(d)
    return {"n": len(rows), "entries": out, "projects": sorted(c.projects())}


def _check(ctx: Context, a: dict):
    from geminga.lookup import check_lead, look_up
    accs = a.get("accessions")
    if isinstance(accs, str):
        accs = [accs]
    accs = [str(x).strip() for x in accs or [] if str(x).strip()][:10]
    if not accs:
        raise ToolError("give accessions: one to ten, such as GSE131928 or PRJNA994130")
    out = []
    conv = ctx.conversation
    if conv is None and a.get("conversation"):
        conv = _conversation(ctx, a)
    for acc in accs:
        rec = look_up(acc)
        lead = None
        if conv is not None:
            lead = next((d for d in conv.basket.values()
                         if acc.lower() in {x["id"].lower() for x in d.get("accessions") or []}), None)
        v = check_lead(lead, rec) if lead is not None else rec
        if lead is not None:
            conv.set_check(lead["id"], v)
        out.append({k: v.get(k) for k in ("accession", "state", "repository", "title", "organism", "facts", "url", "note")
                    if v.get(k) not in (None, "", [], {})})
    if conv is not None:
        _touched(ctx, conv, [])
    return {"checked": out}


TOOLS: list = [
    Tool("find_datasets", "Find datasets on this machine",
         "Search everything GEMINGA knows here — the datasets under the configured folders, the open ones, "
         "bookmarks, the catalog and the journal of what was read — by name, path, kind, organism, gene or "
         "accession. Use it before suggesting a download: the data may already be here.",
         {"type": "object", "properties": {
             "query": {"type": "string", "description": "Words, a file name, an accession or a gene"},
             "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10}},
          "required": ["query"], "additionalProperties": False}, _find),
    Tool("look_inside", "Look inside a dataset",
         "The first or last records of a dataset, the way head and tail show a text file: cells and genes of "
         "an h5ad or 10x file, bins of a Stereo-seq GEF, spots of Visium, rows of a table, reads of a BAM or "
         "FASTQ, variants of a VCF (a region such as chr2:1,000,000-2,000,000 for an indexed VCF or BAM). "
         "Takes a path under the folders, an http(s)/ftp URL (read in place, nothing downloaded) or an "
         "accession (its first file).",
         {"type": "object", "properties": {
             "target": {"type": "string", "description": "A path, a URL or an accession"},
             "end": {"type": "string", "enum": ["head", "tail"], "default": "head"},
             "n": {"type": "integer", "minimum": 1, "maximum": 30, "default": 8},
             "region": {"type": "string", "description": "A genomic region, a modality or a sheet name"}},
          "required": ["target"], "additionalProperties": False}, _look),
    Tool("pick_up_datasets", "Pick up datasets named in a text",
         "Read a text — a chat with Claude, Gemini or ChatGPT, a list, a paragraph — and return every dataset "
         "it names: accessions (GEO, SRA, ENA, BioProject, ArrayExpress, EGA, dbGaP, CNGB, Zenodo, figshare, "
         "CELLxGENE, HCA, TCGA …) with the organism, tissue, assay, disease, platform and counts the text gave.",
         {"type": "object", "properties": {
             "text": {"type": "string", "description": "The text to read"},
             "keep": {"type": "boolean", "default": True,
                      "description": "Also keep them in the conversation's basket"},
             "conversation": {"type": "string", "description": "A conversation id; default: this one, or "
                                                               "\"From agents\" for callers from outside"}},
          "required": ["text"], "additionalProperties": False}, _pick),
    Tool("plan_fetch", "Price getting an accession",
         "Every route to an accession's files — HTTPS, FTP, IBM Aspera, the AWS Open Data bucket, NCBI "
         "prefetch — with sizes, cost and whether GEMINGA can stream it in place. Resolves online (ENA, NCBI) "
         "unless offline is true.",
         {"type": "object", "properties": {
             "accession": {"type": "string"},
             "offline": {"type": "boolean", "default": False}},
          "required": ["accession"], "additionalProperties": False}, _plan),
    Tool("keep_datasets", "Keep datasets in the basket",
         "Record datasets you recommend, with what you know of each, in the user's basket (a Console "
         "conversation) where they can be checked against the archives and sent to the Inventory. Only real "
         "accessions: never invent one.",
         {"type": "object", "properties": {
             "datasets": {"type": "array", "items": {"type": "object", "properties": {
                 "accession": {"type": "string"}, "title": {"type": "string"}, "organism": {"type": "string"},
                 "tissue": {"type": "string"}, "assay": {"type": "string"}, "disease": {"type": "string"},
                 "platform": {"type": "string"}, "n_cells": {"type": "integer"}, "n_samples": {"type": "integer"},
                 "notes": {"type": "string"}}, "required": ["accession"]}},
             "conversation": {"type": "string", "description": "A conversation id; default: this one"}},
          "required": ["datasets"], "additionalProperties": False}, _keep, read_only=False),
    Tool("list_kept_datasets", "List the basket",
         "The datasets kept in a conversation's basket so far, with their facets and whether they were "
         "checked against the archives.",
         {"type": "object", "properties": {"conversation": {"type": "string"}}, "additionalProperties": False},
         _kept),
    Tool("dataset_topics", "Topics of the basket",
         "Group the kept datasets into topics (LDA over what was said about them) with each topic's words "
         "and features (the organisms, assays and tissues of its datasets), and the keywords overall.",
         {"type": "object", "properties": {
             "conversation": {"type": "string"},
             "n_topics": {"type": "integer", "minimum": 1, "maximum": 8}}, "additionalProperties": False},
         _topics),
    Tool("check_accessions", "Check accessions against the archives",
         "Ask each archive whether an accession exists and what it is: GEO, SRA/ENA, BioProject, BioSample, "
         "ArrayExpress, data DOIs (Zenodo, figshare, Mendeley, Dryad …), CELLxGENE and HCA. Returns found, missing, "
         "private or unknown, with the archive's own title and organism. Check before recommending an accession "
         "you are not sure of.",
         {"type": "object", "properties": {
             "accessions": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 10},
             "conversation": {"type": "string", "description": "Also record the verdicts on this basket's datasets"}},
          "required": ["accessions"], "additionalProperties": False}, _check),
    Tool("list_open_datasets", "List the open datasets",
         "The datasets open in this workspace, each with its slice of the RAM ceiling.",
         {"type": "object", "properties": {}, "additionalProperties": False}, _open),
    Tool("catalog", "Look in the catalog",
         "The catalog of datasets on this machine: what each file's own headers say it holds (cells, genes, "
         "columns, voxel size), its facets (organism, tissue, assay, donor), its projects and the accessions it "
         "came from. Give `dataset` (an open dataset's id, a catalog key or a path) for one entry with its "
         "columns, or `query` and/or `project` to list several.",
         {"type": "object", "properties": {
             "dataset": {"type": "string"}, "query": {"type": "string"}, "project": {"type": "string"},
             "limit": {"type": "integer", "minimum": 1, "maximum": 100}}, "additionalProperties": False},
         _catalog),
    Tool("dataset_trail", "Where a dataset was accessed",
         "Where and when one dataset was read, from the journal: its visits (time, project, how much), the "
         "distinct places read (window, resolution, other coordinates) with the notes written there, and the "
         "last place. `dataset` is an open dataset's id, a catalog key or a path.",
         {"type": "object", "properties": {
             "dataset": {"type": "string"}, "project": {"type": "string"},
             "places": {"type": "integer", "minimum": 1, "maximum": 100}},
          "required": ["dataset"], "additionalProperties": False}, _trail),
    Tool("write_note", "Write a note on a dataset",
         "Write a note into the journal against a dataset, optionally at a place: `window` in the dataset's own "
         "coordinates, `level` (its resolution), and `where` for other coordinates such as "
         "{\"locus\": \"chr7:55019017-55211628\"} or {\"axis\": 2, \"index\": 88}. Filed under the project in "
         "use unless `project` is given.",
         {"type": "object", "properties": {
             "dataset": {"type": "string"}, "text": {"type": "string", "minLength": 1, "maxLength": 4000},
             "window": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 6},
             "level": {"type": "object"}, "where": {"type": "object"}, "project": {"type": "string"}},
          "required": ["dataset", "text"], "additionalProperties": False}, _note, read_only=False),
]

_BY_NAME = {t.name: t for t in TOOLS}


def get(name: str) -> Tool:
    t = _BY_NAME.get(name)
    if t is None:
        raise ToolError(f"no tool {name!r}; there are {', '.join(_BY_NAME)}")
    return t


def _validate(t: Tool, args: dict) -> dict:
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ToolError(f"{t.name} takes a JSON object of arguments")
    props = t.parameters.get("properties") or {}
    for r in t.parameters.get("required") or []:
        if args.get(r) in (None, ""):
            raise ToolError(f"{t.name} needs {r}")
    if t.parameters.get("additionalProperties") is False:
        extra = [k for k in args if k not in props]
        if extra:
            raise ToolError(f"{t.name} does not take {', '.join(extra)}")
    for k, v in args.items():
        typ = (props.get(k) or {}).get("type")
        if typ == "integer" and v is not None and not isinstance(v, bool):
            try:
                args[k] = int(v)
            except (TypeError, ValueError):
                raise ToolError(f"{k} is a whole number")
        elif typ == "boolean" and isinstance(v, str):
            args[k] = v.lower() in ("1", "true", "yes")
    return args


# ---- the library's own tools for models (geminga.llm), through the interface's doors --------
# `describe_file` and `list_datasets` are defined once, in the library, and work without the
# interface. Here they are offered beside the interface's own tools, confined to the folders the
# session may read and using its catalog and journal. A refusal from the library (an error with
# a hint) becomes this registry's ToolError, the hint kept.

def _library_box(ctx: Context):
    from geminga.llm import ToolBox
    s = ctx.session
    box = getattr(s, "_llm_box", None)
    roots = list(s.roots.roots)
    if box is None or box.roots != [os.path.realpath(r) for r in roots]:
        box = ToolBox(roots or [os.path.expanduser("~")], catalog=s.catalog, journal=s.journal())
        s._llm_box = box
    return box


def _from_library(name: str):
    def run(ctx: Context, a: dict):
        res = _library_box(ctx).call(name, a)
        if isinstance(res, dict) and "error" in res:
            raise ToolError(res["error"] + (f". {res['hint']}" if res.get("hint") else ""))
        return res
    return run


def _add_library_tools() -> None:
    try:
        from geminga.llm import TOOLS_BY_NAME
    except ImportError:                              # an older library: the interface's own remain
        return
    have = {t.name for t in TOOLS}
    for name, title in (("describe_file", "What a file says about itself"),
                        ("list_datasets", "List the datasets in a folder")):
        t = TOOLS_BY_NAME.get(name)
        if t is not None and name not in have:
            tool = Tool(name, title, t.description, t.parameters, _from_library(name))
            TOOLS.append(tool)
            _BY_NAME[name] = tool


_add_library_tools()


def call(ctx: Context, name: str, args: Optional[dict] = None):
    """Run a tool. Raises ToolError with a message meant for the caller."""
    from .web import HTTPError
    t = get(name)
    args = _validate(t, dict(args or {}))
    try:
        return t.fn(ctx, args)
    except ToolError:
        raise
    except HTTPError as e:
        raise ToolError(e.message)
    except (KeyError, FileNotFoundError, PermissionError, ValueError, MemoryError, TimeoutError) as e:
        raise ToolError(f"{type(e).__name__}: {e}")


def schemas(style: str = "plain") -> list:
    """The tools as a model's API wants them: "openai" (function calling), "anthropic" (tool use),
    "mcp" (tools/list), or "plain"."""
    out = []
    for t in TOOLS:
        if style == "openai":
            out.append({"type": "function", "function": {"name": t.name, "description": t.description,
                                                         "parameters": t.parameters}})
        elif style == "anthropic":
            out.append({"name": t.name, "description": t.description, "input_schema": t.parameters})
        elif style == "mcp":
            out.append({"name": t.name, "title": t.title, "description": t.description, "inputSchema": t.parameters,
                        "annotations": {"title": t.title, "readOnlyHint": t.read_only,
                                        "openWorldHint": t.name in ("plan_fetch", "look_inside", "check_accessions")}})
        else:
            out.append(t.schema())
    return out


def openapi(server_url: str = "", version: str = "") -> dict:
    """An OpenAPI 3.1 description of the HTTP tools, for agent frameworks that import one."""
    paths = {}
    for t in TOOLS:
        paths[f"/api/tools/{t.name}"] = {"post": {
            "operationId": t.name, "summary": t.title, "description": t.description,
            "requestBody": {"required": True, "content": {"application/json": {"schema": t.parameters}}},
            "responses": {"200": {"description": "The tool's result",
                                  "content": {"application/json": {"schema": {"type": "object"}}}},
                          "400": {"description": "The arguments were not right; `error` says why"}}}}
    doc = {"openapi": "3.1.0",
           "info": {"title": "GEMINGA tools", "version": version or "1",
                    "description": "GEMINGA's tools for agents: find, look inside, pick up datasets from a text, "
                                   "price a fetch, keep datasets, topics. Authenticate with the server's token "
                                   "as a Bearer token."},
           "paths": paths,
           "components": {"securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}}},
           "security": [{"bearer": []}]}
    if server_url:
        doc["servers"] = [{"url": server_url}]
    return doc
