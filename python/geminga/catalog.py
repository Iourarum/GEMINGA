"""A lab notebook for streamed datasets.

Students lose track of what they streamed, from where, and what it turned out to be. The
catalog is a durable, append-only record of exactly that: one JSON object per event, written
to a file you can read with `cat`, grep with `grep`, and query with DuckDB if it is installed.

JSONL first, on purpose. A text log survives a corrupted index, a half-written database and a
version bump; it diffs, it greps, and it copies between machines. DuckDB is layered on top as
a query surface over the same file rather than as the storage itself, so nothing is lost if it
is missing.
"""
from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Optional, Sequence

__all__ = ["Catalog", "CatalogEntry", "ScanReport", "catalog", "CATALOG_SCHEMA", "FACETS",
           "SHEET_COLUMNS"]


def _append_line(path: str, line: str, expect: Optional[tuple] = None) -> Optional[tuple]:
    """Append one line to a JSONL log, and say whether the caller's cache survived the write.

    Two things go wrong with a bare ``open(path, "a").write(line)``:

    * A writer that died mid-line leaves a tail with no newline. The next record lands on that
      same line, and a fresh reader then loses *both* — the torn one and the new one. So if the
      file is non-empty and does not end in a newline, one is written first.
    * Another process may append between the caller deciding its cache is current and this
      write. Stamping the cache with the file's *new* size and mtime would then vouch for an
      event the cache never saw. So the open handle is measured with ``fstat`` before and after:
      the cache is only advanced if the file really went from the signature the caller holds
      (``expect``, a ``(size, mtime_ns)`` pair) to that size plus exactly the bytes written here.

    Returns the file's ``(size, mtime_ns)`` after the write when the cache may be advanced to it,
    otherwise ``None`` — the caller must then drop its cache and re-read the log.
    """
    data = line.encode("utf-8")
    with open(path, "a+b") as fh:
        before = os.fstat(fh.fileno())
        if before.st_size:
            fh.seek(before.st_size - 1)
            if fh.read(1) != b"\n":                  # a torn tail: start this record on a fresh line
                data = b"\n" + data
        fh.write(data)                               # append mode: always lands at the end
        fh.flush()
        after = os.fstat(fh.fileno())
    if expect is None or (before.st_size, before.st_mtime_ns) != tuple(expect):
        return None                                  # somebody wrote between the check and the open
    if after.st_size != before.st_size + len(data):
        return None                                  # somebody wrote between our open and our close
    return (after.st_size, after.st_mtime_ns)


#: Bumped only on an incompatible change. Additive fields keep the number. Other tools —
#: HyVESTA pulls facets from this file, PRISM dispatches on it — read the catalog now, so the
#: record shape is a contract: renaming, retyping or removing a field is a schema bump.
CATALOG_SCHEMA = "geminga.catalog/1"

#: The facet keys downstream tools may rely on. Values are free strings — use ontology terms
#: where you have them (UBERON, CL, MONDO, EFO) — but the keys are fixed, so a consumer can ask
#: facets_for(key)["tissue"] and never guess a column name.
FACETS = ("organism", "tissue", "assay", "disease", "sample", "donor", "condition", "platform")


@dataclass
class CatalogEntry:
    """One dataset, as the analyst understands it."""
    key: str
    target: str
    url: str = ""
    kind: str = ""               # format
    molecule: str = ""
    assay: str = ""
    assay_confidence: float = 0.0
    modality: str = ""
    note: str = ""
    tags: list = field(default_factory=list)
    bytes_streamed: int = 0
    metadata: dict = field(default_factory=dict)
    protocol_summary: str = ""
    sources: list = field(default_factory=list)
    first_seen: float = 0.0
    last_seen: float = 0.0
    host: str = ""
    facets: dict = field(default_factory=dict)      # controlled keys, see FACETS
    local_paths: list = field(default_factory=list)  # where copies and regions live
    projects: list = field(default_factory=list)    # the projects it is used in
    dataset_key: str = ""        # its key in the journal and the selection book
    accessions: list = field(default_factory=list)  # archive accessions it came from
    size_bytes: int = 0          # on disk, when last looked at
    summary: str = ""            # one line from its headers: "1,306,127 cells × 27,998 features"

    #: Field -> (JSON type, meaning). This is the contract; keep it in step with the class.
    SCHEMA = {
        "key":              ("string",  "analyst's short name; unique within a catalog"),
        "target":           ("string",  "path or Hub id as opened"),
        "url":              ("string",  "where it was downloaded from, if known"),
        "kind":             ("string",  "container format, e.g. 'AnnData h5ad'"),
        "molecule":         ("string",  "DNA | RNA | protein | lipid | metabolite | image | mixed"),
        "assay":            ("string",  "profiler's leading assay hypothesis"),
        "assay_confidence": ("number",  "probability of that hypothesis, 0..1"),
        "modality":         ("string",  "single | multi-modal | unknown"),
        "note":             ("string",  "free text"),
        "tags":             ("array of string", "free labels"),
        "bytes_streamed":   ("integer", "cumulative bytes streamed through GEMINGA"),
        "metadata":         ("object",  "profiler metadata; keys not frozen"),
        "protocol_summary": ("string",  "assistant or analyst prose about the protocol"),
        "sources":          ("array of string", "links worth reading"),
        "first_seen":       ("number",  "unix time"),
        "last_seen":        ("number",  "unix time"),
        "host":             ("string",  "machine that wrote the record"),
        "facets":           ("object",  f"keys from FACETS {FACETS}; string values"),
        "local_paths":      ("array of string", "absolute paths of local copies or regions"),
        "projects":         ("array of string", "projects the dataset is used in"),
        "dataset_key":      ("string",  "its key in the journal (blake2b of path and size)"),
        "accessions":       ("array of string", "archive accessions named by its path or sidecars"),
        "size_bytes":       ("integer", "bytes on disk when last looked at"),
        "summary":          ("string",  "one line read from its headers"),
    }

    @classmethod
    def from_event(cls, ev: dict) -> "CatalogEntry":
        """Tolerant constructor: unknown fields are ignored, missing ones default."""
        return cls(**{f: ev[f] for f in cls.__dataclass_fields__ if f in ev})

    def line(self) -> str:
        a = f"{self.assay} ({self.assay_confidence:.0%})" if self.assay else "assay unknown"
        return f"{self.key:<20} {self.kind or '?':<18} {a:<28} {self.target}"


class Catalog:
    """Append-only JSONL, with a folded current view.

        cat = g.catalog("~/geminga-catalog.jsonl")
        cat.record("chip1", "run1.gef", url=..., profile=prof, note="tumour section")
        cat.find("stereo")
        cat.print_table()
    """

    def __init__(self, path: str = "~/.geminga/catalog.jsonl"):
        # absolute, so a later os.chdir() cannot fork the log into a second file
        self.path = os.path.abspath(os.path.expanduser(path))
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.host = socket.gethostname()
        self._fold: Optional[tuple] = None          # ((size, mtime_ns), folded dict)
        # path -> key, kept beside the fold so finding an entry by its file is one lookup;
        # without it a scan of n files over n entries compares n * n paths
        self._paths: Optional[tuple] = None         # (the folded dict it indexes, targets, copies, by key)

    def _signature(self) -> Optional[tuple]:
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            return None
        return (st.st_size, st.st_mtime_ns)

    # ---- writing ----
    def _append(self, obj: dict) -> None:
        obj = dict(obj)
        obj.setdefault("ts", time.time())
        obj.setdefault("schema", CATALOG_SCHEMA)
        line = json.dumps(obj, default=str)
        fold = self._fold if self._fold is not None and self._fold[0] == self._signature() else None
        # The cache is advanced only if the file went from the signature it was built against to
        # exactly that plus this line; if another process appended in between, drop it and re-read.
        sig = _append_line(self.path, line + "\n", fold[0] if fold is not None else None)
        if fold is not None and sig is not None:
            self._apply(fold[1], json.loads(line))
            self._fold = (sig, fold[1])
            if self._paths is not None and self._paths[0] is fold[1] and obj.get("key"):
                self._index_key(str(obj["key"]))
        else:
            self._fold = None
            self._paths = None

    @staticmethod
    def _norm(target: str) -> str:
        """How a target is compared: a URL as it is; a path with its symlinks followed, so two
        ways of writing one file find one entry."""
        return target if "://" in target else os.path.realpath(os.path.expanduser(target))

    def _path_index(self) -> tuple:
        """`(targets, copies)`: absolute path or URL -> key. Built once per fold, then kept
        current by `_append`. Where two entries name one file, the older entry is found."""
        folded = self._folded()
        if self._paths is None or self._paths[0] is not folded:
            self._paths = (folded, {}, {}, {})
            for k in folded:
                self._index_key(k)
        return self._paths[1], self._paths[2]

    def _index_key(self, key: str) -> None:
        folded, targets, copies, by_key = self._paths
        for table, path in by_key.pop(key, ()):
            if table.get(path) == key:
                del table[path]
        e = folded.get(key)
        if e is None:
            # forgotten: another entry may name the same file and must now be the one found,
            # so the index is rebuilt on the next lookup rather than patched
            self._paths = None
            return
        mine = []
        t = self._norm(e.target)
        if t and targets.setdefault(t, key) == key:
            mine.append((targets, t))
        for p in e.local_paths:
            if copies.setdefault(p, key) == key:
                mine.append((copies, p))
        by_key[key] = mine

    @staticmethod
    def _clean_facets(facets: Optional[dict]) -> dict:
        """Keep only the controlled keys; a typo in a key is a silent data loss, so say so."""
        if not facets:
            return {}
        bad = [k for k in facets if k not in FACETS]
        if bad:
            raise KeyError(f"unknown facet key(s) {bad}; allowed: {list(FACETS)}. "
                           f"Put anything else in metadata= or tags=.")
        return {k: str(v) for k, v in facets.items() if v is not None and str(v) != ""}

    def record(self, key: str, target: Any, url: str = "", profile=None,
               note: str = "", tags: Optional[list] = None,
               bytes_streamed: int = 0, protocol_summary: str = "",
               sources: Optional[list] = None, facets: Optional[dict] = None,
               local_paths: Optional[list] = None, project: Optional[str] = None,
               extract: bool = False, **extra) -> CatalogEntry:
        """Record (or update) what a dataset is. Safe to call repeatedly.

        ``extract=True`` reads the file's own headers (`geminga.extract_metadata`): its counts,
        columns, voxel size and so on go to ``metadata["extracted"]``, a one-line ``summary``
        and its ``size_bytes`` are kept, accessions named in its path are listed, and any facet
        the file states without ambiguity fills a facet the analyst has not set
        (``metadata["facets_from_file"]`` lists which). ``project=`` adds a project to it.

        The profiler's assay is mirrored into ``facets["assay"]`` for as long as the analyst has
        not named one: ``metadata["assay_from_profiler"]`` is True while the facet is the
        profiler's (so a newer profile refreshes it) and False once a person set it, in
        ``facets=`` here or via :meth:`annotate` (after which no profile overwrites it).
        """
        now = time.time()
        prev = self.get(key)
        # who owns the assay facet: the profiler (True), the analyst (False), or nobody yet (None)
        auto_assay = prev.metadata.get("assay_from_profiler") if prev else None
        e = CatalogEntry(
            key=key, target=str(target), url=url or (prev.url if prev else ""),
            note=note or (prev.note if prev else ""),
            tags=list(tags or (prev.tags if prev else [])),
            bytes_streamed=int(bytes_streamed) + (prev.bytes_streamed if prev else 0),
            protocol_summary=protocol_summary or (prev.protocol_summary if prev else ""),
            sources=list(sources or (prev.sources if prev else [])),
            first_seen=prev.first_seen if prev else now, last_seen=now, host=self.host,
            facets=dict(prev.facets) if prev else {},
            local_paths=list(prev.local_paths) if prev else [],
            projects=list(prev.projects) if prev else [],
            dataset_key=prev.dataset_key if prev else "",
            accessions=list(prev.accessions) if prev else [],
            size_bytes=prev.size_bytes if prev else 0,
            summary=prev.summary if prev else "",
        )
        if profile is not None:
            e.kind = profile.format or ""
            e.molecule = profile.molecule or ""
            e.modality = profile.modality
            if profile.best:
                e.assay = profile.best.label
                e.assay_confidence = float(profile.best.probability)
            e.metadata = dict(profile.metadata)
            e.metadata["confident"] = profile.confident
            if not profile.confident and profile.best:
                e.metadata["unsettled_because"] = profile.best.distinguish
        elif prev:
            e.kind, e.molecule, e.assay = prev.kind, prev.molecule, prev.assay
            e.assay_confidence, e.modality = prev.assay_confidence, prev.modality
            e.metadata = dict(prev.metadata)
        if prev and profile is not None:           # a new profile does not erase what others wrote
            for k in ("extracted", "facets_from_file", "extract_error", "sheet", "bundle_mtime"):
                if k in prev.metadata and k not in e.metadata:
                    e.metadata[k] = prev.metadata[k]
        e.metadata.update(extra)
        given = self._clean_facets(facets)
        e.facets.update(given)
        from_file = [k for k in e.metadata.get("facets_from_file", []) if k not in given]
        if extract:
            self._extract_into(e, from_file, given)
        if from_file or "facets_from_file" in e.metadata:
            e.metadata["facets_from_file"] = from_file
        project = str(project or "").strip()
        if project and project not in e.projects:
            e.projects.append(project)
        # the profiler's assay is a facet too — until the analyst names one, and only then final
        if "assay" in given:
            auto_assay = False
        elif e.assay and ("assay" not in e.facets or auto_assay is True):
            e.facets["assay"] = e.assay
            auto_assay = True
        if auto_assay is not None:
            e.metadata["assay_from_profiler"] = bool(auto_assay)
        for p in (local_paths or []):
            p = os.path.abspath(os.path.expanduser(str(p)))
            if p not in e.local_paths:
                e.local_paths.append(p)
        self._append({"event": "record", **asdict(e)})
        return e

    @staticmethod
    def _extract_into(e: CatalogEntry, from_file: list, given: dict) -> None:
        """Read the target's headers into the entry (see `record(extract=True)`)."""
        from .metadata import compact, extract_metadata, summary_line
        target = e.target
        if "://" in target or not os.path.exists(os.path.expanduser(target)):
            return
        try:
            m = extract_metadata(target)
        except Exception as err:                 # a catalog write never fails on a strange file
            e.metadata["extract_error"] = f"{type(err).__name__}: {err}"
            return
        e.metadata.pop("extract_error", None)
        e.metadata["extracted"] = compact(m)
        if os.path.isdir(os.path.expanduser(target)):
            e.metadata["bundle_mtime"] = _bundle_mtime(os.path.expanduser(target))
        else:
            e.metadata.pop("bundle_mtime", None)
        e.size_bytes = int(m.get("bytes") or 0)
        e.summary = summary_line(m)
        if not e.kind:
            e.kind = str(m.get("container") or "")
        for a in m.get("accessions") or []:
            if a not in e.accessions:
                e.accessions.append(a)
        try:
            from .selections import dataset_key
            e.dataset_key = str(dataset_key(os.path.abspath(os.path.expanduser(target)))["key"])
        except Exception:
            pass
        for k, v in (m.get("facets") or {}).items():
            if k not in FACETS or k in given or not v:
                continue
            # a facet the file states fills an empty one, and refreshes one it filled before;
            # the assay facet stays the profiler's while the profiler owns it
            if k == "assay" and e.metadata.get("assay_from_profiler") and e.facets.get("assay"):
                continue
            if k not in e.facets or k in from_file:
                e.facets[k] = str(v)
                if k not in from_file:
                    from_file.append(k)

    # ---- finding a dataset's entry, and making one ----
    def key_for(self, target: Any) -> Optional[str]:
        """The key of the entry whose target (or a local copy) is this path or URL, or None.
        One dictionary lookup, however large the catalog."""
        t = self._norm(str(target))
        targets, copies = self._path_index()
        return targets.get(t) or copies.get(t)

    @staticmethod
    def _safe_key(name: str) -> str:
        """A key is one segment of a URL: no slash, and none of `# ? %`."""
        out = "".join("_" if c in "/\\#?%" or ord(c) < 32 else c for c in str(name)).strip()
        return (out + "_") if out in _RESERVED_KEYS else out

    def _new_key(self, target: str) -> str:
        """A short name nobody else has: the file's stem; with its folder when that is taken."""
        t = target.rstrip("/")
        base = os.path.basename(t) or t
        stem = base
        for ext in (".gz", ".bgz"):
            if stem.lower().endswith(ext):
                stem = stem[:-len(ext)]
        stem = os.path.splitext(stem)[0] if "." in stem[1:] else stem
        if stem.lower().endswith((".ome", ".nii")):
            stem = stem.rsplit(".", 1)[0]
        stem = self._safe_key(stem) or "dataset"      # (also: never a name the routes use)
        taken = self._folded()
        if stem not in taken:
            return stem
        # the same name elsewhere: told apart by its folder ("s@b", then "s@a.b")
        parts = [self._safe_key(p) for p in os.path.dirname(t).replace("\\", "/").split("/") if p]
        for n in (1, 2, 3):
            key = f"{stem}@{'.'.join(parts[-n:])}"
            if parts and key not in taken:
                return key
        import hashlib
        return f"{stem}~{hashlib.blake2b(t.encode(), digest_size=3).hexdigest()}"

    def ensure(self, target: Any, *, key: Optional[str] = None, project: Optional[str] = None,
               extract: bool = True, refresh: bool = False, **fields) -> CatalogEntry:
        """The entry for `target`, made if there is none: what opening a dataset should call.

        An existing entry is found by its path, whatever its key. Its headers are read again
        only when the file's size changed (or `refresh=True`), so calling this on every open
        costs one `stat`. `project=` adds the project; other `fields` go to `record()`.

        `key=` names a new entry. It is only a wish: if that key already belongs to another
        file, the new entry gets a name of its own (as from a scan) and the other is untouched.
        """
        t = str(target)
        local = "://" not in t
        if local:
            t = os.path.abspath(os.path.expanduser(t))
        k = self.key_for(t)
        prev = self.get(k) if k else None
        if prev is None:
            k = self._safe_key(key) if key else ""
            if not k or k in self._folded():
                k = self._new_key(t)
            return self.record(k, t, project=project, extract=extract and local, **fields)
        stale = refresh
        if extract and local and not stale:
            if "extracted" not in prev.metadata and "extract_error" not in prev.metadata:
                stale = True
            else:
                try:
                    if os.path.isdir(t):         # a bundle: has anything at its top level changed
                        stale = _bundle_mtime(t) != prev.metadata.get("bundle_mtime")
                    else:
                        stale = os.path.isfile(t) and os.path.getsize(t) != prev.size_bytes
                except OSError:
                    stale = False
        if stale or fields:
            return self.record(k, prev.target, project=project, extract=stale and local, **fields)
        self.seen(k, project=project)
        return self.get(k)

    def seen(self, key: str, project: Optional[str] = None) -> None:
        """The dataset was used just now (and for `project`): one short line, not a record."""
        ev = {"event": "seen", "key": key}
        if project:
            ev["project"] = str(project)
        self._append(ev)

    def link(self, key: str, project: str) -> None:
        """Say a dataset belongs to a project (it need not have been read for it yet)."""
        project = str(project or "").strip()
        if not project:
            raise ValueError("a project needs a name")
        if self.get(key) is None:
            raise KeyError(f"no catalog entry {key!r}")
        self._append({"event": "link", "key": key, "project": project})

    def unlink(self, key: str, project: str) -> None:
        """Take a dataset out of a project. The journal still says where it was read for it."""
        self._append({"event": "unlink", "key": key, "project": str(project)})

    def forget(self, key: str) -> None:
        """Drop an entry from the catalog's current view. The log keeps its history; recording
        the key again brings a fresh entry."""
        self._append({"event": "forget", "key": key})

    # ---- projects ----
    def define_project(self, name: str, description: str = "", **fields) -> dict:
        """Name a project and say what it is for. Projects need no definition to be used —
        `g.use_project("x")` is enough — but a defined one has a description, and is listed
        before anything was read for it. Extra `fields` (a `root` folder, a `lead`…) are kept."""
        name = str(name or "").strip()
        if not name:
            raise ValueError("a project needs a name")
        ev = {"event": "project", "key": f"project:{name}", "name": name,
              "description": str(description or ""), **fields}
        self._append(ev)
        return self.projects()[name]

    def projects(self) -> dict:
        """`{name: {"description", "created", "datasets": [keys], ...}}`: every project that is
        defined or that an entry belongs to."""
        out: dict = {}
        for ev in self.events():
            if ev.get("event") == "project" and ev.get("name"):
                d = out.setdefault(ev["name"], {"name": ev["name"], "created": ev.get("ts", 0),
                                                "datasets": []})
                d.update({k: v for k, v in ev.items()
                          if k not in ("event", "key", "ts", "schema", "name")})
        for k, e in self._folded().items():
            for p in e.projects:
                out.setdefault(p, {"name": p, "description": "", "created": e.first_seen,
                                   "datasets": []})["datasets"].append(k)
        return out

    def in_project(self, project: str) -> list:
        """The entries that belong to a project."""
        return [_copy_entry(e) for e in self._folded().values() if project in e.projects]

    def note_opened(self, key: str, target: Any, ram: str, note: str = "",
                    project: Optional[str] = None) -> None:
        """Called by Workspace when a cell is added — a breadcrumb, not a full record."""
        ev = {"event": "open", "key": key, "target": str(target),
              "ram": ram, "note": note, "host": self.host}
        if project:
            ev["project"] = str(project)
        self._append(ev)

    def note_streamed(self, key: str, nbytes: int, what: str = "") -> None:
        self._append({"event": "stream", "key": key, "bytes": int(nbytes), "what": what})

    def note_local(self, key: str, path: str, what: str = "") -> None:
        """A copy or an extracted region landed on local disk (staging, harvest)."""
        self._append({"event": "local", "key": key,
                      "path": os.path.abspath(os.path.expanduser(str(path))), "what": what})

    def annotate(self, key: str, facets: Optional[dict] = None, **fields) -> None:
        """Add the analyst's own judgement — the thing automated profiling cannot supply.

        ``fields`` are :class:`CatalogEntry` fields (``note=``, ``tags=``, ``molecule=`` …);
        controlled vocabulary goes in ``facets={"tissue": "cortex"}``. Anything else raises
        ``TypeError`` instead of being logged and then silently dropped when the log is folded.
        """
        settable = [f for f in CatalogEntry.__dataclass_fields__ if f != "key"]
        bad = [f for f in fields if f not in settable]
        if bad:
            as_facets = [f for f in bad if f in FACETS]
            hint = (f" {as_facets} are facet keys: pass facets={{"
                    + ", ".join(f"{f!r}: ..." for f in as_facets) + "}}." if as_facets else "")
            raise TypeError(f"annotate() got unexpected field(s) {bad}.{hint} "
                            f"Fields it can set: {settable}.")
        ev = {"event": "annotate", "key": key, **fields}
        if facets:
            ev["facets"] = self._clean_facets(facets)
        self._append(ev)

    # ---- reading ----
    def events(self) -> Iterator[dict]:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue          # a partial last line survives; skip it

    @staticmethod
    def _apply(out: dict, ev: dict) -> None:
        """Fold one event into the current state. The one place the log's semantics live."""
        k = ev.get("key")
        if not k:
            return
        kind = ev.get("event")
        if kind == "record":
            out[k] = CatalogEntry.from_event(ev)
        elif kind == "local" and k in out:
            p = ev.get("path", "")
            if p and p not in out[k].local_paths:
                out[k].local_paths.append(p)
        elif kind == "stream" and k in out:
            out[k].bytes_streamed += int(ev.get("bytes", 0))
            out[k].last_seen = ev.get("ts", out[k].last_seen)
        elif kind == "annotate" and k in out:
            for f, v in ev.items():
                if f == "facets" and isinstance(v, dict):
                    out[k].facets.update({kk: str(vv) for kk, vv in v.items()})
                    if str(v.get("assay") or "") and isinstance(out[k].metadata, dict):
                        out[k].metadata["assay_from_profiler"] = False   # a person named the assay
                    ff = out[k].metadata.get("facets_from_file") if isinstance(
                        out[k].metadata, dict) else None
                    if ff:                               # ...and these are no longer the file's
                        out[k].metadata["facets_from_file"] = [x for x in ff if x not in v]
                elif f in CatalogEntry.__dataclass_fields__ and f not in ("key",):
                    setattr(out[k], f, v)
        elif kind == "open":
            if k not in out:
                out[k] = CatalogEntry(key=k, target=ev.get("target", ""),
                                      note=ev.get("note", ""),
                                      first_seen=ev.get("ts", 0), last_seen=ev.get("ts", 0))
            p = str(ev.get("project") or "")
            if p and p not in out[k].projects:
                out[k].projects.append(p)
        elif kind in ("seen", "link") and k in out:
            p = str(ev.get("project") or "")
            if p and p not in out[k].projects:
                out[k].projects.append(p)
            if kind == "seen":
                out[k].last_seen = ev.get("ts", out[k].last_seen)
        elif kind == "unlink" and k in out:
            p = str(ev.get("project") or "")
            if p in out[k].projects:
                out[k].projects.remove(p)
        elif kind == "forget":
            out.pop(k, None)

    def _folded(self) -> dict:
        """The log folded into current state, cached against the file's size and mtime and kept
        current across this object's own appends — so `record()` in a loop, which looks each
        key up first, never re-parses the log. Callers get copies; this dict is the cache."""
        sig = self._signature()
        if sig is None:
            return {}
        if self._fold is not None and self._fold[0] == sig:
            return self._fold[1]
        out: dict[str, CatalogEntry] = {}
        for ev in self.events():
            self._apply(out, ev)
        self._fold = (sig, out)
        return out

    def entries(self) -> dict[str, CatalogEntry]:
        """The current state of every key, as copies you may edit."""
        return {k: _copy_entry(e) for k, e in self._folded().items()}

    def get(self, key: str) -> Optional[CatalogEntry]:
        e = self._folded().get(key)
        return _copy_entry(e) if e is not None else None

    def find(self, needle: str) -> list[CatalogEntry]:
        n = needle.lower()
        return [_copy_entry(e) for e in self._folded().values()
                if n in " ".join([e.key, e.target, e.kind, e.assay, e.molecule,
                                  e.note, " ".join(e.tags), e.summary,
                                  " ".join(e.projects), " ".join(e.accessions),
                                  " ".join(e.facets.values())]).lower()]

    def unsettled(self) -> list[CatalogEntry]:
        """Datasets the profiler looked at and could not pin down — the analyst's queue. One
        that was only cataloged from its headers was never asked, and is not in it."""
        return [e for e in self.entries().values() if _unsettled(e)]

    def print_table(self, needle: str = "") -> None:
        rows = self.find(needle) if needle else list(self.entries().values())
        if not rows:
            print("(catalog empty)")
            return
        print(f"{'key':<20} {'format':<18} {'assay':<28} target")
        for e in sorted(rows, key=lambda x: -x.last_seen):
            print(" " + e.line())
        un = [e for e in rows if _unsettled(e)]
        if un:
            print(f"\n{len(un)} of {len(rows)} still unsettled — "
                  f"`catalog.unsettled()` lists what would decide each.")

    # ---- the surface other tools read ----
    def facets_for(self, key: str) -> dict:
        """``{facet: value}`` for one dataset, with every FACETS key present ('' if unset)."""
        e = self.get(key)
        if e is None:
            raise KeyError(f"no catalog entry {key!r}")
        return {f: e.facets.get(f, "") for f in FACETS}

    def facet_table(self) -> list:
        """One row per dataset: key, target, then every FACETS column. Stable column order."""
        rows = []
        for e in sorted(self.entries().values(), key=lambda x: x.key):
            row = {"key": e.key, "target": e.target}
            row.update({f: e.facets.get(f, "") for f in FACETS})
            row["local_paths"] = list(e.local_paths)
            rows.append(row)
        return rows

    def validate(self) -> list:
        """Problems found against CatalogEntry.SCHEMA, as strings. Empty means conformant."""
        problems = []
        types = {"string": str, "number": (int, float), "integer": int, "object": dict,
                 "array of string": list, "boolean": bool}
        for i, ev in enumerate(self.events(), 1):
            sch = ev.get("schema", "")
            if sch and sch != CATALOG_SCHEMA:
                problems.append(f"line {i}: schema {sch!r} is not {CATALOG_SCHEMA!r}")
            if ev.get("event") != "record":
                continue
            for f, (jtype, _) in CatalogEntry.SCHEMA.items():
                if f not in ev:
                    continue
                if not isinstance(ev[f], types[jtype]) or (jtype == "integer"
                                                            and isinstance(ev[f], bool)):
                    problems.append(f"line {i}: {f} should be {jtype}, got "
                                    f"{type(ev[f]).__name__}")
            bad = [k for k in (ev.get("facets") or {}) if k not in FACETS]
            if bad:
                problems.append(f"line {i}: unknown facet key(s) {bad}")
        return problems

    # ---- setting a catalog up: scan folders, fill a sheet in, read it back ----
    def scan(self, root: str, *, project: Optional[str] = None, recursive: bool = True,
             max_depth: int = 8, profile: bool = False, refresh: bool = False,
             include: Optional[Sequence[str]] = None, exclude: Sequence[str] = (),
             limit: Optional[int] = None, on_progress=None, facets: Optional[dict] = None,
             tags: Optional[list] = None) -> "ScanReport":
        """Walk a folder and catalog every dataset in it: the quick way to set a catalog up.

        Each dataset found gets an entry (or its entry is brought up to date) with what its
        headers say: counts, columns, voxel size, the accessions its path names, and the facets
        the file states. A folder that *is* a dataset (a Zarr store, a Visium or Xenium bundle,
        a 10x matrix folder, a DICOM series) is one entry and is not walked into. Index and
        sidecar files are not datasets.

        `project=` puts everything found into a project; `facets=` and `tags=` apply to all of
        it (a folder of one donor's scans, say). `profile=True` also runs the assay profiler on
        each (slower: it looks at content). `include`/`exclude` are container names
        (`["h5ad", "gef"]`) or glob patterns matched against the path. Files whose size has not
        changed since they were cataloged are not read again unless `refresh=True`.

        `on_progress(i, path)` is called before the i-th dataset (from 0) is read. Returns a
        `ScanReport`. Finding each file's entry is one lookup, so a rescan of a large tree
        costs a `stat` and a short line per unchanged file.
        """
        import fnmatch

        from .metadata import container_of
        root = os.path.abspath(os.path.expanduser(str(root)))
        if not os.path.exists(root):
            raise FileNotFoundError(root)
        t0 = time.time()
        rep = ScanReport(root=root, project=str(project or ""))
        inc = [str(x) for x in (include or [])]

        def wanted(path: str, kind: str) -> bool:
            if any(x == kind or fnmatch.fnmatch(path, x) for x in exclude):
                return False
            return not inc or any(x == kind or fnmatch.fnmatch(path, x) for x in inc)

        found: list = []

        def walk(d: str, depth: int) -> None:
            try:
                names = sorted(os.listdir(d))
            except OSError as err:
                rep.errors.append({"path": d, "error": str(err)})
                return
            for name in names:
                if limit is not None and len(found) >= limit:
                    rep.truncated = True
                    return
                if name.startswith("."):
                    continue
                p = os.path.join(d, name)
                if os.path.isdir(p):
                    kind = container_of(p)
                    if kind in _BUNDLES:
                        if wanted(p, kind):
                            found.append((p, kind))
                    elif recursive and depth < max_depth and not os.path.islink(p):
                        walk(p, depth + 1)
                    continue
                low = name.lower()
                if low.endswith(_NOT_DATASETS) or low.startswith("readme"):
                    continue
                kind = container_of(p)
                if kind in ("unknown", "text"):
                    rep.skipped += 1
                    continue
                if wanted(p, kind):
                    found.append((p, kind))

        if os.path.isfile(root):
            found.append((root, container_of(root)))
        elif container_of(root) in _BUNDLES:
            found.append((root, container_of(root)))
        else:
            walk(root, 0)
        rep.found = len(found)
        for i, (path, kind) in enumerate(found):
            if on_progress is not None:
                try:
                    on_progress(i, path)
                except Exception:
                    pass
            try:
                k = self.key_for(path)
                prev = self.get(k) if k else None
                prof = None
                if profile and (prev is None or refresh or not prev.assay):
                    from .profile import profile as _profile
                    try:
                        prof = _profile(path, scan_content=True)
                    except Exception as err:
                        rep.errors.append({"path": path, "error": f"profile: {err}"})
                extra = {}
                if prof is not None:
                    extra["profile"] = prof
                if facets and (prev is None or refresh):
                    extra["facets"] = {f: v for f, v in facets.items()
                                       if prev is None or f not in prev.facets}
                if tags:
                    have = list(prev.tags) if prev else []
                    new = have + [t for t in tags if t not in have]
                    if new != have:
                        extra["tags"] = new
                before = prev.size_bytes if prev else None
                e = self.ensure(path, project=project, refresh=refresh, **extra)
                if prev is None:
                    rep.added.append(e.key)
                elif e.size_bytes != before or refresh or extra:
                    rep.updated.append(e.key)
                else:
                    rep.unchanged.append(e.key)
                rep.bytes += e.size_bytes
                rep.kinds[kind] = rep.kinds.get(kind, 0) + 1
            except Exception as err:
                rep.errors.append({"path": path, "error": f"{type(err).__name__}: {err}"})
        rep.seconds = round(time.time() - t0, 3)
        return rep

    def export_sheet(self, path: str, project: Optional[str] = None) -> str:
        """Write the catalog as a CSV to fill in by hand (or a TSV, by the file's extension):
        one row per dataset, the facet columns ready to be typed into. `import_sheet` reads it
        back. Columns: `SHEET_COLUMNS`."""
        import csv
        rows = self.in_project(project) if project else list(self.entries().values())
        delim = "\t" if str(path).lower().endswith((".tsv", ".tab")) else ","
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter=delim)
            w.writerow(SHEET_COLUMNS)
            for e in sorted(rows, key=lambda x: x.key):
                w.writerow([e.key, e.target, e.kind, e.summary, e.size_bytes,
                            ";".join(e.projects), *[e.facets.get(f, "") for f in FACETS],
                            ";".join(e.accessions), e.url, ";".join(e.tags), e.note])
        return path

    def import_sheet(self, path: str, *, project: Optional[str] = None, extract: bool = True,
                     base: Optional[str] = None) -> "ScanReport":
        """Read a sample sheet into the catalog: a CSV or TSV with a `target` (or `path`)
        column and any of `key`, the facet columns, `projects` (or `project`), `accessions`,
        `url`, `tags`, `note`. Lists are separated by `;`. The delimiter is found from the header
        line (comma, tab, or semicolon: a `;`-separated sheet must quote its list cells, which
        spreadsheets do). A row whose target is cataloged
        already is annotated, not duplicated; an empty cell changes nothing. Relative targets
        are resolved against `base` (default: the sheet's folder). Unknown columns are kept
        under `metadata["sheet"]`."""
        import csv
        path = os.path.abspath(os.path.expanduser(str(path)))
        base = base or os.path.dirname(path)
        t0 = time.time()
        rep = ScanReport(root=path, project=str(project or ""))
        with open(path, newline="", encoding="utf-8-sig") as fh:
            head = fh.readline()
            fh.seek(0)
            # tabs, commas, or the semicolons a spreadsheet writes where the comma is the decimal mark
            delim = max(("\t", ",", ";"), key=head.count) if head.strip() else ","
            rows = list(csv.DictReader(fh, delimiter=delim))
        known = set(SHEET_COLUMNS) | {"path", "project"}
        split = lambda v: [x.strip() for x in str(v or "").split(";") if x.strip()]   # noqa: E731
        for i, row in enumerate(rows, 2):
            row = {str(k or "").strip().lower(): str(v or "").strip() for k, v in row.items()}
            target = row.get("target") or row.get("path") or ""
            if not target:
                rep.errors.append({"path": f"line {i}", "error": "no target"})
                continue
            if "://" not in target:
                target = os.path.expanduser(target)
                if not os.path.isabs(target):
                    target = os.path.normpath(os.path.join(base, target))
            try:
                k = self.key_for(target)
                is_new = k is None
                fac = {f: row[f] for f in FACETS if row.get(f)}
                fields = {}
                if row.get("key") and is_new:
                    fields["key"] = row["key"]
                e = self.ensure(target, project=project, extract=extract, **fields)
                ann = {}
                for col in ("note", "url"):
                    if row.get(col):
                        ann[col] = row[col]
                if row.get("tags"):
                    ann["tags"] = split(row["tags"])
                if row.get("accessions"):
                    ann["accessions"] = sorted(set(e.accessions) | set(split(row["accessions"])))
                other = {c: v for c, v in row.items() if c and c not in known and v}
                if other:
                    ann["metadata"] = {**e.metadata, "sheet": {**(e.metadata.get("sheet") or {}),
                                                               **other}}
                if ann or fac:
                    self.annotate(e.key, facets=fac or None, **ann)
                for p in split(row.get("projects")) + split(row.get("project")):
                    if p not in e.projects:
                        self.link(e.key, p)
                (rep.added if is_new else rep.updated).append(e.key)
                if "://" not in target and not os.path.exists(target):
                    rep.errors.append({"path": target, "error": "not on this machine (kept)"})
            except Exception as err:
                rep.errors.append({"path": target, "error": f"{type(err).__name__}: {err}"})
        rep.found = len(rows)
        rep.seconds = round(time.time() - t0, 3)
        return rep

    def compact(self, keep_backup: bool = True) -> dict:
        """Rewrite the log as its own fold: one `record` event per entry and one `project`
        event per defined project, in place of every event that led there. The catalog reads
        exactly the same afterwards (this is checked before the old file is replaced); only the
        history is gone. Worth doing when the log has grown far past its content, which
        `refresh=True` scans and many edits cause.

        The old log is kept beside the new one as `<path>.bak` unless `keep_backup=False`.
        Returns `{"before": bytes, "after": bytes, "events_before": n, "events_after": m}`.
        """
        start = self._signature()
        before = start[0] if start else 0
        n_before = sum(1 for _ in self.events())
        entries = self.entries()
        want_projects = self.projects()
        projects: dict = {}
        for ev in self.events():
            if ev.get("event") == "project" and ev.get("name"):
                first = projects.get(ev["name"], {}).get("ts", ev.get("ts"))
                projects.setdefault(ev["name"], {}).update(
                    {k: v for k, v in ev.items() if k != "schema"})
                projects[ev["name"]]["ts"] = first     # a project keeps the day it was made
        tmp = self.path + ".compact"
        n_after = 0
        with open(tmp, "w", encoding="utf-8") as fh:
            for ev in projects.values():
                fh.write(json.dumps({"schema": CATALOG_SCHEMA, **ev}, default=str) + "\n")
                n_after += 1
            for e in sorted(entries.values(), key=lambda x: x.first_seen):
                fh.write(json.dumps({"schema": CATALOG_SCHEMA, "event": "record",
                                     "ts": e.last_seen, **asdict(e)}, default=str) + "\n")
                n_after += 1
        check = Catalog(tmp)
        after = check.entries()
        if {k: asdict(v) for k, v in after.items()} != {k: asdict(v) for k, v in entries.items()} \
                or check.projects() != want_projects:
            os.remove(tmp)
            raise RuntimeError("the compacted catalog does not read the same; nothing was changed")
        if self._signature() != start:               # somebody appended while this was at work
            os.remove(tmp)
            raise RuntimeError("the catalog was written to during compaction; nothing was changed. "
                               "Run it again when nothing else is writing.")
        if keep_backup and os.path.exists(self.path):
            os.replace(self.path, self.path + ".bak")
        os.replace(tmp, self.path)
        self._fold = None
        self._paths = None
        return {"before": before, "after": os.path.getsize(self.path),
                "events_before": n_before, "events_after": n_after}

    # ---- optional query surface ----
    def duckdb(self):
        """A DuckDB connection with the log exposed as a view. Storage stays the JSONL."""
        import duckdb
        con = duckdb.connect()
        con.execute(
            f"CREATE VIEW events AS SELECT * FROM read_json_auto('{self.path}', "
            f"union_by_name=true, ignore_errors=true)")
        return con

    def to_parquet(self, path: str) -> str:
        """Snapshot the folded view for sharing or archiving."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        rows = [asdict(e) for e in self.entries().values()]
        for r in rows:
            r["tags"] = ",".join(r["tags"])
            r["sources"] = ",".join(r["sources"])
            r["local_paths"] = ",".join(r["local_paths"])
            r["projects"] = ",".join(r["projects"])
            r["accessions"] = ",".join(r["accessions"])
            r["metadata"] = json.dumps(r["metadata"], default=str)
            r["facets"] = json.dumps(r["facets"], default=str)
        pq.write_table(pa.Table.from_pylist(rows), path)
        return path

    def __repr__(self) -> str:
        try:
            n = len(self.entries())
        except Exception:
            n = 0
        return f"Catalog({self.path}, {n} datasets)"


def _bundle_mtime(path: str) -> float:
    """When a dataset that is a folder (a Zarr store, a Visium or Xenium bundle) last changed at
    its top level: the newest modification time of the folder and of what sits directly in it.
    One listing, never a walk, so it is cheap on a store of a million chunks. A change deep
    inside that touches nothing at the top is not seen; `refresh=True` is for that."""
    newest = os.stat(path).st_mtime
    with os.scandir(path) as it:
        for entry in it:
            try:
                newest = max(newest, entry.stat(follow_symlinks=False).st_mtime)
            except OSError:
                pass
    return round(newest, 3)


def _unsettled(e: CatalogEntry) -> bool:
    return "confident" in e.metadata and not e.metadata["confident"]


def _copy_entry(e: CatalogEntry) -> CatalogEntry:
    """A per-call copy, so a caller editing an entry cannot corrupt the cached fold."""
    d = dict(e.__dict__)
    for k in ("tags", "sources", "local_paths", "projects", "accessions"):
        d[k] = list(d[k])
    d["metadata"] = dict(d["metadata"])
    d["facets"] = dict(d["facets"])
    return CatalogEntry(**d)


#: Keys an automatic name never takes: `/api/catalog/scan` and the like are routes.
_RESERVED_KEYS = ("scan", "sheet", "facets", "projects")
#: Folders that are one dataset each: cataloged whole, never walked into.
_BUNDLES = ("zarr", "visium", "xenium", "tenx-mtx", "dicom")
#: Files that sit beside a dataset and are not one.
_NOT_DATASETS = (".json", ".fai", ".tbi", ".csi", ".bai", ".crai", ".gzi", ".md5", ".sha256",
                 ".log", ".md", ".yaml", ".yml", ".png", ".jpg", ".jpeg", ".pdf", ".html",
                 ".py", ".r", ".sh", ".ipynb", ".tgx", ".jsonl", ".lock", ".tmp", ".part")
#: The columns of `export_sheet`, and those `import_sheet` understands.
SHEET_COLUMNS = ("key", "target", "kind", "summary", "size_bytes", "projects", *FACETS,
                 "accessions", "url", "tags", "note")


@dataclass
class ScanReport:
    """What `Catalog.scan` or `Catalog.import_sheet` did."""
    root: str
    project: str = ""
    found: int = 0
    added: list = field(default_factory=list)       # keys
    updated: list = field(default_factory=list)
    unchanged: list = field(default_factory=list)
    skipped: int = 0                                # files that are not datasets GEMINGA knows
    errors: list = field(default_factory=list)      # {"path", "error"}
    kinds: dict = field(default_factory=dict)       # container -> count
    bytes: int = 0
    seconds: float = 0.0
    truncated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    def line(self) -> str:
        kinds = ", ".join(f"{n} {k}" for k, n in sorted(self.kinds.items(), key=lambda kv: -kv[1]))
        return (f"{self.found} found under {self.root}: {len(self.added)} added, "
                f"{len(self.updated)} updated, {len(self.unchanged)} unchanged, "
                f"{len(self.errors)} problems, {self.seconds} s" + (f" ({kinds})" if kinds else ""))


def catalog(path: str = "~/.geminga/catalog.jsonl") -> Catalog:
    """Open (or create) the catalog of datasets you have streamed."""
    return Catalog(path)


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m geminga.catalog",
                                 description="The catalog of datasets: set it up, look at it.")
    ap.add_argument("--path", default="~/.geminga/catalog.jsonl", help="the catalog file")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("scan", help="catalog every dataset under a folder")
    p.add_argument("root")
    p.add_argument("--project", default=None)
    p.add_argument("--profile", action="store_true", help="also guess each assay (slower)")
    p.add_argument("--refresh", action="store_true", help="read headers again even if unchanged")
    p.add_argument("--no-recursive", action="store_true")
    p = sub.add_parser("list", help="one line per dataset")
    p.add_argument("needle", nargs="?", default="")
    p.add_argument("--project", default=None)
    p = sub.add_parser("show", help="everything about one entry")
    p.add_argument("key")
    p = sub.add_parser("export", help="write a sheet to fill in")
    p.add_argument("sheet")
    p.add_argument("--project", default=None)
    p = sub.add_parser("import", help="read a filled-in sheet")
    p.add_argument("sheet")
    p.add_argument("--project", default=None)
    sub.add_parser("projects", help="the projects and how many datasets each has")
    sub.add_parser("compact", help="rewrite the log as its current state (keeps a .bak)")
    a = ap.parse_args(argv)
    c = Catalog(a.path)
    if a.cmd == "scan":
        rep = c.scan(a.root, project=a.project, profile=a.profile, refresh=a.refresh,
                     recursive=not a.no_recursive,
                     on_progress=lambda i, p: print(f"  {i + 1}: {p}", flush=True))
        print(rep.line())
        for err in rep.errors:
            print(f"  problem: {err['path']}: {err['error']}")
    elif a.cmd in (None, "list"):
        rows = c.find(getattr(a, "needle", "") or "") if getattr(a, "needle", "") \
            else list(c.entries().values())
        proj = getattr(a, "project", None)
        if proj:
            rows = [e for e in rows if proj in e.projects]
        for e in sorted(rows, key=lambda x: x.key):
            fac = ", ".join(f"{k}={v}" for k, v in e.facets.items())
            print(f"{e.key:<28} {e.kind or '?':<12} {e.summary:<44} {fac}")
        print(f"{len(rows)} datasets in {c.path}")
    elif a.cmd == "show":
        e = c.get(a.key) or (c.get(c.key_for(a.key)) if c.key_for(a.key) else None)
        if e is None:
            print(f"no entry {a.key!r}")
            return 1
        print(json.dumps(asdict(e), indent=1, default=str))
    elif a.cmd == "export":
        print(c.export_sheet(a.sheet, project=a.project))
    elif a.cmd == "import":
        rep = c.import_sheet(a.sheet, project=a.project)
        print(rep.line())
        for err in rep.errors:
            print(f"  problem: {err['path']}: {err['error']}")
    elif a.cmd == "compact":
        r = c.compact()
        print(f"{r['events_before']:,} events, {r['before']:,} bytes -> {r['events_after']:,} events, "
              f"{r['after']:,} bytes; the old log is {c.path}.bak")
    elif a.cmd == "projects":
        for name, d in sorted(c.projects().items()):
            print(f"{name:<28} {len(d['datasets']):>4} datasets  {d.get('description', '')}")
    return 0


if __name__ == "__main__":                    # pragma: no cover
    import sys
    sys.exit(_main())
