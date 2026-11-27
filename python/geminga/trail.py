"""Where was I? The journal, folded into what a person asks of it.

The journal is one line per piece read. That is the right thing to store and the wrong thing to
read: after a month a dataset has ten thousand lines. This module folds them into three shapes.

* `AccessTrail` — one dataset: its **visits** (a sitting: one process, one project, no pause
  longer than half an hour), the **places** read (each distinct window, level and `where`, with
  how often and when), and the **notes**, each beside the access it is about.
* `ProjectTrail` — one project: which datasets were read for it, how much, and when.
* `last_place()` — the single answer to "take me back".

Nothing here writes. The trail is always derived from the journal, so it cannot disagree with it.

    t = g.journal().trail("chip.gef")
    t.print()                       # visits, newest first, with places and notes
    t.last_place()                  # {"window": [...], "level": {"bin": 50}, "t": ..., "project": ...}
    t.places(project="glioma")      # where it was read for that project
    open("chip.trail.md", "w").write(t.to_markdown())     # for the lab notebook
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

__all__ = ["AccessTrail", "Visit", "Place", "ProjectTrail", "build_trail", "fold_projects",
           "READ_OPS"]

#: The operations that read data (as opposed to opening a file or writing a note).
READ_OPS = ("load", "chunks", "overview", "read_window", "rasterize", "select", "similar")


def _when(t: float, seconds: bool = False) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S" if seconds else "%Y-%m-%d %H:%M", time.localtime(t))


def _human(n) -> str:
    n = float(n)
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def _fmt(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(f)) if f.is_integer() else f"{f:.4g}"


def place_text(window, level: Optional[dict], where: Optional[dict], unit: str = "") -> str:
    """A place as one phrase: 'x 1000–2000, y 500–900 at bin 50' / 'rows 0–5000' /
    'axis 2 index 88' / 'chr7:55019017-55211628'."""
    parts = []
    w = list(window or [])
    if len(w) == 4:
        parts.append(f"x {_fmt(w[0])}–{_fmt(w[1])}, y {_fmt(w[2])}–{_fmt(w[3])}")
    elif len(w) == 6:
        parts.append(f"z {_fmt(w[0])}–{_fmt(w[1])}, y {_fmt(w[2])}–{_fmt(w[3])}, "
                     f"x {_fmt(w[4])}–{_fmt(w[5])}")
    elif len(w) == 2:
        parts.append(f"{unit or 'rows'} {_fmt(w[0])}–{_fmt(w[1])}")
    elif w:
        parts.append("[" + ", ".join(_fmt(v) for v in w) + "]")
    wh = dict(where or {})
    if "locus" in wh:
        parts.append(str(wh.pop("locus")))
    if "axis" in wh and "index" in wh:
        parts.append(f"axis {wh.pop('axis')} index {wh.pop('index')}")
    if "point" in wh:
        parts.append("point " + ", ".join(_fmt(v) for v in wh.pop("point")))
    for k, v in wh.items():
        if k == "tab":
            continue
        v = ", ".join(_fmt(x) for x in v[:6]) + ("…" if len(v) > 6 else "") \
            if isinstance(v, list) else v
        parts.append(f"{k} {v}")
    lv = ", ".join(f"{k} {v}" for k, v in (level or {}).items())
    text = "; ".join(parts) if parts else "the whole dataset"
    return f"{text} at {lv}" if lv else text


def _place_key(e) -> tuple:
    w = tuple(round(float(v), 3) for v in (e.window or ()))
    lv = tuple(sorted((str(k), str(v)) for k, v in e.level.items()))
    wh = tuple(sorted((str(k), str(v)) for k, v in e.where.items() if k != "tab"))
    return (w, lv, wh)


@dataclass
class Place:
    """One distinct place of a dataset that was read: a window (or other coordinates) at a level."""
    window: Optional[list]
    level: dict
    where: dict
    unit: str = ""
    n: int = 0                           # how many times it was read
    first: float = 0.0
    last: float = 0.0
    bytes: int = 0
    units: int = 0
    genes: list = field(default_factory=list)
    projects: list = field(default_factory=list)
    ops: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)      # the notes written at this place (Entry)
    entry: str = ""                      # id of the newest record of it: what `replay` takes

    @property
    def text(self) -> str:
        return place_text(self.window, self.level, self.where, self.unit)

    def to_dict(self) -> dict:
        return {"window": self.window, "level": self.level, "where": self.where,
                "unit": self.unit, "n": self.n, "first": self.first, "last": self.last,
                "bytes": self.bytes, "units": self.units, "genes": self.genes[:50],
                "projects": self.projects, "ops": self.ops, "text": self.text,
                "entry": self.entry, "notes": [_note_dict(x) for x in self.notes]}


def _note_dict(e) -> dict:
    return {"id": e.id, "t": e.t, "text": e.note, "tags": list(e.tags), "project": e.project,
            "ref": e.ref, "window": e.window, "level": e.level, "where": e.where,
            "place": place_text(e.window, e.level, e.where, e.unit)
            if (e.window or e.where) else ""}


@dataclass
class Visit:
    """One sitting with a dataset: one process, one project, no pause longer than the gap."""
    start: float
    end: float
    project: str = ""
    session: str = ""
    host: str = ""
    n: int = 0                           # records, notes included
    reads: int = 0                       # records that read data
    bytes: int = 0
    units: int = 0
    ops: dict = field(default_factory=dict)
    via: list = field(default_factory=list)
    bbox: Optional[list] = None          # the union of the windows read in this visit
    unit: str = ""
    levels: list = field(default_factory=list)
    genes: list = field(default_factory=list)
    places: int = 0                      # distinct places read
    notes: list = field(default_factory=list)      # Entry
    last: Optional[dict] = None          # the last place read: {window, level, where, genes, t, entry}
    entries: list = field(default_factory=list)    # every Entry, oldest first

    @property
    def seconds(self) -> float:
        return max(0.0, self.end - self.start)

    def line_text(self) -> str:
        span = _when(self.start)
        if self.end - self.start >= 60:
            span += "–" + time.strftime("%H:%M", time.localtime(self.end))
        proj = f" [{self.project}]" if self.project else ""
        bb = ""
        if self.bbox:
            bb = "  " + place_text(self.bbox, None, None, self.unit)
        return (f"{span}{proj}  {self.reads} reads, {self.places} places, "
                f"{_human(self.bytes)}{bb}")

    def to_dict(self, entries: bool = False) -> dict:
        d = {"start": self.start, "end": self.end, "seconds": self.seconds,
             "project": self.project, "session": self.session, "host": self.host, "n": self.n,
             "reads": self.reads, "bytes": self.bytes, "units": self.units, "ops": self.ops,
             "via": self.via, "bbox": self.bbox, "unit": self.unit, "levels": self.levels,
             "genes": self.genes[:50], "places": self.places, "last": self.last,
             "notes": [_note_dict(x) for x in self.notes]}
        if entries:
            d["entries"] = [x.id for x in self.entries]
        return d


@dataclass
class AccessTrail:
    """Everything the journal knows about where one dataset was accessed."""
    key: str
    path: str
    kind: str = ""
    first: float = 0.0
    last: float = 0.0
    n: int = 0
    bytes: int = 0
    opened: int = 0                      # how many times it was opened
    projects: list = field(default_factory=list)
    visits: list = field(default_factory=list)       # Visit, oldest first
    notes: list = field(default_factory=list)        # every note Entry, oldest first
    filter_project: Optional[str] = None

    @property
    def name(self) -> str:
        return os.path.basename(self.path.rstrip("/")) or self.path

    def entries(self) -> Iterable:
        for v in self.visits:
            yield from v.entries

    def places(self, project: Optional[str] = None, limit: Optional[int] = 500) -> list:
        """Each distinct place read (window, level, `where`), newest first, with how often it
        was read and the notes written there. A note belongs to a place when it points at a
        record of it (`ref`) or was written with the same coordinates."""
        by_key: dict = {}
        by_id: dict = {}
        for e in self.entries():
            if project is not None and e.project != project:
                continue
            if e.op not in READ_OPS or (e.window is None and not e.where):
                continue
            k = _place_key(e)
            p = by_key.get(k)
            if p is None:
                p = by_key[k] = Place(window=e.window, level=dict(e.level), where=dict(e.where),
                                      unit=e.unit, first=e.t)
            p.n += 1
            p.last = max(p.last, e.t)
            p.first = min(p.first, e.t)
            p.bytes += e.bytes
            p.units += e.units
            p.ops[e.op] = p.ops.get(e.op, 0) + 1
            p.entry = e.id
            for g in e.genes or ():
                if g not in p.genes and len(p.genes) < 200:
                    p.genes.append(g)
            if e.project and e.project not in p.projects:
                p.projects.append(e.project)
            by_id[e.id] = p
        for note in self.notes:
            if project is not None and note.project != project:
                continue
            p = by_id.get(note.ref) if note.ref else None
            if p is None and (note.window is not None or note.where):
                p = by_key.get(_place_key(note))
                if p is None:                    # a note at a place nothing was read from
                    p = by_key[_place_key(note)] = Place(
                        window=note.window, level=dict(note.level), where=dict(note.where),
                        unit=note.unit, first=note.t, last=note.t)
            if p is not None:
                p.notes.append(note)
        out = sorted(by_key.values(), key=lambda p: -p.last)
        return out[:limit] if limit else out

    def dataset_notes(self, project: Optional[str] = None) -> list:
        """Notes about the dataset as a whole: no place, and pointing at no record."""
        return [n for n in self.notes if not n.ref and n.window is None and not n.where
                and (project is None or n.project == project)]

    def last_place(self, project: Optional[str] = None) -> Optional[dict]:
        """Where it was last read (for `project`, when given): the answer to 'take me back'."""
        # the newest read of all, not the last read of the visit that began last: two visits
        # under different projects can interleave within one sitting
        best = None
        for v in self.visits:
            if project is not None and v.project != project:
                continue
            if v.last is not None and (best is None or v.last["t"] >= best.last["t"]):
                best = v
        return dict(best.last, project=best.project) if best is not None else None

    def to_dict(self, places: int = 200, entries: bool = False) -> dict:
        pl = self.places(limit=None)
        return {"key": self.key, "path": self.path, "name": self.name, "kind": self.kind,
                "first": self.first, "last": self.last, "n": self.n, "bytes": self.bytes,
                "opened": self.opened, "projects": self.projects,
                "project": self.filter_project,
                "visits": [v.to_dict(entries) for v in reversed(self.visits)],
                "places": [p.to_dict() for p in pl[:places]], "n_places": len(pl),
                "notes": [_note_dict(n) for n in reversed(self.notes)],
                "last_place": self.last_place()}

    def to_markdown(self, places: int = 40) -> str:
        """The trail as a page for a lab notebook."""
        L = [f"# Where `{self.name}` was accessed", "",
             f"- path: `{self.path}`", f"- journal key: `{self.key}`"]
        if self.n:
            L += [f"- first {_when(self.first)}, last {_when(self.last)}",
                  f"- {self.n:,} records in {len(self.visits)} visits, {_human(self.bytes)} read"]
        if self.projects:
            L.append("- projects: " + ", ".join(self.projects))
        whole = self.dataset_notes()
        if whole:
            L += ["", "## Notes on the dataset", ""]
            L += [f"- {_when(n.t)}{' [' + n.project + ']' if n.project else ''}: {n.note}"
                  for n in whole]
        L += ["", "## Visits", "", "| when | project | reads | places | read | where |",
              "|---|---|---|---|---|---|"]
        for v in reversed(self.visits):
            span = _when(v.start) + ("–" + time.strftime("%H:%M", time.localtime(v.end))
                                     if v.seconds >= 60 else "")
            where = place_text(v.bbox, None, None, v.unit) if v.bbox else ""
            L.append(f"| {span} | {v.project} | {v.reads} | {v.places} | {_human(v.bytes)} "
                     f"| {where} |")
        pl = self.places(limit=None)
        if pl:
            L += ["", f"## Places ({len(pl)})", ""]
            for p in pl[:places]:
                proj = f" [{', '.join(p.projects)}]" if p.projects else ""
                L.append(f"- **{p.text}**: read {p.n}×, last {_when(p.last)}{proj}"
                         + (f", genes {', '.join(p.genes[:8])}" if p.genes else ""))
                L += [f"  - note, {_when(n.t)}: {n.note}" for n in p.notes]
            if len(pl) > places:
                L.append(f"- … and {len(pl) - places} more")
        return "\n".join(L) + "\n"

    def print(self, file=None, visits: int = 20) -> None:
        print(f"{self.name}  ({self.key})  {self.path}", file=file)
        if not self.n:
            print("  nothing in the journal", file=file)
            return
        print(f"  {self.n:,} records, {len(self.visits)} visits, {_human(self.bytes)}; "
              f"projects: {', '.join(self.projects) or 'none'}", file=file)
        for v in list(reversed(self.visits))[:visits]:
            print("  " + v.line_text(), file=file)
            for n in v.notes:
                at = place_text(n.window, n.level, n.where, n.unit) if (n.window or n.where) else ""
                print(f"      note{' at ' + at if at else ''}: {n.note}", file=file)
        lp = self.last_place()
        if lp:
            print(f"  last place: {lp['text']}", file=file)


def build_trail(journal, dataset, *, project: Optional[str] = None, gap: float = 1800.0,
                since: Optional[float] = None, until: Optional[float] = None) -> AccessTrail:
    """Fold one dataset's records into an `AccessTrail`. `dataset` is a key, a path, a view or
    a reader, as `Journal.search` takes it."""
    ents = [e for e in journal.search(dataset=dataset, since=since, until=until)
            if e.op != "assign"]                        # bookkeeping, not an access
    ents.sort(key=lambda e: e.t)
    if project is not None:
        ents = [e for e in ents if e.project == project]
    if ents:
        trail = AccessTrail(key=ents[-1].key, path=ents[-1].path,
                            kind=str(ents[-1].dataset.get("kind", "")), filter_project=project)
    else:
        from .selections import dataset_key
        try:
            d = dataset if isinstance(dataset, dict) else dataset_key(dataset)
        except Exception:
            d = {"key": str(dataset), "path": str(dataset), "kind": ""}
        return AccessTrail(key=str(d.get("key", "")), path=str(d.get("path", "")),
                           kind=str(d.get("kind", "")), filter_project=project)
    open_visit: dict = {}                # (session, project) -> Visit still within the gap
    seen_places: dict = {}
    for e in ents:
        trail.n += 1
        trail.bytes += e.bytes
        trail.first = e.t if not trail.first else min(trail.first, e.t)
        trail.last = max(trail.last, e.t)
        if e.op == "open":
            trail.opened += 1
        if e.project and e.project not in trail.projects:
            trail.projects.append(e.project)
        if e.op == "note":
            trail.notes.append(e)
        vk = (e.session, e.project)
        v = open_visit.get(vk)
        if v is None or e.t - v.end > gap:
            v = Visit(start=e.t, end=e.t, project=e.project, session=e.session, host=e.host)
            open_visit[vk] = v
            trail.visits.append(v)
            seen_places[id(v)] = set()
        v.end = max(v.end, e.t)
        v.n += 1
        v.bytes += e.bytes
        v.units += e.units
        v.ops[e.op] = v.ops.get(e.op, 0) + 1
        v.entries.append(e)
        if e.via and e.via not in v.via:
            v.via.append(e.via)
        if e.op == "note":
            v.notes.append(e)
            continue
        if e.level and e.level not in v.levels:
            v.levels.append(dict(e.level))
        if e.op != "open":
            for g in e.genes or ():
                if g not in v.genes and len(v.genes) < 200:
                    v.genes.append(g)
        if e.op in READ_OPS:
            v.reads += 1
            if e.window is not None or e.where:
                seen_places[id(v)].add(_place_key(e))
                v.places = len(seen_places[id(v)])
                v.last = {"window": e.window, "level": dict(e.level), "where": dict(e.where),
                          "genes": list(e.genes or ())[:50], "t": e.t, "entry": e.id,
                          "unit": e.unit,
                          "text": place_text(e.window, e.level, e.where, e.unit)}
            if e.window is not None:
                if v.bbox is None or len(v.bbox) != len(e.window):
                    v.bbox = list(e.window)
                    v.unit = e.unit
                else:
                    for i in range(0, len(e.window), 2):
                        v.bbox[i] = min(v.bbox[i], e.window[i])
                        v.bbox[i + 1] = max(v.bbox[i + 1], e.window[i + 1])
    trail.visits.sort(key=lambda v: v.start)
    return trail


@dataclass
class ProjectTrail:
    """What was read for one project."""
    name: str
    first: float = 0.0
    last: float = 0.0
    n: int = 0
    bytes: int = 0
    notes: int = 0
    sessions: int = 0
    hosts: list = field(default_factory=list)
    datasets: dict = field(default_factory=dict)     # key -> {path, kind, n, bytes, first, last, notes}

    def line_text(self) -> str:
        span = time.strftime("%Y-%m-%d", time.localtime(self.first))
        if time.localtime(self.last)[:3] != time.localtime(self.first)[:3]:
            span += "…" + time.strftime("%Y-%m-%d", time.localtime(self.last))
        return (f"{self.name or '(no project)':<24} {len(self.datasets):>4} datasets "
                f"{self.n:>7,} records {_human(self.bytes):>9}  {span}")

    def to_dict(self) -> dict:
        return {"name": self.name, "first": self.first, "last": self.last, "n": self.n,
                "bytes": self.bytes, "notes": self.notes, "sessions": self.sessions,
                "hosts": self.hosts,
                "datasets": sorted(({"key": k, **d} for k, d in self.datasets.items()),
                                   key=lambda d: -d["last"])}


def fold_projects(entries: Iterable) -> dict:
    """`{name: ProjectTrail}` from journal records. One pass, constant memory per dataset."""
    out: dict = {}
    sessions: dict = {}
    for e in entries:
        if e.op == "assign":
            continue
        p = out.get(e.project)
        if p is None:
            p = out[e.project] = ProjectTrail(e.project, first=e.t, last=e.t)
            sessions[e.project] = set()
        p.first, p.last = min(p.first, e.t), max(p.last, e.t)
        p.n += 1
        p.bytes += e.bytes
        sessions[e.project].add(e.session)
        if e.host and e.host not in p.hosts:
            p.hosts.append(e.host)
        d = p.datasets.get(e.key)
        if d is None:
            d = p.datasets[e.key] = {"path": e.path, "kind": str(e.dataset.get("kind", "")),
                                     "n": 0, "bytes": 0, "first": e.t, "last": e.t, "notes": 0}
        d["n"] += 1
        d["bytes"] += e.bytes
        d["first"], d["last"] = min(d["first"], e.t), max(d["last"], e.t)
        if e.op == "note":
            p.notes += 1
            d["notes"] += 1
    for k, p in out.items():
        p.sessions = len(sessions[k])
    return out
