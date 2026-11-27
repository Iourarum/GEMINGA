"""Getting around: what there is to open, one search across all of it, places to come back to,
and the same place in another dataset.

The page's navigation has a server half, because most of what an analyst looks for lives here:

* `FileIndex` walks the folder roots once — in the background, within limits — and keeps the
  datasets it finds in `~/.geminga/ui/index.json`, so "which files do I have" is answered without
  browsing folder by folder;
* `find()` ranks one query against the open datasets, the bookmarks, the library's regions, the
  journal's trails, the catalog, the file index and the gene lists of the open maps: the command
  palette's results;
* `Bookmarks` are named places — a dataset, a screen, a window, a level, a gene filter — kept by
  the dataset's journal key, so a bookmark follows the file from one session to the next;
* `align()` carries a window on one dataset to the others: by the same fraction of each extent
  (datasets that share structure but not coordinates), or by the same coordinates (datasets that
  share a frame, such as a chip and the image registered to it);
* `coverage()` is where a dataset has been looked at *closely*: the journal's windows read at a
  level at least as fine as the one asked about, so a whole-chip overview does not count as
  having seen everything.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import deque
from typing import Optional, Sequence

import numpy as np

from .fsaccess import FAMILY, OPENABLE, kind_of
from .settings import ui_home
from .web import HTTPError

__all__ = ["FileIndex", "Bookmarks", "match_score", "find", "align", "coverage", "default_tab",
           "family_of", "place_text", "place_from_entry", "trails", "AXES", "DATA_KINDS"]

#: Kinds the index keeps: everything GEMINGA opens, and the bundles and tables it identifies.
DATA_KINDS = set(OPENABLE) | {"arrow", "table", "mtx", "visium", "xenium", "variants", "alignments",
                              "intervals"}
#: How the sky and the gallery group datasets: the screen families, and genomic files.
GROUPS = ("map", "rows", "image", "volume", "sequence", "genome", "other")
_GENOME_KINDS = {"variants", "alignments", "intervals"}


def group_of(kind: Optional[str], family: Optional[str]) -> str:
    """The constellation a dataset belongs to: its screen family, "genome" for variants,
    alignments and intervals, else "other"."""
    if family in GROUPS:
        return family
    k = (kind or "").lower()
    if k in _GENOME_KINDS:
        return "genome"
    if k in ("arrow", "table", "mtx", "tenx", "h5ad", "parquet"):
        return "rows"
    if k in ("visium", "xenium"):
        return "map"
    return "other"
#: A directory of one of these kinds is a dataset itself, not a folder of them: not entered.
_LEAF_DIRS = {"image", "volume", "mtx", "visium"}
#: Folders a search for datasets never needs to enter (hidden ones are skipped as well).
_SKIP_DIRS = {"node_modules", "__pycache__", "site-packages", "dist-packages", "Library", "AppData",
              "$RECYCLE.BIN", "System Volume Information", "miniconda3", "anaconda3", "miniforge3",
              "mambaforge", "micromamba", "proc", "sys"}

#: The screen each family opens on.
TABS = {"map": "map", "rows": "rows", "image": "image", "volume": "volume", "sequence": "records"}

#: What each family's window is made of, in order: a map is (x0, x1, y0, y1), an image
#: (y0, y1, x0, x1), a table (lo, hi), a volume (i0, i1, j0, j1, k0, k1).
AXES = {"map": ("x", "y"), "image": ("y", "x"), "rows": ("row",), "sequence": ("row",),
        "volume": ("i", "j", "k")}


def default_tab(family: Optional[str]) -> str:
    return TABS.get(family or "", "details")


def family_of(path: str, kind: str = "") -> Optional[str]:
    """The screen family a path (or a journal's dataset kind) opens in, if any."""
    k = (kind or "").lower()
    if k in FAMILY:
        return FAMILY[k]
    if path and "://" not in path:
        fam = FAMILY.get(kind_of(path, os.path.isdir(path) if os.path.exists(path) else False))
        if fam:
            return fam
    low = (kind or "").lower()
    for word, fam in (("gem", "map"), ("gef", "map"), ("image", "image"), ("volume", "volume"),
                      ("nifti", "volume"), ("fast", "sequence"), ("seq", "sequence"),
                      ("table", "rows"), ("h5ad", "rows"), ("parquet", "rows")):
        if word in low:
            return fam
    if path and "://" in path:
        low = path.lower().split("?", 1)[0]
        if low.endswith(".gef"):
            return "map"
        if low.endswith((".parquet", ".pq")):
            return "rows"
    return None


def _norm(path: Optional[str]) -> str:
    if not path:
        return ""
    if "://" in path:
        return path
    try:
        return os.path.realpath(os.path.abspath(os.path.expanduser(path)))
    except (OSError, ValueError):
        return path


def _basename(path: str) -> str:
    p = (path or "").rstrip("/\\")
    if "://" in p:
        return p.rsplit("/", 1)[-1].split("?", 1)[0] or p
    return os.path.basename(p) or p


def _ago(t: float) -> str:
    d = time.time() - float(t or 0)
    if d < 90:
        return "just now"
    if d < 3600:
        return f"{int(d // 60)} min ago"
    if d < 86400:
        return f"{int(d // 3600)} h ago"
    if d < 86400 * 30:
        n = int(d // 86400)
        return f"{n} day{'s' if n != 1 else ''} ago"
    return time.strftime("%Y-%m-%d", time.localtime(t))


def _num(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(f - round(f)) < 1e-9:
        return f"{int(round(f)):,}"
    return f"{f:,.4g}"


def place_text(family: Optional[str], place: dict) -> str:
    """A place in words: "x 100–200, y 50–80, bin 50, genes Ttr, Pmch"."""
    w = place.get("window") or []
    parts = []
    if family == "map" and len(w) >= 4:
        parts.append(f"x {_num(w[0])}–{_num(w[1])}, y {_num(w[2])}–{_num(w[3])}")
    elif family == "image" and len(w) >= 4:
        parts.append(f"rows {_num(w[0])}–{_num(w[1])}, columns {_num(w[2])}–{_num(w[3])}")
    elif family in ("rows", "sequence") and len(w) >= 2:
        parts.append(f"{'records' if family == 'sequence' else 'rows'} {_num(w[0])}–{_num(w[1])}")
    if family == "volume" and place.get("index") is not None:
        idx = place["index"]
        parts.append("voxel " + ", ".join(_num(i) for i in (idx if isinstance(idx, list) else [idx])))
    if place.get("rung") is not None:
        parts.append(f"bin {place['rung']}" if family == "map" else f"zoom {place['rung']}")
    genes = place.get("genes") or []
    if genes:
        parts.append("genes " + ", ".join(genes[:4]) + ("…" if len(genes) > 4 else ""))
    return ", ".join(parts) or "the whole of it"


def place_from_entry(family: Optional[str], e) -> dict:
    """The place a journal record describes, in the terms a screen goes back to: its tab, its
    window, its level and gene filter — and for a volume's slice, the voxel at its centre."""
    place: dict = {"tab": default_tab(family)}
    w = list(e.window) if e.window else None
    lv = e.level or {}
    if family == "volume" and w and len(w) >= 6:
        spans = [w[2 * i + 1] - w[2 * i] for i in range(3)]
        place["index"] = [int((w[2 * i] + w[2 * i + 1]) // 2) for i in range(3)]
        if 1 in spans:
            place["axis"] = spans.index(1)
        return place
    if w:
        place["window"] = w
    if "bin" in lv:
        place["rung"] = int(lv["bin"])
    if e.genes and e.op != "open":
        place["genes"] = list(e.genes)
    return place


# ---------------------------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------------------------

def _word_score(w: str, t: str, subsequence: bool) -> float:
    i = t.find(w)
    if i == 0:
        return 100.0 if len(w) == len(t) else 80.0
    if i > 0:
        return 60.0 if not t[i - 1].isalnum() else 40.0
    if not subsequence or len(w) < 2:
        return 0.0
    # the letters in order, anywhere: "chp" finds "chip"; every gap costs
    j, gaps, last = 0, 0, -2
    for k, ch in enumerate(t):
        if ch == w[j]:
            if last >= 0 and k != last + 1:
                gaps += 1
            last = k
            j += 1
            if j == len(w):
                return max(4.0, 24.0 - 4.0 * gaps)
    return 0.0


def match_score(query: str, title: str, *more: str) -> float:
    """0 when `title` and `more` do not match `query`; higher is better otherwise.

    Every word of the query must match: in the title as a substring (best at the start of the
    title, then at the start of a word) or as the title's letters in order; in the other texts
    as a substring only, at a little over half the weight. Shorter titles win ties. The page's
    palette ranks its own entries with the same rules (static/js/palette.js), so the two lists
    merge on one scale.
    """
    words = (query or "").lower().split()
    if not words:
        return 1.0
    t = (title or "").lower()
    rest = [str(m).lower() for m in more if m]
    total = 0.0
    for w in words:
        best = _word_score(w, t, True)
        for m in rest:
            if best >= 60.0:
                break
            best = max(best, 0.6 * _word_score(w, m, False))
        if best <= 0:
            return 0.0
        total += best
    return total - min(len(t), 80) * 0.05


# ---------------------------------------------------------------------------------------------
# The file index
# ---------------------------------------------------------------------------------------------

class FileIndex:
    """The datasets under the roots: one bounded walk, remembered between runs.

    The walk is breadth-first, so the datasets nearest a root are found first; it skips hidden
    folders, package and cache folders, and does not follow links to folders (a link out of the
    roots could not be opened anyway). It stops after `max_entries` directory entries or
    `max_seconds`, and says so — an index is a convenience, never a reason to wait.
    """

    VERSION = 2                    # 2: each folder's modification time, for incremental walks
    MAX_DATASETS = 20_000          # openable kinds kept
    MAX_OTHER = 5_000              # tables, bundles and formats GEMINGA identifies but does not open

    def __init__(self, path: Optional[str] = None):
        self.path = path or os.path.join(ui_home(), "index.json")
        self._lock = threading.Lock()
        self.entries: list = []
        self.roots: list = []
        self.scanned_at: Optional[float] = None
        self.seconds = 0.0
        self.visited = 0
        self.truncated = False
        self.state = "none"                     # none | scanning | ready
        self.error: Optional[str] = None
        self.job = None                         # the job walking the roots, while there is one
        self.dirs: dict = {}                    # folder -> {"m": mtime_ns, "sub": [subfolders]}
        self.reused = 0                         # folders the last walk did not need to list
        self._load()

    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            return
        if not isinstance(d, dict) or d.get("version") not in (1, self.VERSION):
            return
        self.entries = [e for e in (d.get("entries") or []) if isinstance(e, dict) and e.get("path")]
        self.dirs = d.get("dirs") or {} if d.get("version") == self.VERSION else {}
        self.roots = list(d.get("roots") or [])
        self.scanned_at = d.get("scanned_at")
        self.seconds = float(d.get("seconds") or 0.0)
        self.visited = int(d.get("visited") or 0)
        self.truncated = bool(d.get("truncated"))
        self.state = "ready"

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"version": self.VERSION, "roots": self.roots, "scanned_at": self.scanned_at,
                       "seconds": self.seconds, "visited": self.visited,
                       "truncated": self.truncated, "entries": self.entries, "dirs": self.dirs}, fh)
        os.replace(tmp, self.path)

    def snapshot(self) -> list:
        with self._lock:
            return list(self.entries)

    @property
    def scanning(self) -> bool:
        """A walk is queued or under way (a job cancelled before it ran does not count)."""
        if self.job is not None:
            return self.job.state in ("queued", "running")
        return self.state == "scanning"

    def summary(self) -> dict:
        state = "scanning" if self.scanning else ("ready" if self.scanned_at else "none")
        return {"state": state, "scanned_at": self.scanned_at, "seconds": round(self.seconds, 2),
                "visited": self.visited, "truncated": self.truncated, "roots": list(self.roots),
                "files": len(self.entries), "error": self.error, "folders": len(self.dirs),
                "reused": self.reused}

    @staticmethod
    def _entry(path: str, name: str, root: str, kind: str, is_dir: bool, st) -> dict:
        fam = FAMILY.get(kind)
        return {"path": path, "name": name, "folder": os.path.dirname(path), "root": root,
                "dir": is_dir, "kind": kind, "family": fam, "openable": kind in OPENABLE,
                "size": None if is_dir or st is None else int(st.st_size),
                "mtime": int(st.st_mtime) if st is not None else None}

    def scan(self, roots, *, allowed=None, max_entries: int = 200_000, max_depth: int = 12,
             max_seconds: float = 60.0, job=None, incremental: bool = True) -> dict:
        """Walk `roots` and replace the index with what is found. `allowed(realpath)` decides
        whether a linked file lands under a root. Returns the summary.

        `incremental`: a folder whose modification time is what the last walk saw has the same
        entries (adding, removing or renaming anything in it changes its time), so its datasets
        and subfolders are taken from the last walk instead of listing it again — a walk of an
        unchanged tree costs one `stat` per folder. A file rewritten in place keeps its old size
        and date in the index until its folder changes."""
        roots = [r for r in roots if r and os.path.isdir(r)]
        t0 = time.perf_counter()
        found_open, found_other = [], []
        visited, truncated, reused = 0, False, 0
        prev_dirs = dict(self.dirs) if incremental else {}
        by_folder: dict = {}
        if prev_dirs:
            for e in self.snapshot():
                by_folder.setdefault(e.get("folder"), []).append(e)
        new_dirs: dict = {}
        with self._lock:
            self.state = "scanning"
            self.error = None
        try:
            queue = deque((r, r, 0) for r in roots)
            seen = set()
            while queue:
                d, root, depth = queue.popleft()
                if d in seen:
                    continue
                seen.add(d)
                try:
                    m = os.stat(d).st_mtime_ns
                except OSError:
                    continue
                pd = prev_dirs.get(d)
                if pd is not None and pd.get("m") == m:
                    reused += 1
                    visited += 1
                    for e in by_folder.get(d, ()):
                        bucket = found_open if e.get("openable") else found_other
                        cap = self.MAX_DATASETS if bucket is found_open else self.MAX_OTHER
                        if len(bucket) < cap:
                            bucket.append(dict(e, root=root))
                    new_dirs[d] = pd
                    if depth + 1 <= max_depth:
                        queue.extend((sub, root, depth + 1) for sub in pd.get("sub", ()))
                    if visited >= max_entries or time.perf_counter() - t0 > max_seconds:
                        truncated = True
                        break
                    continue
                subs: list = []
                try:
                    with os.scandir(d) as it:
                        items = list(it)
                except OSError:
                    continue
                items.sort(key=lambda e: e.name.lower())
                for e in items:
                    visited += 1
                    name = e.name
                    if name.startswith("."):
                        continue
                    try:
                        link = e.is_symlink()
                        is_dir = e.is_dir() if link else e.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if is_dir:
                        if link or name in _SKIP_DIRS:
                            continue
                        k = kind_of(e.path, True)
                        if k in DATA_KINDS:
                            bucket = found_open if k in OPENABLE else found_other
                            bucket.append(self._entry(e.path, name, root, k, True, _stat(e)))
                        if k not in _LEAF_DIRS:
                            subs.append(e.path)
                            if depth + 1 <= max_depth:
                                queue.append((e.path, root, depth + 1))
                        continue
                    k = kind_of(e.path, False)
                    if k not in DATA_KINDS:
                        continue
                    if link and allowed is not None:
                        try:
                            if not allowed(os.path.realpath(e.path)):
                                continue
                        except OSError:
                            continue
                    bucket = found_open if k in OPENABLE else found_other
                    if bucket is found_open and len(bucket) >= self.MAX_DATASETS:
                        truncated = True
                        continue
                    if bucket is found_other and len(bucket) >= self.MAX_OTHER:
                        continue
                    bucket.append(self._entry(e.path, name, root, k, False, _stat(e)))
                new_dirs[d] = {"m": m, "sub": subs}
                if visited >= max_entries or time.perf_counter() - t0 > max_seconds:
                    truncated = True
                    break
                if job is not None:
                    job.step(None, f"{visited:,} entries looked at, {len(found_open):,} datasets found")
        except Exception as err:                  # a scan that fails leaves the old index in place
            with self._lock:
                self.state = "ready" if self.scanned_at else "none"
                self.error = f"{type(err).__name__}: {err}"
            raise
        with self._lock:
            self.entries = found_open + found_other
            self.roots = list(roots)
            self.scanned_at = time.time()
            self.seconds = time.perf_counter() - t0
            self.visited = visited
            self.truncated = truncated
            self.reused = reused
            self.dirs = new_dirs           # a walk cut short lists what it did not reach next time
            self.state = "ready"
        try:
            self.save()
        except OSError:
            pass
        return self.summary()


    def note(self, path: str) -> Optional[dict]:
        """Add or refresh one file the interface wrote itself (a conversion's Parquet) without
        walking the roots again."""
        p = os.path.realpath(path)
        try:
            st = os.stat(p)
        except OSError:
            return None
        is_dir = os.path.isdir(p)
        k = kind_of(p, is_dir)
        if k not in DATA_KINDS:
            return None
        root = next((r for r in self.roots if p == r or p.startswith(r.rstrip(os.sep) + os.sep)),
                    os.path.dirname(p))
        e = self._entry(p, os.path.basename(p), root, k, is_dir, st)
        with self._lock:
            self.entries = [x for x in self.entries if x.get("path") != p] + [e]
            folder = os.path.dirname(p)
            if folder in self.dirs:
                try:
                    self.dirs[folder] = dict(self.dirs[folder], m=os.stat(folder).st_mtime_ns)
                except OSError:
                    pass
        try:
            self.save()
        except OSError:
            pass
        return e


def _stat(e):
    try:
        return e.stat()
    except OSError:
        return None


# ---------------------------------------------------------------------------------------------
# Bookmarks
# ---------------------------------------------------------------------------------------------

_PLACE_KEYS = ("tab", "window", "rung", "zoom", "genes", "axis", "index", "channel")


def clean_place(place) -> dict:
    """Only what a screen can go back to, checked: numbers are numbers, genes are names."""
    if not isinstance(place, dict):
        raise HTTPError(400, "place must be an object: {tab, window, rung, genes, …}")
    out: dict = {}
    for k in _PLACE_KEYS:
        v = place.get(k)
        if v is None:
            continue
        try:
            if k == "tab":
                out[k] = str(v)[:32]
            elif k == "window":
                w = [float(x) for x in v]
                if len(w) not in (2, 4, 6) or any(not np.isfinite(x) for x in w):
                    raise ValueError
                out[k] = w
            elif k in ("rung", "zoom", "axis", "channel"):
                out[k] = int(v)
            elif k == "index":
                out[k] = [int(x) for x in v] if isinstance(v, (list, tuple)) else int(v)
            elif k == "genes":
                out[k] = [str(g)[:80] for g in v][:50]
        except (TypeError, ValueError):
            raise HTTPError(400, f"place.{k} is not valid: {v!r}")
    return out


class Bookmarks:
    """Named places, in `~/.geminga/ui/bookmarks.json`, keyed by the dataset's journal key."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or os.path.join(ui_home(), "bookmarks.json")
        self._lock = threading.Lock()
        self._items: list = []
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
            self._items = [b for b in (d.get("bookmarks") if isinstance(d, dict) else d) or []
                           if isinstance(b, dict) and b.get("id")]
        except (OSError, ValueError):
            self._items = []

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "bookmarks": self._items}, fh, indent=1)
        os.replace(tmp, self.path)

    def all(self, key: Optional[str] = None, path: Optional[str] = None) -> list:
        with self._lock:
            items = list(self._items)
        if key or path:
            p = _norm(path) if path else None
            items = [b for b in items if (key and b.get("key") == key) or (p and _norm(b.get("path")) == p)]
        return sorted(items, key=lambda b: -(b.get("updated") or b.get("created") or 0))

    def get(self, bid: str) -> dict:
        with self._lock:
            for b in self._items:
                if b["id"] == bid:
                    return dict(b)
        raise HTTPError(404, f"no bookmark {bid}")

    def add(self, *, key: Optional[str], path: str, dataset_name: str, family: Optional[str],
            kind: str, name: str, place: dict, note: str = "") -> dict:
        now = time.time()
        place = clean_place(place)
        b = {"id": "b" + uuid.uuid4().hex[:10], "key": key, "path": path,
             "dataset_name": dataset_name, "family": family, "kind": kind,
             "name": (name or "").strip()[:120] or place_text(family, place),
             "note": (note or "").strip()[:2000], "place": place, "created": now, "updated": now}
        with self._lock:
            self._items.append(b)
            self._save()
        return dict(b)

    def update(self, bid: str, **fields) -> dict:
        with self._lock:
            for b in self._items:
                if b["id"] == bid:
                    if "name" in fields and fields["name"] is not None:
                        b["name"] = str(fields["name"]).strip()[:120] or b["name"]
                    if "note" in fields and fields["note"] is not None:
                        b["note"] = str(fields["note"]).strip()[:2000]
                    if fields.get("place") is not None:
                        b["place"] = clean_place(fields["place"])
                    b["updated"] = time.time()
                    self._save()
                    return dict(b)
        raise HTTPError(404, f"no bookmark {bid}")

    def delete(self, bid: str) -> None:
        with self._lock:
            n = len(self._items)
            self._items = [b for b in self._items if b["id"] != bid]
            if len(self._items) == n:
                raise HTTPError(404, f"no bookmark {bid}")
            self._save()


# ---------------------------------------------------------------------------------------------
# The journal's trails, folded as the journal grows
# ---------------------------------------------------------------------------------------------

class TrailFold:
    """`Journal.datasets()`, kept up to date a few lines at a time.

    The journal grows with every frame read, and folding a long one from the start takes
    seconds — too slow for a search box. So this keeps the fold and the byte offset it has
    read to, and each call reads only the lines added since; a journal that shrank, or was
    replaced, is folded again from the start. A line still being written (no newline yet) is
    left for the next call. The rules are the core's own (a UI test holds the two equal)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._reset(None, None)

    def _reset(self, path, ino) -> None:
        self.path, self.ino, self.offset, self.line = path, ino, 0, 0
        self.trails: dict = {}
        self.sessions: dict = {}
        self.levels: dict = {}

    def fold(self, journal) -> dict:
        from geminga.journal import DatasetTrail, _parse
        with self._lock:
            path = journal.path
            try:
                st = os.stat(path)
            except OSError:
                self._reset(path, None)
                return {}
            if self.path != path or self.ino != st.st_ino or st.st_size < self.offset:
                self._reset(path, st.st_ino)
            if st.st_size > self.offset:
                with open(path, "rb") as fh:
                    fh.seek(self.offset)
                    for raw in fh:
                        if not raw.endswith(b"\n"):
                            break
                        self.offset += len(raw)
                        e = _parse(raw, self.line)
                        self.line += 1
                        if e is not None:
                            self._add(e, DatasetTrail)
            return self._snapshot()

    def _add(self, e, DatasetTrail) -> None:
        if e.op == "assign":
            # bookkeeping, not an access: earlier reads of this dataset were filed under a
            # project. The fold only keeps the list of projects, so that is all there is to do.
            d = self.trails.get(e.key)
            if d is not None and e.project and e.project not in d.projects:
                d.projects.append(e.project)
            return
        d = self.trails.get(e.key)
        if d is None:
            d = self.trails[e.key] = DatasetTrail(e.key, e.path, str(e.dataset.get("kind", "")),
                                                  first=e.t, last=e.t)
            self.sessions[e.key] = set()
            self.levels[e.key] = []
        d.last = max(d.last, e.t)
        d.first = min(d.first, e.t)
        d.n += 1
        d.bytes += e.bytes
        d.units += e.units
        d.ops[e.op] = d.ops.get(e.op, 0) + 1
        self.sessions[e.key].add(e.session)
        lv = tuple(sorted(e.level.items()))
        if lv and lv not in self.levels[e.key]:
            self.levels[e.key].append(lv)
        if e.op == "open":
            d.n_genes = len(e.genes or ())
        elif e.genes:
            for gname in e.genes:
                if gname not in d.genes and len(d.genes) < 200:
                    d.genes.append(gname)
        if e.window is not None and e.op != "open":
            if d.bbox is None or len(d.bbox) != len(e.window):
                d.bbox = list(e.window)
                d.unit = e.unit
            else:
                for i in range(0, len(e.window), 2):
                    d.bbox[i] = min(d.bbox[i], e.window[i])
                    d.bbox[i + 1] = max(d.bbox[i + 1], e.window[i + 1])

    def _snapshot(self) -> dict:
        import dataclasses
        out = {}
        for k, d in self.trails.items():
            out[k] = dataclasses.replace(d, ops=dict(d.ops), genes=list(d.genes),
                                         bbox=list(d.bbox) if d.bbox is not None else None,
                                         levels=[dict(lv) for lv in self.levels[k]],
                                         sessions=len(self.sessions[k]))
        return out


_folds: dict = {}
_folds_lock = threading.Lock()


def trails(session) -> dict:
    """`{key: DatasetTrail}` from the active journal, read incrementally (see `TrailFold`)."""
    j = session.journal()
    with _folds_lock:
        fold = _folds.get(j.path)
        if fold is None:
            fold = _folds[j.path] = TrailFold()
    return fold.fold(j)


# ---------------------------------------------------------------------------------------------
# One search across everything
# ---------------------------------------------------------------------------------------------

#: How much each kind of result is worth before the text match: what is open now first.
BONUS = {"dataset": 15.0, "bookmark": 10.0, "gene": 6.0, "region": 5.0, "trail": 3.0,
         "record": 2.0, "catalog": 0.0, "file": -5.0}


def find(session, q: str, limit: int = 40, types: Optional[Sequence[str]] = None) -> dict:
    """Rank `q` against everything the server knows of. An empty query lists what is open, the
    newest bookmarks and the datasets looked at most recently."""
    s = session
    q = (q or "").strip()
    want = set(types) if types else None
    out: list = []

    def add(kind: str, item: dict, title: str, *more: str, extra: float = 0.0) -> None:
        if want is not None and kind not in want:
            return
        sc = match_score(q, title, *more) if q else 1.0
        if sc <= 0:
            return
        item["type"] = kind
        item["score"] = round(sc + BONUS.get(kind, 0.0) + extra, 2)
        out.append(item)

    open_by_path: dict = {}
    open_by_key: dict = {}
    for ds in list(s.datasets.values()):
        open_by_path[_norm(ds.target)] = ds
        if ds.key:
            open_by_key[ds.key] = ds
        add("dataset", {"id": ds.id, "title": ds.name, "sub": ds.target, "family": ds.family,
                        "kind": ds.kind, "state": ds.state, "href": f"#/d/{ds.id}"},
            ds.name, ds.target, ds.kind, ds.family)

    def open_as(key=None, path=None):
        ds = open_by_key.get(key) if key else None
        if ds is None and path:
            ds = open_by_path.get(_norm(path))
        return ds.id if ds is not None else None

    # bookmarks
    marks = s.bookmarks.all()
    for i, b in enumerate(marks):
        if not q and i >= 6:
            break
        add("bookmark", {"id": b["id"], "title": b["name"],
                         "sub": f"{b.get('dataset_name') or _basename(b.get('path'))}: "
                                f"{place_text(b.get('family'), b.get('place') or {})}",
                         "family": b.get("family"), "kind": b.get("kind"), "path": b.get("path"),
                         "key": b.get("key"), "place": b.get("place") or {},
                         "open_as": open_as(b.get("key"), b.get("path"))},
            b["name"], b.get("dataset_name") or "", b.get("note") or "")

    # the library and the selection book
    if q:
        for book, src in ((s.library, "library"), (s.book, "selections")):
            try:
                recs = list(book.all().values())
            except Exception:
                recs = []
            for sel in recs:
                dsd = sel.dataset or {}
                path = str(dsd.get("path") or "")
                region = sel.kind in ("rect", "polygon", "interval")
                try:
                    bounds = [float(v) for v in sel.bounds] if region else None
                except Exception:
                    bounds = None
                fam = family_of(path, str(dsd.get("kind") or "")) or ("rows" if sel.kind == "interval" else "map")
                where = _basename(path) if path else "no dataset"
                sub = (f"region on {where}, {sel.intent}, {sel.status}" if region
                       else f"{sel.kind}, {sel.intent}, {sel.status}")
                add("region" if region else "record",
                    {"id": sel.id, "title": sel.name, "sub": sub, "family": fam if region else None,
                     "kind": sel.kind, "intent": sel.intent, "status": sel.status, "book": src,
                     "bounds": bounds, "path": path, "open_as": open_as(dsd.get("key"), path),
                     "href": f"#/library/{sel.id}"},
                    sel.name, sel.note or "", " ".join(sel.tags or []), " ".join(sel.genes or []),
                    where)

    # the journal's trails: datasets looked at before
    try:
        tr = trails(s)
    except Exception:
        tr = {}
    rows = sorted(tr.items(), key=lambda kv: -float(kv[1].last or 0))
    for i, (key, t) in enumerate(rows):
        if key in open_by_key or _norm(t.path) in open_by_path:
            continue
        if not q and i >= 8:
            break
        recency = max(0.0, 6.0 - (time.time() - float(t.last or 0)) / 86400.0)   # a few points for this week
        exists = ("://" in t.path) or os.path.exists(t.path)
        fk = kind_of(t.path) if exists and "://" not in t.path else t.kind
        add("trail", {"key": key, "title": _basename(t.path),
                      "sub": f"looked at {_ago(t.last)}, {t.n:,} pieces", "path": t.path,
                      "kind": fk if fk not in ("file", "folder") else t.kind,
                      "family": family_of(t.path, t.kind), "last": t.last, "exists": exists},
            _basename(t.path), t.path, t.kind, extra=recency)

    if q:
        # the catalog
        try:
            cat = list(s.catalog.entries().values())
        except Exception:
            cat = []
        for e in cat:
            if _norm(e.target) in open_by_path:        # it is open: listed as a dataset already
                continue
            facets = e.facets or {}
            sub = ", ".join(str(v) for v in (e.assay or e.summary, facets.get("organism"),
                                             facets.get("tissue"), " ".join(e.projects)) if v)
            add("catalog", {"key": e.key, "title": e.key, "sub": sub or e.target, "path": e.target,
                            "kind": e.kind, "family": family_of(e.target, ""),
                            "open_as": open_as(None, e.target),
                            "exists": ("://" in e.target) or os.path.exists(e.target)},
                e.key, e.target, e.assay, e.note or "", " ".join(e.tags or []),
                " ".join(str(v) for v in facets.values() if v), " ".join(e.projects),
                " ".join(e.accessions))

        # the file index
        for f in s.file_index.snapshot():
            if _norm(f["path"]) in open_by_path:
                continue
            add("file", {"title": f["name"], "sub": f["folder"], "path": f["path"], "kind": f["kind"],
                         "family": f.get("family"), "openable": f.get("openable"),
                         "size": f.get("size")},
                f["name"], f["path"], f["kind"], f.get("family") or "",
                extra=0.0 if f.get("openable") else -10.0)

        # genes of the open maps
        if len(q) >= 2 and " " not in q and (want is None or "gene" in want):
            for ds in list(s.datasets.values()):
                if ds.family != "map" or ds.state != "open" or ds.kind == "gem":
                    continue
                if not ds.lock.acquire(timeout=0.15):     # busy reading a frame: skip, not wait
                    continue
                try:
                    res = ds.map_genes(q, 5)
                except Exception:
                    res = {"genes": []}
                finally:
                    ds.lock.release()
                for g in res.get("genes", []):
                    name = g["gene"]
                    where = (f"seen in {g['bins']:,} spots" if g.get("unit") == "spots"
                             else f"in {g['bins']:,} bins at bin {g['bin']}")
                    add("gene", {"title": name, "dataset": ds.id, "dataset_name": ds.name,
                                 "sub": f"gene on {ds.name}, {where}",
                                 "family": "map", "kind": ds.kind,
                                 "href": f"#/d/{ds.id}/map?genes={name}"},
                        name, extra=8.0 if name.lower() == q.lower() else 0.0)

    out.sort(key=lambda r: (-r["score"], r["title"].lower()))
    counts: dict = {}
    for r in out:
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    return {"q": q, "results": out[: max(1, int(limit))], "counts": counts,
            "index": s.file_index.summary()}


# ---------------------------------------------------------------------------------------------
# The same place elsewhere
# ---------------------------------------------------------------------------------------------

def align(session, src_id: str, window: Sequence[float], mode: str = "frac") -> dict:
    """Carry `window` on dataset `src_id` to every other open dataset.

    `frac`: the same fraction of each extent, axis by axis (x to x, y to y, row to row) — the
    workspace's `select_frac`, for datasets that share structure but not coordinates.
    `absolute`: the same coordinates, cut to each extent — for datasets that share a frame.
    Datasets that share no axis with the source, or are parked, are listed with the reason."""
    if mode not in ("frac", "absolute"):
        raise HTTPError(400, "mode is frac (the same fraction of each extent) or absolute")
    s = session
    try:
        src = s.get(src_id)
    except KeyError:
        raise HTTPError(404, f"no dataset {src_id}")
    sa = AXES.get(src.family)
    if not sa:
        raise HTTPError(400, f"{src.name} has no axes to align by")
    if src.state != "open" and not src.auto_parked and src.state == "suspended":
        raise HTTPError(409, f"{src.name} is {src.state}; resume it first")
    # (one the session parked to make room comes back by being touched, below)
    with src.lock:
        sfull = [float(v) for v in src.view._full_window()]
    w = [float(v) for v in window]
    if len(w) < 2 * len(sa):
        raise HTTPError(400, f"a {src.family} window has {2 * len(sa)} numbers")
    targets = []
    for ds in list(s.datasets.values()):
        if ds.id == src.id:
            continue
        item = {"id": ds.id, "name": ds.name, "family": ds.family, "kind": ds.kind,
                "tab": default_tab(ds.family)}
        targets.append(item)
        ta = AXES.get(ds.family) or ()
        common = [a for a in ta if a in sa]
        if ds.state != "open":
            item["skipped"] = "parked" if ds.state == "suspended" else ds.state
            continue
        if not common:
            item["skipped"] = f"a {ds.family} shares no axis with a {src.family}"
            continue
        with ds.lock:
            tfull = [float(v) for v in ds.view._full_window()]
        out = []
        for i, a in enumerate(ta):
            lo, hi = tfull[2 * i], tfull[2 * i + 1]
            if a in sa:
                k = sa.index(a)
                s0, s1 = sfull[2 * k], sfull[2 * k + 1]
                a0, a1 = w[2 * k], w[2 * k + 1]
                if mode == "frac":
                    span = max(s1 - s0, 1e-12)
                    v0, v1 = lo + (a0 - s0) / span * (hi - lo), lo + (a1 - s0) / span * (hi - lo)
                else:
                    v0, v1 = a0, a1
                v0, v1 = max(v0, lo), min(v1, hi)
            else:
                v0, v1 = lo, hi
            out += [v0, v1]
        # any trailing axes of the target (an image's channels) stay whole
        out += tfull[len(out):]
        if any(out[2 * i + 1] <= out[2 * i] for i in range(len(ta))):
            item["skipped"] = "the window falls outside its extent"
            continue
        if ds.family in ("rows", "sequence", "image", "volume"):
            out = [float(int(np.floor(v))) if i % 2 == 0 else float(int(np.ceil(v)))
                   for i, v in enumerate(out)]
        item["window"] = out
        if ds.family == "map":
            try:
                est = ds.map_estimate(out[:4])
                if not est.get("empty"):
                    item["rung"] = est.get("rung")
                    item["price"] = est.get("price")
            except Exception:
                pass
    return {"from": src.id, "mode": mode, "window": w, "targets": targets}


# ---------------------------------------------------------------------------------------------
# Where it has been looked at closely
# ---------------------------------------------------------------------------------------------

#: Ops that are someone looking at the data; summaries (rasterize, overview) are not.
LOOK_OPS = ("load", "chunks", "read_window")


def _finer(level: dict, finer_than: Optional[float]) -> bool:
    if finer_than is None:
        return True
    if "bin" in level:
        return float(level["bin"]) <= finer_than
    stride = level.get("stride")
    if stride is None and "zoom" in level:
        stride = 2 ** max(int(level["zoom"]), 0)
    return stride is None or float(stride) <= finer_than


def coverage(session, ds, shape: int = 128, finer_than: Optional[float] = None) -> tuple:
    """(meta, image): how often each part of a map or image was read at a level at least as fine
    as `finer_than` (a bin for a GEF, a stride for anything else), as a `shape`-square count
    image over the whole extent — row `i` is y, column `j` is x, as the minimap draws it."""
    if ds.family not in ("map", "image"):
        raise HTTPError(400, "coverage is drawn for maps and images")
    with ds.lock:
        full = [float(v) for v in ds.view._full_window()]
        key = ds.key or (ds.learn_key() or {}).get("key") or ds.target
    if ds.family == "image":
        x0, x1, y0, y1 = full[2], full[3], full[0], full[1]
        xi, yi = 2, 0
    else:
        x0, x1, y0, y1 = full[:4]
        xi, yi = 0, 2
    j = session.journal()
    img = np.zeros((shape, shape), np.int32)
    sx, sy = shape / max(x1 - x0, 1e-9), shape / max(y1 - y0, 1e-9)
    pieces = 0
    for e in j.search(dataset=key, op=list(LOOK_OPS)):
        w = e.window
        if not w or len(w) < 4 or not _finer(e.level or {}, finer_than):
            continue
        a, b, c, d = w[xi], w[xi + 1], w[yi], w[yi + 1]
        j0 = int(np.clip(np.floor((a - x0) * sx), 0, shape))
        j1 = int(np.clip(np.ceil((b - x0) * sx), 0, shape))
        i0 = int(np.clip(np.floor((c - y0) * sy), 0, shape))
        i1 = int(np.clip(np.ceil((d - y0) * sy), 0, shape))
        if j1 > j0 and i1 > i0:
            img[i0:i1, j0:j1] += 1
            pieces += 1
    meta = {"extent": [x0, x1, y0, y1], "shape": [shape, shape], "pieces": pieces,
            "finer_than": finer_than, "seen_fraction": float((img > 0).mean()), "max": int(img.max())}
    return meta, img
