"""Everything one running interface holds: the workspace, the datasets, the books, the bus.

One process, one `Session`. The page is a client of it; so is any script that talks to the
same HTTP API. The session owns

* a `geminga.Workspace` — the ceiling every dataset's slice is reserved from;
* the opened datasets, by id (`d1`, `d2`, …), each a workspace cell;
* the selection book and library (`library.jsonl`), the catalog, and the active journal;
* the event bus, the background jobs, and the samplers that feed the page.

Changing the RAM ceiling parks every dataset (giving back its slice), swaps the workspace's
budget, and resumes them under the new one; any that no longer fit stay parked and say so.
"""
from __future__ import annotations

import itertools
import os
import re
import threading
import time
from typing import Optional

from .bus import Bus, JournalWatcher, Sampler
from .datasets import Dataset, opener_for
from .fsaccess import FAMILY, Roots, kind_of
from .web import HTTPError
from .jobs import JobManager
from .manage import ManageMixin
from .navigation import Bookmarks, FileIndex
from .settings import Settings

__all__ = ["Session", "process_rss"]

_HUB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def process_rss() -> Optional[int]:
    """Resident bytes of this process: what the operating system sees, budget or not."""
    try:
        with open("/proc/self/statm") as fh:
            pages = int(fh.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        pass
    try:
        import psutil                                     # optional
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def _round_slice(n: int) -> int:
    mb = 1 << 20
    return max(64 * mb, (int(n) // (64 * mb)) * 64 * mb)


class Session(ManageMixin):
    def __init__(self, settings: Optional[Settings] = None, roots=None, journal: Optional[str] = None,
                 start_samplers: bool = True):
        import geminga as g
        self.g = g
        self.settings = settings or Settings.load()
        if roots:
            for r in roots:
                if r not in self.settings.roots:
                    self.settings.roots.append(r)
        self.roots = Roots(self.settings.roots)
        self.bus = Bus()
        self.jobs = JobManager(self.bus)
        self._ids = itertools.count(1)
        self._lock = threading.RLock()
        self.datasets: dict[str, Dataset] = {}
        self.started = time.time()
        self.reservation = None
        # the journal: a path given here or in settings, the environment's choice otherwise
        import importlib
        # `geminga.journal` the attribute is the function; the module is what is wanted here
        jmod = importlib.import_module("geminga.journal")
        if journal is not None:
            self.settings.journal = journal
        self._apply_journal()
        self.jmod = jmod
        # the books
        self.library = g.Library(self.settings.library)
        self.book = g.SelectionBook(self.settings.selections)
        self.catalog = g.Catalog(self.settings.catalog)
        # places to come back to, and what there is to open under the roots
        self.bookmarks = Bookmarks()
        self.file_index = FileIndex()
        # transforms found between pairs of scans
        from .register import RegistrationBook
        self.registrations = RegistrationBook()
        # the ceiling
        s = self.settings
        self.ws = g.Workspace(ram=s.ram, vram=s.vram, spill=s.spill, timeout_s=float(s.timeout_s),
                              name="geminga-ui")
        # (the workspace is not given the catalog: it would file every dataset under its
        # session id, d1, d2…; `note_in_catalog` files it under its own name instead)
        from geminga.journal import use_project
        use_project(s.project or "")
        self._samplers: list = []
        if start_samplers:
            self.start()

    # ---- background feeds -------------------------------------------------------------------
    def start(self) -> None:
        if self._samplers:
            return
        self._samplers = [Sampler(self.bus, "budget", self.budget_snapshot, period=0.5, heartbeat=5.0),
                          JournalWatcher(self.bus, self.journal_path, period=1.0)]
        for t in self._samplers:
            t.start()
        # The first run walks the roots for datasets, in the background; later runs reuse what
        # it found until the analyst asks for a fresh walk.
        if self.settings.index_on_start and self.file_index.state == "none":
            self.start_index()
        # Fold the journal's trails once now, so the first search does not wait for it.
        def _warm():
            try:
                from .navigation import trails
                trails(self)
            except Exception:
                pass
        threading.Thread(target=_warm, name="geminga-ui-trails", daemon=True).start()

    def start_index(self, max_entries: int = 200_000, max_seconds: float = 60.0):
        """Walk the roots for datasets as a background job; the index is kept for later runs."""
        idx = self.file_index
        roots = list(self.roots.roots)

        def run(job):
            job.step(None, f"walking {len(roots)} folder{'s' if len(roots) != 1 else ''}")
            out = idx.scan(roots, allowed=self.roots.allowed, max_entries=max_entries,
                           max_seconds=max_seconds, job=job)
            self.bus.publish("dataset", {"event": "indexed", "files": out["files"]})
            return out

        idx.job = self.jobs.submit("index", "Index the folders for datasets", run)
        return idx.job

    def stop(self) -> None:
        for t in self._samplers:
            t.stop()
        self._samplers = []

    def shutdown(self) -> None:
        self.stop()
        self.jobs.shutdown()
        self.save_state()                           # the list, for the next run to offer back
        self._restoring = True                      # (closing them below is not "closed by hand")
        for ds in list(self.datasets.values()):
            try:
                ds.close()
            except Exception:
                pass
        if self.reservation is not None:
            try:
                self.reservation.release()
            except Exception:
                pass

    # ---- the journal ------------------------------------------------------------------------
    def _apply_journal(self) -> None:
        from geminga.journal import use_journal
        s = self.settings
        if not s.journal_enabled:
            use_journal(None)
        elif s.journal:
            use_journal(os.path.expanduser(s.journal))
        else:
            use_journal(...)                    # the environment decides (GEMINGA_JOURNAL)

    def journal(self):
        """The journal records go to, or one to read when recording is off."""
        return self.jmod.journal()

    def journal_path(self) -> Optional[str]:
        j = self.jmod.active()
        if j is None:
            return os.path.abspath(os.path.expanduser(self.settings.journal or self.jmod.DEFAULT_PATH))
        return j.path

    # ---- the ceiling ------------------------------------------------------------------------
    def budget_snapshot(self) -> dict:
        b = self.ws.budget
        st = b.stats()
        tiers = {}
        for t in ("ram", "vram", "spill"):
            d = st[t]
            tiers[t] = {"capacity": int(d["capacity"]), "reserved": int(d["used"]),
                        "peak": int(d["peak"]), "free": int(b.available(t)),
                        "denials": int(d["denials"])}
        sets = []
        for ds in list(self.datasets.values()):
            c = ds.cell
            try:
                cs = c.budget.stats()["ram"]
            except Exception:
                cs = {"used": 0, "peak": 0, "waits": 0, "denials": 0, "capacity": 0}
            sets.append({"id": ds.id, "name": ds.name, "family": ds.family, "kind": ds.kind,
                         "state": c.state, "slice": int(c.caps["ram"]),
                         "reserved": int(c.reserved("ram")), "used": int(cs["used"]),
                         "peak": int(cs["peak"]), "waits": int(cs["waits"]),
                         "denials": int(cs["denials"]), "project": ds.project,
                         "pinned": ds.pinned, "touched": ds.touched,
                         "frame": int(ds.map_hold.bytes) if ds.map_hold is not None else 0})
        return {"t": round(time.time(), 2), "tiers": tiers, "datasets": sets,
                "rss": process_rss(), "jobs_running": sum(
                    1 for j in self.jobs.jobs.values() if j.state == "running")}

    def set_ceiling(self, ram: Optional[str] = None, vram: Optional[str] = None,
                    spill: Optional[str] = None, timeout_s: Optional[float] = None) -> dict:
        """Swap the workspace budget. Datasets are parked with their slices given back, the new
        budget goes in, and each is resumed; one that no longer fits stays parked."""
        g = self.g
        s = self.settings
        new = {"ram": ram or s.ram, "vram": vram or s.vram, "spill": spill or s.spill}
        for k, v in new.items():
            g.parse_size(str(v))                     # ValueError before anything changes
        with self._lock:
            was_open = [d for d in self.datasets.values() if d.state == "open"]
            for d in self.datasets.values():
                d.suspend(release=True)
            if timeout_s is not None:
                s.timeout_s = float(timeout_s)
            self.ws.budget = g.Budget(ram=new["ram"], vram=new["vram"], spill=new["spill"],
                                      timeout_s=float(s.timeout_s))
            self.ws.timeout_s = float(s.timeout_s)
            s.ram, s.vram, s.spill = new["ram"], new["vram"], new["spill"]
            parked = []
            for d in was_open:
                try:
                    d.resume()
                except MemoryError as e:
                    parked.append({"id": d.id, "name": d.name, "reason": str(e)})
        self.bus.publish("dataset", {"event": "ceiling", "parked": parked})
        return {"ceiling": new, "parked": parked}

    # ---- datasets ---------------------------------------------------------------------------
    def classify(self, target: str, kind: Optional[str] = None) -> tuple:
        """(target, kind) — a path resolved under the roots, a URL or a Hub id as given."""
        t = str(target).strip()
        if not t:
            raise HTTPError(400, "nothing to open")
        if "://" in t:
            low = t.lower().split("?", 1)[0]
            if kind:
                return t, kind
            if low.endswith(".gef"):
                return t, "remote-gef"
            if low.endswith((".parquet", ".pq")):
                return t, "parquet"
            raise HTTPError(400, "a URL opens as a remote GEF (.gef) or Parquet (.parquet); "
                                 "for anything else, download it first (Fetch)")
        if _HUB_ID.match(t) and not os.path.exists(os.path.expanduser(t)):
            return t, kind or "hub"
        p = self.roots.resolve(t)
        k = kind or kind_of(p)
        return p, k

    def get(self, did: str) -> Dataset:
        ds = self.datasets.get(did)
        if ds is None:
            raise KeyError(f"no dataset {did}")
        return ds

    def find_open(self, target: str) -> Optional[Dataset]:
        for d in self.datasets.values():
            if d.target == target and d.state != "closed":
                return d
        return None

    def open(self, target: str, *, kind: Optional[str] = None, name: Optional[str] = None,
             ram: Optional[str] = None, note: str = "", image: Optional[str] = None,
             image_scale: float = 1.0, image_origin=(0, 0), open_kw: Optional[dict] = None,
             wait: bool = False, parked: bool = False, project: Optional[str] = None,
             slice_hint: Optional[int] = None):
        """Reserve a slice for `target` and open it in the background. Returns (dataset, job).

        With no room for the slice and `auto_park` on, the datasets used longest ago are parked
        to make it. With `parked=True` nothing is reserved or read: the dataset is listed, and
        takes its slice the first time it is looked at (job is None)."""
        g = self.g
        target, kind = self.classify(target, kind)
        if kind == "hub":
            kind_family = "rows"
        else:
            kind_family = FAMILY.get(kind)
        if kind_family is None:
            raise HTTPError(400, f"GEMINGA has no screen for a {kind} yet; profile it to see what "
                                 f"it is, or convert it")
        if image:
            image = self.roots.resolve(image)
        elif kind == "visium":
            # the bundle's own tissue image, registered by its scale factor
            from .spots import bundle_image
            image, image_scale = bundle_image(target)
            image_origin = (0, 0)
        size = g.parse_size(str(ram)) if ram else (int(slice_hint) if slice_hint else
                                                   self.default_slice())
        if not ram and kind == "volume" and size > (64 << 20):
            # a scan says in its header how big it is decoded: a slice for that, not half the
            # workspace, so the scans of a study open side by side
            from .volumes import slice_for
            size = slice_for(target, size)
        if not parked and size > 0:
            self.make_room(size)
            free = int(self.ws.budget.available("ram"))
            if not ram and free < size and free >= self.min_slice():
                size = free                       # nothing more could be parked: take what there is
        if size <= 0:
            raise MemoryError("the workspace has no RAM free for another dataset; close or park "
                              "one, or raise the ceiling under Settings")
        with self._lock:
            did = f"d{next(self._ids)}"
            label = name or (os.path.basename(target.rstrip("/")) if "://" not in target else
                             target.rsplit("/", 1)[-1]) or target
            cell = self.ws.add(did, target, ram=str(size), opener=opener_for(kind), note=label,
                               parked=parked, **(open_kw or {}))
            ds = Dataset(self, did, label, target, "rows" if kind == "hub" else kind, cell,
                         image=image, image_scale=image_scale, image_origin=image_origin, note=note)
            if kind == "hub":
                ds.family = "rows"
            ds.project = self.settings.project if project is None else str(project)
            self.datasets[did] = ds
        self.bus.publish("dataset", {"event": "declared", "id": did, "name": label})
        self.save_state()
        if parked:
            ds.auto_parked = True
            threading.Thread(target=self.note_in_catalog, args=(ds,), daemon=True).start()
            return ds, None

        def _open(job):
            job.step(None, f"opening {label}")
            with ds.lock:
                if self.datasets.get(did) is not ds:     # closed before this job got its turn
                    return {"id": did, "closed": True}
                ds.learn_key(ds.view)
            self.bus.publish("dataset", {"event": "opened", "id": did, "name": label})
            self.note_in_catalog(ds)                     # its headers, read once, off the request
            return {"id": did}

        job = self.jobs.submit("open", f"Open {label}", _open, meta={"dataset": did})
        if wait:
            self.wait(job)
        return ds, job

    def wait(self, job, timeout: float = 60.0):
        t0 = time.time()
        while job.state in ("queued", "running") and time.time() - t0 < timeout:
            time.sleep(0.01)
        return job

    def close(self, did: str, quiet: bool = False) -> None:
        ds = self.get(did)
        with self._lock:                          # new requests stop finding it first
            self.datasets.pop(did, None)
        try:
            ds.close()
        finally:
            with self._lock:
                try:
                    self.ws.drop(did)
                except KeyError:
                    pass
        if not quiet:
            self.bus.publish("dataset", {"event": "closed", "id": did, "name": ds.name})
            self.save_state()

    def park(self, did: str, release: bool = True) -> None:
        ds = self.get(did)
        ds.suspend(release=release)
        ds.auto_parked = False
        self.bus.publish("dataset", {"event": "parked", "id": did, "name": ds.name})
        self.save_state()

    def resume(self, did: str) -> None:
        ds = self.get(did)
        ds.resume()
        self.bus.publish("dataset", {"event": "resumed", "id": did, "name": ds.name})

    def resize(self, did: str, ram: str, quiet: bool = False, keep_parked: bool = False) -> dict:
        """Give a dataset a different slice, keeping its place. All or nothing: if the new
        slice cannot be reserved, the old one is taken back. `keep_parked` changes the size of
        a parked dataset without taking the slice."""
        g = self.g
        ds = self.get(did)
        new = g.parse_size(str(ram))
        with ds.lock, self._lock:
            old = ds.cell
            old_ram = str(old.caps["ram"])
            ds.drop_frame()
            ds.nav = None
            old._save()
            saved = dict(old._saved)
            was_open = old.state == "open"
            old.close()
            self.ws.cells.pop(did, None)
            try:
                cell = self.ws.add(did, ds.target, ram=str(new), opener=opener_for(ds.kind),
                                   note=ds.name, parked=keep_parked, **old.open_kw)
            except MemoryError:
                cell = self.ws.add(did, ds.target, ram=old_ram, opener=opener_for(ds.kind),
                                   note=ds.name, **old.open_kw)
                cell._saved = saved
                ds.cell = cell
                if was_open:
                    _ = ds.view
                raise
            cell._saved = saved
            ds.cell = cell
            if was_open:
                _ = ds.view
        if not quiet:
            ds.trimmed_from = 0                    # set by hand: no longer the session's to grow
            self.bus.publish("dataset", {"event": "resized", "id": did, "name": ds.name})
            self.save_state()
        return ds.report()

    def list(self) -> list:
        return [d.report() for d in self.datasets.values()]
