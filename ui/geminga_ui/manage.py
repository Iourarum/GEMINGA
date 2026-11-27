"""Many datasets at once: who gets how much, who waits parked, and what is remembered.

A workspace budget that holds five datasets comfortably can still have fifty *open*, the way an
operating system runs more programs than fit in RAM. Three rules make that work, and they are
all in this file:

1. **Slices shrink as the list grows.** The first dataset gets half the ceiling; the tenth gets a
   tenth (`Session.default_slice`). Nobody has to type a size to open the twentieth.
2. **A parked dataset costs nothing and loses nothing.** Parking closes the reader and gives the
   slice back, but keeps the window, zoom and gene selection. Touching it takes the slice again.
3. **The one used longest ago makes room.** When a dataset needs a slice and the workspace has
   none free, `make_room` parks idle datasets, least recently used first, until it fits. Pinned
   datasets and ones in the middle of a read are never parked. With `auto_park` off, the old
   behaviour is back: a refusal that says what to close.

So "open" means *in the list, with its place kept*; "resident" means *holding its slice now*. The
budget only ever counts residents, which is why the ceiling still cannot be exceeded.

The list itself is remembered (`workspace.json`): after a restart every dataset comes back
parked, at its place, costing nothing until it is looked at.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Optional, Sequence

from .settings import ui_home
from .web import HTTPError

__all__ = ["ManageMixin", "STATE_SCHEMA"]

STATE_SCHEMA = "geminga-ui.workspace/1"
MB = 1 << 20


def _round_slice(n: int) -> int:
    step = 64 * MB
    return max(step, (int(n) // step) * step)


class ManageMixin:
    """The part of `Session` that manages the set of open datasets. Mixed in, not stand-alone:
    it uses the session's `datasets`, `ws`, `settings`, `bus`, `catalog` and `_lock`."""

    # ---- slices ----------------------------------------------------------------------------
    def min_slice(self) -> int:
        try:
            return max(MB, int(self.g.parse_size(str(self.settings.min_slice))))
        except Exception:
            return 64 * MB

    def residents(self) -> list:
        """The datasets holding a slice right now."""
        return [d for d in self.datasets.values() if d.cell.reserved("ram") > 0]

    def default_slice(self) -> int:
        """What a new dataset asks for unless told otherwise.

        `half` (the rule before 0.8): half the ceiling, at most what is free.
        `adaptive`: the ceiling divided by the number of datasets open plus two, so the first
        gets a half, the second a third, the tenth a twelfth; never under `min_slice`, never
        over a half. If that much is not free, what is free — and if nothing is, the adaptive
        slice anyway, for `make_room` to find.
        """
        cap = int(self.ws.budget.stats()["ram"]["capacity"])
        free = int(self.ws.budget.available("ram"))
        if getattr(self.settings, "slice_policy", "adaptive") != "adaptive":
            return min(_round_slice(cap // 2), _round_slice(free)) if free >= 64 * MB else free
        n = len(self.datasets)
        want = max(self.min_slice(), min(cap // 2, cap // (n + 2)))
        want = _round_slice(want) if want >= 64 * MB else want
        want = min(want, cap)
        if free >= want:
            return want
        if free >= max(self.min_slice(), want // 2):
            return _round_slice(free) if free >= 64 * MB else free
        return want if self.settings.auto_park else free

    # ---- making room -----------------------------------------------------------------------
    def make_room(self, need: int, keep: Sequence[str] = ()) -> list:
        """Park idle datasets, least recently used first, until `need` bytes of RAM are free.
        Returns the ids parked. Does nothing when there is room already, or when `auto_park`
        is off. Never parks a pinned dataset, one in `keep`, or one whose lock is held (it is
        reading). If everything that may be parked still does not free enough, what was parked
        stays parked and the caller's reservation fails with the usual message."""
        if not self.settings.auto_park:
            return []
        budget = self.ws.budget
        if int(budget.available("ram")) >= need:
            return []
        parked = []
        cands = sorted((d for d in self.residents() if d.id not in keep and not d.pinned),
                       key=lambda d: d.touched)
        # First, trim: a dataset holding far more than it has ever used gives the surplus back
        # and stays resident. Never below a fair share of the ceiling, so it can still work.
        if getattr(self.settings, "auto_trim", True):
            self.trim(self.fair_slice(extra=1), need=need, keep=keep)
            if int(budget.available("ram")) >= need:
                self.save_state()
                return []
        for d in cands:
            if int(budget.available("ram")) >= need:
                break
            if not d.lock.acquire(blocking=False):       # busy: it is the opposite of idle
                continue
            try:
                d.suspend(release=True)
                d.auto_parked = True
                parked.append(d.id)
            except Exception:
                pass
            finally:
                d.lock.release()
        if parked:
            names = [self.datasets[i].name for i in parked if i in self.datasets]
            self.bus.publish("dataset", {"event": "auto-parked", "ids": parked, "names": names})
            self.save_state()
        return parked

    def trim(self, floor: int, need: Optional[int] = None, keep: Sequence[str] = ()) -> list:
        """Shrink resident datasets that hold more than they have ever used, least recently
        used first, to `floor` or one and a half times their peak, whichever is larger. Stops
        once `need` bytes are free (when given). Each stays resident, at its place. A busy
        dataset is left alone. Returns the ids trimmed."""
        budget = self.ws.budget
        out = []
        for d in sorted((d for d in self.residents() if d.id not in keep), key=lambda d: d.touched):
            if need is not None and int(budget.available("ram")) >= need:
                break
            fit = max(int(floor), self._fit_slice(d))
            if int(d.cell.caps["ram"]) - fit < 16 * MB or d.state != "open":
                continue
            if not d.lock.acquire(blocking=False):
                continue
            try:
                before = int(d.cell.caps["ram"])
                self.resize(d.id, str(fit), quiet=True)
                d.trimmed_from = max(before, getattr(d, "trimmed_from", 0) or 0)
                out.append(d.id)
            except Exception:
                pass
            finally:
                d.lock.release()
        if out:
            self.bus.publish("dataset", {"event": "trimmed", "ids": out})
        return out

    def grow(self, ds, need: int) -> bool:
        """Give a dataset a slice large enough for a read of `need` bytes, when that is possible:
        the undoing of a trim. The new slice is `need` plus a quarter, at most half the ceiling;
        room is made the usual way (trim others, then park the least recently used). Returns
        whether the slice grew. Called by a reader when its cost check fails, so a dataset that
        was trimmed while idle does not refuse the first large read afterwards. Only a dataset
        the session trimmed is grown: a slice set by hand stays as it was set."""
        if not self.settings.auto_park or not getattr(ds, "trimmed_from", 0):
            return False                           # a size the person chose is theirs to change
        cap = int(self.ws.budget.stats()["ram"]["capacity"])
        have = int(ds.cell.caps["ram"])
        want = min(cap // 2, ((int(need * 1.25) + 16 * MB - 1) // (16 * MB)) * 16 * MB)
        if want <= have:
            return False                           # even half the ceiling would not hold it
        self.make_room(want - have, keep=(ds.id,))
        try:
            self.resize(ds.id, str(want), quiet=True)
        except (MemoryError, ValueError, OSError, RuntimeError):
            return False
        self.bus.publish("dataset", {"event": "grew", "id": ds.id, "name": ds.name})
        return True

    def fair_slice(self, extra: int = 0) -> int:
        """An even share of the ceiling for everything open (plus `extra` about to be), at
        least `min_slice`: the floor trimming never goes under."""
        cap = int(self.ws.budget.stats()["ram"]["capacity"])
        n = max(1, len(self.datasets) + extra)
        share = int(cap * 0.9) // n
        share = (share // (16 * MB)) * 16 * MB
        return max(self.min_slice(), share)

    def _fit_slice(self, d) -> int:
        """One and a half times the most a dataset has ever held, in 16 MB steps."""
        try:
            peak = int(d.cell.budget.stats()["ram"]["peak"])
        except Exception:
            peak = 0
        n = max(self.min_slice(), int(peak * 1.5))
        return ((n + 16 * MB - 1) // (16 * MB)) * 16 * MB

    def park_idle(self, minutes: float = 10.0, keep: Sequence[str] = ()) -> list:
        """Park every resident dataset not touched for `minutes` (pinned ones excepted)."""
        cut = time.time() - float(minutes) * 60.0
        out = []
        for d in list(self.residents()):
            if d.id in keep or d.pinned or d.touched > cut:
                continue
            if d.lock.acquire(blocking=False):
                try:
                    d.suspend(release=True)
                    d.auto_parked = True
                    out.append(d.id)
                finally:
                    d.lock.release()
        if out:
            self.bus.publish("dataset", {"event": "parked", "ids": out})
            self.save_state()
        return out

    # ---- many at once ----------------------------------------------------------------------
    def bulk(self, action: str, ids: Sequence[str], **kw) -> dict:
        """One action on many datasets. Each is tried; a failure is reported for that dataset
        and the rest go on. Actions: park, resume, close, resize (ram=), project (project=),
        pin, unpin."""
        done, failed = [], []
        for did in list(ids):
            try:
                ds = self.get(did)
                if action == "park":
                    ds.suspend(release=bool(kw.get("release", True)))
                    ds.auto_parked = False
                elif action == "resume":
                    ds.resume()
                elif action == "close":
                    self.close(did, quiet=True)
                elif action == "resize":
                    self.resize(did, str(kw["ram"]), quiet=True)
                elif action == "project":
                    self.assign_project(ds, str(kw.get("project") or ""))
                elif action in ("pin", "unpin"):
                    ds.pinned = action == "pin"
                else:
                    raise HTTPError(400, f"unknown action {action!r}")
                done.append(did)
            except HTTPError as e:
                if e.status == 400:
                    raise
                failed.append({"id": did, "error": e.message if hasattr(e, "message") else str(e)})
            except (KeyError, MemoryError, ValueError, OSError, RuntimeError) as e:
                failed.append({"id": did, "error": str(e)})
        self.bus.publish("dataset", {"event": f"bulk-{action}", "ids": done})
        self.save_state()
        return {"action": action, "done": done, "failed": failed}

    def assign_project(self, ds, project: str) -> None:
        ds.project = project.strip()
        if ds.project and ds.catalog_key:
            try:
                self.catalog.link(ds.catalog_key, ds.project)
            except Exception:
                pass

    def rebalance(self, mode: str = "equal", ids: Optional[Sequence[str]] = None) -> dict:
        """Give the resident datasets (or `ids`) new slices in one step.

        `equal`: the same slice each, together 90 % of the ceiling. `fit`: each gets one and a
        half times the most it has ever used, at least `min_slice` — what a dataset that has
        been looked at actually needs, which is usually far less than it was given.

        Datasets that shrink go first, so the ones that grow find the room. Each keeps its
        place; a dataset that was parked stays parked with its new size.
        """
        if mode not in ("equal", "fit"):
            raise HTTPError(400, "mode is 'equal' or 'fit'")
        with self._lock:
            sets = [self.datasets[i] for i in (ids or []) if i in self.datasets] if ids \
                else list(self.residents())
        if not sets:
            return {"mode": mode, "changed": [], "failed": []}
        cap = int(self.ws.budget.stats()["ram"]["capacity"])
        lo = self.min_slice()
        if mode == "equal":
            others = sum(d.cell.reserved("ram") for d in self.residents() if d not in sets)
            room = max(0, int(cap * 0.9) - others)
            each = max(lo, room // len(sets))
            each = _round_slice(each) if each >= 64 * MB else each
            want = {d.id: each for d in sets}
        else:
            want = {d.id: min(cap, max(lo, self._fit_slice(d))) for d in sets}
        order = sorted(sets, key=lambda d: want[d.id] - int(d.cell.caps["ram"]))
        changed, failed = [], []
        for d in order:
            new, old = want[d.id], int(d.cell.caps["ram"])
            if new == old:
                continue
            parked = d.cell.reserved("ram") == 0
            try:
                self.resize(d.id, str(new), quiet=True, keep_parked=parked)
                changed.append({"id": d.id, "name": d.name, "from": old, "to": new})
            except (MemoryError, ValueError, OSError, RuntimeError) as e:
                failed.append({"id": d.id, "name": d.name, "error": str(e)})
        self.bus.publish("dataset", {"event": "rebalanced", "mode": mode})
        self.save_state()
        return {"mode": mode, "changed": changed, "failed": failed}

    def open_many(self, targets: Sequence, *, project: Optional[str] = None,
                  parked: Optional[bool] = None) -> dict:
        """Open a list of targets (paths, or `{target, kind, name, ram}`), reusing any already
        open. The first few are opened for real; once slices run out the rest are declared
        parked — listed, placed, costing nothing — unless `parked` says all or none."""
        opened, reused, failed = [], [], []
        # the number is known up front, so each can have an even share from the start
        hint = self.fair_slice(extra=len(targets))
        if self.settings.auto_park and getattr(self.settings, "auto_trim", True):
            self.trim(hint)                       # those already open make room for the newcomers
        for item in targets:
            spec = dict(item) if isinstance(item, dict) else {"target": item}
            try:
                target, kind = self.classify(spec.get("target") or spec.get("path") or "",
                                             spec.get("kind"))
                hit = self.find_open(target)
                if hit is not None:
                    reused.append(hit.id)
                    continue
                free = int(self.ws.budget.available("ram"))
                park = parked if parked is not None else free < 2 * self.min_slice()
                ds, _job = self.open(target, kind=kind, name=spec.get("name"),
                                     ram=spec.get("ram"), parked=park, slice_hint=hint,
                                     project=project if project is not None else spec.get("project"))
                opened.append(ds.id)
            except HTTPError as e:
                failed.append({"target": str(spec.get("target")), "error": getattr(e, "message", str(e))})
            except (MemoryError, ValueError, OSError, KeyError) as e:
                failed.append({"target": str(spec.get("target")), "error": str(e)})
        return {"opened": opened, "reused": reused, "failed": failed}

    # ---- the project every read is filed under ------------------------------------------------
    def set_project(self, name: Optional[str]) -> str:
        from geminga.journal import use_project
        name = str(name or "").strip()
        self.settings.project = name
        use_project(name)
        try:
            self.settings.save()
        except OSError:
            pass
        self.bus.publish("notice", {"text": f"Reads are now filed under {name}." if name else
                                    "Reads are no longer filed under a project.", "level": "info"})
        return name

    def note_in_catalog(self, ds) -> Optional[str]:
        """Find or make the catalog entry of an opened dataset, reading its headers the first
        time (and again when the file changed). Runs in the open job, off the request."""
        try:
            e = self.catalog.ensure(ds.target, project=ds.project or None,
                                    extract="://" not in ds.target)
            ds.catalog_key = e.key
            return e.key
        except Exception:
            return None

    # ---- remembering the list ------------------------------------------------------------------
    def state_path(self) -> str:
        return os.path.join(ui_home(), "workspace.json")

    def save_state(self) -> None:
        """Write what is open (targets, sizes, projects, places) so a restart can offer it back.
        Never raises; coalesced so a bulk action writes once."""
        if not getattr(self.settings, "restore_session", True) or getattr(self, "_restoring", False):
            return
        lock = self.__dict__.setdefault("_state_lock", threading.Lock())
        with lock:
            rows = []
            for d in list(self.datasets.values()):
                c = d.cell
                saved = dict(c._saved)
                v = c._view
                if v is not None:
                    try:
                        genes = getattr(v, "genes", None)
                        saved = {"window": list(v.window) if v.window is not None else None,
                                 "zoom": int(getattr(v, "zoom", 0)),
                                 "genes": list(genes) if isinstance(genes, (list, tuple)) else None,
                                 "bin": getattr(v, "_forced_bin", None)}
                    except Exception:
                        pass
                if saved.get("window") is not None:
                    saved["window"] = [float(x) for x in saved["window"]]
                rows.append({"target": d.target, "kind": d.kind, "name": d.name,
                             "ram": int(c.caps["ram"]), "project": d.project, "pinned": d.pinned,
                             "note": d.note, "image": d.image, "image_scale": d.image_scale,
                             "image_origin": list(d.image_origin), "touched": d.touched,
                             "saved": saved})
            data = {"schema": STATE_SCHEMA, "saved_at": time.time(), "datasets": rows}
            p = self.state_path()
            try:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                tmp = p + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, default=str)
                os.replace(tmp, p)
            except OSError:
                pass

    def saved_state(self) -> dict:
        """What the last run left open, with which of it still exists and is not open now."""
        p = self.state_path()
        try:
            with open(p, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return {"saved_at": None, "datasets": [], "restorable": 0}
        open_now = {d.target for d in self.datasets.values()}
        rows = []
        for r in data.get("datasets", []):
            t = str(r.get("target", ""))
            exists = ("://" in t) or os.path.exists(t) or r.get("kind") == "hub"
            rows.append({**r, "exists": exists, "open": t in open_now})
        return {"saved_at": data.get("saved_at"), "datasets": rows, "path": p,
                "restorable": sum(1 for r in rows if r["exists"] and not r["open"])}

    def restore_state(self, targets: Optional[Sequence[str]] = None) -> dict:
        """Bring back what the last run left open: every dataset parked, at its place, costing
        nothing until it is looked at. `targets` limits it to some of them."""
        st = self.saved_state()
        want = set(targets) if targets else None
        opened, failed = [], []
        self._restoring = True
        try:
            for r in sorted(st["datasets"], key=lambda r: r.get("touched") or 0):
                if r["open"] or not r["exists"] or (want is not None and r["target"] not in want):
                    continue
                try:
                    ds, _ = self.open(r["target"], kind=r.get("kind") if r.get("kind") != "rows" else None,
                                      name=r.get("name"), ram=str(int(r.get("ram") or 0)) or None,
                                      note=str(r.get("note") or ""), image=r.get("image"),
                                      image_scale=float(r.get("image_scale") or 1.0),
                                      image_origin=tuple(r.get("image_origin") or (0, 0)),
                                      parked=True, project=str(r.get("project") or ""))
                    ds.pinned = bool(r.get("pinned"))
                    saved = r.get("saved") or {}
                    if saved.get("window") is not None:
                        saved = dict(saved, window=tuple(saved["window"]))
                    ds.cell._saved = saved
                    if r.get("touched"):
                        ds.touched = float(r["touched"])
                    opened.append(ds.id)
                except Exception as e:
                    failed.append({"target": r["target"], "error": str(getattr(e, "message", e))})
        finally:
            self._restoring = False
        self.save_state()
        return {"opened": opened, "failed": failed}

    def workspace_summary(self) -> dict:
        b = self.ws.budget
        st = b.stats()["ram"]
        sets = list(self.datasets.values())
        res = self.residents()
        return {"open": len(sets), "resident": len(res),
                "parked": len(sets) - len(res),
                "capacity": int(st["capacity"]), "free": int(b.available("ram")),
                "reserved": sum(d.cell.reserved("ram") for d in res),
                "used": sum(int(d.cell.budget.stats()["ram"]["used"]) for d in res),
                "default_slice": self.default_slice(), "min_slice": self.min_slice(),
                "auto_park": bool(self.settings.auto_park),
                "slice_policy": self.settings.slice_policy,
                "project": self.settings.project,
                "projects": sorted({d.project for d in sets if d.project}),
                "saved": {k: v for k, v in self.saved_state().items() if k != "datasets"}}
