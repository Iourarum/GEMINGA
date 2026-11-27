"""Background jobs: anything that may take longer than a click should.

A job is a function `fn(job, *args)` run on a small thread pool. It reports with
`job.step(fraction, message)` and checks `job.cancelled` between steps — cancellation is
cooperative, because the library's readers hold leases that must be given back cleanly, not
torn out of a thread. Every change is published on the bus as a `job` event.
"""
from __future__ import annotations

import itertools
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from .bus import Bus

__all__ = ["Job", "JobManager", "Cancelled"]

_ids = itertools.count(1)


class Cancelled(Exception):
    """Raised by `job.check()` once the job has been asked to stop."""


class Job:
    STATES = ("queued", "running", "done", "failed", "cancelled")

    def __init__(self, manager: "JobManager", kind: str, title: str, meta: Optional[dict] = None):
        self.id = f"j{next(_ids)}"
        self.kind = kind
        self.title = title
        self.meta = dict(meta or {})
        self.state = "queued"
        self.progress: Optional[float] = None
        self.message = ""
        self.log: list = []
        self.result: Any = None
        self.error: Optional[str] = None
        self.created = time.time()
        self.started: Optional[float] = None
        self.finished: Optional[float] = None
        self._cancel = threading.Event()
        self._manager = manager
        self._last_pub = 0.0

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def cancel(self) -> None:
        self._cancel.set()
        self._publish(force=True)

    def check(self) -> None:
        if self._cancel.is_set():
            raise Cancelled(f"{self.title}: cancelled")

    def step(self, progress: Optional[float] = None, message: str = "") -> None:
        """Report progress (0..1, or None for 'working, length unknown') and a line of text."""
        if progress is not None:
            self.progress = max(0.0, min(1.0, float(progress)))
        if message:
            self.message = message
            self.log.append({"t": time.time(), "text": message})
            if len(self.log) > 200:
                self.log = self.log[-200:]
        self._publish()
        self.check()

    def _publish(self, force: bool = False) -> None:
        now = time.time()
        if force or now - self._last_pub > 0.1:
            self._last_pub = now
            self._manager.bus.publish("job", self.summary())

    def summary(self, with_result: bool = False) -> dict:
        d = {"id": self.id, "kind": self.kind, "title": self.title, "state": self.state,
             "progress": self.progress, "message": self.message, "error": self.error,
             "created": self.created, "started": self.started, "finished": self.finished,
             "meta": self.meta}
        if with_result:
            d["result"] = self.result
            d["log"] = list(self.log)
        return d


class JobManager:
    def __init__(self, bus: Bus, workers: int = 2, keep: int = 100):
        self.bus = bus
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="geminga-ui-job")
        self.jobs: dict[str, Job] = {}
        self.keep = keep
        self._lock = threading.Lock()

    #: pools of their own, by lane, and how many jobs each runs at once
    LANES = {"transfer": 2, "console": 4}

    def submit(self, kind: str, title: str, fn: Callable, *args, meta: Optional[dict] = None,
               long: bool = False, lane: Optional[str] = None, **kw) -> Job:
        """Run `fn(job, *args, **kw)` in the background. A `long` job (a transfer that may take
        hours) runs on a pool of its own, so it never holds up opening or reading anything; a
        `lane` names another such pool ("console": a model answering, an archive being asked)."""
        job = Job(self, kind, title, meta)
        with self._lock:
            self.jobs[job.id] = job
            self._trim()
        job._publish(force=True)
        if long and lane is None:
            lane = "transfer"
        pool = self._lane(lane) if lane else self.pool
        pool.submit(self._run, job, fn, args, kw)
        return job

    def _lane(self, name: str) -> ThreadPoolExecutor:
        with self._lock:
            lanes = self.__dict__.setdefault("_lanes", {})
            p = lanes.get(name)
            if p is None:
                p = ThreadPoolExecutor(max_workers=self.LANES.get(name, 2), thread_name_prefix=f"geminga-ui-{name}")
                lanes[name] = p
                if name == "transfer":
                    self.long_pool = p
            return p

    def _run(self, job: Job, fn: Callable, args, kw) -> None:
        if job.cancelled:
            job.state, job.finished = "cancelled", time.time()
            job._publish(force=True)
            return
        job.state, job.started = "running", time.time()
        job._publish(force=True)
        try:
            job.result = fn(job, *args, **kw)
            job.state = "done"
            job.progress = 1.0
        except Cancelled as e:
            job.state, job.error = "cancelled", str(e)
        except Exception as e:                           # the job fails; the server does not
            job.state = "failed"
            job.error = f"{type(e).__name__}: {e}"
            job.log.append({"t": time.time(), "text": traceback.format_exc(limit=6)})
            cost = getattr(e, "cost", None)
            if cost is not None:
                job.meta["cost"] = cost
        finally:
            job.finished = time.time()
            job._publish(force=True)

    def _trim(self) -> None:
        if len(self.jobs) <= self.keep:
            return
        done = sorted((j for j in self.jobs.values() if j.state in ("done", "failed", "cancelled")),
                      key=lambda j: j.finished or 0)
        for j in done[: len(self.jobs) - self.keep]:
            self.jobs.pop(j.id, None)

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(f"no job {job_id}")
        return job

    def list(self) -> list:
        return [j.summary() for j in sorted(self.jobs.values(), key=lambda j: -j.created)]

    def shutdown(self) -> None:
        for j in self.jobs.values():
            j.cancel()
        self.pool.shutdown(wait=False, cancel_futures=True)
        for p in list(self.__dict__.get("_lanes", {}).values()):
            p.shutdown(wait=False, cancel_futures=True)
