"""Events from the server to every open page, over Server-Sent Events.

Topics the interface listens to:

* `budget`  — the workspace and every dataset's slice, sampled twice a second when it changes;
* `journal` — records appended to the journal, by whatever process wrote them;
* `job`     — a background job's state and progress;
* `dataset` — a dataset opened, parked, resumed or closed;
* `notice`  — a one-line message for the status bar.

A slow or vanished page never blocks a publisher: each subscriber has a bounded queue and the
oldest event is dropped when it is full (the next `budget` sample supersedes it anyway).
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from typing import Any, Callable, Optional

from .web import to_jsonable

__all__ = ["Bus", "Sampler", "JournalWatcher"]


class Bus:
    def __init__(self, maxsize: int = 512):
        self._subs: list = []
        self._lock = threading.Lock()
        self.maxsize = maxsize
        self.published = 0

    def subscribe(self) -> "queue.Queue":
        q: queue.Queue = queue.Queue(maxsize=self.maxsize)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    @property
    def subscribers(self) -> int:
        with self._lock:
            return len(self._subs)

    def publish(self, topic: str, data: Any) -> None:
        msg = (topic, json.dumps(to_jsonable(data), separators=(",", ":"), allow_nan=False))
        with self._lock:
            subs = list(self._subs)
        self.published += 1
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                try:
                    q.get_nowait()                     # drop the oldest, keep the newest
                    q.put_nowait(msg)
                except (queue.Empty, queue.Full):
                    pass

    def notice(self, text: str, level: str = "info") -> None:
        self.publish("notice", {"text": text, "level": level, "t": time.time()})


class _Ticker(threading.Thread):
    """A daemon thread calling `tick()` every `period` seconds until stopped."""

    def __init__(self, period: float, name: str):
        super().__init__(name=name, daemon=True)
        self.period = period
        self._stop_ev = threading.Event()

    def stop(self) -> None:
        self._stop_ev.set()

    def run(self) -> None:
        while not self._stop_ev.wait(self.period):
            try:
                self.tick()
            except Exception:                           # a sampler never takes the server down
                pass

    def tick(self) -> None:                             # pragma: no cover - overridden
        raise NotImplementedError


class Sampler(_Ticker):
    """Publishes `snapshot()` on `topic` when it changes, and at least every `heartbeat` s."""

    def __init__(self, bus: Bus, topic: str, snapshot: Callable[[], Any], period: float = 0.5,
                 heartbeat: float = 5.0):
        super().__init__(period, f"geminga-ui-{topic}")
        self.bus, self.topic, self.snapshot = bus, topic, snapshot
        self.heartbeat = heartbeat
        self._last: Optional[str] = None
        self._last_t = 0.0

    def tick(self) -> None:
        if not self.bus.subscribers:
            return
        snap = self.snapshot()
        key = json.dumps(to_jsonable(snap), sort_keys=True)
        now = time.time()
        if key != self._last or now - self._last_t >= self.heartbeat:
            self._last, self._last_t = key, now
            self.bus.publish(self.topic, snap)


class JournalWatcher(_Ticker):
    """Tails the journal file and publishes new complete lines as parsed records.

    Any process can append to the journal — a notebook, a script, another UI — so the page sees
    every streamed piece, not only the ones this server read."""

    MAX_PER_TICK = 200

    def __init__(self, bus: Bus, path_fn: Callable[[], Optional[str]], period: float = 1.0):
        super().__init__(period, "geminga-ui-journal")
        self.bus = bus
        self.path_fn = path_fn
        self._path: Optional[str] = None
        self._pos = 0
        self._line = 0

    def _reset(self, path: Optional[str]) -> None:
        self._path = path
        self._pos, self._line = 0, 0
        if path and os.path.exists(path):
            with open(path, "rb") as fh:
                for _ in fh:
                    self._line += 1
                self._pos = fh.tell()

    def tick(self) -> None:
        path = self.path_fn()
        if path != self._path:
            self._reset(path)
            return
        if not path or not os.path.exists(path):
            return
        size = os.path.getsize(path)
        if size < self._pos:                            # rewritten: start over from its end
            self._reset(path)
            return
        if size == self._pos:
            return
        from geminga.journal import _parse
        out = []
        with open(path, "rb") as fh:
            fh.seek(self._pos)
            data = fh.read(size - self._pos)
        cut = data.rfind(b"\n")
        if cut < 0:
            return                                       # a line still being written
        for raw in data[:cut].split(b"\n"):
            e = _parse(raw, self._line)
            self._line += 1
            if e is not None and len(out) < self.MAX_PER_TICK:
                d = to_jsonable(e)
                d["line"] = e.line
                out.append(d)
        self._pos += cut + 1
        if out:
            self.bus.publish("journal", {"entries": out, "lines": self._line})
