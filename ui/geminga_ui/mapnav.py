"""The explorer's navigation rules, without its window.

`geminga.Explorer` decides when a pan or a zoom needs I/O: it loads a margin around what is on
screen, picks the finest rung of the pyramid that fits a point cap — with hysteresis, so a zoom
hovering at a boundary does not thrash — and serves every other frame from memory. Those rules
are the reason a whole chip and a close-up cost about the same, and the page must not grow a
second, subtly different copy of them.

So this is the explorer itself, minus the wgpu Stage it would otherwise build: the page owns the
camera and the GPU, and asks the navigator two questions — *what would showing this window take*
(`estimate`, metadata only) and *give me what I need to show it* (`frame`). A UI test pins the
inherited methods, so a change to the explorer's rules shows up here as a failing test rather
than as two navigators that disagree.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from geminga.explorer import Explorer, Telemetry
from geminga.journal import recording

__all__ = ["MapNavigator", "aggregate", "INHERITED"]

#: The explorer methods this class relies on unchanged.
INHERITED = ("rungs", "_set_rung", "_estimate", "_choose_rung", "_expand", "_inside", "_plan")


def aggregate(x, y, v=None):
    """One point per location — the stage's rule (`Stage.aggregate`): a GEF holds one row per gene
    per bin, and summing them is what makes a point's value mean total MID at that spot."""
    from geminga.stage import Stage
    return Stage.aggregate(x, y, v)


class MapNavigator(Explorer):
    """A headless `Explorer` for a page that draws its own frames.

    `cap` is the number of observations a frame may hold (the explorer's `_cap`); `policy` and
    `margin` are the explorer's. Nothing here touches a GPU.
    """

    def __init__(self, view, cap: int = 600_000, policy: str = "balanced",
                 margin: float = Explorer.MARGIN):
        if len(view._full_window()) != 4:
            raise TypeError(f"{type(view).__name__} is not a 2-D point-cloud view")
        if not (hasattr(view, "gef") or hasattr(view, "index")):
            raise TypeError(f"{type(view).__name__} has no pyramid to navigate")
        if policy not in self.POLICIES:
            raise ValueError(f"policy must be one of {list(self.POLICIES)}")
        self.view = view
        self.budget = getattr(view, "budget", None)
        self.margin = float(margin)
        self.policy = policy
        self.adaptive_margin = policy != "smooth"
        self.full = tuple(int(v) for v in view._full_window())
        self.loaded_window: Optional[tuple] = None
        self.loaded_rung = None
        self.loaded_points = 0
        self.telemetry = Telemetry()
        self._cap = max(int(cap), 1000)
        self.book = None
        self._sels: list = []
        self.active = None
        self.bookmarks: dict = {}
        self._genes = None

    # ---- geometry the page sends -------------------------------------------
    def clamp(self, vis) -> tuple:
        """The visible window, inside the data."""
        x0, x1, y0, y1 = (float(v) for v in vis)
        f = self.full
        return (max(x0, f[0]), min(x1, f[1]), max(y0, f[2]), min(y1, f[3]))

    @property
    def is_gef(self) -> bool:
        return hasattr(self.view, "gef")

    def cell_size(self, rung) -> Optional[float]:
        """A GEF rung is a bin size, and a bin is drawn as its square footprint."""
        return float(rung) if self.is_gef else None

    # ---- the two questions --------------------------------------------------
    def estimate(self, vis, rung=None) -> dict:
        """What showing `vis` would take: the planned window and rung, whether it is already in
        memory, and the view's own price for it. Reads metadata only. A `rung` holds the level
        the analyst chose instead of the explorer's."""
        vis = self.clamp(vis)
        if vis[1] <= vis[0] or vis[3] <= vis[2]:
            return {"empty": True}
        want, rung = self._plan_at(vis, rung)
        covered = self.loaded_window is not None and self._inside(vis, self.loaded_window)
        cached = bool(covered and rung == self.loaded_rung)
        self.view.select(*want)
        self._set_rung(rung)
        cost = self.view.cost()
        self._restore()
        return {"window": list(want), "rung": rung, "cached": cached, "cost": cost,
                "cap": self._cap}

    def plan(self, vis, rung=None) -> Optional[tuple]:
        """`(want, rung, served)` for a visible window: the region and rung a load would use,
        and whether the last load already serves it. None for an empty window."""
        vis = self.clamp(vis)
        if vis[1] <= vis[0] or vis[3] <= vis[2]:
            return None
        want, rung = self._plan_at(vis, rung)
        covered = self.loaded_window is not None and self._inside(vis, self.loaded_window)
        served = bool(covered and rung == self.loaded_rung)
        if served:
            self._restore()
        return want, rung, served

    def _plan_at(self, vis, rung=None) -> tuple:
        """The explorer's plan, or — with a level held — that level, with the policy's
        narrowest margin that still leaves slack for a small pan."""
        if rung is None:
            return self._plan(vis)
        if rung not in self.rungs:
            raise ValueError(f"no level {rung}; the levels are {self.rungs}")
        scale = self.margin / 0.5
        m = min([f for f in self.POLICIES[self.policy] if f > 0] or [0.125]) * scale
        return self._expand(vis, m), rung

    def frame(self, vis, force: bool = False) -> dict:
        """Load what `vis` needs, unless memory already covers it.

        Returns `{"reloaded": False}` when the last load still serves, else the window, rung and
        the arrays (`x`, `y`, `v`), aggregated to one value per location, plus timings."""
        p = self.plan(vis)
        if p is None:
            return {"reloaded": False, "empty": True}
        want, rung, served = p
        if served and not force:
            return {"reloaded": False, "window": list(self.loaded_window), "rung": rung}
        return self.load(want, rung)

    def load(self, want: tuple, rung) -> dict:
        """Read `want` at `rung`. A load that does not fit the cell's budget steps to the next
        coarser rung, and says so in `stepped`."""
        from geminga.view import CostError, _Hold
        rungs = self.rungs
        tried, stepped = [], None
        i = rungs.index(rung)
        while True:
            r = rungs[i]
            self.view.select(*want)
            self._set_rung(r)
            t0 = time.perf_counter()
            try:
                with recording(via="geminga-ui"):
                    data = self.view.load()
                x, y, v = _xyv(data)
                n_obs = int(np.asarray(x).size)
                # Summing per location sorts a key: its scratch is accounted like any read.
                with _Hold(self.budget, "ram", n_obs * AGG_BYTES_PER_OBS):
                    x, y, v = aggregate(x, y, v)
                    x, y, v = compact(x, y, v)
            except CostError as e:
                data = x = y = v = None
                self.view.release()
                tried.append(r)
                if i + 1 < len(rungs):
                    i += 1
                    stepped = str(e)
                    continue
                self._restore()
                raise
            break
        data = None
        dt = time.perf_counter() - t0
        if self.loaded_rung is not None and r != self.loaded_rung:
            self.telemetry.rung_changes += 1
        self.telemetry.reloads += 1
        self.telemetry.load_seconds += dt
        self.loaded_window, self.loaded_rung, self.loaded_points = want, r, int(x.size)
        out = {"reloaded": True, "window": list(want), "rung": r, "x": x, "y": y, "v": v,
               "seconds": dt, "observations": n_obs}
        if stepped:
            out["stepped"] = {"from": tried[0], "to": r, "reason": stepped}
        return out

    def _restore(self) -> None:
        """Put the view back on the loaded window and rung after a what-if, so the cell parks
        where the page actually is."""
        if self.loaded_window is not None:
            self.view.select(*self.loaded_window)
            self._set_rung(self.loaded_rung)

    def forget(self) -> None:
        """The next frame reloads (a gene filter changed what a load returns)."""
        self.loaded_window, self.loaded_rung, self.loaded_points = None, None, 0


#: Scratch a per-location sum needs per observation: int64 key, sort order, inverse, the casts.
AGG_BYTES_PER_OBS = 64


def compact(x, y, v):
    """The smallest exact types for the page: int32 coordinates when they fit, int32 values
    when they are whole numbers that fit, float32 otherwise."""
    x, y = np.asarray(x), np.asarray(y)

    def _coord(a):
        if a.size and np.issubdtype(a.dtype, np.integer):
            lo, hi = int(a.min()), int(a.max())
            if -(2 ** 31) <= lo and hi < 2 ** 31:
                return a.astype(np.int32, copy=False)
        return a.astype(np.float32, copy=False) if a.size else a.astype(np.int32)

    x, y = _coord(x), _coord(y)
    if v is None:
        v = np.ones(x.size, np.int32)
    v = np.asarray(v)
    if v.size and (np.issubdtype(v.dtype, np.integer) or
                   (np.all(np.isfinite(v)) and np.all(v == np.round(v)))):
        if 0 <= float(v.min()) and float(v.max()) < 2 ** 31:
            v = v.astype(np.int32, copy=False)
        else:
            v = v.astype(np.float32, copy=False)
    else:
        v = v.astype(np.float32, copy=False)
    return np.ascontiguousarray(x), np.ascontiguousarray(y), np.ascontiguousarray(v)


def _xyv(data):
    """Coordinates and value from what a point-cloud view's `load()` returns."""
    if isinstance(data, dict) and "x" in data:
        v = data.get("count")
        return (np.asarray(data["x"]), np.asarray(data["y"]),
                None if v is None else np.asarray(v))
    if hasattr(data, "schema"):
        names = data.schema.names
        xs = "x" if "x" in names else ("x_location" if "x_location" in names else None)
        ys = "y" if "y" in names else ("y_location" if "y_location" in names else None)
        if xs is None or ys is None:
            raise TypeError(f"no coordinate columns in {names}")
        vs = next((c for c in ("count", "MIDCount", "MIDCounts", "UMICount") if c in names), None)
        v = data.column(vs).to_numpy(zero_copy_only=False) if vs else None
        return (data.column(xs).to_numpy(zero_copy_only=False),
                data.column(ys).to_numpy(zero_copy_only=False), v)
    raise TypeError(f"cannot map a {type(data).__name__}")


def value_range(v, log: bool = True) -> tuple:
    """The colour scale's ends: 1st and 99.5th percentiles, on log1p by default (the stage's
    choice, so a frame looks the same in the page and in a rendered PNG)."""
    if v is None or np.asarray(v).size == 0:
        return (0.0, 1.0)
    vv = np.asarray(v, np.float64)
    if log:
        vv = np.log1p(np.clip(vv, 0, None))
    lo, hi = float(np.percentile(vv, 1)), float(np.percentile(vv, 99.5))
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    return (lo, hi)
