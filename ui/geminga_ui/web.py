"""The small amount of HTTP the UI needs, on the standard library.

A route is a function `fn(req) -> result`. The result is a dict/list (sent as JSON), a
`Response` (bytes with a content type), or `None` (204). Errors are exceptions: `HTTPError`
for the expected ones, and a fixed mapping for the library's own — a `CostError` is a 409
carrying the cost dict, because "that would not fit the budget" is an answer the interface
shows, not a crash.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
import urllib.parse
from typing import Any, Callable, Optional

import numpy as np

__all__ = ["Request", "Response", "HTTPError", "Router", "to_jsonable", "dumps"]


class HTTPError(Exception):
    """An error with a status and a message the interface can show as it is."""

    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.extra = extra


class Response:
    def __init__(self, body: bytes = b"", content_type: str = "application/octet-stream",
                 status: int = 200, headers: Optional[dict] = None):
        self.body = body
        self.content_type = content_type
        self.status = status
        self.headers = dict(headers or {})


class Request:
    """What a route sees: method, path, query, headers, body, path parameters, session."""

    def __init__(self, method: str, path: str, query: dict, headers, body: bytes,
                 params: dict, session: Any):
        self.method = method
        self.path = path
        self.query = query                  # name -> list of values
        self.headers = headers
        self.body = body
        self.params = params
        self.session = session
        self._json = None

    # ---- query helpers ----
    def arg(self, name: str, default=None):
        v = self.query.get(name)
        return v[-1] if v else default

    def int(self, name: str, default: Optional[int] = None) -> Optional[int]:
        v = self.arg(name)
        if v in (None, ""):
            return default
        try:
            return int(float(v))
        except ValueError:
            raise HTTPError(400, f"{name} must be a number, not {v!r}")

    def float(self, name: str, default: Optional[float] = None) -> Optional[float]:
        v = self.arg(name)
        if v in (None, ""):
            return default
        try:
            return float(v)
        except ValueError:
            raise HTTPError(400, f"{name} must be a number, not {v!r}")

    def bool(self, name: str, default: bool = False) -> bool:
        v = self.arg(name)
        if v in (None, ""):
            return default
        return str(v).lower() in ("1", "true", "yes", "on")

    def list(self, name: str) -> list:
        """A comma-separated or repeated parameter as a list of non-empty strings."""
        out = []
        for v in self.query.get(name, []):
            out += [s for s in (p.strip() for p in str(v).split(",")) if s]
        return out

    def window(self, name: str = "window", n: Optional[int] = None) -> Optional[tuple]:
        v = self.arg(name)
        if v in (None, ""):
            return None
        try:
            w = tuple(float(p) for p in str(v).split(","))
        except ValueError:
            raise HTTPError(400, f"{name} must be comma-separated numbers")
        if n is not None and len(w) != n:
            raise HTTPError(400, f"{name} needs {n} numbers, got {len(w)}")
        return w

    # ---- body ----
    def json(self) -> dict:
        if self._json is None:
            if not self.body:
                self._json = {}
            else:
                try:
                    self._json = json.loads(self.body.decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as e:
                    raise HTTPError(400, f"the request body is not JSON: {e}")
        return self._json

    def need(self, *names):
        """Required JSON fields, in order; a missing one is a 400 naming it."""
        body = self.json()
        missing = [n for n in names if body.get(n) in (None, "")]
        if missing:
            raise HTTPError(400, f"missing {', '.join(missing)}")
        return [body[n] for n in names]


class Router:
    """`@router.get("/api/datasets/{id}/cost")` — `{name}` captures one path segment."""

    def __init__(self):
        self.routes: list = []

    def add(self, method: str, pattern: str, fn: Callable, **opts):
        rx = "^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", pattern) + "$"
        self.routes.append((method.upper(), re.compile(rx), fn, pattern, opts))
        return fn

    def route(self, method: str, pattern: str, **opts):
        def deco(fn):
            return self.add(method, pattern, fn, **opts)
        return deco

    def get(self, pattern: str, **opts):
        return self.route("GET", pattern, **opts)

    def post(self, pattern: str, **opts):
        return self.route("POST", pattern, **opts)

    def put(self, pattern: str, **opts):
        return self.route("PUT", pattern, **opts)

    def patch(self, pattern: str, **opts):
        return self.route("PATCH", pattern, **opts)

    def delete(self, pattern: str, **opts):
        return self.route("DELETE", pattern, **opts)

    def match(self, method: str, path: str):
        """(fn, params, opts), or raises HTTPError 404/405."""
        allowed = []
        for m, rx, fn, _pattern, opts in self.routes:
            hit = rx.match(path)
            if hit:
                if m == method:
                    params = {k: urllib.parse.unquote(v) for k, v in hit.groupdict().items()}
                    return fn, params, opts
                allowed.append(m)
        if allowed:
            raise HTTPError(405, f"{method} is not allowed here; use {', '.join(sorted(set(allowed)))}")
        raise HTTPError(404, f"no such endpoint: {path}")

    def describe(self) -> list:
        """Every route, for the API page and for tests."""
        out = []
        for m, _rx, fn, pattern, _opts in self.routes:
            doc = (fn.__doc__ or "").strip().split("\n")[0]
            out.append({"method": m, "path": pattern, "doc": doc})
        return out


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def to_jsonable(obj: Any, depth: int = 0) -> Any:
    """Plain JSON from what the library returns: numpy scalars and arrays, tuples, sets,
    dataclasses, NaN and infinity (as null), bytes (as text)."""
    if depth > 40:
        return str(obj)
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item(), depth + 1)
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "fc":
            a = obj.astype(np.float64)
            return [to_jsonable(float(v), depth + 1) for v in a.ravel()] if a.ndim == 1 else \
                [to_jsonable(row, depth + 1) for row in a]
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v, depth + 1) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj), depth + 1)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            return to_jsonable(obj.to_dict(), depth + 1)
        except Exception:
            pass
    if hasattr(obj, "__fspath__"):
        return str(obj)
    return str(obj)


def dumps(obj: Any) -> bytes:
    return json.dumps(to_jsonable(obj), separators=(",", ":"), allow_nan=False).encode("utf-8")
