"""The HTTP API, one module per screen family. Every route is a plain function of a `Request`.

The API is the interface's contract, not an implementation detail of the page: a notebook, a
script or PRISM can drive the same server with `Authorization: Bearer <token>`. `GET /api/routes`
lists every endpoint with the first line of its docstring.
"""
from __future__ import annotations

from ..web import Router

MODULES = ("system", "files", "datasets", "maps", "views", "selections", "journal", "catalog",
           "inventory", "acquire", "gpu", "harvest", "jobs", "navigate", "volumes",
           "registration", "study", "peek", "thumbs", "console", "agents", "workspace")


def build_router() -> Router:
    import importlib
    r = Router()
    for name in MODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        mod.register(r)
    r.add("GET", "/api/routes", lambda req: {"routes": r.describe()})
    return r
