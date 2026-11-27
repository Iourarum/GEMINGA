"""Who the server is, the RAM ceiling, the settings, the shaders the page draws with."""
from __future__ import annotations

import os
import platform
import socket
import time

from .. import __version__
from ..web import HTTPError
from ._util import body, size_arg

_LIVE = ("point_cap", "policy", "transport", "renderer", "theme", "colormap", "reserve_url", "user")


def register(r):
    r.get("/api/hello")(hello)
    r.get("/api/budget")(budget)
    r.put("/api/budget/ceiling")(ceiling)
    r.get("/api/settings")(get_settings)
    r.put("/api/settings")(put_settings)
    r.get("/api/gpu/wgsl")(wgsl)


def hello(req):
    """The server, the library, this machine, and what the page should start with."""
    import geminga as g
    s = req.session
    try:
        stage = bool(g.stage_available())
    except Exception:
        stage = False
    return {
        "ui": __version__, "geminga": g.__version__, "python": platform.python_version(),
        "host": socket.gethostname(), "platform": platform.platform(terse=True),
        "user": s.settings.user, "started": s.started, "now": time.time(),
        "pid": os.getpid(), "roots": s.roots.roots, "journal": s.journal_path(),
        "journal_enabled": s.settings.journal_enabled,
        "library": s.library.path, "selections": s.book.path, "catalog": s.catalog.path,
        "settings": s.settings.to_dict(), "settings_path": s.settings.path(),
        "server_wgpu": stage, "default_slice": s.default_slice(),
        "families": ["map", "rows", "image", "volume", "sequence"],
    }


def budget(req):
    """The ceiling, what each dataset's slice holds, and this process's resident size."""
    return req.session.budget_snapshot()


def ceiling(req):
    """Change the RAM / VRAM / spill ceiling. Open datasets are parked and resumed under it."""
    b = body(req)
    ram = size_arg(b["ram"], "ram") if b.get("ram") else None
    vram = size_arg(b["vram"], "vram") if b.get("vram") not in (None, "") else None
    spill = size_arg(b["spill"], "spill") if b.get("spill") not in (None, "") else None
    out = req.session.set_ceiling(ram, vram, spill, b.get("timeout_s"))
    if b.get("save", True):
        req.session.settings.save()
    return out


def get_settings(req):
    """Everything the interface remembers, and where."""
    s = req.session.settings
    return {"settings": s.to_dict(), "path": s.path()}


def put_settings(req):
    """Change settings; the ceiling goes through /api/budget/ceiling, roots through /api/files/roots."""
    s = req.session
    b = body(req)
    bad = [k for k in b if k in ("ram", "vram", "spill", "roots")]
    if bad:
        raise HTTPError(400, f"{', '.join(bad)}: use the ceiling or the folders endpoint")
    model = [k for k in b if k.startswith("console_")]
    if model:
        raise HTTPError(400, f"{', '.join(model)}: the Console's model is set with PUT /api/console/model")
    if "point_cap" in b:
        try:
            b["point_cap"] = max(10_000, min(int(b["point_cap"]), 8_000_000))
        except (TypeError, ValueError):
            raise HTTPError(400, "point_cap must be a whole number")
    if "policy" in b and b["policy"] not in ("smooth", "balanced", "sharp"):
        raise HTTPError(400, "policy is smooth, balanced or sharp")
    for k, allowed in (("transport", ("auto", "raw", "bitpack")),
                       ("renderer", ("auto", "webgpu", "webgl2")),
                       ("theme", ("auto", "light", "dark")),
                       ("colormap", ("ink", "magma", "viridis", "gray"))):
        if k in b and b[k] not in allowed:
            raise HTTPError(400, f"{k} is one of {', '.join(allowed)}")
    changed = s.settings.update(b)
    if any(k in changed for k in ("journal", "journal_enabled")):
        s._apply_journal()
    if any(k in changed for k in ("point_cap", "policy")):
        for d in s.datasets.values():                  # the next frame plans with the new rules
            with d.lock:
                d.drop_frame()
                d.nav = None
    if "library" in changed:
        import geminga as g
        s.library = g.Library(s.settings.library)
    if "selections" in changed:
        import geminga as g
        s.book = g.SelectionBook(s.settings.selections)
    if "catalog" in changed:
        import geminga as g
        s.catalog = g.Catalog(s.settings.catalog)
        s.ws.catalog = s.catalog
    path = s.settings.save()
    return {"changed": changed, "settings": s.settings.to_dict(), "path": path}


def wgsl(req):
    """The library's own shaders: the point/cell pipeline the wgpu Stage draws with, and the
    bitpack decoder `BitpackCodec.decode_device` runs. The page compiles these same strings."""
    from geminga.codec import BLOCK, WGSL_BITPACK_DECODE
    from geminga.stage import POINTS_WGSL
    return {"points": POINTS_WGSL, "bitpack_decode": WGSL_BITPACK_DECODE, "block": BLOCK}
