"""Devices, a reserved slice of a shared GPU, and the codecs that move data onto it."""
from __future__ import annotations

import dataclasses
import json
import threading
import urllib.request

from ..web import HTTPError
from ._util import body, size_arg

_ADAPTER: dict = {}
_ADAPTER_LOCK = threading.Lock()


def register(r):
    r.get("/api/gpu")(overview)
    r.get("/api/gpu/server")(server_status)
    r.post("/api/gpu/reserve")(reserve)
    r.post("/api/gpu/release")(release)
    r.post("/api/gpu/codec-check")(codec_check)
    r.get("/api/gpu/sample-frame")(sample_frame)


def _adapter() -> dict:
    """The server's wgpu adapter, asked once."""
    with _ADAPTER_LOCK:
        if not _ADAPTER:
            try:
                from geminga.stage import adapter_info
                info = adapter_info()
                _ADAPTER.update({k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                                 for k, v in info.items()})
                _ADAPTER["ok"] = True
            except Exception as e:
                _ADAPTER.update({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return dict(_ADAPTER)


def _reservation(s) -> dict:
    r = s.reservation
    if r is None:
        return {"held": False}
    st = r.budget.stats()["vram"]
    return {"held": not r.lost, "lost": r.lost, "reason": r.reason, "url": r.url, "user": r.user,
            "device": r.device, "bytes": r.bytes, "ttl_s": r.ttl_s, "label": r.label,
            "used": int(st["used"]), "peak": int(st["peak"])}


def overview(req):
    """Devices here, the server's GPU adapter, the codecs, and any reservation held."""
    import geminga as g
    s = req.session
    devs = [{**dataclasses.asdict(d), "id": d.id, "tier": d.tier} for d in g.devices()]
    return {"devices": devs, "adapter": _adapter(), "codecs": list(g.available_codecs()),
            "reservation": _reservation(s), "reserve_url": s.settings.reserve_url}


def server_status(req):
    """A reservation server's device table and queue (GET <url>/status)."""
    url = (req.arg("url") or req.session.settings.reserve_url or "").rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise HTTPError(400, "give the reservation server's http(s) address")
    try:
        with urllib.request.urlopen(url + "/status", timeout=10) as r:
            st = json.loads(r.read())
    except Exception as e:
        raise HTTPError(502, f"{url} did not answer: {type(e).__name__}: {e}")
    return {"url": url, "status": st}


def reserve(req):
    """Ask a reservation server for a VRAM slice; waits in its queue, in the background. The
    grant becomes the workspace's VRAM ceiling while it is held."""
    import geminga as g
    s = req.session
    b = body(req)
    url = str(b.get("url") or s.settings.reserve_url or "").rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise HTTPError(400, "give the reservation server's http(s) address")
    if s.reservation is not None and not s.reservation.lost:
        raise HTTPError(409, "a slice is already held; release it first")
    vram = size_arg(b.get("vram") or "4GB", "vram")
    min_vram = size_arg(b["min_vram"], "min_vram") if b.get("min_vram") else None
    wait = float(b.get("wait") or 120)

    def run(job):
        job.step(None, f"asking {url} for {vram}")
        r = g.reserve(url, vram=vram, user=s.settings.user, device=b.get("device") or None,
                      min_vram=min_vram, wait=wait, label=str(b.get("label") or "geminga-ui"))
        s.reservation = r
        s._vram_before = s.settings.vram
        s.set_ceiling(vram=str(r.bytes))
        if s.settings.reserve_url != url:
            s.settings.reserve_url = url
            s.settings.save()
        return _reservation(s)

    job = s.jobs.submit("reserve", f"Reserve {vram}", run, meta={"url": url})
    return {"job": job.summary()}


def release(req):
    """Give the slice back to the server; the VRAM ceiling returns to what it was."""
    s = req.session
    r = s.reservation
    if r is None:
        return {"held": False}
    r.release()
    s.reservation = None
    s.set_ceiling(vram=getattr(s, "_vram_before", None) or "0")
    return {"held": False, "released": True}


def codec_check(req):
    """Run a codec through the conformance cases — on the server's GPU when it has one."""
    import geminga as g
    s = req.session
    b = body(req)
    name = str(b.get("codec") or "bitpack")
    on_gpu = bool(b.get("gpu", True))

    def run(job):
        dev = None
        if on_gpu:
            job.step(None, "requesting a wgpu device")
            try:
                import wgpu
                dev = wgpu.utils.get_default_device()
            except Exception as e:
                job.step(None, f"no GPU device ({e}); checking on the host only")
                dev = None
        job.step(None, f"checking {name}")
        rep = g.check_codec(name, device=dev, strict=False)
        rep["device_name"] = _adapter().get("device") if dev is not None else None
        return rep

    job = s.jobs.submit("codec", f"Check codec {name}", run)
    return {"job": job.summary()}


def sample_frame(req):
    """The same integers twice — bit-packed and raw — so the page can run the library's decode
    kernel on its own GPU and check it gives back exactly the raw copy."""
    import numpy as np

    from ..frames import frame
    n = max(1024, min(req.int("n", 1_000_000), 8_000_000))
    rng = np.random.default_rng(req.int("seed", 7))
    # coordinates (sorted runs, delta-friendly) then counts (small, base+offset friendly)
    half = n // 2
    coords = np.sort(rng.integers(-2_000, 40_000, half)).astype(np.int32)
    counts = rng.poisson(3.0, n - half).astype(np.int32) + rng.integers(0, 2, n - half).astype(np.int32) * 1000
    a = np.concatenate([coords, counts])
    return frame([("packed", a, "bitpack"), ("plain", a, "raw")], {"n": int(n), "seed": req.int("seed", 7)})
