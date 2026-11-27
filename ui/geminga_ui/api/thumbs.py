"""Pictures of datasets: what each looks like, small, for galleries and cards."""
from __future__ import annotations

from ..web import HTTPError, Response


def register(r):
    r.get("/api/thumb")(thumb)


def thumb(req):
    """A PNG of a dataset under your folders — its tissue, embedding, image, reads, values or
    karyogram — drawn once per version of the file and cached. When there is nothing to draw, or
    no room in the workspace to draw it now, a blank 1 × 1 picture says so (the page shows an
    icon instead, and nothing is logged as failed); `strict=1` answers 404 or 409 instead."""
    from ..thumbs import BLANK, thumbnail
    theme = (req.arg("theme") or "light").lower()
    try:
        data, key = thumbnail(req.session, req.arg("path") or "", theme)
    except HTTPError as e:
        if req.bool("strict") or e.status not in (404, 409):
            raise
        busy = e.status == 409
        return Response(BLANK, "image/png", 200, {
            "Cache-Control": "no-store" if busy else "private, max-age=3600",
            "X-Geminga-Thumb": "busy" if busy else "none"})
    etag = f'"{key}"'
    headers = {"Cache-Control": "private, max-age=604800", "ETag": etag}
    if (req.headers.get("If-None-Match") or "") == etag:
        return Response(b"", "image/png", 304, headers)
    return Response(data, "image/png", 200, headers)
