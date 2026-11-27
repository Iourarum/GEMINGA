"""Small helpers the API modules share."""
from __future__ import annotations

from ..frames import frame
from ..web import HTTPError

_LOOP = ("localhost", "127.0.0.1", "::1")


def dataset(req):
    """The dataset named by the `{id}` in the path."""
    try:
        return req.session.get(req.params["id"])
    except KeyError:
        raise HTTPError(404, f"no dataset {req.params.get('id')}: it was closed, or the server "
                             f"restarted")


def codec_for(req) -> str:
    """raw on this machine, bitpack across a network — unless the request or the settings say."""
    want = (req.arg("codec") or req.session.settings.transport or "auto").lower()
    if want in ("raw", "bitpack"):
        return want
    host = (req.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
    return "raw" if host in _LOOP or host.startswith("127.") else "bitpack"


def frame_response(req, meta: dict, arrays) -> object:
    return frame(arrays or [], meta, codec=codec_for(req))


def body(req) -> dict:
    b = req.json()
    if not isinstance(b, dict):
        raise HTTPError(400, "the request body must be a JSON object")
    return b


def size_arg(v, name: str) -> str:
    """A size the user typed ("2GB", "512 MB", "1.5g"), checked by the core's parser."""
    import geminga as g
    s = str(v).strip().replace(" ", "")
    try:
        g.parse_size(s)
    except Exception:
        raise HTTPError(400, f"{name} must be a size like 2GB or 512MB, not {v!r}")
    return s
