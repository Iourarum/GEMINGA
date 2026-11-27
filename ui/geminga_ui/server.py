"""The HTTP server: the API, the page, and the event stream, on the standard library.

Who may talk to it
------------------
The server is a door into your files and your memory budget, so it opens only for the page it
started. At start it makes a token and prints a link carrying it. Opening that link sets an
HttpOnly, SameSite=Strict cookie and drops the token from the address bar; every later request
carries the cookie (or `Authorization: Bearer <token>`, for scripts). On top of that:

* bound to a loopback address (the default), it answers only requests whose `Host` is a
  loopback name — a web page elsewhere cannot rebind a name of its own to 127.0.0.1;
* anything that changes state must carry `X-Geminga-UI: 1`, a header a cross-site form or
  `fetch` cannot add without a preflight this server never grants, and an `Origin`, when
  present, must be this server;
* files are listed and opened only under the configured roots (`fsaccess.Roots`).

To serve a lab machine to a building network, bind `--host 0.0.0.0` and give people the link;
the token is then the lock, so treat the link like a password and prefer an SSH tunnel.
"""
from __future__ import annotations

import gzip
import hashlib
import http.cookies
import json
import mimetypes
import os
import queue
import secrets
import socket
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .web import HTTPError, Request, Response, Router, dumps

__all__ = ["make_server", "UIServer", "STATIC"]

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
COOKIE = "geminga_ui"
MAX_BODY = 32 << 20
_LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1", "[::1]"}
_TEXT = (".html", ".js", ".mjs", ".css", ".json", ".svg", ".txt", ".wgsl", ".map")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("image/svg+xml", ".svg")


def _is_loopback(host: str) -> bool:
    if host in ("", "localhost"):
        return True
    try:
        return socket.inet_pton(socket.AF_INET6 if ":" in host else socket.AF_INET, host) and (
            host.startswith("127.") or host == "::1")
    except OSError:
        return False


class _Static:
    """The page's files, read once, with an ETag and a gzipped copy for text."""

    def __init__(self, root: str):
        self.root = os.path.realpath(root)
        self._cache: dict = {}
        self._lock = threading.Lock()

    def get(self, rel: str):
        rel = rel.lstrip("/") or "index.html"
        path = os.path.realpath(os.path.join(self.root, rel))
        if os.path.commonpath([path, self.root]) != self.root or not os.path.isfile(path):
            return None
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._cache.get(path)
            if hit is not None and hit[0] == key:
                return hit[1]
        with open(path, "rb") as fh:
            body = fh.read()
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/json", "image/svg+xml"):
            ctype += "; charset=utf-8"
        etag = '"' + hashlib.blake2b(body, digest_size=10).hexdigest() + '"'
        gz = gzip.compress(body, 6) if path.endswith(_TEXT) and len(body) > 1024 else None
        entry = (body, ctype, etag, gz)
        with self._lock:
            self._cache[path] = (key, entry)
        return entry


class UIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, addr, session, router: Router, token: str, allow_hosts=(), quiet=True):
        self.session = session
        self.router = router
        self.token = token
        self.static = _Static(STATIC)
        self.allow_hosts = {h.lower() for h in allow_hosts}
        self.quiet = quiet
        self.started = time.time()
        self._stopping = threading.Event()
        super().__init__(addr, _Handler)
        self.loopback = _is_loopback(self.server_address[0]) if self.server_address[0] else False

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        shown = "127.0.0.1" if host in ("0.0.0.0", "") else ("[" + host + "]" if ":" in host else host)
        return f"http://{shown}:{port}/"

    @property
    def login_url(self) -> str:
        return f"{self.url}?token={self.token}"

    def stopping(self) -> bool:
        return self._stopping.is_set()

    def shutdown(self) -> None:
        self._stopping.set()
        super().shutdown()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # headers and body go out as separate writes; without TCP_NODELAY, Nagle's algorithm and a
    # delayed ACK hold small responses back by ~40 ms on loopback
    disable_nagle_algorithm = True
    server_version = "geminga-ui"
    sys_version = ""

    # ---- plumbing --------------------------------------------------------------------------
    def log_message(self, fmt, *args):
        if not self.server.quiet:
            sys.stderr.write("geminga-ui: " + (fmt % args) + "\n")

    def _send(self, status: int, body: bytes, ctype: str, headers: Optional[dict] = None,
              head_only: bool = False):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if not head_only and body:
            self.wfile.write(body)

    def _json(self, status: int, obj, headers: Optional[dict] = None):
        body = dumps(obj)
        h = {"Cache-Control": "no-store"}
        h.update(headers or {})
        if len(body) > 4096 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            body = gzip.compress(body, 5)
            h["Content-Encoding"] = "gzip"
            h["Vary"] = "Accept-Encoding"
        self._send(status, body, "application/json; charset=utf-8", h)

    def _error(self, status: int, message: str, **extra):
        self._json(status, {"error": message, "status": status, **extra})

    # ---- who is asking ---------------------------------------------------------------------
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        name = name.strip("[]")
        if name in self.server.allow_hosts:
            return True
        if self.server.loopback:
            return name in ("localhost", "127.0.0.1", "::1") or name.startswith("127.")
        return True                                    # bound wide: the token is the lock

    def _token_from_cookie(self) -> Optional[str]:
        raw = self.headers.get("Cookie")
        if not raw:
            return None
        try:
            c = http.cookies.SimpleCookie()
            c.load(raw)
        except http.cookies.CookieError:
            return None
        m = c.get(COOKIE)
        return m.value if m else None

    def _authed(self) -> bool:
        tok = self.server.token
        auth = self.headers.get("Authorization") or ""
        if auth.startswith("Bearer ") and secrets.compare_digest(auth[7:].strip(), tok):
            return True
        ck = self._token_from_cookie()
        return bool(ck) and secrets.compare_digest(ck, tok)

    def _csrf_ok(self) -> bool:
        if self.command in ("GET", "HEAD", "OPTIONS"):
            return True
        if (self.headers.get("X-Geminga-UI") or "") != "1":
            # scripts holding the token by header are not a browser: let them through
            auth = self.headers.get("Authorization") or ""
            return auth.startswith("Bearer ")
        origin = self.headers.get("Origin")
        if origin:
            o = urllib.parse.urlsplit(origin)
            if (o.netloc or "").lower() != (self.headers.get("Host") or "").lower():
                return False
        return True

    # ---- verbs -----------------------------------------------------------------------------
    def do_GET(self):
        self._dispatch()

    def do_HEAD(self):
        self._dispatch(head_only=True)

    def do_POST(self):
        self._dispatch()

    def do_PUT(self):
        self._dispatch()

    def do_PATCH(self):
        self._dispatch()

    def do_DELETE(self):
        self._dispatch()

    def do_OPTIONS(self):
        # no CORS: a preflight is answered with nothing that allows anything
        self._send(204, b"", "text/plain", {"Allow": "GET, HEAD, POST, PUT, PATCH, DELETE"})

    # ---- routing ---------------------------------------------------------------------------
    def _dispatch(self, head_only: bool = False):
        try:
            if not self._host_ok():
                return self._error(421, "this server answers only to its own address")
            parts = urllib.parse.urlsplit(self.path)
            path = parts.path or "/"
            query = urllib.parse.parse_qs(parts.query, keep_blank_values=True)
            # the link printed at start: trade the token for a cookie, and clean the address
            if "token" in query and self.command in ("GET", "HEAD") and not path.startswith("/api/"):
                tok = query["token"][-1]
                if secrets.compare_digest(tok, self.server.token):
                    q = {k: v for k, v in query.items() if k != "token"}
                    loc = path + ("?" + urllib.parse.urlencode(q, doseq=True) if q else "")
                    cookie = (f"{COOKIE}={tok}; HttpOnly; SameSite=Strict; Path=/; "
                              f"Max-Age={60 * 60 * 24 * 30}")
                    return self._send(303, b"", "text/plain",
                                      {"Location": loc or "/", "Set-Cookie": cookie,
                                       "Cache-Control": "no-store"})
                return self._login_page(403, "That link's token is not this server's. Use the link "
                                             "the server printed when it started.")
            if not self._authed():
                if path.startswith("/api/"):
                    return self._error(401, "not signed in: open the link the server printed")
                if path in ("/", "/index.html"):
                    return self._login_page(401, "Open the link the server printed when it "
                                                 "started — it signs this browser in.")
                if path.startswith("/fonts/") or path in ("/favicon.svg",):
                    return self._static(path, head_only)
                return self._error(401, "not signed in")
            if not self._csrf_ok():
                return self._error(403, "refused: a request that changes state must come from "
                                        "this interface")
            if path == "/api/events":
                return self._events(query)
            if path.startswith("/api/"):
                return self._api(path, query, head_only)
            return self._static(path, head_only)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:                                  # pragma: no cover - last resort
            traceback.print_exc()
            try:
                self._error(500, f"{type(e).__name__}: {e}")
            except Exception:
                pass

    def _login_page(self, status: int, text: str):
        html = ("<!doctype html><meta charset=utf-8><title>GEMINGA</title>"
                "<meta name=viewport content='width=device-width,initial-scale=1'>"
                "<style>body{font:16px/1.5 system-ui,sans-serif;background:#EEF1F4;color:#1A1A1A;"
                "display:grid;place-items:center;min-height:100vh;margin:0;padding:16px}"
                "main{background:#FFFCF3;border:1px solid #D9DFE7;border-radius:8px;padding:24px 28px;"
                "max-width:30rem}h1{font-size:20px;margin:0 0 8px}code{font-size:14px}"
                "@media (prefers-color-scheme:dark){body{background:#0A1220;color:#E8ECF2}"
                "main{background:#101B2C;border-color:#22314A}}</style>"
                f"<main><h1>GEMINGA</h1><p>{text}</p><p>Lost it? Restart "
                "<code>geminga-ui</code>: it prints a fresh link.</p></main>")
        self._send(status, html.encode(), "text/html; charset=utf-8", {"Cache-Control": "no-store"})

    def _static(self, path: str, head_only: bool):
        entry = self.server.static.get(path)
        if entry is None:
            # the page routes with the fragment, so anything else is simply not there
            return self._error(404, f"no such file: {path}")
        body, ctype, etag, gz = entry
        if self.headers.get("If-None-Match") == etag:
            return self._send(304, b"", ctype, {"ETag": etag, "Cache-Control": "no-cache"})
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if path in ("/", "/index.html"):
            headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; "
                "script-src 'self'; connect-src 'self'; font-src 'self'; object-src 'none'; "
                "base-uri 'none'; frame-ancestors 'none'")
        if gz is not None and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            headers["Content-Encoding"] = "gzip"
            headers["Vary"] = "Accept-Encoding"
            body = gz
        self._send(200, body, ctype, headers, head_only)

    def _api(self, path: str, query: dict, head_only: bool):
        from geminga.view import CostError
        try:
            fn, params, opts = self.server.router.match(
                "GET" if self.command == "HEAD" else self.command, path)
        except HTTPError as e:
            return self._error(e.status, e.message)
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return self._error(413, f"the request body is over {MAX_BODY >> 20} MB")
        body = self.rfile.read(n) if n else b""
        req = Request(self.command, path, query, self.headers, body, params, self.server.session)
        try:
            out = fn(req)
        except HTTPError as e:
            return self._error(e.status, e.message, **e.extra)
        except CostError as e:
            return self._error(409, str(e), kind="cost", cost=getattr(e, "cost", None))
        except MemoryError as e:
            return self._error(409, str(e) or "out of budget", kind="memory")
        except (KeyError, FileNotFoundError) as e:
            msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
            return self._error(404, str(msg))
        except PermissionError as e:
            return self._error(403, str(e))
        except TimeoutError as e:
            return self._error(504, str(e) or "timed out")
        except (ValueError, TypeError) as e:
            return self._error(400, str(e))
        except Exception as e:
            traceback.print_exc()
            return self._error(500, f"{type(e).__name__}: {e}")
        if out is None:
            return self._send(204, b"", "text/plain", {"Cache-Control": "no-store"})
        if isinstance(out, Response):
            h = {"Cache-Control": "no-store"}
            h.update(out.headers)
            body = out.body
            if (len(body) > 4096 and out.content_type.startswith(("text/", "application/json"))
                    and "gzip" in (self.headers.get("Accept-Encoding") or "")):
                body = gzip.compress(body, 5)
                h["Content-Encoding"] = "gzip"
            return self._send(out.status, body, out.content_type, h, head_only)
        return self._json(200, out)

    # ---- the event stream ------------------------------------------------------------------
    def _events(self, query):
        bus = self.server.session.bus
        q = bus.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.close_connection = True
            hello = json.dumps({"t": time.time(), "server": "geminga-ui"})
            self.wfile.write(f"retry: 2000\nevent: hello\ndata: {hello}\n\n".encode())
            # the page draws its strip straight away rather than waiting for a change
            snap = self.server.session.budget_snapshot()
            self.wfile.write(f"event: budget\ndata: {dumps(snap).decode()}\n\n".encode())
            self.wfile.flush()
            while not self.server.stopping():
                try:
                    topic, data = q.get(timeout=15)
                    chunk = f"event: {topic}\ndata: {data}\n\n"
                except queue.Empty:
                    chunk = ": keep-alive\n\n"
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            bus.unsubscribe(q)


def make_server(session, host: str = "127.0.0.1", port: int = 8765, token: Optional[str] = None,
                allow_hosts=(), quiet: bool = True) -> UIServer:
    """A server bound and ready; call `serve_forever()` (or use the CLI)."""
    from .api import build_router
    router = build_router()
    tok = token or secrets.token_urlsafe(24)
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    UIServer.address_family = family
    srv = UIServer((host, int(port)), session, router, tok, allow_hosts=allow_hosts, quiet=quiet)
    return srv
