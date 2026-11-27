"""A small HTTP server that honours Range requests (and suffix ranges), for reading files where
they sit without the network: what a remote look inside, and a transfer, are tested against.
`slow=` throttles it, so a transfer can be stopped half way."""
from __future__ import annotations

import functools
import os
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

SERVED = {"bytes": 0, "requests": 0}


class Handler(SimpleHTTPRequestHandler):
    slow = 0.0

    def log_message(self, *a):
        pass

    def _size(self):
        path = self.translate_path(self.path)
        return path, (os.path.getsize(path) if os.path.isfile(path) else None)

    def do_HEAD(self):
        path, size = self._size()
        if size is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        path, size = self._size()
        if size is None:
            self.send_error(404)
            return
        SERVED["requests"] += 1
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        status = 200
        if rng and rng.startswith("bytes="):
            a, b = rng[6:].split("-", 1)
            if a == "":
                start, end = max(0, size - int(b)), size - 1
            else:
                start, end = int(a), (int(b) if b else size - 1)
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206
        n = end - start + 1
        self.send_response(status)
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(n))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = n
            while left > 0:
                chunk = f.read(min(left, 64 << 10))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)
                SERVED["bytes"] += len(chunk)
                if self.slow:
                    time.sleep(self.slow)


def serve(directory: str, slow: float = 0.0):
    """(server, base URL) serving `directory` on a free port of this machine."""
    handler = functools.partial(type("H", (Handler,), {"slow": slow}), directory=os.path.abspath(directory))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"
