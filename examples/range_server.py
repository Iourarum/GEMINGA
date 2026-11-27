"""A tiny HTTP server that honours Range requests and counts what it serves.

Used to test geminga's HTTP path locally (the Hub is not reachable from every sandbox), and to
measure round trips: `latency` delays every reply (one network round trip), `connect_latency`
delays every new connection (the TCP and TLS handshakes a kept-alive connection saves).

Run:  python examples/range_server.py /path/to/dir 8765 [latency_ms] [connect_latency_ms]
"""
import functools
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

SERVED = {"bytes": 0, "requests": 0, "ranges": 0, "connections": 0}
_LOCK = threading.Lock()


def _count(**kw):
    with _LOCK:
        for k, v in kw.items():
            SERVED[k] += v


class RangeHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"          # replies carry their length, so connections stay open
    latency = 0.0
    connect_latency = 0.0

    def log_message(self, *a):  # quiet
        pass

    def setup(self):
        super().setup()
        _count(connections=1)
        if self.connect_latency:
            time.sleep(self.connect_latency)

    def do_HEAD(self):
        if self.latency:
            time.sleep(self.latency)
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404); return
        size = os.path.getsize(path)
        self.send_response(200)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        _count(requests=1)

    def do_GET(self):
        if self.latency:
            time.sleep(self.latency)
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404); return
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        _count(requests=1)
        if rng and rng.startswith("bytes="):
            _count(ranges=1)
            start, end = rng[6:].split("-", 1)
            if start == "":
                length = int(end); start = max(0, size - length); end = size - 1
            else:
                start = int(start); end = int(end) if end else size - 1
            end = min(end, size - 1)
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers(); return
            n = end - start + 1
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(n))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start); self.wfile.write(f.read(n))
            _count(bytes=n)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(size))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            with open(path, "rb") as f:
                self.wfile.write(f.read())
            _count(bytes=size)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass                                # clients hang up on purpose


def serve(directory: str, port: int, *, latency: float = 0.0,
          connect_latency: float = 0.0) -> ThreadingHTTPServer:
    """Serve `directory` on 127.0.0.1:`port` in a background thread. Latencies in seconds."""
    # Serve `directory` without chdir: a process-wide cwd change leaks into whatever imports
    # this (the test suite did, and every later relative fixture path broke).
    handler = type("Handler", (RangeHandler,), {"latency": latency, "connect_latency": connect_latency})
    httpd = _Server(("127.0.0.1", port), functools.partial(handler, directory=os.path.abspath(directory)))
    t = threading.Thread(target=httpd.serve_forever, daemon=True); t.start()
    return httpd


if __name__ == "__main__":
    lat = float(sys.argv[3]) / 1000 if len(sys.argv) > 3 else 0.0
    con = float(sys.argv[4]) / 1000 if len(sys.argv) > 4 else 0.0
    httpd = serve(sys.argv[1], int(sys.argv[2]), latency=lat, connect_latency=con)
    print(f"serving {sys.argv[1]} on http://127.0.0.1:{sys.argv[2]} "
          f"(reply latency {lat * 1000:.0f} ms, new connection {con * 1000:.0f} ms)")
    threading.Event().wait()
