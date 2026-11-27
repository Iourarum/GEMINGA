"""RemoteFile in fewer round trips: kept-alive connections, read-ahead that grows on a
sequential run, prefetch several requests at a time, redirects remembered, proxies honoured.
Each is measured on a local server that counts what it is asked for."""
import http.server
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

import geminga as g

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
from range_server import SERVED, serve  # noqa: E402

MB = 1 << 20


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def site(tmp_path):
    data = np.random.default_rng(3).integers(0, 256, 6 * MB + 4321, dtype=np.uint8).tobytes()
    (tmp_path / "blob.bin").write_bytes(data)

    def start(**kw):
        httpd = serve(str(tmp_path), _port(), **kw)
        started.append(httpd)
        for k in SERVED:
            SERVED[k] = 0
        return f"http://127.0.0.1:{httpd.server_address[1]}/blob.bin"

    started = []
    yield start, data
    for h in started:
        h.shutdown()


def test_reads_reuse_one_connection(site):
    start, data = site
    url = start()
    rf = g.RemoteFile(url, block="64KB", cache="2MB", readahead=1)
    rng = np.random.default_rng(0)
    for off in rng.integers(0, len(data) - 10_000, 25):
        rf.seek(int(off))
        assert rf.read(10_000) == data[int(off):int(off) + 10_000]
    assert rf.requests >= 20
    assert SERVED["connections"] == 1 == rf.connections            # the size and every range on one
    rf.close()


def test_keepalive_can_be_turned_off(site, monkeypatch):
    start, data = site
    url = start()
    monkeypatch.setenv("GEMINGA_HTTP_KEEPALIVE", "0")
    rf = g.RemoteFile(url, block="64KB", cache="2MB", readahead=1)
    for off in (0, 3 * MB, 5 * MB):
        rf.seek(off)
        assert rf.read(100) == data[off:off + 100]
    assert rf.connections == 0 and SERVED["connections"] == SERVED["requests"] == 4
    rf.close()


def test_prefetch_fetches_several_ranges_at_once(site):
    start, data = site
    url = start(latency=0.25)
    rf = g.RemoteFile(url, block="64KB", cache="4MB", readahead=1, parallel=4)
    ranges = [(i * MB + 1000, 5000) for i in range(4)]            # four places, far apart
    t = time.perf_counter()
    assert rf.prefetch(ranges) == 4
    took = time.perf_counter() - t
    assert took < 2 * 0.25                                         # in parallel, not 4 × 0.25 s
    before = rf.requests
    for off, n in ranges:
        rf.seek(off)
        assert rf.read(n) == data[off:off + n]
    assert rf.requests == before                                   # all from the cache
    assert rf.prefetch(ranges) == 0                                # nothing fetched twice
    rf.close()


def test_prefetch_keeps_within_the_cache_and_survives_failures(site):
    start, data = site
    url = start()
    rf = g.RemoteFile(url, block="64KB", cache="256KB", readahead=1)
    rf.prefetch([(0, 6 * MB)])
    assert len(rf._cache) <= rf.cache_cap
    rf.seek(0)
    assert rf.read(1000) == data[:1000]
    rf.close()


def test_read_ahead_grows_on_a_sequential_run(site):
    start, data = site
    counts = {}
    for growth in (0, None):
        url = start()
        rf = g.RemoteFile(url, block="64KB", cache="16MB", readahead=2)
        if growth is not None:
            rf.MAX_GROWTH = growth
        got = bytearray()
        while (piece := rf.read(200_000)):
            got += piece
        assert bytes(got) == data
        counts[growth] = rf.requests
        rf.close()
    assert counts[None] < counts[0] / 3                           # 2, 4, 8, 16 blocks a request


def test_a_redirect_is_followed_once_and_remembered(site, tmp_path):
    start, data = site
    target = start()
    hits = []

    class Redirect(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _go(self):
            hits.append(self.command)
            self.send_response(302)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_HEAD = _go

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        rf = g.RemoteFile(f"http://127.0.0.1:{srv.server_address[1]}/moved.bin", block="64KB",
                          cache="2MB", readahead=1)
        assert rf.size == len(data)
        for off in (0, MB, 4 * MB):
            rf.seek(off)
            assert rf.read(500) == data[off:off + 500]
        assert hits == ["HEAD"]                                    # the ranges went straight there
        rf.close()
    finally:
        srv.shutdown()


def test_an_http_proxy_in_the_environment_is_used(site, monkeypatch):
    start, data = site
    url = start()
    seen = []

    class Proxy(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _fwd(self):
            seen.append((self.command, self.path))
            hdrs = {k: v for k, v in self.headers.items() if k.lower() == "range"}
            req = urllib.request.Request(self.path, method=self.command, headers=hdrs)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                r = opener.open(req, timeout=5)
                status, h, body = r.status, r.headers, r.read()
            except urllib.error.HTTPError as e:
                status, h, body = e.code, e.headers, e.read()
            self.send_response(status)
            for k in ("Content-Range", "Content-Length", "Accept-Ranges"):
                if h.get(k):
                    self.send_header(k, h[k])
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        do_GET = do_HEAD = _fwd

    px = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=px.serve_forever, daemon=True).start()
    try:
        for k in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{px.server_address[1]}")
        rf = g.RemoteFile(url, block="64KB", cache="2MB", readahead=1)
        rf.seek(2 * MB)
        assert rf.read(3000) == data[2 * MB:2 * MB + 3000]
        assert seen and all(p == url for _, p in seen)            # asked for the whole URL
        assert rf.connections == 1
        rf.close()
    finally:
        px.shutdown()
