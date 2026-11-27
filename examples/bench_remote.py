"""How many round trips a remote read costs, before and after keep-alive, growing read-ahead and
prefetch — measured against a local Range server that adds a network's latency.

    python examples/bench_remote.py fixtures [rtt_ms] [handshake_ms]

Three reads, each done twice: as RemoteFile did through 0.18 (a new connection per request,
fixed read-ahead, no prefetch) and as it does now.

  look      what Look inside reads from an h5ad: obs and var names, the first and last cells'
            counts (h5py over a RemoteFile with 256 KB blocks)
  regions   twenty regions of a block-gzipped, tabix-indexed VCF through geminga.genomics
  scan      a 64 MB file read from start to end (1 MB blocks, read-ahead 4)

The defaults model a transatlantic link: 40 ms per reply and 80 ms more for each new
connection's TCP and TLS handshakes. Nothing leaves the machine.
"""
import os
import random
import socket
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from range_server import SERVED, serve  # noqa: E402

import geminga as g  # noqa: E402
from geminga import genomics  # noqa: E402


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _rf(url, before: bool, **kw):
    rf = g.RemoteFile(url, keepalive=not before, **kw)
    if before:
        rf.MAX_GROWTH = 0
    return rf


def _first(node, n=10):
    """The first `n` values of a dataset, or of each array of an AnnData-encoded group
    (categorical codes and categories, nullable values and their mask)."""
    import h5py
    if isinstance(node, h5py.Dataset):
        return node[:n]
    return [_first(node[k], n) for k in node]


def look(url, before):
    import h5py
    rf = _rf(url, before, block="256KB", cache="64MB", readahead=1)
    with h5py.File(rf, "r") as f:
        for side in ("obs", "var"):
            grp = f[side]
            idx = grp.attrs.get("_index", "_index")
            _first(grp[idx.decode() if isinstance(idx, bytes) else str(idx)])
            for col in list(grp)[:3]:
                _first(grp[col])
        X = f["X"]
        ip = X["indptr"]
        a = ip[:11]
        _ = X["data"][a[0]:a[-1]], X["indices"][a[0]:a[-1]]
        z = ip[-11:]
        _ = X["data"][z[0]:z[-1]], X["indices"][z[0]:z[-1]]
    return rf


def regions(url, before, regs):
    f = genomics.open_genomic(url, journal=False)
    if before:
        f._fh.close()
        f._fh = _rf(url, True, block="128KB", cache="16MB", readahead=4)
        f.bg = genomics.BgzfReader(f._fh, name=f.name)
        f._fh.prefetch = lambda *a, **k: 0
    n = 0
    for r in regs:
        n += sum(1 for _ in f.fetch(r))
    return f._fh


def scan(url, before):
    rf = _rf(url, before, block="1MB", cache="64MB", readahead=4)
    while rf.read(4 << 20):
        pass
    return rf


def _vcf(tmp: str) -> list:
    random.seed(11)
    lines = ["##fileformat=VCFv4.2", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"]
    for c in ("chr1", "chr2", "chr3"):
        for p in sorted(random.randint(1, 50_000_000) for _ in range(120_000)):
            lines.append(f"{c}\t{p}\t.\tA\tG\t50\tPASS\tDP={random.randint(1, 99)}")
    path = os.path.join(tmp, "calls.vcf")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    genomics.index_tabix(genomics.bgzip(path))
    return [f"{random.choice(['chr1', 'chr2', 'chr3'])}:{s:,}-{s + 2_000_000:,}"
            for s in (random.randint(1, 45_000_000) for _ in range(20))]


def main():
    fixtures = sys.argv[1] if len(sys.argv) > 1 else "fixtures"
    rtt = float(sys.argv[2]) / 1000 if len(sys.argv) > 2 else 0.040
    hs = float(sys.argv[3]) / 1000 if len(sys.argv) > 3 else 0.080
    tmp = tempfile.mkdtemp(prefix="geminga-bench-")
    regs = _vcf(tmp)
    for name in ("sc.h5ad", "reads.fastq"):
        src = os.path.join(fixtures, name)
        if os.path.exists(src):
            os.symlink(os.path.abspath(src), os.path.join(tmp, name))
    port = _port()
    httpd = serve(tmp, port, latency=rtt, connect_latency=hs)
    base = f"http://127.0.0.1:{port}/"
    print(f"reply latency {rtt * 1000:.0f} ms, new connection {hs * 1000:.0f} ms\n")
    print(f"{'read':<9} {'how':<8} {'requests':>9} {'connections':>12} {'seconds':>8}")
    rows = []
    jobs = [("look", lambda b: look(base + "sc.h5ad", b), "sc.h5ad"),
            ("regions", lambda b: regions(base + "calls.vcf.gz", b, regs), "calls.vcf.gz"),
            ("scan", lambda b: scan(base + "reads.fastq", b), "reads.fastq")]
    try:
        for label, fn, need in jobs:
            if not os.path.exists(os.path.join(tmp, need)):
                print(f"{label:<9} (no {need} in {fixtures})")
                continue
            for before in (True, False):
                for k in SERVED:
                    SERVED[k] = 0
                t = time.perf_counter()
                rf = fn(before)
                dt = time.perf_counter() - t
                rf.close()
                how = "0.18" if before else "now"
                print(f"{label:<9} {how:<8} {SERVED['requests']:>9} {SERVED['connections']:>12} {dt:>8.2f}")
                rows.append((label, how, SERVED["requests"], SERVED["connections"], dt))
    finally:
        httpd.shutdown()
    return rows


if __name__ == "__main__":
    main()
