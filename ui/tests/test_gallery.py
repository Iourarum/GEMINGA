"""0.6: pictures of datasets (/api/thumb), the index's groups, and genomic files looked inside by
region through GEMINGA's own readers — locally and where they sit."""
from __future__ import annotations

import os
import shutil
import struct
import time
import urllib.parse
import zlib

import numpy as np
import pytest

import rangeserver


def q(path, **kw):
    return urllib.parse.urlencode({"path": path, **kw})


def png_size(data: bytes) -> tuple:
    """(width, height, colour type) of a PNG, after checking it decodes."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h, depth, ctype = struct.unpack(">IIBB", data[16:26])
    assert depth == 8
    # every chunk's CRC holds, and the image data inflates to the right size
    p, idat = 8, b""
    while p < len(data):
        (n,) = struct.unpack(">I", data[p:p + 4])
        tag, body = data[p + 4:p + 8], data[p + 8:p + 8 + n]
        (crc,) = struct.unpack(">I", data[p + 8 + n:p + 12 + n])
        assert zlib.crc32(tag + body) & 0xFFFFFFFF == crc
        if tag == b"IDAT":
            idat += body
        p += 12 + n
    ch = {0: 1, 4: 2, 2: 3, 6: 4}[ctype]
    assert len(zlib.decompress(idat)) == h * (1 + w * ch)
    return w, h, ctype


@pytest.fixture(scope="module")
def genome_dir(data_dir, peek_dir):
    """The peek fixtures' VCF and BAM with indexes written by the core, a BED made here, and a
    plain-gzip VCF that cannot be indexed."""
    from geminga import genomics as gg
    d = os.path.join(data_dir, "genome")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(4)
    lines = ["##fileformat=VCFv4.2", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"]
    for c, n in (("chr1", 40000), ("chr2", 2500), ("chrX", 600)):
        for i, p in enumerate(np.sort(rng.integers(1, 5_000_000, n))):
            lines.append(f"{c}\t{p}\tv{i}\t{'ACGT'[i % 4]}\t{'ACGT'[(i + 1) % 4]}\t50\tPASS\tDP={i % 90}")
    with open(os.path.join(d, "calls.vcf"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    gg.index_tabix(gg.bgzip(os.path.join(d, "calls.vcf")))
    rows = sorted(((c, int(s)) for c in ("chr1", "chr2") for s in rng.integers(0, 2_000_000, 3000)),
                  key=lambda r: (r[0], r[1]))
    with open(os.path.join(d, "peaks.bed"), "w") as fh:
        fh.write("".join(f"{c}\t{s}\t{s + 200}\tpeak{i}\t{i % 1000}\n" for i, (c, s) in enumerate(rows)))
    gg.index_tabix(gg.bgzip(os.path.join(d, "peaks.bed")))
    shutil.copy(os.path.join(peek_dir, "aligned.bam"), os.path.join(d, "aligned.bam"))
    gg.index_bam(os.path.join(d, "aligned.bam"))
    os.remove(os.path.join(d, "calls.vcf"))
    os.remove(os.path.join(d, "peaks.bed"))
    return d


# ---------------------------------------------------------------------------------------------
# pictures
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["chip.gef", "sc.h5ad", "qc.parquet", "tissue.tif", "brain.nii.gz",
                                  "reads.fastq", "slide"])
def test_every_kind_has_a_picture_drawn_from_its_data(client, data_dir, name):
    st, data, hdrs = client.get("/api/thumb?" + q(os.path.join(data_dir, name), strict=1), raw=True)
    assert st == 200, data[:300]
    assert hdrs["Content-Type"] == "image/png" and hdrs.get("ETag")
    w, h, _ = png_size(data)
    assert 24 <= max(w, h) <= 400 and min(w, h) >= 8


def test_genomic_files_are_drawn_too(client, genome_dir):
    for name in ("calls.vcf.gz", "peaks.bed.gz", "aligned.bam"):
        st, data, _ = client.get("/api/thumb?" + q(os.path.join(genome_dir, name), strict=1), raw=True)
        assert st == 200, (name, data[:300])
        png_size(data)


def test_a_picture_is_drawn_once_then_served_and_revalidated(client, data_dir):
    path = os.path.join(data_dir, "chip.gef")
    client.get("/api/thumb?" + q(path), raw=True)                        # drawn (or already)
    t = time.perf_counter()
    st, a, hdrs = client.get("/api/thumb?" + q(path), raw=True)
    assert st == 200 and time.perf_counter() - t < 0.5                  # from the cache
    st, b, _ = client.get("/api/thumb?" + q(path), raw=True, headers={"If-None-Match": hdrs["ETag"]})
    assert st == 304 and not b
    st, dark, _ = client.get("/api/thumb?" + q(path, theme="dark"), raw=True)
    assert st == 200 and dark != a                                       # the dark theme's own ink
    assert client.get("/api/thumb?" + q(path, theme="sepia"))[0] == 400


def test_a_changed_file_gets_a_new_picture(client, data_dir):
    from geminga_ui.thumbs import _key
    path = os.path.join(data_dir, "qc.parquet")
    st1 = os.stat(path)
    k1 = _key(path, st1, "light")
    os.utime(path, ns=(st1.st_atime_ns, st1.st_mtime_ns + 10 ** 9))
    k2 = _key(path, os.stat(path), "light")
    assert k1 != k2
    assert client.get("/api/thumb?" + q(path, strict=1), raw=True)[0] == 200


def test_nothing_to_draw_is_a_blank_picture_not_an_error(client, data_dir):
    path = os.path.join(data_dir, "wanted.csv")
    with open(os.path.join(data_dir, "empty.txt"), "w") as fh:
        fh.write("")
    st, data, hdrs = client.get("/api/thumb?" + q(os.path.join(data_dir, "empty.txt")), raw=True)
    assert st == 200 and hdrs.get("X-Geminga-Thumb") == "none" and png_size(data)[:2] == (1, 1)
    assert client.get("/api/thumb?" + q(os.path.join(data_dir, "empty.txt"), strict=1), raw=True)[0] == 404
    assert client.get("/api/thumb?" + q(path, strict=1), raw=True)[0] in (200, 404)


def test_a_mask_shows_every_lesion_even_when_the_middle_misses_them(client, data_dir):
    """Lesions off every middle plane: the middle slices are empty, so the look projects the
    labels through the volume, and the mask's picture is drawn from that projection."""
    nib = pytest.importorskip("nibabel")
    m = np.zeros((40, 48, 36), np.uint8)
    for z, y, x, r in ((6, 8, 6, 2), (30, 36, 28, 3), (10, 38, 8, 1)):     # none on 20, 24 or 18
        m[z - r:z + r + 1, y - r:y + r + 1, x - r:x + r + 1] = 1
    path = os.path.join(data_dir, "off_middle_mask.nii.gz")
    nib.save(nib.Nifti1Image(m, np.eye(4)), path)
    st, d = client.get("/api/peek?" + q(path))
    assert st == 200, d
    imgs = {b["title"]: b for b in blocks(d, "image")}
    mid = imgs["Through the middle"]
    a = np.frombuffer(__import__("base64").b64decode(mid["data"]), np.uint8)
    assert not a.any()                                                   # nothing on the middle planes
    proj = next(b for t, b in imgs.items() if t.startswith("Every label, projected"))
    assert proj["thumb"] and proj["mode"] == "density"
    p = np.frombuffer(__import__("base64").b64decode(proj["data"]), np.uint8).reshape(proj["shape"])
    try:
        from scipy import ndimage
        assert ndimage.label(p > 0)[1] == 3                              # all three, apart
    except ImportError:
        assert (p > 0).sum() >= 3
    # the plate is drawn from the projection: not blank
    st, data, hdrs = client.get("/api/thumb?" + q(path, strict=1), raw=True)
    w, h, ctype = png_size(data)
    assert st == 200 and ctype == 6 and (w, h) != (1, 1)
    rows = np.frombuffer(zlib.decompress(b"".join(_chunks(data, b"IDAT"))), np.uint8).reshape(h, 1 + w * 4)
    alpha = rows[:, 1:].reshape(h, w, 4)[..., 3]                         # the writer filters nothing
    assert (alpha > 0).sum() > 30                                        # the lesions are inked
    # a scan with whole-number values is not taken for a mask: no projection
    scan = (np.arange(40 * 48 * 36) % 997).reshape(40, 48, 36).astype(np.int16)
    sp = os.path.join(data_dir, "int_scan.nii.gz")
    nib.save(nib.Nifti1Image(scan, np.eye(4)), sp)
    st, d = client.get("/api/peek?" + q(sp))
    assert st == 200 and not [b for b in blocks(d, "image") if b["title"].startswith("Every label")]


def _chunks(data: bytes, want: bytes) -> list:
    out, p = [], 8
    while p < len(data):
        (n,) = struct.unpack(">I", data[p:p + 4])
        if data[p + 4:p + 8] == want:
            out.append(data[p + 8:p + 8 + n])
        p += 12 + n
    return out


def test_pictures_stay_inside_the_folders(client):
    assert client.get("/api/thumb?" + q("/etc/hostname"), raw=True)[0] == 403
    st, _, hdrs = client.get("/api/thumb?" + q("https://example.org/x.h5ad"), raw=True)
    assert st == 200 and hdrs.get("X-Geminga-Thumb") == "none"


def test_pictures_yield_to_a_busy_workspace(server, client, data_dir):
    """Drawn in the background, a picture takes room only while 40 % of the ceiling stays free."""
    from geminga_ui.thumbs import _room, LEASE
    budget = server.session.ws.budget
    assert _room(budget) in (LEASE, LEASE // 2)
    free = int(budget.available("ram"))
    cap = int(budget.stats()["ram"]["capacity"])
    hold = budget.acquire("ram", str(max(free - int(cap * 0.4) + 1, 1)))
    try:
        assert _room(budget) == 0
        path = os.path.join(data_dir, "tissue.tif")
        os.utime(path)                                                   # a version not drawn yet
        st, data, hdrs = client.get("/api/thumb?" + q(path), raw=True)
        assert st == 200 and hdrs.get("X-Geminga-Thumb") == "busy" and hdrs["Cache-Control"] == "no-store"
    finally:
        hold.release()
    assert client.get("/api/thumb?" + q(path, strict=1), raw=True)[0] == 200


def test_the_index_groups_genomic_files(client, genome_dir):
    # by path: other tests leave files of the same names elsewhere, and an index from before
    # this scan may already list them
    want = {os.path.join(genome_dir, n) for n in ("calls.vcf.gz", "peaks.bed.gz", "aligned.bam")}
    client.post("/api/index/scan", {})
    for _ in range(200):
        st, d = client.get("/api/index")
        if d["index"]["state"] != "scanning" and want <= {e["path"] for e in d["entries"]}:
            break
        time.sleep(0.1)
    at = {e["path"]: e for e in d["entries"]}
    kinds = {os.path.basename(p): at[p]["kind"] for p in want}
    assert kinds == {"calls.vcf.gz": "variants", "peaks.bed.gz": "intervals", "aligned.bam": "alignments"}
    assert all(at[p]["group"] == "genome" for p in want)
    by = {e["name"]: e for e in d["entries"]}
    assert by["chip.gef"]["group"] == "map" and by["sc.h5ad"]["group"] == "rows"
    assert d["groups"]["genome"] >= 3


# ---------------------------------------------------------------------------------------------
# genomic looks
# ---------------------------------------------------------------------------------------------

def blocks(d, kind):
    return [b for b in d["blocks"] if b["type"] == kind]


def test_a_vcf_by_region_through_its_index(client, genome_dir):
    from geminga import genomics as gg
    path = os.path.join(genome_dir, "calls.vcf.gz")
    st, d = client.get("/api/peek?" + q(path, part="chr2:1,000,001-2,000,000", n=50))
    assert st == 200, d
    rows = blocks(d, "table")[0]["rows"]
    want = list(gg.open_genomic(path, journal=False).fetch("chr2:1,000,001-2,000,000", limit=50))
    assert [str(r[2]) for r in rows] == [w.split("\t")[2] for w in want]
    assert all(r[0] == "chr2" and 1_000_001 <= r[1] <= 2_000_000 for r in rows)
    assert d["region"]["value"] == "chr2:1,000,001-2,000,000" and d["region"]["contigs"] == ["chr1", "chr2", "chrX"]
    bars = blocks(d, "bars")[0]
    assert dict(zip(bars["labels"], bars["values"])) == {"chr1": 40000, "chr2": 2500, "chrX": 600}
    st, d = client.get("/api/peek?" + q(path, part="chrX", end="tail", n=3))
    assert st == 200 and [r[0] for r in blocks(d, "table")[0]["rows"]] == ["chrX"] * 3
    assert client.get("/api/peek?" + q(path, part="chr9:1-10"))[0] == 404
    assert client.get("/api/peek?" + q(path, part="chr1:20-10"))[0] == 400


def test_a_bam_tail_without_samtools_and_its_regions(client, genome_dir):
    from geminga import genomics as gg
    path = os.path.join(genome_dir, "aligned.bam")
    b = gg.open_genomic(path, journal=False)
    st, d = client.get("/api/peek?" + q(path, end="tail", n=5))
    assert st == 200, d
    aln = blocks(d, "table")[0]
    assert [r[0] for r in aln["rows"]] == [r.qname for r in b.tail(5)]
    assert aln["types"][9] == "bases" and any("no index and no samtools" in n for n in d["notes"])
    contig = b.contigs[0]
    st, d = client.get("/api/peek?" + q(path, part=f"{contig}:1-1,000", n=200))
    assert st == 200
    assert [r[0] for r in blocks(d, "table")[0]["rows"]] == [r.qname for r in b.fetch(f"{contig}:1-1,000")]


def test_a_bed_region_and_a_file_without_an_index(client, genome_dir, tmp_path):
    path = os.path.join(genome_dir, "peaks.bed.gz")
    st, d = client.get("/api/peek?" + q(path, part="chr1:1-100,000", n=200))
    assert st == 200 and d["format"] == "BED intervals"
    rows = blocks(d, "table")[0]["rows"]
    assert rows and all(r[0] == "chr1" and r[2] > 0 and r[1] < 100_000 for r in rows)
    os.rename(path + ".tbi", path + ".tbi.away")
    try:
        st, d = client.get("/api/peek?" + q(path, end="tail", n=2))
        assert st == 200 and len(blocks(d, "table")[0]["rows"]) == 2 and "region" not in d
        assert client.get("/api/peek?" + q(path, part="chr1:1-10"))[0] == 409
    finally:
        os.rename(path + ".tbi.away", path + ".tbi")


def test_a_remote_vcf_region_equals_the_local_one(client, genome_dir):
    srv, base = rangeserver.serve(genome_dir)
    try:
        url = base + "/calls.vcf.gz"
        st, r = client.get("/api/peek?" + q(url, part="chr1:2,000,001-2,400,000", n=40))
        assert st == 200 and "job" in r, r
        j = client.wait(r["job"])
        assert j["state"] == "done", j
        there = client.get(f"/api/jobs/{r['job']['id']}")[1]["result"]
        st2, here = client.get("/api/peek?" + q(os.path.join(genome_dir, "calls.vcf.gz"), part="chr1:2,000,001-2,400,000", n=40))
        assert blocks(there, "table")[0]["rows"] == blocks(here, "table")[0]["rows"]
        assert any("nothing downloaded" in n for n in there["notes"])
        assert there["read_bytes"] < 0.5 * os.path.getsize(os.path.join(genome_dir, "calls.vcf.gz"))
    finally:
        srv.shutdown()
