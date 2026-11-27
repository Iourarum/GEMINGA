"""geminga.genomics: BGZF, tabix, CSI and BAI read and written without htslib.

Two kinds of check. Without pysam, every region is compared with a brute-force answer computed
from the records themselves (htslib's overlap rules written out), on files made here — a BAM
included, packed by hand. With pysam (htslib inside), the indexes this module writes are
compared with htslib's field by field, and every region with pysam's answer for the same file.
"""
import os
import random
import socket
import struct
import sys

import pytest

import geminga as g
from geminga import genomics as gg

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------------------------
# helpers: files made here
# ---------------------------------------------------------------------------------------------

CONTIGS = {"chr1": 3_000_000, "chr2": 900_000, "chrX": 40_000_000}


def _vcf_lines(seed=1, n=(9000, 4000, 1500), lengths=False):
    rnd = random.Random(seed)
    hdr = ["##fileformat=VCFv4.2"]
    hdr += [f"##contig=<ID={c},length={L}>" if lengths else f"##contig=<ID={c}>" for c, L in CONTIGS.items()]
    hdr.append("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO")
    body = []
    for (c, L), k in zip(CONTIGS.items(), n):
        for i, p in enumerate(sorted(rnd.randint(1, L) for _ in range(k))):
            ref = "".join(rnd.choice("ACGT") for _ in range(rnd.choice([1, 1, 2, 7, 60])))
            info = f"DP={rnd.randint(1, 99)}"
            alt = rnd.choice("ACGT")
            if rnd.random() < 0.03:                       # a structural variant: INFO END
                info = f"SVTYPE=DEL;END={p + rnd.randint(1, 80_000)}"
                alt = "<DEL>"
            body.append(f"{c}\t{p}\tv{i}\t{ref}\t{alt}\t50\tPASS\t{info}")
    return hdr, body


def _vcf_span(line):
    """htslib's VCF record span, written out: POS-1 to POS-1+len(REF), or INFO END."""
    c, pos, _id, ref, _alt, _q, _f, info = line.split("\t")[:8]
    beg = int(pos) - 1
    end = beg + len(ref)
    for kv in info.split(";"):
        if kv.startswith("END="):
            e = int(kv[4:])
            if e > beg:
                end = e
    return c, beg, end


def _brute(lines, span, contig, beg, end):
    out = []
    for ln in lines:
        c, b, e = span(ln)
        if c == contig and e > beg and b < end:
            out.append(ln)
    return out


def _write(path, lines):
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return str(path)


def _queries(rnd, n=120):
    out = []
    for _ in range(n):
        c = rnd.choice(list(CONTIGS))
        a = rnd.randint(0, CONTIGS[c])
        out.append((c, a, a + rnd.choice([1, 2, 60, 5_000, 250_000, 2_000_000])))
    return out


_BASES = "=ACMGRSVTWYHKDBN"


def _bam_record(tid, pos, name, cigar, seq, qual, flag=0, mapq=30, ntid=-1, npos=-1, tlen=0,
                tags=b""):
    nb = name.encode() + b"\x00"
    cig = b"".join(struct.pack("<I", (ln << 4) | op) for op, ln in cigar)
    codes = [_BASES.index(ch) for ch in seq]
    packed = bytes((codes[i] << 4) | (codes[i + 1] if i + 1 < len(codes) else 0)
                   for i in range(0, len(codes), 2))
    q = bytes(qual) if qual is not None else b"\xff" * len(seq)
    rlen = sum(ln for op, ln in cigar if op in (0, 2, 3, 7, 8))
    end = pos + (rlen if not flag & 4 and rlen else 1)
    b = gg.reg2bin(pos, end) if tid >= 0 else 4680
    body = (struct.pack("<iiBBHHHiiii", tid, pos, len(nb), mapq, b, len(cigar), flag, len(seq),
                        ntid, npos, tlen) + nb + cig + packed + q + tags)
    return struct.pack("<i", len(body)) + body, end


def _make_bam(path, seed=2, per_ref=(5000, 2500)):
    """A sorted BAM packed by hand: two references with reads, one without, unplaced reads at the
    end. Returns (path, references, [(tid, beg, end, name, flag)] in file order)."""
    rnd = random.Random(seed)
    refs = [("chr1", 3_000_000), ("chr2", 900_000), ("chrEmpty", 1000)]
    text = "@HD\tVN:1.6\tSO:coordinate\n" + "".join(f"@SQ\tSN:{n}\tLN:{L}\n" for n, L in refs)
    out = bytearray(b"BAM\x01") + struct.pack("<i", len(text)) + text.encode() + struct.pack("<i", len(refs))
    for n, L in refs:
        nb = n.encode() + b"\x00"
        out += struct.pack("<i", len(nb)) + nb + struct.pack("<i", L)
    truth, k = [], 0
    for tid, count in enumerate(per_ref):
        L = refs[tid][1]
        for pos in sorted(rnd.randint(0, L - 10_000) for _ in range(count)):
            k += 1
            flag = 4 if rnd.random() < 0.05 else (16 if rnd.random() < 0.5 else 0)
            if flag & 4:
                cigar, seq = [], "ACGTN" * 8
            else:
                cigar = [(0, rnd.randint(10, 60))]
                if rnd.random() < 0.3:
                    cigar += [(3, rnd.randint(100, 6000)), (0, rnd.randint(10, 40))]      # spliced
                if rnd.random() < 0.2:
                    cigar += [(2, 3), (0, 12)]
                if rnd.random() < 0.2:
                    cigar = [(4, 5)] + cigar + [(1, 2), (0, 9)]
                qlen = sum(ln for op, ln in cigar if op in (0, 1, 4, 7, 8))
                seq = "".join(rnd.choice("ACGT") for _ in range(qlen))
            qual = [rnd.randint(2, 40) for _ in seq] if rnd.random() < 0.9 else None
            tags = b"NMC" + bytes([rnd.randint(0, 9)]) + b"RGZrg1\x00" + b"XBBs" + struct.pack("<i", 2) + struct.pack("<hh", -3, 7)
            rec, end = _bam_record(tid, pos, f"r{k}", cigar, seq, qual, flag=flag,
                                   ntid=tid, npos=pos + 100, tlen=150, tags=tags)
            out += rec
            truth.append((tid, pos, end, f"r{k}", flag))
    for i in range(40):                                        # unplaced, unmapped
        k += 1
        rec, _ = _bam_record(-1, -1, f"u{k}", [], "ACGT" * 6, [30] * 24, flag=4)
        out += rec
        truth.append((-1, -1, 0, f"u{k}", 4))
    with open(path, "wb") as fh:
        w = gg.BgzfWriter(fh)
        w.write(bytes(out))
        w.close()
    return str(path), refs, truth


# ---------------------------------------------------------------------------------------------
# without htslib
# ---------------------------------------------------------------------------------------------

def test_bins_follow_the_sam_specification():
    assert gg.reg2bin(0, 1) == 4681                      # a bottom-level 16 kb window
    assert gg.reg2bin(0, 1 << 14) == 4681
    assert gg.reg2bin(0, (1 << 14) + 1) == 585           # across two windows: a level up
    assert gg.reg2bin(0, 1 << 29) == 0                   # the whole range: the root
    assert gg.reg2bins(0, 1) == [0, 1, 9, 73, 585, 4681]
    assert len(gg.reg2bins(0, 1 << 29)) == 37449
    assert gg.reg2bins(5, 5) == []


def test_bgzf_round_trip_by_virtual_offset(tmp_path):
    rnd = random.Random(0)
    lines = [("".join(rnd.choice("ACGT\t") for _ in range(rnd.randint(0, 400)))).encode()
             for _ in range(6000)]
    p = tmp_path / "x.bgz"
    offs = []
    with open(p, "wb") as fh:
        w = gg.BgzfWriter(fh)
        for ln in lines:
            offs.append(w.tell())
            w.write(ln + b"\n")
        w.close()
    assert gg.is_bgzf(str(p)) and open(p, "rb").read()[-28:] == gg.EOF_BLOCK
    with open(p, "rb") as fh:
        r = gg.BgzfReader(fh)
        got = []
        while (ln := r.readline()) is not None:
            got.append(ln)
        assert got == lines
        # at the end, the position is where the end marker starts — as htslib's tell() says
        assert r.tell() == (os.path.getsize(p) - 28) << 16
        for i in rnd.sample(range(len(lines)), 200):
            r.seek(offs[i])
            assert r.readline() == lines[i]


def test_concatenated_bgzf_files_read_through(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("".join(f"a{i}\n" for i in range(20_000)))
    b.write_text("".join(f"b{i}\n" for i in range(20_000)))
    za, zb = gg.bgzip(str(a)), gg.bgzip(str(b))
    cat = tmp_path / "cat.gz"
    cat.write_bytes(open(za, "rb").read() + open(zb, "rb").read())   # an end marker in the middle
    with open(cat, "rb") as fh:
        r = gg.BgzfReader(fh)
        n = 0
        while r.readline() is not None:
            n += 1
    assert n == 40_000


def test_regions_are_read_the_way_genome_browsers_print_them():
    assert gg.parse_region("chr1:1,001-2,000") == ("chr1", 1000, 2000)
    assert gg.parse_region("chr1") == ("chr1", 0, gg.WHOLE)
    assert gg.parse_region("chr1:5") == ("chr1", 4, gg.WHOLE)
    assert gg.parse_region("chr1:5-") == ("chr1", 4, gg.WHOLE)
    assert gg.parse_region("{HLA-A*01:01}:3-9") == ("HLA-A*01:01", 2, 9)
    assert gg.parse_region("HLA-A*01:01", ["HLA-A*01:01"]) == ("HLA-A*01:01", 0, gg.WHOLE)
    with pytest.raises(ValueError):
        gg.parse_region("chr1:20-10")


def test_vcf_regions_match_a_brute_force_reading(tmp_path):
    hdr, body = _vcf_lines()
    src = _write(tmp_path / "c.vcf", hdr + body)
    gz = gg.bgzip(src)
    tbi = gg.index_tabix(gz)
    assert tbi.endswith(".tbi")
    f = g.open(gz)                                    # g.open hands block-gzipped VCF to genomics
    assert isinstance(f, gg.TabixFile) and f.contigs == list(CONTIGS)
    assert f.counts() == {"chr1": 9000, "chr2": 4000, "chrX": 1500}      # from the index alone
    assert f.header[0] == "##fileformat=VCFv4.2" and f.header[-1].startswith("#CHROM")
    assert f.head(3) == body[:3] and f.tail(4) == body[-4:]
    rnd = random.Random(5)
    for c, a, b in _queries(rnd):
        assert list(f.fetch(c, a, b)) == _brute(body, _vcf_span, c, a, b), (c, a, b)
    # the same with a CSI index
    gg.index_tabix(gz, csi=True)
    fc = gg.open_genomic(gz, index=gz + ".csi", journal=False)
    assert fc.index.kind == "csi"
    for c, a, b in _queries(rnd, 40):
        assert list(fc.fetch(c, a, b)) == _brute(body, _vcf_span, c, a, b)
    assert list(f.fetch("chr2")) == [ln for ln in body if ln.startswith("chr2\t")]
    assert list(f.fetch("chr1:1-1")) == _brute(body, _vcf_span, "chr1", 0, 1)


def test_a_region_costs_a_fraction_of_the_file(tmp_path):
    hdr, body = _vcf_lines(n=(40_000, 4000, 1500))
    gz = gg.bgzip(_write(tmp_path / "c.vcf", hdr + body))
    gg.index_tabix(gz)
    f = gg.open_genomic(gz, journal=False)
    c = f.cost("chr1:1,000,001-1,050,000")
    assert c["chunks"] >= 1 and c["estimate_bytes"] < 0.25 * f.size
    before = f.bg.compressed
    n = sum(1 for _ in f.fetch("chr1:1,000,001-1,050,000"))
    read = f.bg.compressed - before
    assert n > 0 and read <= c["at_most_bytes"] and read < 0.25 * f.size


def test_bed_is_zero_based_and_gff_one_based(tmp_path):
    rnd = random.Random(3)
    rows = sorted(((c, s, s + rnd.choice([1, 50, 3000])) for c in CONTIGS for s in
                   (rnd.randint(0, CONTIGS[c]) for _ in range(3000))),
                  key=lambda r: (list(CONTIGS).index(r[0]), r[1]))
    bed = [f"{c}\t{s}\t{e}\tpeak" for c, s, e in rows]
    gff = [f"{c}\tsrc\tgene\t{s + 1}\t{e}\t.\t+\t.\tID=g" for c, s, e in rows]
    for name, lines in (("p.bed", bed), ("a.gff3", gff)):
        gz = gg.bgzip(_write(tmp_path / name, lines))
        gg.index_tabix(gz)                                     # preset from the name
        f = gg.open_genomic(gz, journal=False)
        assert f.conf.kind == "generic"
        for c, a, b in _queries(rnd, 60):
            want = [ln for ln, (cc, s, e) in zip(lines, rows) if cc == c and e > a and s < b]
            assert list(f.fetch(c, a, b)) == want


def test_scatac_fragments_by_region(tmp_path):
    """A Cell Ranger ATAC fragments file (chrom, start, end, barcode, count; '#' header lines),
    indexed as BED from its name, read by region; with pysam, the index equals htslib's."""
    rnd = random.Random(11)
    rows = sorted(((c, s, s + rnd.randint(40, 900)) for c in CONTIGS for s in
                   (rnd.randint(0, CONTIGS[c]) for _ in range(4000))),
                  key=lambda r: (list(CONTIGS).index(r[0]), r[1]))
    head = ["# id=pbmc_atac", "# reference_path=/refs/GRCh38", "# primary_contig=chr1"]
    body = [f"{c}\t{s}\t{e}\t{''.join(rnd.choice('ACGT') for _ in range(16))}-1\t{rnd.randint(1, 4)}"
            for c, s, e in rows]
    gz = gg.bgzip(_write(tmp_path / "atac_fragments.tsv", head + body))
    assert gg.preset_for(gz) == "bed"
    ours = gg.index_tabix(gz)
    f = g.open(gz)                                             # g.open sends it to open_genomic
    assert isinstance(f, gg.TabixFile) and f.header == head
    for c, a, b in _queries(rnd, 60):
        want = [ln for ln, (cc, s, e) in zip(body, rows) if cc == c and e > a and s < b]
        assert list(f.fetch(c, a, b)) == want
    try:
        import pysam
    except ImportError:
        return
    theirs = str(tmp_path / "h.tbi")
    pysam.tabix_index(gz, preset="bed", index=theirs, keep_original=True, force=True)
    _same_index(ours, theirs)


def test_unsorted_and_unseekable_files_are_refused_with_the_reason(tmp_path):
    lines = ["chr1\t500\t600", "chr1\t100\t200"]
    gz = gg.bgzip(_write(tmp_path / "u.bed", lines))
    with pytest.raises(ValueError, match="not sorted"):
        gg.index_tabix(gz)
    lines = ["chr1\t100\t200", "chr2\t100\t200", "chr1\t300\t400"]
    gz = gg.bgzip(_write(tmp_path / "v.bed", lines))
    with pytest.raises(ValueError, match="comes back"):
        gg.index_tabix(gz)
    import gzip
    plain = tmp_path / "w.bed.gz"
    with gzip.open(plain, "wt") as fh:
        fh.write("chr1\t1\t2\n")
    with pytest.raises(ValueError, match="bgzip"):
        gg.index_tabix(str(plain))
    f = gg.open_genomic(str(plain), journal=False)
    with pytest.raises(ValueError, match="BGZF"):
        f.tail(2)
    with pytest.raises(ValueError, match="CRAM"):
        gg.open_genomic(str(tmp_path / "x.cram"))
    with pytest.raises(ValueError, match="BCF"):
        gg.open_genomic(str(tmp_path / "x.bcf"))


def test_a_file_without_an_index_says_how_to_make_one(tmp_path):
    hdr, body = _vcf_lines(n=(100, 10, 10))
    gz = gg.bgzip(_write(tmp_path / "c.vcf", hdr + body))
    f = gg.open_genomic(gz, journal=False)
    assert not f.has_index
    assert f.head(2) == body[:2] and f.tail(2) == body[-2:]        # these need no index
    with pytest.raises(FileNotFoundError, match="index_tabix"):
        list(f.fetch("chr1:1-100"))


def test_hand_packed_bam_regions_head_tail_and_index(tmp_path):
    path, refs, truth = _make_bam(tmp_path / "s.bam")
    bai = g.index_bam(path)
    b = g.open(path)
    assert isinstance(b, gg.BamFile) and b.contigs == [r[0] for r in refs]
    assert b.sort_order == "coordinate"
    stats = b.idxstats()
    for tid, (name, L) in enumerate(refs):
        mapped = sum(1 for t in truth if t[0] == tid and not t[4] & 4)
        unmapped = sum(1 for t in truth if t[0] == tid and t[4] & 4)
        assert stats[tid] == (name, L, mapped, unmapped)
    assert stats[-1] == ("*", 0, 0, 40)
    rnd = random.Random(9)
    for _ in range(150):
        tid = rnd.choice([0, 1])
        a = rnd.randint(0, refs[tid][1])
        e = a + rnd.choice([1, 100, 20_000, 400_000])
        want = [t[3] for t in truth if t[0] == tid and t[2] > a and t[1] < e]
        assert [r.qname for r in b.fetch(refs[tid][0], a, e)] == want
        assert b.count(refs[tid][0], a, e) == len(want)
    assert list(b.fetch("chrEmpty")) == []
    assert [r.qname for r in b.head(5)] == [t[3] for t in truth[:5]]
    for n in (1, 10, 60, 500):
        assert [r.qname for r in b.tail(n)] == [t[3] for t in truth[-n:]]
    r = b.head(1)[0]
    assert r.tags["XB"] == [-3, 7] and r.tags["RG"] == "rg1"
    sam = r.to_sam().split("\t")
    assert sam[0] == r.qname and sam[2] == "chr1" and int(sam[3]) == r.pos + 1 and "RG:Z:rg1" in sam
    assert os.path.getsize(bai) > 0
    gg.index_bam(path, csi=True)
    bc = gg.open_genomic(path, index=path + ".csi", journal=False)
    assert bc.index.kind == "csi"
    assert [r.qname for r in bc.fetch("chr1:100,001-200,000")] == [r.qname for r in b.fetch("chr1:100,001-200,000")]


def test_regions_are_journaled_and_replay_reads_the_same_records(tmp_path):
    hdr, body = _vcf_lines(n=(3000, 500, 100))
    gz = gg.bgzip(_write(tmp_path / "c.vcf", hdr + body))
    gg.index_tabix(gz)
    j = g.journal(str(tmp_path / "j.jsonl"))
    prev = g.use_journal(j)
    try:
        f = gg.open_genomic(gz)
        got = list(f.fetch("chr1:200,001-900,000"))
        e = [x for x in j.tail(5) if x.op == "load"][-1]
        assert e.level == {"contig": "chr1"} and e.window == [200_000, 900_000]
        assert e.unit == "bases" and e.units == len(got) and e.dataset["kind"] == "tabix"
        again = j.replay(e)
        assert isinstance(again, gg.GenomicRegion) and again.load() == got
        whole = list(f.fetch("chr2"))                         # a whole contig: the window it covered
        e2 = [x for x in j.tail(5) if x.op == "load"][-1]
        assert e2.window[0] == 0 and e2.window[1] >= max(_vcf_span(ln)[2] for ln in whole)
    finally:
        g.use_journal(prev)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_remote_regions_equal_local_ones_and_read_a_fraction(tmp_path):
    sys.path.insert(0, os.path.join(HERE, "..", "examples"))
    from range_server import serve
    hdr, body = _vcf_lines(n=(120_000, 3000, 1000))
    gz = gg.bgzip(_write(tmp_path / "c.vcf", hdr + body))
    gg.index_tabix(gz)
    bam, refs, truth = _make_bam(tmp_path / "s.bam")
    gg.index_bam(bam)
    httpd = serve(str(tmp_path), _free_port())
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}/"
        loc, rem = gg.open_genomic(gz, journal=False), gg.open_genomic(base + "c.vcf.gz", journal=False)
        assert list(rem.fetch("chr1:1,000,001-1,200,000")) == list(loc.fetch("chr1:1,000,001-1,200,000"))
        assert rem.stats()["bytes_transferred"] < 0.2 * rem.size            # a region, not the file
        for region in ("chr2", "chrX:30,000,001-"):
            assert list(rem.fetch(region)) == list(loc.fetch(region))
        assert rem.tail(3) == loc.tail(3)
        assert rem._fh.connections <= rem._fh.parallel + 1            # kept alive, not one per request
        lb, rb = gg.open_genomic(bam, journal=False), gg.open_genomic(base + "s.bam", journal=False)
        assert [r.to_sam() for r in rb.fetch("chr1:500,001-700,000")] == \
               [r.to_sam() for r in lb.fetch("chr1:500,001-700,000")]
        assert [r.qname for r in rb.tail(5)] == [t[3] for t in truth[-5:]]
        assert rb.idxstats() == lb.idxstats()
        rem.close(), rb.close()
    finally:
        httpd.shutdown()


# ---------------------------------------------------------------------------------------------
# against htslib (pysam)
# ---------------------------------------------------------------------------------------------

def _same_index(ours, theirs, names=None):
    a = gg.read_index(ours, names=names)
    b = gg.read_index(theirs, names=names)
    assert a.summary() == b.summary()
    assert a.n_no_coor == b.n_no_coor and a.aux == b.aux


@pytest.mark.parametrize("csi,lengths", [(False, False), (True, False), (True, True)])
def test_vcf_indexes_equal_htslibs(tmp_path, csi, lengths):
    pysam = pytest.importorskip("pysam")
    hdr, body = _vcf_lines(seed=7, lengths=lengths)
    gz = gg.bgzip(_write(tmp_path / "c.vcf", hdr + body))
    ours = gg.index_tabix(gz, csi=csi)
    theirs = str(tmp_path / ("h.csi" if csi else "h.tbi"))
    pysam.tabix_index(gz, preset="vcf", index=theirs, csi=csi, keep_original=True, force=True)
    _same_index(ours, theirs)
    p_theirs = pysam.TabixFile(gz, index=theirs)
    p_ours = pysam.TabixFile(gz, index=ours)                  # htslib reads what was written here
    f = gg.open_genomic(gz, index=theirs, journal=False)      # ...and this reads htslib's
    for c, a, b in _queries(random.Random(1), 80):
        want = list(p_theirs.fetch(c, a, b))
        assert list(f.fetch(c, a, b)) == want
        assert list(p_ours.fetch(c, a, b)) == want


@pytest.mark.parametrize("preset,suffix", [("bed", "bed"), ("gff", "gff")])
def test_bed_and_gff_indexes_equal_htslibs(tmp_path, preset, suffix):
    pysam = pytest.importorskip("pysam")
    rnd = random.Random(4)
    rows = sorted(((c, s, s + rnd.choice([1, 50, 3000, 70_000])) for c in CONTIGS for s in
                   (rnd.randint(1, CONTIGS[c]) for _ in range(5000))),
                  key=lambda r: (list(CONTIGS).index(r[0]), r[1]))
    lines = ([f"{c}\t{s}\t{e}\tx" for c, s, e in rows] if preset == "bed"
             else [f"{c}\ts\tgene\t{s}\t{e}\t.\t+\t.\tID=g" for c, s, e in rows])
    gz = gg.bgzip(_write(tmp_path / f"a.{suffix}", lines))
    for csi in (False, True):
        ours = gg.index_tabix(gz, preset=preset, csi=csi)
        theirs = str(tmp_path / ("h.csi" if csi else "h.tbi"))
        pysam.tabix_index(gz, preset=preset, index=theirs, csi=csi, keep_original=True, force=True)
        _same_index(ours, theirs)
    p = pysam.TabixFile(gz, index=theirs)
    f = gg.open_genomic(gz, journal=False)
    for c, a, b in _queries(rnd, 60):
        assert list(f.fetch(c, a, b)) == list(p.fetch(c, a, b))


def test_bam_indexes_regions_and_records_equal_htslibs(tmp_path):
    pysam = pytest.importorskip("pysam")
    path, refs, truth = _make_bam(tmp_path / "s.bam", per_ref=(12_000, 6000))
    ours_bai = gg.index_bam(path, out=str(tmp_path / "o.bai"))
    ours_csi = gg.index_bam(path, csi=True, out=str(tmp_path / "o.csi"))
    pysam.index(path, str(tmp_path / "h.bai"))
    pysam.index("-c", path, str(tmp_path / "h.csi"))
    names = [r[0] for r in refs]
    _same_index(ours_bai, str(tmp_path / "h.bai"), names)
    _same_index(ours_csi, str(tmp_path / "h.csi"), names)
    p = pysam.AlignmentFile(path, index_filename=str(tmp_path / "h.bai"))
    f = gg.open_genomic(path, index=ours_bai, journal=False)
    rnd = random.Random(8)
    for _ in range(80):
        tid = rnd.choice([0, 1])
        a = rnd.randint(0, refs[tid][1])
        e = a + rnd.choice([1, 300, 30_000, 500_000])
        want = [x.to_string() for x in p.fetch(refs[tid][0], a, e)]
        assert [r.to_sam() for r in f.fetch(refs[tid][0], a, e)] == want
    every = [x.to_string() for x in pysam.AlignmentFile(path).fetch(until_eof=True)]
    assert [r.to_sam() for r in f.tail(25)] == every[-25:]
    assert [r.to_sam() for r in f.head(25)] == every[:25]
    stats = p.get_index_statistics()
    assert [(s.contig, s.mapped, s.unmapped) for s in stats] == \
           [(n, m, u) for n, _l, m, u in f.idxstats()[:-1]]
