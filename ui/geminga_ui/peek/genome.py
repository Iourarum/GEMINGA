"""Looks into genomic files through GEMINGA's own readers (`geminga.genomics`): a VCF, BED, GFF or
fragments file by region through its tabix index, a BAM by region through its BAI or CSI — and
the last records of any of them from the file's last blocks, without reading what comes before
and without samtools. Local or where it sits: the same code reads a URL with Range requests.

A look shows what the index already knows (the contigs, how many records each holds) before any
record is read, and offers the page a region to type: `part` is a region (`chr7:55,019,017-
55,211,628`) or a contig's name.
"""
from __future__ import annotations

import collections
import os

from ..web import HTTPError
from . import Look, human
from .text import _as_cells

#: the most compressed bytes a tail inside a region may read (a region's records are read
#: through to keep its last ones)
REGION_TAIL_LIMIT = 64 << 20
#: contigs drawn as bars
BARS = 24

VCF_COLUMNS = ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"]
BAM_COLUMNS = ["qname", "flag", "rname", "pos", "mapq", "cigar", "rnext", "pnext", "tlen", "seq", "qual"]
_INTERVAL_COLUMNS = {
    "bed": ["chrom", "start", "end", "name", "score", "strand", "thickStart", "thickEnd", "itemRgb",
            "blockCount", "blockSizes", "blockStarts"],
    "fragments": ["chrom", "start", "end", "barcode", "count"],
    "gff": ["seqid", "source", "type", "start", "end", "score", "strand", "phase", "attributes"],
    "sam": ["qname", "flag", "rname", "pos", "mapq", "cigar", "rnext", "pnext", "tlen", "seq", "qual"],
}

GENOMIC_SUFFIXES = (".vcf.gz", ".vcf.bgz", ".bed.gz", ".bed.bgz", ".gff.gz", ".gff3.gz", ".gtf.gz",
                    ".bedgraph.gz", ".narrowpeak.gz", ".broadpeak.gz", "fragments.tsv.gz", ".sam.gz",
                    ".bam")


def is_genomic(name: str) -> bool:
    return name.lower().split("?", 1)[0].endswith(GENOMIC_SUFFIXES)


def _region_spec(look: Look, f, value) -> None:
    """What the page needs to offer a region: the contigs (with their records, from the index)
    and the region now shown."""
    if not f.has_index:
        return
    try:
        counts = f.counts()
    except Exception:
        counts = {}
    contigs = list(f.contigs)
    look.d["region"] = {"contigs": contigs[:2000], "counts": [counts.get(c) for c in contigs[:2000]],
                        "value": value or "", "total": len(contigs),
                        "example": _example(f, contigs, counts)}


def _example(f, contigs, counts) -> str:
    """A region worth typing: the first megabase of the contig with the most records."""
    if not contigs:
        return "chr1:1-1,000,000"
    best = max(contigs, key=lambda c: counts.get(c) or 0)
    return f"{best}:1-1,000,000"


def _bars(look: Look, f, title: str, unit: str) -> None:
    try:
        counts = f.counts()
    except Exception:
        return
    rows = [(c, n) for c, n in counts.items() if n]
    if len(rows) < 2:
        return
    rows.sort(key=lambda r: -r[1])
    shown = rows[:BARS]
    look.d["blocks"].append({"type": "bars", "title": title, "unit": unit,
                             "labels": [c for c, _ in shown], "values": [int(n) for _, n in shown],
                             "note": f"the {BARS} with the most of {len(rows):,}" if len(rows) > BARS else
                             "from the index alone: nothing of the file was read for these"})


def _records(f, part, end: str, n: int, look: Look) -> tuple:
    """(records, region text or None, numbered from) for a head or tail, in a region or not."""
    if not part and end == "tail" and f.__class__.__name__ != "BamFile":
        look.note("The end of a block-gzipped file, read from its last blocks.")
    if part:
        if not f.has_index:
            raise HTTPError(409, f"{f.name} has no index beside it, so a region cannot be read "
                                 f"without reading all of it: index it first (g.index_tabix or "
                                 f"g.index_bam)")
        try:
            contig, beg, stop = f._region(str(part))
        except ValueError as e:
            raise HTTPError(400, str(e))
        if f.tid(contig) < 0:
            raise HTTPError(404, f"{contig!r} is not one of {f.name}'s contigs")
        if end == "head":
            return list(f.fetch(contig=contig, start=beg, end=stop, limit=n)), part, 0
        c = f.cost(contig=contig, start=beg, end=stop)
        if c["estimate_bytes"] > REGION_TAIL_LIMIT:
            raise HTTPError(413, f"the last records of {part} are reached by reading the region "
                                 f"through: about {human(c['estimate_bytes'])} compressed. Look at "
                                 f"its head, or a smaller region")
        q = collections.deque(f.fetch(contig=contig, start=beg, end=stop), maxlen=n)
        return list(q), part, None
    if end == "head":
        return f.head(n), None, 0
    return f.tail(n), None, None


def vcf(look: Look, f, end: str, n: int, part=None) -> None:
    """A block-gzipped VCF: its header, its samples, its records per contig (from the index), and
    the first or last variants — of the file or of a region."""
    header = f.header
    meta = [h for h in header if h.startswith("##")]
    cols = next((h[1:].split("\t") for h in header if h.startswith("#CHROM")), VCF_COLUMNS[:8])
    samples = cols[9:]
    look.fmt("VCF variants", f"VCF: {len(samples)} sample{'s' if len(samples) != 1 else ''}" if samples
             else "VCF: sites only, no samples",
             "Meta lines (##) describe the fields; then one variant per line: chromosome, position, "
             "alleles, quality, filters, INFO, and a genotype column per sample. Block-gzipped, so "
             "its end and — with its index — any region are read without the rest.")
    look.fact("Meta lines", len(meta))
    look.fact("Version", next((m.split("=", 1)[1] for m in meta if m.startswith("##fileformat")), None))
    if samples:
        look.fact("Samples", ", ".join(samples[:8]) + (f" … ({len(samples)})" if len(samples) > 8 else ""))
    if f.has_index:
        counts = f.counts()
        look.fact("Records", f"{sum(counts.values()):,} on {sum(1 for v in counts.values() if v):,} contigs")
        look.fact("Index", os.path.basename(f.index_path or "") or f.index.kind)
    else:
        look.fact("Index", "none: regions cannot be read until it is indexed")
    recs, region, start = _records(f, part, end, n, look)
    shown = cols[:9] + samples[:6]
    rows = _as_cells([ln.split("\t")[:len(shown)] for ln in recs])
    where = f" in {region}" if region else ""
    types = [None] * len(shown)
    for j, c in enumerate(shown):
        if c in ("REF", "ALT"):
            types[j] = "bases"
    look.table(f"{'Last' if end == 'tail' else 'First'} {len(rows)} variants{where}", shown, rows,
               start=start, types=types, window=region is None)
    if region and not rows:
        look.note(f"No variants in {region}.")
    _bars(look, f, "Variants per contig", "variants")
    if meta:
        look.text("Meta lines", meta[:30], first=1, note=f"the first 30 of {len(meta)}" if len(meta) > 30 else None)
    _region_spec(look, f, region)


def intervals(look: Look, f, end: str, n: int, part=None) -> None:
    """A block-gzipped BED, GFF, fragments or SAM text file and its tabix index."""
    low = f.name.lower()
    kind = ("fragments" if "fragments" in low else "gff" if any(x in low for x in (".gff", ".gtf"))
            else "sam" if ".sam" in low else "bed")
    names = {"fragments": "ATAC fragments", "gff": "GFF/GTF annotation", "sam": "SAM alignments",
             "bed": "BED intervals"}
    look.fmt(names[kind], f"{names[kind]}, block-gzipped",
             "One interval per line; block-gzipped with a tabix index beside it, so its end and any "
             "region are read without the rest." if f.has_index else
             "One interval per line, block-gzipped: its end is read from its last blocks. With a "
             "tabix index beside it, any region could be read too.")
    if f.has_index:
        counts = f.counts()
        look.fact("Records", f"{sum(counts.values()):,} on {sum(1 for v in counts.values() if v):,} contigs")
    recs, region, start = _records(f, part, end, n, look)
    rows = _as_cells([ln.split("\t") for ln in recs])
    width = max((len(r) for r in rows), default=3)
    cols = (_INTERVAL_COLUMNS[kind] + [f"col{i + 1}" for i in range(len(_INTERVAL_COLUMNS[kind]), width)])[:width]
    look.table(f"{'Last' if end == 'tail' else 'First'} {len(rows)} records{f' in {region}' if region else ''}",
               cols, [r + [None] * (width - len(r)) for r in rows], start=start, window=region is None)
    if region and not rows:
        look.note(f"Nothing in {region}.")
    _bars(look, f, "Records per contig", "records")
    _region_spec(look, f, region)


def bam(look: Look, f, end: str, n: int, part=None) -> None:
    """A BAM: its header and references, mapped and unmapped reads per reference (from the
    index), and the first or last alignments — of the file or of a region. The tail is found from
    the file's last blocks, with or without an index."""
    hdr = f.header
    so = f.sort_order
    look.fmt("BAM alignments", f"BAM: {len(f.references):,} reference sequences" + (f", sorted by {so}" if so else ""),
             "Reads aligned to a genome, compressed in blocks: a header naming the reference sequences, "
             "then one record per alignment — the read, where it maps, how well, and how.")
    look.fact("References", f"{len(f.references):,}").fact("Sorted", so)
    look.fact("Read groups", sum(1 for s in hdr if s.startswith("@RG")) or None)
    look.fact("Programs", ", ".join(dict.fromkeys(s.split("ID:")[1].split("\t")[0] for s in hdr
                                                  if s.startswith("@PG") and "ID:" in s)) or None)
    if f.has_index:
        st = f.idxstats()
        mapped = sum(m for _, _, m, _ in st)
        unmapped = sum(u for _, _, _, u in st)
        look.fact("Mapped", f"{mapped:,}").fact("Unmapped", f"{unmapped:,}")
        look.fact("Index", os.path.basename(f.index_path or "") or f.index.kind)
    recs, region, start = _records(f, part, end, n, look)
    rows = []
    for r in recs:
        seq = r.seq
        q = r.qual
        rows.append([r.qname, r.flag, r.reference_name, r.pos + 1, r.mapq, r.cigarstring,
                     "=" if r.next_tid == r.tid and r.tid >= 0 else r.next_reference_name, r.next_pos + 1,
                     r.tlen, (seq[:200] + "…") if len(seq) > 200 else (seq or "*"),
                     (q[:200] + "…") if q and len(q) > 200 else (q or "*")])
    look.table(f"{'Last' if end == 'tail' else 'First'} {len(rows)} alignments{f' in {region}' if region else ''}",
               BAM_COLUMNS, rows, start=start, window=region is None,
               types=[None] * 9 + ["bases", "quality"])
    if end == "tail" and not region:
        look.note("The last alignments, found from the file's last blocks — no index and no "
                  "samtools needed.")
    if region and not rows:
        look.note(f"No alignments in {region}.")
    if f.has_index:
        st = [(name, m) for name, _, m, _ in f.idxstats()[:-1] if m]
        if len(st) >= 2:
            st.sort(key=lambda x: -x[1])
            look.d["blocks"].append({"type": "bars", "title": "Mapped reads per reference", "unit": "reads",
                                     "labels": [a for a, _ in st[:BARS]], "values": [int(b) for _, b in st[:BARS]],
                                     "note": "from the index alone"})
    look.text("Header", hdr[:60], first=1, note=f"the first 60 of {len(hdr):,} lines" if len(hdr) > 60 else None)
    look.table("Reference sequences", ["name", "length"], [[a, b] for a, b in f.references[:50]],
               total=len(f.references), start=0,
               note=f"the first 50 of {len(f.references):,}" if len(f.references) > 50 else None)
    _region_spec(look, f, region)


def look_at(look: Look, f, end: str, n: int, part=None) -> None:
    """Whichever of the three the file is."""
    from geminga.genomics import BamFile
    if isinstance(f, BamFile):
        return bam(look, f, end, n, part)
    if f.conf.kind == "vcf" or f.name.lower().split("?", 1)[0].endswith((".vcf.gz", ".vcf.bgz")):
        return vcf(look, f, end, n, part)
    return intervals(look, f, end, n, part)


def local(look: Look, path: str, end: str, n: int, part=None) -> None:
    """A genomic file on this machine."""
    from geminga.genomics import BgzfError, open_genomic
    try:
        f = open_genomic(path, journal=False)
    except ValueError as e:                         # CRAM, BCF: refused with the reason
        look.fmt("Genomic file", os.path.basename(path), str(e))
        return
    try:
        if not f.__class__.__name__ == "BamFile" and not f.bgzf:
            raise HTTPError(415, "not block-gzipped")
        look_at(look, f, end, n, part)
        st = f.stats()
        look.read(st.get("compressed_bytes", 0))
    except BgzfError as e:
        raise HTTPError(415, str(e))
    finally:
        f.close()
