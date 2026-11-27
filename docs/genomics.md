# Genomic files by region

VCF, BED, GFF and fragment files travel block-gzipped (BGZF) with a tabix index beside them;
BAM files with a BAI or a CSI. The index says which compressed blocks can hold a region's
records, so a region costs a few blocks wherever the file sits — on this disk, or on a server
that answers HTTP Range requests. `geminga.genomics` reads those files and indexes, and writes
the indexes, in plain Python: no htslib, pysam or samtools. On Windows, where pysam does not
install, and on a shared machine where nobody can build htslib, that is the difference between
reading a region and not.

```python
import geminga as g

f = g.open_genomic("calls.vcf.gz")             # or g.open(...), or an https:// or ftp:// URL
f.contigs                                       # ['chr1', 'chr2', …] from the index
f.counts()                                      # records per contig, from the index alone
f.cost("chr7:55,019,017-55,211,628")            # chunks and bytes, before reading any
for line in f.fetch("chr7:55,019,017-55,211,628"):
    ...
f.head(5), f.tail(5)                            # the tail from the last blocks only

b = g.open_genomic("sample.bam")
for r in b.fetch("chr7", 55_019_016, 55_211_628):    # 0-based, half-open, as in pysam
    r.qname, r.pos, r.cigarstring, r.seq, r.qual, r.tags, r.to_sam()
b.idxstats()                                    # samtools idxstats, from the index
b.tail(5)                                       # the last records — no index needed
```

## Coordinates

Region strings are read the way samtools and genome browsers print them, 1-based and
inclusive: `"chr1:1,001-2,000"` is bases 1000 to 1999 counted from 0. `"chr1"` is the whole
contig, `"chr1:5,000-"` runs to its end, and a contig whose name holds a colon (the HLA alleles
of GRCh38) is matched whole first or named in braces: `"{HLA-A*01:01:01:01}:1-500"`. Numbers
given as arguments are 0-based and half-open, as in pysam and BED.

## What a region reads

The reading follows htslib's iterator step for step, because the point is to return exactly
what `tabix` and `samtools view` would:

1. **Bins.** Every bin that can hold a record overlapping the region (the UCSC scheme for TBI
   and BAI; CSI's deeper trees for long contigs).
2. **Bounds.** Chunks ending before the linear index's lower bound for the region's first
   16 kb window are dropped; so are chunks starting after the first bin to the right of the
   region.
3. **Merging.** Chunks inside another are dropped, overlaps trimmed, chunks meeting in one
   compressed block joined.
4. **Overlap.** Each record is placed as htslib places it — a VCF record spans its REF allele
   or its INFO `END`, a BAM record its CIGAR's reference length (one base when unmapped), a
   BED line is 0-based and half-open, a GFF line 1-based and closed — and kept if it overlaps.
   Reading stops at the first record that starts past the region.

`cost(region)` answers before reading: the chunks, the compressed bytes they span (a bound —
htslib's merged bins make it loose) and an estimate of where reading will stop, from the
linear index. On a 3 Mb contig of 40,000 variants, a 50 kb region was planned at 221 KB, the
estimate said 84 KB, and the read took 37 KB.

## Writing indexes

```python
g.bgzip("peaks.bed")                         # -> peaks.bed.gz (block-gzipped)
g.index_tabix("peaks.bed.gz")                # -> .tbi; preset from the name: vcf, bed, gff, sam
g.index_tabix("calls.vcf.gz", csi=True)      # -> .csi, for contigs past 512 Mb
g.index_bam("sample.bam")                    # -> .bai, as samtools index writes it
g.index_bam("sample.bam", csi=True)          # -> .csi
```

The indexes hold what htslib's would: the same bins and chunks, the same linear index and the
same per-contig counts, compared field by field in the tests for VCF (TBI, CSI, CSI with
declared contig lengths), BED, GFF and BAM (BAI, CSI, a 700 Mb contig). Only the order of the
bins in the file differs, because htslib writes them in hash-table order; htslib reads either.
An unsorted file is refused with the line where the order breaks, a gzip file that is not BGZF
with the advice to run `bgzip`.

## Files on a server

A URL is opened in place: the index is read whole (indexes are small), the data with Range
requests. Before a region is read, its chunks' blocks are fetched together — several requests
at once over a kept-alive connection, up to where the linear index says reading will stop.

| on a local server, one region | records | requests | bytes of the file |
|---|---:|---:|---:|
| VCF, 1.4 MB, `chr1:1,000,000-1,100,000` | 117 | 1 | 131 KB (9 %) |
| BAM, 11 MB, `chr2:200,001-260,000` | 511 | 2 | 328 KB (3 %) |

## Tails without reading through

The end of a BGZF file is reachable without its beginning: the reader finds a block boundary
in the file's last kilobytes, checks that the blocks from there inflate and chain to exactly
the end, and decodes only those. For text that gives `tail`. For BAM it gives the last
records too, without an index: from the decoded tail, every offset is tried until well-formed
records — block size, reference ids, name length and its terminating NUL, CIGAR and sequence
lengths — follow one another to exactly the end of the file. The first record found that way
is dropped unless it is needed, so a false start can never be shown.

## Checked against htslib

The suite builds VCF, BED, GFF and BAM files (the BAM with every CIGAR operation, every tag
type, unmapped reads placed by their mates, a reference with no reads and unplaced reads at
the end), then compares with pysam 0.24 (htslib 1.24): the indexes field by field, every
region's records (SAM text for BAM), head, tail, and `idxstats`. Without pysam the same files
are checked against a brute-force reading of htslib's overlap rules, so the module is tested
on machines where htslib is not installed. On the development machine, 400 random VCF regions
(394,000 records) and 600 BAM regions (660,000 records) came back identical to pysam's.

## Speed, and what is not here

It is Python, and three to seven times slower than htslib depending on the task:

| Task | GEMINGA | pysam (htslib) |
|---|---|---|
| 400 VCF regions, 394,000 records | 1.1 s | 0.35 s |
| A whole paired-end BAM, 48,000 records | 0.39 s | 0.09 s |
| The same as SAM text | 0.69 s | 0.11 s |
| A whole two-sample VCF, 26,000 lines | 0.23 s | 0.03 s |

A single small region pays for opening the file and reading its index: 57 ms against 5 ms for
a 29 Mb region of a BAM with a 2 MB index. Indexing a 63,000-line VCF takes 0.26 s. That is fine
for looking at regions and indexing what htslib is not there to index; for whole-genome passes,
use htslib.

Not read: **CRAM** (its reads are compressed against the reference genome) and **BCF records**
(binary VCF: its CSI index is read, its typed records are not decoded). Both are refused with
the reason and the command that converts them.
