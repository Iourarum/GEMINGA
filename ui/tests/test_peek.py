"""Looking inside datasets: what a head and a tail show for every kind, checked against the data
itself, and that only what is shown is read — locally, and where a file sits on a server."""
from __future__ import annotations

import gzip
import json
import os

import numpy as np
import pytest

import peekdata
from geminga_ui.fsaccess import Roots
from geminga_ui.peek import MAX_N, peek
from geminga_ui.web import HTTPError


class _S:
    def __init__(self, root):
        self.roots = Roots([root])


@pytest.fixture(scope="module")
def pk(peek_dir):
    return peek_dir


@pytest.fixture(scope="module")
def s(data_dir):
    return _S(data_dir)


def blocks(d, kind):
    return [b for b in d["blocks"] if b["type"] == kind]


def fact(d, label):
    return dict((k, v) for k, v in d["facts"]).get(label)


def corner_ok(block, dense_rows, names):
    """Every value a matrix corner shows equals the data's, and the totals are the rows' sums."""
    cols = [names.index(c) for c in block["cols"]]
    for i, row in enumerate(block["values"]):
        assert row == [dense_rows[i][j] for j in cols]
    if "total" in block["extra"]:
        assert block["extra"]["total"] == pytest.approx([float(np.sum(r)) for r in dense_rows])


# ---------------------------------------------------------------------------------------------
# single cell
# ---------------------------------------------------------------------------------------------

def test_a_cite_seq_10x_matrix_shows_genes_antibodies_and_guides_apart(s, pk):
    M, names, types = peekdata.write_tenx_cite(os.path.join(pk, "cite_10x.h5"))
    for end in ("head", "tail"):
        d = peek(s, os.path.join(pk, "cite_10x.h5"), end, 7)
        assert d["format"].startswith("10x Genomics HDF5")
        assert "antibodies (CITE-seq)" in d["title"] and "guides (CRISPR)" in d["title"]
        mats = blocks(d, "matrix")
        assert [m["title"].split(":")[0] for m in mats] == ["Gene Expression", "Antibody Capture", "CRISPR Guide Capture"]
        cells = range(7) if end == "head" else range(M.shape[1] - 7, M.shape[1])
        for m, t in zip(mats, ("Gene Expression", "Antibody Capture", "CRISPR Guide Capture")):
            keep = [i for i, x in enumerate(types) if x == t]
            sub_names = [names[i] for i in keep]
            rows = [[int(M[i, c]) for i in keep] for c in cells]
            corner_ok(m, rows, sub_names)
            assert all(c in sub_names for c in m["cols"])        # never a gene among the antibodies
            assert m["start"] == cells[0]
        assert fact(d, "Antibody Capture") == "6" and fact(d, "CRISPR Guide Capture") == "3"
        assert fact(d, "Values") == "whole numbers: counts"
        feats = [b for b in blocks(d, "table") if b["title"].startswith("Antibody Capture")][0]
        assert "pattern" in feats["columns"]


def test_an_h5ad_shows_its_cells_genes_and_a_true_corner_of_x(s, data_dir):
    import anndata as ad
    path = os.path.join(data_dir, "sc.h5ad")
    a = ad.read_h5ad(path)
    X = a.X.toarray()
    for end, rows in (("head", range(0, 5)), ("tail", range(595, 600))):
        d = peek(s, path, end, 5)
        assert d["title"] == "AnnData: 600 cells × 80 genes"
        m = blocks(d, "matrix")[0]
        assert m["rows"] == [a.obs_names[i] for i in rows]
        corner_ok(m, [[float(v) for v in X[i]] for i in rows], list(a.var_names))
        # the genes shown are the ones with most counts in these cells
        sums = X[list(rows)].sum(0)
        top = sorted(sums, reverse=True)[:len(m["cols"])]
        assert sorted((sums[list(a.var_names).index(c)] for c in m["cols"]), reverse=True) == pytest.approx(top)
        assert m["extra"]["genes"] == [int((X[i] > 0).sum()) for i in rows]
        cells = [b for b in blocks(d, "table") if b["title"].startswith("The cells")][0]
        assert cells["index"] == [a.obs_names[i] for i in rows]


def test_a_matrix_stored_gene_by_gene_is_read_right(s, pk):
    import anndata as ad
    path = os.path.join(pk, "csc.h5ad")
    a = ad.read_h5ad(path)
    X = a.X.toarray()
    d = peek(s, path, "tail", 4)
    assert "by gene (CSC)" in fact(d, "X stored")
    m = blocks(d, "matrix")[0]
    corner_ok(m, [[float(v) for v in X[i]] for i in range(296, 300)], list(a.var_names))


def test_cite_seq_in_one_h5ad_and_in_obsm(s, pk):
    d = peek(s, os.path.join(pk, "cite.h5ad"), "head", 5)
    assert d["title"] == "AnnData: 400 cells × 72 features (60 genes, 12 antibodies)"
    mats = blocks(d, "matrix")
    assert [m["title"].split(":")[0] for m in mats] == ["Gene Expression", "Antibody Capture"]
    assert all(c.endswith("_TotalSeqB") for c in mats[1]["cols"])
    assert any(b["type"] == "image" and "embedding" in b["title"] for b in d["blocks"])
    assert d["parts"]["options"] == ["X", "layers/counts"]
    d2 = peek(s, os.path.join(pk, "totalvi.h5ad"), "head", 5)
    prot = [m for m in blocks(d2, "matrix") if m["title"].startswith("Antibodies (obsm/protein_expression)")][0]
    assert prot["rows"] == [f"cell{i}" for i in range(5)] and set(prot["cols"]) <= {"CD3", "CD4", "CD8", "CD19", "CD14", "CD56"}


def test_a_spatial_h5ad_shows_its_slide_and_its_spots(s, pk):
    d = peek(s, os.path.join(pk, "visium_scanpy.h5ad"), "head", 5)
    assert "log values" in fact(d, "Values")
    imgs = blocks(d, "image")
    assert any(b["mode"] == "rgb" and "uns/spatial" in b["title"] for b in imgs)
    assert any(b["mode"] == "density" and "obsm/spatial" in b["title"] for b in imgs)
    d2 = peek(s, os.path.join(pk, "visium_scanpy.h5ad"), "head", 5, part="layers/counts")
    assert fact(d2, "Values") == "whole numbers: counts"


def test_mudata_loom_and_seurat(s, pk):
    d = peek(s, os.path.join(pk, "pbmc_cite.h5mu"), "head", 5)
    assert d["format"] == "MuData (h5mu)" and d["parts"]["options"] == ["rna", "prot"]
    titles = [m["title"] for m in blocks(d, "matrix")]
    assert titles[0].startswith("rna: X") and "antibodies" in titles[1]
    d = peek(s, os.path.join(pk, "pbmc_cite.h5mu"), "head", 5, part="prot")
    assert d["parts"]["value"] == "prot"
    import h5py
    with h5py.File(os.path.join(pk, "velocity.loom")) as f:
        M = f["matrix"][:]
        genes = [x.decode() for x in f["row_attrs/Gene"][:]]
    d = peek(s, os.path.join(pk, "velocity.loom"), "tail", 3)
    corner_ok(blocks(d, "matrix")[0], [[float(v) for v in M[:, c]] for c in range(177, 180)], genes)
    d = peek(s, os.path.join(pk, "pbmc.h5seurat"), "head", 4)
    assert d["format"] == "Seurat (h5Seurat)"
    md = [b for b in blocks(d, "table") if "meta.data" in b["title"]][0]
    assert md["columns"] == ["nCount_RNA", "nFeature_RNA", "orig.ident"]
    assert set(r[2] for r in md["rows"]) <= {"ctrl", "stim"}


# ---------------------------------------------------------------------------------------------
# spatial
# ---------------------------------------------------------------------------------------------

def test_a_gef_shows_its_records_its_levels_and_the_tissue(s, data_dir):
    import h5py
    path = os.path.join(data_dir, "chip.gef")
    with h5py.File(path) as f:
        exp = f["geneExp/bin1/expression"][:]
        gene = f["geneExp/bin1/gene"][:]
    for end, sl in (("head", slice(0, 6)), ("tail", slice(len(exp) - 6, len(exp)))):
        d = peek(s, path, end, 6)
        assert d["format"] == "Stereo-seq GEF"
        rec = [b for b in blocks(d, "table") if b["title"].startswith("Bin 1:")][0]
        assert [r[1:] for r in rec["rows"]] == [[int(x), int(y), int(c)] for x, y, c in exp[sl]]
        want = gene[0]["gene"].decode() if end == "head" else gene[-1]["gene"].decode()
        assert {r[0] for r in rec["rows"]} == {want}
        assert any(b["type"] == "image" and b["mode"] == "density" for b in d["blocks"])
        assert d["parts"]["options"] == ["bin1", "bin10", "bin50", "bin100"]
        assert d["read_bytes"] > 0
    d = peek(s, path, "head", 3, part="bin50")
    assert any(b["title"].startswith("Bin 50:") for b in blocks(d, "table"))


def test_a_look_reads_a_slice_of_a_large_file(s, pk):
    big = os.path.join(pk, "big.gef")
    d = peek(s, big, "head", 10)
    assert 0 < d["read_bytes"] < os.path.getsize(big) / 3


def test_a_cell_bin_gef(s, pk):
    d = peek(s, os.path.join(pk, "brain.cellbin.gef"), "head", 5)
    assert d["title"] == "Stereo-seq cells: 500 cells × 30 genes"
    m = blocks(d, "matrix")[0]
    assert m["rows"] == ["0", "1", "2", "3", "4"] and all(c.startswith("Gene") for c in m["cols"])
    import h5py
    with h5py.File(os.path.join(pk, "brain.cellbin.gef")) as f:
        cell = f["cellBin/cell"][:5]
    assert m["extra"]["total"] == pytest.approx([float(c["expCount"]) for c in cell])
    assert any(b["type"] == "image" for b in d["blocks"])


def test_a_visium_slide_and_visium_hd_bins(s, data_dir, pk):
    d = peek(s, os.path.join(data_dir, "slide"), "head", 5)
    assert d["format"] == "Visium" and fact(d, "Spots") == "280"
    assert any(b["type"] == "image" and b["mode"] == "rgb" and "spots" in b["title"] for b in d["blocks"])
    m = blocks(d, "matrix")[0]
    assert set(m["cols"]) <= {"Sox2", "Gfap", "Actb"}
    d = peek(s, os.path.join(pk, "visium_hd"), "head", 5)
    assert d["format"] == "Visium HD" and d["parts"]["options"] == ["2 µm", "8 µm", "16 µm"] and d["parts"]["value"] == "8 µm"
    d16 = peek(s, os.path.join(pk, "visium_hd"), "head", 5, part="16 µm")
    assert d16["parts"]["value"] == "16 µm" and fact(d16, "Spots") == "100"


def test_a_xenium_run(s, pk):
    d = peek(s, os.path.join(pk, "xenium_run"), "tail", 4)
    assert d["format"] == "Xenium" and fact(d, "Transcripts") == "3,000"
    tx = [b for b in blocks(d, "table") if b["title"].startswith("Transcripts")][0]
    assert [r[0] for r in tx["rows"]] == [2996, 2997, 2998, 2999] and tx["start"] == 2996


def test_a_gem_file(s, data_dir, pk):
    p = os.path.join(pk, "mini.gem")
    with open(p, "w") as fh:
        fh.write("#FileFormat=GEMv0.1\n#SortedBy=None\n#BinSize=1\n#Stereo-seqChip=A01\n#OffsetX=0\n#OffsetY=0\n")
        fh.write("geneID\tx\ty\tMIDCount\n")
        for i in range(50):
            fh.write(f"G{i % 7}\t{i}\t{2 * i}\t{1 + i % 3}\n")
    d = peek(s, p, "tail", 3)
    assert d["format"] == "Stereo-seq GEM" and fact(d, "Chip") == "A01"
    t = [b for b in blocks(d, "table") if b["columns"] == ["geneID", "x", "y", "MIDCount"]][0]
    assert t["rows"] == [["G5", 47, 94, 3], ["G6", 48, 96, 1], ["G0", 49, 98, 2]]


# ---------------------------------------------------------------------------------------------
# tables, text, reads, genomics
# ---------------------------------------------------------------------------------------------

def test_parquet_head_and_tail_come_from_the_end_row_groups(s, data_dir, pk):
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(data_dir, "qc.parquet")).to_pylist()
    d = peek(s, os.path.join(data_dir, "qc.parquet"), "tail", 5)
    tb = blocks(d, "table")[0]
    assert tb["start"] == len(t) - 5 and tb["rows"][-1][0] == t[-1]["cell"]
    rng = np.random.default_rng(0)
    big = os.path.join(pk, "big.parquet")
    pq.write_table(pa.table({"i": np.arange(400_000), "x": rng.random(400_000), "s": rng.choice(["a", "b", "c"], 400_000)}),
                   big, row_group_size=20_000)
    for end in ("head", "tail"):
        d = peek(s, big, end, 5)
        assert blocks(d, "table")[0]["rows"][0][0] == (0 if end == "head" else 399_995)
        assert d["read_bytes"] < os.path.getsize(big) / 4


def test_text_tables_plain_and_gzipped(s, pk):
    rows = [f"r{i},{i},{i * 0.5}" for i in range(5000)]
    p = os.path.join(pk, "big.csv")
    with open(p, "w") as fh:
        fh.write("name,n,x\n" + "\n".join(rows) + "\n")
    with gzip.open(p + ".gz", "wt") as fh:
        fh.write("name,n,x\n" + "\n".join(rows) + "\n")
    for path in (p, p + ".gz"):
        d = peek(s, path, "head", 3)
        tb = blocks(d, "table")[0]
        assert tb["columns"] == ["name", "n", "x"] and tb["rows"][0] == ["r0", 0, 0]
        assert tb["types"] == ["text", "integer", "number"]
        d = peek(s, path, "tail", 2)
        assert blocks(d, "table")[0]["rows"] == [["r4998", 4998, 2499], ["r4999", 4999, 2499.5]]
    d = peek(s, p, "tail", 2)
    assert d["read_bytes"] < os.path.getsize(p)          # a plain tail reads backwards from the end


def test_the_end_of_a_large_gzip_is_refused_not_read(s, pk, monkeypatch):
    import geminga_ui.peek as P
    import geminga_ui.peek.text as T
    monkeypatch.setattr(T, "TAIL_GZ_LIMIT", 1000)
    monkeypatch.setattr(P, "TAIL_GZ_LIMIT", 1000)
    with pytest.raises(HTTPError) as e:
        peek(s, os.path.join(pk, "big.csv.gz"), "tail", 2)
    assert e.value.status == 413 and "from the start" in e.value.message


def test_vcf_bgzipped_tail_reads_only_its_last_blocks(s, pk):
    d = peek(s, os.path.join(pk, "calls.vcf.gz"), "tail", 3)
    assert d["format"] == "VCF variants" and fact(d, "Samples") == "NA12878, NA12891"
    plain = peek(s, os.path.join(pk, "calls.vcf"), "tail", 3)
    assert blocks(d, "table")[0]["rows"] == blocks(plain, "table")[0]["rows"]
    assert any("block-gzipped" in n for n in d["notes"])


def test_bam_sam_bed_gtf(s, pk):
    d = peek(s, os.path.join(pk, "aligned.bam"), "head", 4)
    assert d["format"] == "BAM alignments" and fact(d, "Sorted") == "coordinate"
    aln = blocks(d, "table")[0]
    assert aln["columns"][:6] == ["qname", "flag", "rname", "pos", "mapq", "cigar"]
    assert [r[0] for r in aln["rows"]] == ["read0", "read1", "read2", "read3"] and aln["rows"][0][5] == "50M"
    assert aln["rows"][0][2] == "chr1" and len(aln["rows"][0][9]) == 50
    d = peek(s, os.path.join(pk, "aligned.sam"), "tail", 2)
    assert d["format"] == "SAM alignments" and blocks(d, "table")[0]["rows"][-1][0] == "read49"
    d = peek(s, os.path.join(pk, "peaks.bed"), "head", 2)
    assert d["format"] == "BED intervals" and blocks(d, "table")[0]["columns"][:3] == ["chrom", "start", "end"]
    d = peek(s, os.path.join(pk, "genes.gtf"), "head", 2)
    assert d["format"] == "GTF annotation"


def test_reads_head_and_tail(s, data_dir):
    d = peek(s, os.path.join(data_dir, "reads.fastq"), "head", 3)
    recs = blocks(d, "records")[0]["records"]
    assert [r["name"] for r in recs] == ["r0", "r1", "r2"] and recs[0]["length"] == 60
    d = peek(s, os.path.join(data_dir, "reads.fastq"), "tail", 2)
    assert [r["name"] for r in blocks(d, "records")[0]["records"]] == ["r2998", "r2999"]


def test_excel_sheets_numpy_and_json(s, pk):
    p = os.path.join(pk, "datasets_of_interest.xlsx")
    d = peek(s, p, "head", 3)
    assert d["parts"]["options"] == ["Datasets", "Later"]
    assert blocks(d, "table")[0]["columns"][:4] == ["Title", "Assay", "Organism", "Accession"]
    d = peek(s, p, "head", 3, part="Later")
    assert blocks(d, "table")[0]["rows"] == [["Spinal cord injury", "GSE162610"]]
    d = peek(s, os.path.join(pk, "embedding.npy"), "tail", 2)
    arr = np.load(os.path.join(pk, "embedding.npy"))
    assert np.allclose(np.asarray(blocks(d, "matrix")[0]["values"]), arr[-2:], rtol=1e-5)
    np.save(os.path.join(pk, "objects.npy"), np.asarray([{"a": 1}], dtype=object), allow_pickle=True)
    d = peek(s, os.path.join(pk, "objects.npy"), "head", 2)
    assert not d["blocks"] and any("not opened here" in n for n in d["notes"])
    d = peek(s, os.path.join(pk, "arrays.npz"), "head", 2)
    assert {i["name"] for i in blocks(d, "keys")[0]["items"]} == {"coords", "labels"}


# ---------------------------------------------------------------------------------------------
# pictures, volumes, folders
# ---------------------------------------------------------------------------------------------

def test_a_tiff_and_its_pixel_corners(s, data_dir):
    import tifffile
    p = os.path.join(data_dir, "tissue.tif")
    img = tifffile.imread(p)
    d = peek(s, p, "head", 5)
    assert blocks(d, "image")[0]["shape"][:2] and blocks(d, "matrix")[0]["values"] == img[:8, :8].tolist()
    d = peek(s, p, "tail", 5)
    assert blocks(d, "matrix")[0]["values"] == img[-8:, -8:].tolist()


def test_ome_zarr_channels_and_anndata_zarr(s, pk):
    d = peek(s, os.path.join(pk, "codex.ome.zarr"), "head", 5)
    assert d["format"] == "OME-Zarr image" and d["parts"]["options"] == ["all", "DAPI", "CD3", "CD20"]
    assert blocks(d, "image")[0]["mode"] == "rgb"
    d = peek(s, os.path.join(pk, "codex.ome.zarr"), "head", 5, part="CD3")
    assert blocks(d, "image")[0]["mode"] == "grey"
    d = peek(s, os.path.join(pk, "sc.zarr"), "head", 5)
    assert d["format"] == "AnnData (zarr)" and blocks(d, "matrix")
    d = peek(s, os.path.join(pk, "xenium_sdata.zarr"), "head", 5)
    assert d["format"] == "SpatialData (zarr)"
    assert any(b["title"].startswith("tables/table") for b in d["blocks"]) and any(b["title"].startswith("points/") for b in d["blocks"])


def test_a_volume_shows_three_planes_and_its_slices(s, data_dir):
    import nibabel as nib
    p = os.path.join(data_dir, "brain.nii.gz")
    vol = np.asarray(nib.load(p).dataobj)                    # x, y, z
    d = peek(s, p, "head", 3)
    imgs = blocks(d, "image")
    assert imgs[0]["title"] == "Through the middle" and "axial" in (imgs[0]["caption"] or "")
    rows = blocks(d, "table")[0]["rows"]
    assert [r[0] for r in rows] == [0, 1, 2]
    assert rows[0][3] == pytest.approx(float(vol[:, :, 0].max()), rel=1e-5)


def test_folders_and_bundles(s, data_dir):
    d = peek(s, data_dir, "head", 50)
    names = [e["name"] for e in blocks(d, "files")[0]["entries"]]
    assert "slide/" in names and "chip.gef" in names


def test_bad_requests(s, data_dir):
    with pytest.raises(HTTPError) as e:
        peek(s, os.path.join(data_dir, "chip.gef"), "middle", 5)
    assert e.value.status == 400
    with pytest.raises(HTTPError) as e:
        peek(s, "/etc/passwd", "head", 5)
    assert e.value.status == 403
    d = peek(s, os.path.join(data_dir, "chip.gef"), "head", 10_000)
    assert d["n"] == MAX_N


# ---------------------------------------------------------------------------------------------
# where a file sits
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def remote(data_dir, pk):
    import rangeserver
    srv, base = rangeserver.serve(data_dir)
    yield base
    srv.shutdown()


def strip(d):
    return [(b["type"], b["title"], b.get("rows") or b.get("values") or b.get("records")) for b in d["blocks"]]


@pytest.mark.parametrize("rel,end", [("sc.h5ad", "head"), ("peek/cite_10x.h5", "tail"), ("chip.gef", "head"),
                                     ("qc.parquet", "tail"), ("peek/calls.vcf.gz", "tail"), ("peek/big.csv", "tail"),
                                     ("reads.fastq", "head"), ("peek/aligned.bam", "head")])
def test_a_remote_look_shows_what_a_local_one_does(s, data_dir, remote, rel, end):
    local = peek(s, os.path.join(data_dir, rel), end, 4)
    there = peek(s, f"{remote}/{rel}", end, 4)
    assert there["remote"] and there["format"] == local["format"]
    want = [b for b in strip(local) if b[0] != "image"]
    got = [b for b in strip(there) if b[0] != "image"]
    assert got == want
    assert any("nothing downloaded" in n for n in there["notes"])


def test_a_remote_look_reads_a_slice_of_a_large_file(s, pk, remote):
    import rangeserver
    before = rangeserver.SERVED["bytes"]
    d = peek(s, f"{remote}/peek/big.gef", "head", 4)
    sent = rangeserver.SERVED["bytes"] - before
    assert d["read_bytes"] == sent < os.path.getsize(os.path.join(pk, "big.gef")) / 3


def test_the_remote_end_of_a_plain_gzip_is_refused(s, remote, pk):
    # small enough to come whole with its head: its end is known
    d = peek(s, f"{remote}/peek/big.csv.gz", "tail", 2)
    assert blocks(d, "table")[0]["rows"] == [["r4998", 4998, 2499], ["r4999", 4999, 2499.5]]
    # larger than a head, and one gzip stream: its end cannot be reached without all of it
    rng = np.random.default_rng(3)
    with gzip.open(os.path.join(pk, "noise.tsv.gz"), "wt") as fh:
        fh.write("a\tb\n")
        for i in range(60_000):
            fh.write(f"{rng.bytes(16).hex()}\t{i}\n")
    assert os.path.getsize(os.path.join(pk, "noise.tsv.gz")) > (1 << 20)
    with pytest.raises(HTTPError) as e:
        peek(s, f"{remote}/peek/noise.tsv.gz", "tail", 3)
    assert e.value.status == 413
    d = peek(s, f"{remote}/peek/noise.tsv.gz", "head", 3)
    assert blocks(d, "table")[0]["columns"] == ["a", "b"] and blocks(d, "table")[0]["rows"][0][1] == 0


# ---------------------------------------------------------------------------------------------
# geminga-peek, in a terminal
# ---------------------------------------------------------------------------------------------

def test_the_terminal_head_and_tail(pk, data_dir, capsys):
    from geminga_ui.peek.cli import main
    assert main([os.path.join(pk, "cite_10x.h5"), "-n", "3"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("10x matrix: 120 cells") and "Antibody Capture: first 3 cells" in out and "total" in out
    assert main([os.path.join(data_dir, "reads.fastq"), "-t", "-n", "2"]) == 0
    out = capsys.readouterr().out
    assert "r2999" in out and "quality: mean" in out
    assert main([os.path.join(pk, "pbmc_cite.h5mu"), "--part", "prot", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["parts"]["value"] == "prot"
    assert main([os.path.join(pk, "nope.h5ad")]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_a_look_does_not_read_link_local_addresses_or_other_schemes(s):
    with pytest.raises(HTTPError) as e:
        peek(s, "http://169.254.169.254/latest/meta-data/", "head", 3)
    assert e.value.status == 403
    with pytest.raises(HTTPError) as e:
        peek(s, "file:///etc/passwd", "head", 3)
    assert e.value.status == 400


def test_the_terminal_command_piped_into_head_ends_quietly(data_dir):
    import subprocess
    import sys
    p = subprocess.run(f'"{sys.executable}" -m geminga_ui.peek "{os.path.join(data_dir, "reads.fastq")}" -n 200 | head -2',
                       shell=True, capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__)))
    assert p.stdout.startswith("FASTQ reads") and "Traceback" not in p.stderr, p.stderr
