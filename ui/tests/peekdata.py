"""Small datasets of the kinds a look inside has to recognise, written here so nothing is
downloaded: single-cell (AnnData with CITE-seq antibodies, CSC and dense, MuData, Loom,
h5Seurat), spatial (a Stereo-seq cell-bin GEF, Visium HD), Zarr (AnnData, OME-Zarr, a
SpatialData folder), genomics text (VCF, block-gzipped VCF, BAM, SAM, BED, GTF), NumPy and an
Excel inventory of datasets.

`write_all(root)` writes every one and returns their paths by name.
"""
from __future__ import annotations

import json
import os
import struct
import zlib

import numpy as np


# ---------------------------------------------------------------------------------------------
# BGZF, for VCF.gz and BAM
# ---------------------------------------------------------------------------------------------

def _bgzf_block(data: bytes) -> bytes:
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    cdata = c.compress(data) + c.flush()
    bsize = len(cdata) + 25
    head = b"\x1f\x8b\x08\x04" + b"\x00\x00\x00\x00" + b"\x00\xff" + struct.pack("<H", 6) + b"BC" + \
        struct.pack("<HH", 2, bsize)
    return head + cdata + struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data))


def write_bgzf(path: str, data: bytes, block: int = 60000) -> str:
    with open(path, "wb") as fh:
        for i in range(0, len(data), block):
            fh.write(_bgzf_block(data[i:i + block]))
        fh.write(_bgzf_block(b""))                         # the EOF marker block
    return path


# ---------------------------------------------------------------------------------------------
# Single-cell
# ---------------------------------------------------------------------------------------------

def _counts(rng, n_cells, n_genes, density=0.08):
    import scipy.sparse as sp
    X = sp.random(n_cells, n_genes, density=density, format="csr", random_state=int(rng.integers(1 << 30)),
                  dtype=np.float32)
    X.data = np.round(X.data * 12) + 1
    return X


def write_cite_h5ad(path, n_cells=400, n_genes=60, n_adt=12, seed=1):
    """A CITE-seq file read with gex_only=False: genes and antibodies in one X, told apart by
    var['feature_types']."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    G = _counts(rng, n_cells, n_genes)
    A = sp.csr_matrix(rng.poisson(30, (n_cells, n_adt)).astype(np.float32))
    X = sp.hstack([G, A]).tocsr()
    names = [f"GENE{i:03d}" for i in range(n_genes)] + [f"CD{c}_TotalSeqB" for c in
                                                        (3, 4, 8, 14, 16, 19, 25, 45, 56, 127, 197, 279)][:n_adt]
    var = pd.DataFrame({"gene_ids": [f"ENSG{i:011d}" for i in range(n_genes)] + [f"ADT{i}" for i in range(n_adt)],
                        "feature_types": pd.Categorical(["Gene Expression"] * n_genes + ["Antibody Capture"] * n_adt)},
                       index=names)
    obs = pd.DataFrame({"sample": pd.Categorical(rng.choice(["donor1", "donor2"], n_cells)),
                        "n_counts": np.asarray(X.sum(1)).ravel()}, index=[f"AAAC{i:06d}-1" for i in range(n_cells)])
    a = ad.AnnData(X=X, obs=obs, var=var)
    a.obsm["X_umap"] = rng.normal(size=(n_cells, 2)).astype(np.float32) + np.where(
        obs["sample"].to_numpy()[:, None] == "donor1", 3, -3)
    a.layers["counts"] = X.copy()
    a.write_h5ad(path)
    return path


def write_spatial_h5ad(path, side=30, seed=2):
    """A Visium slide read by scanpy: obsm['spatial'], the image in uns['spatial'], log values
    in a dense X and raw counts in a layer."""
    import anndata as ad
    import pandas as pd
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:side, 0:side]
    keep = (yy - side / 2) ** 2 + (xx - side / 2) ** 2 < (side / 2.2) ** 2
    pts = np.stack([xx[keep] * 40 + 100.0, yy[keep] * 40 + 100.0], 1)
    n = len(pts)
    counts = rng.poisson(3, (n, 25)).astype(np.float32)
    X = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4).astype(np.float32)
    obs = pd.DataFrame({"in_tissue": np.ones(n, int), "cluster": pd.Categorical(rng.choice(list("ABC"), n))},
                       index=[f"SPOT{i:04d}-1" for i in range(n)])
    a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"Gene{i}" for i in range(25)]))
    a.layers["counts"] = counts
    a.obsm["spatial"] = pts
    img = np.zeros((140, 140, 3), np.float32)
    img[..., 0], img[..., 1], img[..., 2] = 0.9, 0.75, 0.85
    cy, cx = np.mgrid[0:140, 0:140]
    img[((cy - 70) ** 2 + (cx - 70) ** 2) < 55 ** 2] = (0.75, 0.45, 0.65)
    a.uns["spatial"] = {"slide1": {"images": {"lowres": img},
                                   "scalefactors": {"tissue_lowres_scalef": 0.1, "spot_diameter_fullres": 30.0}}}
    a.write_h5ad(path)
    return path


def write_csc_h5ad(path, seed=3):
    import anndata as ad
    rng = np.random.default_rng(seed)
    X = _counts(rng, 300, 50).tocsc()
    a = ad.AnnData(X=X)
    a.obs_names = [f"c{i}" for i in range(300)]
    a.var_names = [f"g{i}" for i in range(50)]
    a.write_h5ad(path)
    return path


def write_protein_h5ad(path, seed=4):
    """Antibodies kept beside the genes, as scvi-tools does: obsm['protein_expression']."""
    import anndata as ad
    import pandas as pd
    rng = np.random.default_rng(seed)
    a = ad.AnnData(X=_counts(rng, 200, 40))
    a.obs_names = [f"cell{i}" for i in range(200)]
    a.var_names = [f"G{i}" for i in range(40)]
    a.obsm["protein_expression"] = pd.DataFrame(rng.poisson(50, (200, 6)), index=a.obs_names,
                                                columns=["CD3", "CD4", "CD8", "CD19", "CD14", "CD56"])
    a.write_h5ad(path)
    return path


def write_h5mu(path, seed=5):
    """MuData's layout, written with anndata alone: an AnnData per modality under mod/."""
    import anndata as ad
    import h5py
    import pandas as pd
    from anndata.io import write_elem
    rng = np.random.default_rng(seed)
    cells = [f"BC{i:05d}-1" for i in range(250)]
    rna = ad.AnnData(X=_counts(rng, 250, 80), obs=pd.DataFrame(index=cells),
                     var=pd.DataFrame(index=[f"GENE{i}" for i in range(80)]))
    prot = ad.AnnData(X=rng.poisson(40, (250, 8)).astype(np.float32), obs=pd.DataFrame(index=cells),
                      var=pd.DataFrame(index=["CD3", "CD4", "CD8a", "CD14", "CD16", "CD19", "CD45RA", "CD45RO"]))
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "MuData"
        f.attrs["encoding-version"] = "0.1.0"
        mod = f.create_group("mod")
        write_elem(mod, "rna", rna)
        write_elem(mod, "prot", prot)
        mod.attrs["mod-order"] = np.asarray(["rna", "prot"], dtype=object).astype("S")
        write_elem(f, "obs", pd.DataFrame({"donor": pd.Categorical(rng.choice(["d1", "d2"], 250))}, index=cells))
        write_elem(f, "var", pd.DataFrame(index=[f"GENE{i}" for i in range(80)] + list(prot.var_names)))
    return path


def write_loom(path, seed=6):
    import h5py
    rng = np.random.default_rng(seed)
    M = rng.poisson(0.4, (70, 180)).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("matrix", data=M, chunks=(16, 16))
        ra = f.create_group("row_attrs")
        ra.create_dataset("Gene", data=np.asarray([f"Gene{i}".encode() for i in range(70)]))
        ca = f.create_group("col_attrs")
        ca.create_dataset("CellID", data=np.asarray([f"cell_{i}".encode() for i in range(180)]))
        ca.create_dataset("Clusters", data=rng.integers(0, 4, 180))
        lay = f.create_group("layers")
        lay.create_dataset("spliced", data=(M * 0.7).round().astype(np.float32))
        f.attrs["LOOM_SPEC_VERSION"] = "3.0.0"
    return path


def write_h5seurat(path, seed=7):
    """SeuratDisk's layout: cell.names, meta.data with a factor, an assay's counts as a
    dgCMatrix (stored by cell), and a UMAP."""
    import h5py
    rng = np.random.default_rng(seed)
    X = _counts(rng, 150, 40)                                   # cells × genes, CSR = genes × cells CSC
    with h5py.File(path, "w") as f:
        f.attrs["active.assay"] = np.asarray([b"RNA"])
        f.attrs["project"] = np.asarray([b"demo"])
        f.attrs["version"] = np.asarray([b"4.0.0"])
        f.create_dataset("cell.names", data=np.asarray([f"cell{i}".encode() for i in range(150)]))
        md = f.create_group("meta.data")
        md.create_dataset("nCount_RNA", data=np.asarray(X.sum(1)).ravel())
        md.create_dataset("nFeature_RNA", data=np.diff(X.indptr).astype(np.int32))
        oi = md.create_group("orig.ident")
        oi.create_dataset("levels", data=np.asarray([b"ctrl", b"stim"]))
        oi.create_dataset("values", data=rng.integers(1, 3, 150).astype(np.int32))
        rna = f.create_group("assays").create_group("RNA")
        rna.create_dataset("features", data=np.asarray([f"GENE{i}".encode() for i in range(40)]))
        c = rna.create_group("counts")
        c.create_dataset("data", data=X.data)
        c.create_dataset("indices", data=X.indices)
        c.create_dataset("indptr", data=X.indptr)
        c.attrs["dims"] = np.asarray([40, 150], np.int32)
        red = f.create_group("reductions").create_group("umap")
        red.create_dataset("cell.embeddings", data=rng.normal(size=(150, 2)))
    return path


def write_tenx_cite(path, n_cells=120, seed=14):
    """A Cell Ranger 3+ matrix with gene expression, CITE-seq antibodies and CRISPR guides:
    one matrix, the feature types telling them apart. Returns the dense matrix (features ×
    cells) and the feature names, for checking what a look shows."""
    import h5py
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    genes = [f"GENE{i:03d}" for i in range(50)]
    adts = ["CD3_TotalSeqB", "CD4_TotalSeqB", "CD8a_TotalSeqB", "CD14_TotalSeqB", "CD19_TotalSeqB", "CD56_TotalSeqB"]
    guides = ["sgTP53_1", "sgTP53_2", "sgNTC_1"]
    names = genes + adts + guides
    types = ["Gene Expression"] * len(genes) + ["Antibody Capture"] * len(adts) + ["CRISPR Guide Capture"] * len(guides)
    G = (rng.random((len(genes), n_cells)) < 0.1) * rng.integers(1, 12, (len(genes), n_cells))
    A = rng.poisson(30, (len(adts), n_cells))
    C = np.zeros((len(guides), n_cells), int)
    C[rng.integers(0, len(guides), n_cells), np.arange(n_cells)] = rng.integers(20, 60, n_cells)
    M = np.vstack([G, A, C]).astype(np.int32)
    X = sp.csc_matrix(M)
    with h5py.File(path, "w") as f:
        f.attrs["chemistry_description"] = "Single Cell 3' v3"
        m = f.create_group("matrix")
        m.create_dataset("data", data=X.data)
        m.create_dataset("indices", data=X.indices.astype(np.int64))
        m.create_dataset("indptr", data=X.indptr.astype(np.int64))
        m.create_dataset("shape", data=np.asarray(M.shape, np.int32))
        m.create_dataset("barcodes", data=np.asarray([f"AAACCTG{i:09d}-1".encode() for i in range(n_cells)]))
        ft = m.create_group("features")
        ft.create_dataset("id", data=np.asarray([f"ID{i}".encode() for i in range(len(names))]))
        ft.create_dataset("name", data=np.asarray([x.encode() for x in names]))
        ft.create_dataset("feature_type", data=np.asarray([t.encode() for t in types]))
        ft.create_dataset("genome", data=np.asarray([b"GRCh38"] * len(names)))
        ft.create_dataset("pattern", data=np.asarray([b""] * len(genes) + [b"5PNNNNNNNNNN(BC)"] * (len(adts) + len(guides))))
    return M, names, types


def write_xenium(root, n=3000, seed=15):
    """A Xenium output folder in miniature: the experiment, transcripts and cells."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "experiment.xenium"), "w") as fh:
        json.dump({"run_name": "demo", "region_name": "slice1", "panel_name": "Demo panel", "num_cells": 200,
                   "pixel_size": 0.2125}, fh)
    pq.write_table(pa.table({"transcript_id": np.arange(n, dtype=np.uint64), "cell_id": [f"cell_{i % 200}" for i in range(n)],
                             "feature_name": rng.choice(["EPCAM", "KRT8", "PTPRC", "CD3E"], n),
                             "x_location": rng.random(n).astype(np.float32) * 500, "y_location": rng.random(n).astype(np.float32) * 400,
                             "z_location": rng.random(n).astype(np.float32) * 10, "qv": rng.random(n).astype(np.float32) * 40}),
                   os.path.join(root, "transcripts.parquet"), row_group_size=500)
    pq.write_table(pa.table({"cell_id": [f"cell_{i}" for i in range(200)], "x_centroid": rng.random(200).astype(np.float32) * 500,
                             "y_centroid": rng.random(200).astype(np.float32) * 400, "transcript_counts": rng.integers(5, 40, 200).astype(np.int32)}),
                   os.path.join(root, "cells.parquet"))
    return root


# ---------------------------------------------------------------------------------------------
# Spatial
# ---------------------------------------------------------------------------------------------

def write_cellbin_gef(path, n_cells=500, n_genes=30, seed=8):
    """A Stereo-seq cell-bin GEF: segmented cells, their genes, their counts cell by cell."""
    import h5py
    rng = np.random.default_rng(seed)
    cell = np.zeros(n_cells, [("id", "<u4"), ("x", "<i4"), ("y", "<i4"), ("offset", "<u4"), ("geneCount", "<u2"),
                              ("expCount", "<u2"), ("dnbCount", "<u2"), ("area", "<u2"), ("cellTypeID", "<u2"),
                              ("clusterID", "<u2")])
    exps, off = [], 0
    ang = rng.random(n_cells) * 2 * np.pi
    rad = np.sqrt(rng.random(n_cells)) * 3000
    for i in range(n_cells):
        k = int(rng.integers(3, 12))
        genes = np.sort(rng.choice(n_genes, k, replace=False))
        cnt = rng.integers(1, 9, k)
        e = np.zeros(k, [("geneID", "<u4"), ("count", "<u2")])
        e["geneID"], e["count"] = genes, cnt
        exps.append(e)
        cell[i] = (i, int(5000 + rad[i] * np.cos(ang[i])), int(5000 + rad[i] * np.sin(ang[i])), off, k, int(cnt.sum()),
                   int(cnt.sum() * 2), int(rng.integers(80, 200)), 0, int(rng.integers(0, 5)))
        off += k
    ce = np.concatenate(exps)
    gene = np.zeros(n_genes, [("geneID", "S64"), ("geneName", "S64"), ("offset", "<u4"), ("cellCount", "<u4"),
                              ("expCount", "<u4"), ("maxMIDcount", "<u2")])
    for g in range(n_genes):
        m = ce["geneID"] == g
        gene[g] = (f"ENSMUSG{g:011d}".encode(), f"Gene{g}".encode(), 0, int(m.sum()), int(ce["count"][m].sum()),
                   int(ce["count"][m].max()) if m.any() else 0)
    with h5py.File(path, "w") as f:
        f.attrs["version"] = np.uint32(2)
        cb = f.create_group("cellBin")
        cb.create_dataset("cell", data=cell)
        cb.create_dataset("gene", data=gene)
        cb.create_dataset("cellExp", data=ce)
    return path


def write_visium_hd(root, seed=9):
    """Space Ranger's Visium HD layout in miniature: three bin sizes, each with a 10x matrix,
    tissue_positions.parquet and scale factors; the tissue image beside the 8 µm bins."""
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    rng = np.random.default_rng(seed)
    for um, side in ((2, 80), (8, 20), (16, 10)):
        d = os.path.join(root, "binned_outputs", f"square_{um:03d}um")
        os.makedirs(os.path.join(d, "spatial"), exist_ok=True)
        n = side * side
        rows, cols = np.divmod(np.arange(n), side)
        bcs = [f"s_{um:03d}um_{r:05d}_{c:05d}-1" for r, c in zip(rows, cols)]
        inside = ((rows - side / 2) ** 2 + (cols - side / 2) ** 2) < (side / 2.3) ** 2
        px = 2000 / side
        pq.write_table(pa.table({"barcode": bcs, "in_tissue": inside.astype(np.int32), "array_row": rows,
                                 "array_col": cols, "pxl_row_in_fullres": rows * px + px / 2,
                                 "pxl_col_in_fullres": cols * px + px / 2}), os.path.join(d, "spatial", "tissue_positions.parquet"))
        with open(os.path.join(d, "spatial", "scalefactors_json.json"), "w") as fh:
            json.dump({"spot_diameter_fullres": px, "bin_size_um": float(um), "microns_per_pixel": 0.5,
                       "tissue_hires_scalef": 0.2, "tissue_lowres_scalef": 0.05}, fh)
        G = 20
        X = (rng.poisson(0.3 * um, (G, n)) * inside[None])[:, inside]     # filtered: under the tissue only
        import scipy.sparse as sp
        C = sp.csc_matrix(X.astype(np.int32))
        n_in = int(inside.sum())
        with h5py.File(os.path.join(d, "filtered_feature_bc_matrix.h5"), "w") as f:
            m = f.create_group("matrix")
            m.create_dataset("data", data=C.data)
            m.create_dataset("indices", data=C.indices.astype(np.int64))
            m.create_dataset("indptr", data=C.indptr.astype(np.int64))
            m.create_dataset("shape", data=np.asarray([G, n_in], np.int32))
            m.create_dataset("barcodes", data=np.asarray([b.encode() for b, i in zip(bcs, inside) if i]))
            ft = m.create_group("features")
            ft.create_dataset("id", data=np.asarray([f"ENSG{i:05d}".encode() for i in range(G)]))
            ft.create_dataset("name", data=np.asarray([f"Gene{i}".encode() for i in range(G)]))
            ft.create_dataset("feature_type", data=np.asarray([b"Gene Expression"] * G))
            ft.create_dataset("genome", data=np.asarray([b"GRCh38"] * G))
        if um == 8:
            yy, xx = np.mgrid[0:400, 0:400]
            img = np.stack([235 - 40 * (((yy - 200) ** 2 + (xx - 200) ** 2) < 170 ** 2), 200 + 0 * xx, 225 + 0 * xx], -1)
            Image.fromarray(img.astype(np.uint8)).save(os.path.join(d, "spatial", "tissue_hires_image.png"))
    os.makedirs(os.path.join(root, "spatial"), exist_ok=True)
    with open(os.path.join(root, "spatial", "scalefactors_json.json"), "w") as fh:
        json.dump({"microns_per_pixel": 0.5, "tissue_hires_scalef": 0.2}, fh)
    return root


# ---------------------------------------------------------------------------------------------
# Zarr
# ---------------------------------------------------------------------------------------------

def write_ome_zarr(path, side=600, channels=("DAPI", "CD3", "CD20"), seed=10):
    import zarr
    rng = np.random.default_rng(seed)
    g = zarr.open_group(path, mode="w", zarr_format=2)
    yy, xx = np.mgrid[0:side, 0:side]
    base = np.stack([(np.sin(xx / (11 + 7 * c)) * np.cos(yy / (13 + 5 * c)) + 1) * 1000 + rng.random((side, side)) * 50
                     for c in range(len(channels))]).astype(np.uint16)
    datasets = []
    for lv in range(3):
        a = base[:, ::2 ** lv, ::2 ** lv]
        g.create_array(str(lv), data=np.ascontiguousarray(a), chunks=(1, 128, 128))
        datasets.append({"path": str(lv), "coordinateTransformations": [{"type": "scale", "scale": [1, 2 ** lv, 2 ** lv]}]})
    g.attrs["multiscales"] = [{"version": "0.4", "axes": [{"name": "c", "type": "channel"}, {"name": "y", "type": "space"},
                                                          {"name": "x", "type": "space"}], "datasets": datasets}]
    g.attrs["omero"] = {"channels": [{"label": c} for c in channels]}
    return path


def write_spatialdata(root, seed=11):
    """A SpatialData folder: an image, a table (AnnData) and points (transcripts)."""
    import anndata as ad
    import pyarrow as pa
    import pyarrow.parquet as pq
    import zarr
    rng = np.random.default_rng(seed)
    g = zarr.open_group(root, mode="w", zarr_format=2)
    g.attrs["spatialdata_attrs"] = {"version": "0.1"}
    for k in ("images", "labels", "points", "shapes", "tables"):
        g.create_group(k)
    write_ome_zarr(os.path.join(root, "images", "morphology"), side=300, channels=("DAPI",))
    a = ad.AnnData(X=_counts(rng, 120, 30))
    a.obs_names = [f"cell_{i}" for i in range(120)]
    a.var_names = [f"Gene{i}" for i in range(30)]
    a.obsm["spatial"] = rng.random((120, 2)) * 300
    a.write_zarr(os.path.join(root, "tables", "table"))
    pdir = os.path.join(root, "points", "transcripts", "points.parquet")
    os.makedirs(pdir, exist_ok=True)
    pq.write_table(pa.table({"x": rng.random(2000) * 300, "y": rng.random(2000) * 300,
                             "feature_name": rng.choice([f"Gene{i}" for i in range(30)], 2000)}),
                   os.path.join(pdir, "part.0.parquet"))
    return root


# ---------------------------------------------------------------------------------------------
# Genomics text and binary
# ---------------------------------------------------------------------------------------------

def _vcf_text(seed=12) -> str:
    rng = np.random.default_rng(seed)
    lines = ["##fileformat=VCFv4.2", "##source=peekdata", "##contig=<ID=chr1,length=248956422>",
             "##contig=<ID=chr2,length=242193529>",
             '##INFO=<ID=DP,Number=1,Type=Integer,Description="Total depth">',
             '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
             "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNA12878\tNA12891"]
    pos = 10000
    for i in range(4000):
        pos += int(rng.integers(50, 500))
        ch = "chr1" if i < 2500 else "chr2"
        ref, alt = rng.choice(list("ACGT"), 2, replace=False)
        lines.append(f"{ch}\t{pos}\trs{100000 + i}\t{ref}\t{alt}\t{rng.integers(20, 99)}\tPASS\tDP={rng.integers(5, 60)}"
                     f"\tGT\t{rng.choice(['0/1', '1/1', '0/0'])}\t{rng.choice(['0/1', '1/1', '0/0'])}")
    return "\n".join(lines) + "\n"


def write_bam(path, n=300, seed=13):
    rng = np.random.default_rng(seed)
    refs = [("chr1", 248956422), ("chr2", 242193529)]
    text = ("@HD\tVN:1.6\tSO:coordinate\n" + "".join(f"@SQ\tSN:{a}\tLN:{b}\n" for a, b in refs)
            + "@RG\tID:lane1\tSM:sample1\n@PG\tID:bwa\tPN:bwa\tVN:0.7.17\n").encode()
    out = [b"BAM\x01", struct.pack("<i", len(text)), text, struct.pack("<i", len(refs))]
    for a, b in refs:
        nm = a.encode() + b"\x00"
        out += [struct.pack("<i", len(nm)), nm, struct.pack("<i", b)]
    code = {c: i for i, c in enumerate("=ACMGRSVTWYHKDBN")}
    pos = 10000
    for i in range(n):
        pos += int(rng.integers(0, 40))
        seq = "".join(rng.choice(list("ACGT"), 50))
        name = f"read{i}".encode() + b"\x00"
        cigar = [(50 << 4) | 0]
        packed = bytes((code[seq[j]] << 4) | (code[seq[j + 1]] if j + 1 < len(seq) else 0) for j in range(0, len(seq), 2))
        qual = bytes([30] * 50)
        body = struct.pack("<iiBBHHHiiii", 0, pos, len(name), 60, 4680, len(cigar), 99 if i % 2 == 0 else 147, len(seq),
                           0, pos + 150, 200) + name + struct.pack("<I", *cigar) + packed + qual
        out += [struct.pack("<i", len(body)), body]
    return write_bgzf(path, b"".join(out))


def write_genomics(d):
    paths = {}
    with open(os.path.join(d, "calls.vcf"), "w") as fh:
        fh.write(_vcf_text())
    paths["vcf"] = os.path.join(d, "calls.vcf")
    paths["vcf_gz"] = write_bgzf(os.path.join(d, "calls.vcf.gz"), _vcf_text().encode())
    paths["bam"] = write_bam(os.path.join(d, "aligned.bam"))
    with open(os.path.join(d, "aligned.sam"), "w") as fh:
        fh.write("@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:248956422\n")
        for i in range(50):
            fh.write(f"read{i}\t99\tchr1\t{10000 + i * 7}\t60\t50M\t=\t{10150 + i * 7}\t200\t{'ACGT' * 12}AC\t{'I' * 50}\tNM:i:0\n")
    paths["sam"] = os.path.join(d, "aligned.sam")
    with open(os.path.join(d, "peaks.bed"), "w") as fh:
        for i in range(200):
            fh.write(f"chr1\t{i * 1000}\t{i * 1000 + 500}\tpeak{i}\t{i % 1000}\t+\n")
    paths["bed"] = os.path.join(d, "peaks.bed")
    with open(os.path.join(d, "genes.gtf"), "w") as fh:
        fh.write("#!genome-build GRCh38\n")
        for i in range(100):
            fh.write(f'chr1\tHAVANA\tgene\t{i * 5000 + 1}\t{i * 5000 + 3000}\t.\t+\t.\tgene_id "ENSG{i:011d}"; gene_name "GENE{i}";\n')
    paths["gtf"] = os.path.join(d, "genes.gtf")
    np.save(os.path.join(d, "embedding.npy"), np.random.default_rng(0).normal(size=(500, 8)).astype(np.float32))
    paths["npy"] = os.path.join(d, "embedding.npy")
    np.savez(os.path.join(d, "arrays.npz"), coords=np.zeros((10, 2)), labels=np.arange(10))
    paths["npz"] = os.path.join(d, "arrays.npz")
    return paths


def write_inventory_xlsx(path, local_dir=None):
    """An inventory of datasets of interest, the way a lab keeps one in Excel: a title, the
    assay, an accession or a path, and notes; a second sheet of extra rows."""
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Datasets"
    ws.append(["Title", "Assay", "Organism", "Accession", "Path", "Genes of interest", "Notes"])
    rows = [
        ("Glioblastoma single-cell atlas", "scRNA-seq", "human", "GSE131928", None, "SOX2;OLIG2", "Neftel 2019"),
        ("PBMC CITE-seq", "CITE-seq", "human", None, "cite.h5ad", "CD3E;CD19", "antibodies in var"),
        ("Mouse brain Stereo-seq", "Stereo-seq", "mouse", "CNP0001543", "chip.gef", "Gfap", "MOSTA"),
        ("Visium HD colon", "Visium HD", "human", None, "visium_hd", "LGR5", "8 µm bins"),
        ("Xenium breast", "Xenium", "human", "E-MTAB-13530", None, "ERBB2", ""),
        ("Lung multiome", "10x Multiome", "human", "PRJNA000002", None, "", "needs approval?"),
    ]
    for r in rows:
        p = os.path.join(local_dir, r[4]) if (local_dir and r[4]) else r[4]
        ws.append([r[0], r[1], r[2], r[3], p, r[5], r[6]])
    ws2 = wb.create_sheet("Later")
    ws2.append(["Title", "Accession"])
    ws2.append(["Spinal cord injury", "GSE162610"])
    wb.save(path)
    return path


def write_all(root) -> dict:
    os.makedirs(root, exist_ok=True)
    out = {
        "cite_h5ad": write_cite_h5ad(os.path.join(root, "cite.h5ad")),
        "spatial_h5ad": write_spatial_h5ad(os.path.join(root, "visium_scanpy.h5ad")),
        "csc_h5ad": write_csc_h5ad(os.path.join(root, "csc.h5ad")),
        "protein_h5ad": write_protein_h5ad(os.path.join(root, "totalvi.h5ad")),
        "h5mu": write_h5mu(os.path.join(root, "pbmc_cite.h5mu")),
        "loom": write_loom(os.path.join(root, "velocity.loom")),
        "h5seurat": write_h5seurat(os.path.join(root, "pbmc.h5seurat")),
        "cellbin": write_cellbin_gef(os.path.join(root, "brain.cellbin.gef")),
        "visium_hd": write_visium_hd(os.path.join(root, "visium_hd")),
        "ome_zarr": write_ome_zarr(os.path.join(root, "codex.ome.zarr")),
        "spatialdata": write_spatialdata(os.path.join(root, "xenium_sdata.zarr")),
    }
    import anndata as ad
    a = ad.read_h5ad(out["csc_h5ad"])
    a.write_zarr(os.path.join(root, "sc.zarr"))
    out["anndata_zarr"] = os.path.join(root, "sc.zarr")
    out.update(write_genomics(root))
    write_tenx_cite(os.path.join(root, "cite_10x.h5"))
    out["tenx_cite"] = os.path.join(root, "cite_10x.h5")
    out["xenium"] = write_xenium(os.path.join(root, "xenium_run"))
    out["inventory"] = write_inventory_xlsx(os.path.join(root, "datasets_of_interest.xlsx"), root)
    return out
