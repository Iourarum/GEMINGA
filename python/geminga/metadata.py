"""What a dataset says about itself, read from its headers.

`profile()` answers "what assay is this?" with ranked hypotheses. This module answers the duller
and more useful question a catalog needs first: *what is in the file* — how many cells, which
columns, what voxel size, which reference genome, which instrument, which accession the folder is
named after. It reads headers, footers and sidecar files; it never decodes the data, so it takes
no memory budget and runs in milliseconds on a file of any size.

    import geminga as g
    m = g.extract_metadata("atlas.h5ad")
    m["container"]              # "h5ad"
    m["shape"]                  # {"n_obs": 1_306_127, "n_vars": 27_998}
    m["fields"]["obs_columns"]  # every column, with its type and, for categoricals, the categories
    m["facets"]                 # what the file itself states: {"organism": "Homo sapiens", ...}
    m["accessions"]             # ["GSE131928"]: named in the path or in a sidecar

The result is a plain dict with fixed top-level keys (`METADATA_SCHEMA`), so it serialises into
the catalog as is. Every extractor is wrapped: a file that cannot be read gives a note, not an
exception, because a catalog scan over ten thousand files must not stop at the first odd one.

Identifying fields are never read. A DICOM header holds the patient's name, id and birth date;
this module reads the acquisition (modality, sequence, field strength, voxel size) and nothing
about the person.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import struct
import time
from typing import Callable, Optional

__all__ = ["extract_metadata", "METADATA_SCHEMA", "container_of", "suggest_facets",
           "summary_line", "compact"]

#: Bumped only on an incompatible change; additive keys keep the number.
METADATA_SCHEMA = "geminga.metadata/1"

#: How many categories of a categorical column are listed (the count is always exact).
MAX_CATEGORIES = 24
#: How many columns are described in full; the rest are counted.
MAX_COLUMNS = 400
#: Sidecars larger than this are not read.
MAX_SIDECAR = 1 << 20

# obs columns that state a catalog facet (CELLxGENE's schema names first, common variants after)
_FACET_COLUMNS = {
    "organism": ("organism", "species", "organism_name", "species_name", "organism_scientific"),
    "tissue": ("tissue", "tissue_general", "tissue_type", "tissue_name", "organ", "organ_name",
               "region", "anatomical_region", "anatomical_site", "brain_region"),
    "assay": ("assay", "assay_name", "technology", "tech", "method", "library_prep",
              "sequencing_technology"),
    "disease": ("disease", "disease_name", "diagnosis", "condition_disease", "disease_state",
                "pathology"),
    "donor": ("donor_id", "donor", "donor_name", "patient", "patient_id", "individual",
              "individual_id", "subject", "subject_id", "animal_id", "mouse_id"),
    "sample": ("sample", "sample_id", "sample_name", "library", "library_id", "orig.ident",
               "specimen", "specimen_id", "section", "slide"),
    "condition": ("condition", "treatment", "group", "genotype", "perturbation", "timepoint",
                  "time_point", "stim"),
    "platform": ("platform", "chemistry", "instrument", "sequencer", "instrument_model"),
}

#: Spellings of a column name that count as the same: "Donor ID", "donor-id", "donorId".
def _norm_column(name: str) -> str:
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name)).lower()
    return re.sub(r"[\s\-./]+", "_", s).strip("_")


_GENOMES = (("grch", "Homo sapiens"), ("hg19", "Homo sapiens"), ("hg38", "Homo sapiens"),
            ("grcm", "Mus musculus"), ("mm10", "Mus musculus"), ("mm39", "Mus musculus"),
            ("mm9", "Mus musculus"), ("mratbn", "Rattus norvegicus"), ("rnor", "Rattus norvegicus"),
            ("grcz", "Danio rerio"), ("danrer", "Danio rerio"), ("bdgp", "Drosophila melanogaster"),
            ("dm6", "Drosophila melanogaster"), ("wbcel", "Caenorhabditis elegans"),
            ("sscrofa", "Sus scrofa"), ("mmul", "Macaca mulatta"), ("galgal", "Gallus gallus"))


def _s(v) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if hasattr(v, "item") and getattr(v, "shape", None) == ():
        v = v.item()
        return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)
    return str(v)


def _plain(v):
    """A header value as something JSON holds."""
    try:
        import numpy as np
    except ImportError:                                   # pragma: no cover
        np = None
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if np is not None:
        if isinstance(v, np.generic):
            return _plain(v.item())
        if isinstance(v, np.ndarray):
            return [_plain(x) for x in v.tolist()[:64]] if v.ndim else _plain(v.item())
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in list(v)[:64]]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def organism_of_genome(name: str) -> str:
    """'GRCh38-2020-A' -> 'Homo sapiens'; '' when the build is not one this knows."""
    low = str(name or "").lower()
    for token, org in _GENOMES:
        if token in low:
            return org
    return ""


# ---------------------------------------------------------------------------
# Which container
# ---------------------------------------------------------------------------

_EXT = (
    (".h5ad", "h5ad"), (".gef", "gef"), (".gem", "gem"), (".gem.gz", "gem"),
    (".parquet", "parquet"), (".pq", "parquet"), (".arrow", "arrow"), (".feather", "arrow"),
    (".nii", "nifti"), (".nii.gz", "nifti"), (".dcm", "dicom"),
    (".ome.tif", "tiff"), (".ome.tiff", "tiff"), (".tif", "tiff"), (".tiff", "tiff"),
    (".svs", "tiff"), (".zarr", "zarr"),
    (".fastq", "fastq"), (".fq", "fastq"), (".fastq.gz", "fastq"), (".fq.gz", "fastq"),
    (".fasta", "fasta"), (".fa", "fasta"), (".fna", "fasta"), (".fasta.gz", "fasta"),
    (".fa.gz", "fasta"),
    (".vcf", "vcf"), (".vcf.gz", "vcf"), (".bcf", "bcf"), (".bam", "bam"), (".cram", "cram"),
    (".bed", "bed"), (".bed.gz", "bed"), (".gff", "gff"), (".gff3", "gff"), (".gtf", "gff"),
    (".gff.gz", "gff"), (".gff3.gz", "gff"), (".gtf.gz", "gff"),
    (".csv", "csv"), (".tsv", "csv"), (".csv.gz", "csv"), (".tsv.gz", "csv"), (".txt", "text"),
    (".h5", "hdf5"), (".hdf5", "hdf5"), (".mtx", "mtx"), (".mtx.gz", "mtx"),
)


def container_of(path: str) -> str:
    """The container, from the name and (for folders and HDF5) a look inside. One of: h5ad, gef,
    gem, tenx-h5, hdf5, parquet, arrow, nifti, dicom, tiff, zarr, fastq, fasta, vcf, bcf, bam,
    cram, bed, gff, csv, mtx, tenx-mtx, visium, xenium, folder, text, unknown."""
    p = str(path)
    low = p.lower().rstrip("/")
    if os.path.isdir(p):
        if low.endswith(".zarr") or os.path.exists(os.path.join(p, ".zgroup")) \
                or os.path.exists(os.path.join(p, ".zarray")) \
                or os.path.exists(os.path.join(p, "zarr.json")):
            return "zarr"
        try:
            names = set(os.listdir(p))
        except OSError:
            return "folder"
        if "experiment.xenium" in names:
            return "xenium"
        if "spatial" in names and any(n.endswith((".h5", "feature_bc_matrix")) or
                                      n == "filtered_feature_bc_matrix" for n in names):
            return "visium"
        if any(n.startswith("matrix.mtx") for n in names):
            return "tenx-mtx"
        if any(n.lower().endswith(".dcm") for n in names):
            return "dicom"
        if any(n.lower().endswith(".parquet") for n in names):
            return "parquet"
        return "folder"
    best = ""
    kind = "unknown"
    for ext, k in _EXT:
        if low.endswith(ext) and len(ext) > len(best):
            best, kind = ext, k
    if kind in ("hdf5", "unknown"):
        try:
            with open(p, "rb") as fh:
                head = fh.read(8)
        except OSError:
            return kind
        if head == b"\x89HDF\r\n\x1a\n":
            kind = _hdf5_kind(p)
        elif head[:4] == b"PAR1":
            kind = "parquet"
        elif head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
            kind = "tiff"
    return kind


def _hdf5_kind(path: str) -> str:
    try:
        import h5py
        with h5py.File(path, "r") as f:
            keys = set(f.keys())
        if "geneExp" in keys or "cellBin" in keys:
            return "gef"
        if {"X", "obs", "var"} <= keys:
            return "h5ad"
        if "matrix" in keys:
            return "tenx-h5"
    except Exception:
        pass
    return "hdf5"


# ---------------------------------------------------------------------------
# The extractors: each takes (path, out) and fills out["shape"], out["fields"], out["facets"]
# ---------------------------------------------------------------------------

def h5_len(node) -> int:
    """How many values an AnnData column holds, whatever its encoding: a plain dataset, a
    categorical (`codes`), or a nullable array (`values` and `mask`)."""
    if node is None:
        return 0
    shape = getattr(node, "shape", None)
    if shape is not None:
        return int(shape[0]) if shape else 0
    for k in ("codes", "values"):
        if k in node:
            return int(node[k].shape[0])
    return 0


def h5_take(node, n: int) -> list:
    """The first `n` values of an AnnData column as plain Python, decoding categoricals and
    honouring the mask of nullable arrays."""
    if node is None:
        return []
    if getattr(node, "shape", None) is not None:
        return [_plain(v) for v in node[:n]]
    if "codes" in node and "categories" in node:
        cats = node["categories"]
        cats = cats[:] if getattr(cats, "shape", None) is not None else h5_take(cats, 10 ** 6)
        return [(_plain(cats[c]) if c >= 0 else None) for c in node["codes"][:n]]
    if "values" in node:
        vals = [_plain(v) for v in node["values"][:n]]
        if "mask" in node:
            return [None if m else v for v, m in zip(vals, node["mask"][:n])]
        return vals
    return []


def _column(node) -> dict:
    """One obs/var column of an h5ad: its type, and for a categorical its categories."""
    import h5py
    d: dict = {}
    if isinstance(node, h5py.Group):
        enc = _s(node.attrs.get("encoding-type", ""))
        if "categories" in node:
            cats = node["categories"]
            n = int(cats.shape[0]) if cats.shape else 0
            d = {"type": "categorical", "n_categories": n}
            if n:
                d["categories"] = [_s(x) for x in cats[:MAX_CATEGORIES]]
        else:
            d = {"type": enc or "group"}
    else:
        d = {"type": str(node.dtype)}
        cats = node.attrs.get("categories")           # the pre-0.8 layout: a reference
        if cats is not None:
            try:
                ref = node.file[cats]
                n = int(ref.shape[0])
                d = {"type": "categorical", "n_categories": n,
                     "categories": [_s(x) for x in ref[:MAX_CATEGORIES]]}
            except Exception:
                pass
    return d


def _frame(grp) -> tuple:
    """(n_rows, {column: description}) of an obs or var group."""
    import h5py
    if grp is None:
        return 0, {}
    if isinstance(grp, h5py.Dataset):                  # a compound table (very old files)
        names = list(grp.dtype.names or ())
        return int(grp.shape[0]), {n: {"type": str(grp.dtype[n])} for n in names[:MAX_COLUMNS]}
    idx = _s(grp.attrs.get("_index", "_index"))
    order = grp.attrs.get("column-order")
    names = [_s(x) for x in order] if order is not None else [k for k in grp.keys() if k != idx]
    n = h5_len(grp.get(idx))
    cols = {}
    for name in names[:MAX_COLUMNS]:
        if name in grp and name != "__categories":
            try:
                cols[name] = _column(grp[name])
            except Exception as e:
                cols[name] = {"type": "unreadable", "error": str(e)[:80]}
    return n, cols


def _h5ad(path: str, out: dict) -> None:
    import h5py
    with h5py.File(path, "r") as f:
        n_obs, obs = _frame(f.get("obs"))
        n_vars, var = _frame(f.get("var"))
        X = f.get("X")
        fields = out["fields"]
        if X is not None:
            enc = _s(X.attrs.get("encoding-type", "")) or ("array" if hasattr(X, "dtype") else "")
            shape = X.attrs.get("shape")
            if shape is None and hasattr(X, "shape"):
                shape = X.shape
            if shape is not None and len(shape) == 2:
                n_obs, n_vars = n_obs or int(shape[0]), n_vars or int(shape[1])
            data = X["data"] if isinstance(X, h5py.Group) and "data" in X else X
            fields["X"] = {"encoding": enc, "dtype": str(getattr(data, "dtype", ""))}
            if isinstance(X, h5py.Group) and "data" in X and n_obs and n_vars:
                nnz = int(X["data"].shape[0])
                fields["X"]["nnz"] = nnz
                fields["X"]["density"] = round(nnz / (n_obs * n_vars), 6)
        out["shape"] = {"n_obs": n_obs, "n_vars": n_vars}
        fields["obs_columns"] = obs
        fields["var_columns"] = var
        if len(obs) >= MAX_COLUMNS:
            out["notes"].append(f"obs has more than {MAX_COLUMNS} columns; the first are listed")
        for name in ("layers", "obsm", "varm", "obsp", "varp"):
            g = f.get(name)
            if g is not None and len(g):
                fields[name] = {k: (list(g[k].shape) if hasattr(g[k], "shape") else
                                    _plain(g[k].attrs.get("shape")))
                                for k in list(g.keys())[:64]}
        uns = f.get("uns")
        if uns is not None:
            fields["uns_keys"] = list(uns.keys())[:80]
            said = {}
            for k in ("title", "schema_version", "organism", "default_embedding", "batch_condition",
                      "citation", "schema_reference"):
                node = uns.get(k)
                if isinstance(node, h5py.Dataset) and node.shape in ((), (1,)):
                    try:
                        said[k] = _s(node[()] if node.shape == () else node[0])[:300]
                    except Exception:
                        pass
            if said:
                fields["uns"] = said
                if said.get("organism"):
                    out["facets"]["organism"] = said["organism"]
        fields["raw"] = "raw" in f
        fields["encoding_version"] = _s(f.attrs.get("encoding-version", ""))
        out["facets"].update({k: v for k, v in suggest_facets(obs).items()
                              if k not in out["facets"]})
        # an embedding named for space is a spatial dataset whatever the assay column says
        if "obsm" in fields and any(k in ("spatial", "X_spatial") for k in fields["obsm"]):
            fields["spatial"] = True


def suggest_facets(columns: dict) -> dict:
    """Catalog facets a table states about itself: for each facet, the first column of a known
    name with exactly one category. A column with several categories states a set, not a value,
    and is left for the analyst (it is still listed in the metadata)."""
    out = {}
    lower = {}
    for k in columns:                                  # the first spelling of a name wins
        lower.setdefault(str(k).lower(), k)
        lower.setdefault(_norm_column(k), k)
    for facet, names in _FACET_COLUMNS.items():
        for name in names:
            col = columns.get(lower.get(name, ""))
            if col and col.get("n_categories") == 1 and col.get("categories"):
                v = str(col["categories"][0]).strip()
                if v and v.lower() not in ("unknown", "na", "nan", "none", ""):
                    out[facet] = v
                    break
    return out


def _gef(path: str, out: dict) -> None:
    import h5py
    with h5py.File(path, "r") as f:
        root = "geneExp" if "geneExp" in f else "cellBin"
        grp = f[root]
        fields = out["fields"]
        fields["group"] = root
        attrs = {k: _plain(v) for k, v in f.attrs.items()}
        if attrs:
            fields["attrs"] = attrs
        levels = {}
        for name in sorted(grp.keys(), key=lambda k: int(k[3:]) if k[3:].isdigit() else 0):
            if not (name.startswith("bin") and name[3:].isdigit()):
                continue
            lv = grp[name]
            d: dict = {}
            if "expression" in lv:
                e = lv["expression"]
                d["records"] = int(e.shape[0])
                for k in ("minX", "minY", "maxX", "maxY", "maxExp", "resolution"):
                    if k in e.attrs:
                        d[k] = _plain(e.attrs[k])
            if "gene" in lv:
                d["genes"] = int(lv["gene"].shape[0])
            levels[int(name[3:])] = d
        if levels:
            fields["bin_levels"] = levels
            first = levels[min(levels)]
            out["shape"] = {"records": first.get("records", 0), "genes": first.get("genes", 0),
                            "bins": sorted(levels)}
            if all(k in first for k in ("minX", "maxX", "minY", "maxY")):
                out["shape"]["extent"] = [first["minX"], first["maxX"], first["minY"], first["maxY"]]
            if first.get("resolution"):
                fields["resolution_nm"] = first["resolution"]
        elif root == "cellBin":
            cb = grp
            if "cell" in cb:
                out["shape"] = {"cells": int(cb["cell"].shape[0])}
            if "gene" in cb:
                out["shape"]["genes"] = int(cb["gene"].shape[0])
        out["facets"]["platform"] = "Stereo-seq"
        sn = attrs.get("sn") or attrs.get("chip") or ""
        if isinstance(sn, list):
            sn = sn[0] if sn else ""
        if sn:
            fields["chip"] = str(sn)


def _tenx_h5(path: str, out: dict) -> None:
    import h5py
    with h5py.File(path, "r") as f:
        m = f["matrix"]
        shape = [int(x) for x in m["shape"][:]] if "shape" in m else []
        fields = out["fields"]
        if len(shape) == 2:
            out["shape"] = {"n_vars": shape[0], "n_obs": shape[1]}
        if "data" in m:
            fields["nnz"] = int(m["data"].shape[0])
        feats = m.get("features")
        if feats is not None:
            if "feature_type" in feats:
                ft = feats["feature_type"]
                kinds = sorted({_s(x) for x in ft[:]}) if ft.shape[0] <= 2_000_000 else []
                fields["feature_types"] = kinds
            if "genome" in feats:
                g = feats["genome"]
                genomes = sorted({_s(x) for x in g[: min(int(g.shape[0]), 200_000)]} - {""})
                fields["genomes"] = genomes
                orgs = sorted({organism_of_genome(x) for x in genomes} - {""})
                if len(orgs) == 1:
                    out["facets"]["organism"] = orgs[0]
        attrs = {k: _plain(v) for k, v in f.attrs.items()}
        keep = {k: attrs[k] for k in ("chemistry_description", "software_version", "library_ids",
                                      "original_gem_groups", "version", "filetype") if k in attrs}
        if keep:
            fields["attrs"] = keep
            chem = keep.get("chemistry_description")
            if chem:
                out["facets"]["platform"] = f"10x {chem}" if "10x" not in str(chem).lower() else str(chem)


def _hdf5(path: str, out: dict) -> None:
    import h5py
    with h5py.File(path, "r") as f:
        tree = {}
        for k in list(f.keys())[:64]:
            node = f[k]
            tree[k] = (list(node.shape) if hasattr(node, "shape") else
                       {"group": list(node.keys())[:24]})
        out["fields"]["root"] = tree
        attrs = {k: _plain(v) for k, v in list(f.attrs.items())[:32]}
        if attrs:
            out["fields"]["attrs"] = attrs


def _parquet(path: str, out: dict) -> None:
    import pyarrow.parquet as pq
    files = [path]
    if os.path.isdir(path):
        files = sorted(os.path.join(dp, n) for dp, _, ns in os.walk(path) for n in ns
                       if n.endswith((".parquet", ".pq")))
        out["fields"]["files"] = len(files)
        if not files:
            return
    rows = groups = 0
    schema = None
    created = ""
    codecs: set = set()
    kv = {}
    for i, p in enumerate(files[:2000]):
        md = pq.ParquetFile(p).metadata if i else None
        if i == 0:
            pf = pq.ParquetFile(p)
            md = pf.metadata
            schema = pf.schema_arrow
            created = md.created_by or ""
            kv = {_s(k): _s(v)[:400] for k, v in (md.metadata or {}).items()
                  if _s(k) not in ("ARROW:schema", "pandas")}
            if md.num_row_groups:
                rg = md.row_group(0)
                codecs = {rg.column(c).compression for c in range(rg.num_columns)}
        rows += md.num_rows
        groups += md.num_row_groups
    cols = {f.name: {"type": str(f.type)} for f in list(schema)[:MAX_COLUMNS]}
    out["shape"] = {"rows": rows, "columns": len(schema), "row_groups": groups}
    f = out["fields"]
    f["columns"] = cols
    f["created_by"] = created
    if codecs:
        f["compression"] = sorted(codecs)
    if kv:
        f["key_value"] = kv
    names = {n.lower() for n in cols}
    xy = [n for n in ("x", "y", "x_location", "y_location", "x_centroid", "y_centroid",
                      "global_x", "global_y") if n in names]
    if len(xy) >= 2:
        f["spatial_columns"] = xy


def _arrow(path: str, out: dict) -> None:
    import pyarrow as pa
    with pa.memory_map(path) as src:
        try:
            r = pa.ipc.open_file(src)
            n = sum(r.get_batch(i).num_rows for i in range(r.num_record_batches)) \
                if r.num_record_batches <= 4096 else None
            out["shape"] = {"columns": len(r.schema), "batches": r.num_record_batches}
            if n is not None:
                out["shape"]["rows"] = n
        except pa.ArrowInvalid:
            r = pa.ipc.open_stream(src)
            out["shape"] = {"columns": len(r.schema)}
        out["fields"]["columns"] = {f.name: {"type": str(f.type)}
                                    for f in list(r.schema)[:MAX_COLUMNS]}


_NIFTI_TYPES = {2: "uint8", 4: "int16", 8: "int32", 16: "float32", 64: "float64", 256: "int8",
                512: "uint16", 768: "uint32", 1024: "int64", 1280: "uint64"}
_NIFTI_SPACE = {0: "", 1: "m", 2: "mm", 3: "um"}
_NIFTI_TIME = {0: "", 8: "s", 16: "ms", 24: "us"}
_XFORM = {0: "unknown", 1: "scanner", 2: "aligned", 3: "Talairach", 4: "MNI152", 5: "template"}


def _nifti(path: str, out: dict) -> None:
    opener = gzip.open if path.lower().endswith(".gz") else open
    with opener(path, "rb") as fh:
        hdr = fh.read(348)
    if len(hdr) < 348:
        raise ValueError("shorter than a NIfTI-1 header")
    end = "<" if struct.unpack("<i", hdr[:4])[0] == 348 else ">"
    dim = struct.unpack(end + "8h", hdr[40:56])
    datatype, bitpix = struct.unpack(end + "hh", hdr[70:74])
    pixdim = struct.unpack(end + "8f", hdr[76:108])
    xyzt = hdr[123]
    descrip = hdr[148:228].split(b"\0", 1)[0].decode("latin-1").strip()
    qform, sform = struct.unpack(end + "hh", hdr[252:256])
    nd = max(0, min(dim[0], 7))
    shape = [int(x) for x in dim[1:1 + nd]]
    out["shape"] = {"shape": shape, "voxels": int(_prod(shape[:3]))}
    f = out["fields"]
    f["voxel_size"] = [round(float(x), 5) for x in pixdim[1:1 + min(nd, 3)]]
    f["voxel_unit"] = _NIFTI_SPACE.get(xyzt & 7, "")
    if nd >= 4:
        f["volumes"] = shape[3]
        if pixdim[4]:
            f["time_step"] = round(float(pixdim[4]), 5)
            f["time_unit"] = _NIFTI_TIME.get(xyzt & 0x38, "")
    f["dtype"] = _NIFTI_TYPES.get(datatype, f"code {datatype}")
    f["bits"] = int(bitpix)
    f["space"] = _XFORM.get(sform or qform, "unknown")
    if descrip:
        f["description"] = descrip
    f["decoded_bytes"] = int(_prod(shape) * bitpix // 8)
    out["facets"]["assay"] = "MRI"


def _prod(xs) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n


#: DICOM fields about the acquisition. Nothing about the person is in this list, by design.
_DICOM_FIELDS = ("Modality", "SeriesDescription", "ProtocolName", "SequenceName",
                 "ScanningSequence", "MRAcquisitionType", "Manufacturer", "ManufacturerModelName",
                 "MagneticFieldStrength", "RepetitionTime", "EchoTime", "InversionTime",
                 "FlipAngle", "SliceThickness", "SpacingBetweenSlices", "PixelSpacing", "Rows",
                 "Columns", "BodyPartExamined", "ContrastBolusAgent", "KVP",
                 "ConvolutionKernel", "ImageType", "PhotometricInterpretation", "BitsAllocated")
_DICOM_ASSAY = {"MR": "MRI", "CT": "CT", "PT": "PET", "US": "ultrasound", "CR": "radiography",
                "DX": "radiography", "MG": "mammography", "NM": "nuclear medicine",
                "SM": "whole-slide microscopy", "XA": "angiography"}


def _dicom(path: str, out: dict) -> None:
    import pydicom
    files = [path]
    if os.path.isdir(path):
        files = sorted(os.path.join(path, n) for n in os.listdir(path)
                       if n.lower().endswith(".dcm") or "." not in n)
        out["fields"]["files"] = len(files)
    if not files:
        return
    ds = pydicom.dcmread(files[0], stop_before_pixels=True, specific_tags=list(_DICOM_FIELDS))
    f = out["fields"]
    for k in _DICOM_FIELDS:
        v = getattr(ds, k, None)
        if v is None or v == "":
            continue
        try:
            f[k] = [float(x) if _is_num(x) else str(x) for x in v] \
                if isinstance(v, (list, pydicom.multival.MultiValue)) else \
                (float(v) if _is_num(v) else str(v))
        except Exception:
            f[k] = str(v)
    rows, cols = f.get("Rows"), f.get("Columns")
    if rows and cols:
        out["shape"] = {"shape": [len(files), int(rows), int(cols)]}
    mod = str(f.get("Modality", ""))
    if mod in _DICOM_ASSAY:
        out["facets"]["assay"] = _DICOM_ASSAY[mod]
    if f.get("BodyPartExamined"):
        out["facets"]["tissue"] = str(f["BodyPartExamined"]).lower()
    maker = " ".join(str(f.get(k, "")) for k in ("Manufacturer", "ManufacturerModelName")).strip()
    if maker:
        out["facets"]["platform"] = maker
    out["notes"].append("patient fields (name, id, birth date) are never read")


def _is_num(v) -> bool:
    try:
        float(v)
        return not isinstance(v, str)
    except (TypeError, ValueError):
        return False


def _tiff(path: str, out: dict) -> None:
    import tifffile
    with tifffile.TiffFile(path) as tf:
        f = out["fields"]
        s = tf.series[0] if tf.series else None
        if s is not None:
            out["shape"] = {"shape": [int(x) for x in s.shape], "axes": s.axes}
            f["dtype"] = str(s.dtype)
            f["levels"] = len(getattr(s, "levels", [s]))
            f["series"] = len(tf.series)
        p = tf.pages[0]
        f["compression"] = getattr(p.compression, "name", str(p.compression))
        f["tiled"] = bool(p.is_tiled)
        if p.is_tiled:
            f["tile"] = [int(p.tilelength), int(p.tilewidth)]
        flavour = [k for k in ("ome", "svs", "ndpi", "imagej", "qpi", "bif", "scn", "lsm")
                   if getattr(tf, f"is_{k}", False)]
        if flavour:
            f["flavour"] = flavour[0]
        if tf.is_ome and tf.ome_metadata:
            ome = tf.ome_metadata
            px = {}
            for k in ("PhysicalSizeX", "PhysicalSizeY", "PhysicalSizeZ", "PhysicalSizeXUnit"):
                m = re.search(rf'{k}="([^"]+)"', ome)
                if m:
                    px[k] = m.group(1) if k.endswith("Unit") else float(m.group(1))
            if px:
                f["pixel_size"] = px
            names = re.findall(r'<Channel[^>]*\bName="([^"]*)"', ome)
            if names:
                f["channels"] = names[:64]
            m = re.search(r'<Objective[^>]*NominalMagnification="([^"]+)"', ome)
            if m:
                f["magnification"] = float(m.group(1))
        elif getattr(tf, "is_svs", False):
            d = p.description or ""
            m = re.search(r"MPP\s*=\s*([\d.]+)", d)
            if m:
                f["pixel_size"] = {"PhysicalSizeX": float(m.group(1)), "PhysicalSizeXUnit": "µm"}
            m = re.search(r"AppMag\s*=\s*([\d.]+)", d)
            if m:
                f["magnification"] = float(m.group(1))


def _zarr(path: str, out: dict) -> None:
    f = out["fields"]

    def read(name):
        p = os.path.join(path, name)
        if os.path.exists(p) and os.path.getsize(p) <= MAX_SIDECAR:
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
        return None

    arr = read(".zarray")
    attrs = read(".zattrs") or {}
    v3 = read("zarr.json")
    if v3:
        f["zarr_format"] = 3
        attrs = v3.get("attributes", attrs) or attrs
        if v3.get("node_type") == "array":
            out["shape"] = {"shape": v3.get("shape")}
            f["dtype"] = v3.get("data_type")
    if arr:
        out["shape"] = {"shape": arr.get("shape")}
        f["chunks"] = arr.get("chunks")
        f["dtype"] = arr.get("dtype")
    ms = attrs.get("multiscales") or (attrs.get("ome") or {}).get("multiscales")
    if ms:
        m0 = ms[0]
        f["ome_ngff"] = str(m0.get("version") or (attrs.get("ome") or {}).get("version") or "")
        f["axes"] = [a.get("name") if isinstance(a, dict) else a for a in m0.get("axes", [])]
        f["levels"] = len(m0.get("datasets", []))
        ds0 = (m0.get("datasets") or [{}])[0]
        for t in ds0.get("coordinateTransformations", []) or []:
            if t.get("type") == "scale":
                f["scale"] = t.get("scale")
        a0 = None
        p0 = os.path.join(path, str(ds0.get("path", "0")), ".zarray")
        if os.path.exists(p0):
            with open(p0, encoding="utf-8") as fh:
                a0 = json.load(fh)
        if a0:
            out["shape"] = {"shape": a0.get("shape")}
            f["chunks"] = a0.get("chunks")
            f["dtype"] = a0.get("dtype")
    om = attrs.get("omero") or (attrs.get("ome") or {}).get("omero")
    if om and om.get("channels"):
        f["channels"] = [c.get("label", "") for c in om["channels"]][:64]
    for k in ("geminga", "spatialdata_attrs", "encoding-type"):
        if k in attrs:
            f[k] = _plain(attrs[k]) if not isinstance(attrs[k], dict) else attrs[k]


_ILLUMINA = re.compile(r"^@([A-Za-z0-9_-]+):(\d+):([A-Za-z0-9-]+):(\d+):\d+:\d+:\d+")
_INSTRUMENTS = (("A0", "NovaSeq 6000"), ("LH", "NovaSeq X"), ("NB", "NextSeq 500/550"),
                ("NS", "NextSeq 500"), ("VH", "NextSeq 1000/2000"), ("VL", "NextSeq 1000/2000"),
                ("M0", "MiSeq"), ("D0", "HiSeq 2500"), ("K0", "HiSeq 3000/4000"),
                ("E0", "HiSeq X"), ("J0", "HiSeq 3000"), ("MN", "MiniSeq"), ("FS", "iSeq 100"))


def _open_text(path: str):
    return gzip.open(path, "rb") if path.lower().endswith((".gz", ".bgz")) else open(path, "rb")


def _fastq(path: str, out: dict, sample: int = 2000) -> None:
    lens = []
    first = ""
    qmin, qmax = 255, 0
    with _open_text(path) as fh:
        for i in range(sample):
            h = fh.readline()
            if not h:
                break
            seq = fh.readline().rstrip(b"\r\n")
            fh.readline()
            q = fh.readline().rstrip(b"\r\n")
            if i == 0:
                first = h.decode("ascii", "replace").strip()
            lens.append(len(seq))
            if q:
                qmin, qmax = min(qmin, min(q)), max(qmax, max(q))
    f = out["fields"]
    if not lens:
        return
    f["sampled_reads"] = len(lens)
    f["read_length"] = {"min": min(lens), "max": max(lens),
                        "mean": round(sum(lens) / len(lens), 1)}
    f["first_header"] = first[:200]
    f["quality_offset"] = 64 if qmin >= 64 else 33
    m = _ILLUMINA.match(first)
    if m:
        f["instrument_id"], f["run"], f["flowcell"], f["lane"] = m.group(1), int(m.group(2)), \
            m.group(3), int(m.group(4))
        for prefix, name in _INSTRUMENTS:
            if m.group(1).upper().startswith(prefix):
                f["instrument"] = name
                out["facets"]["platform"] = f"Illumina {name}"
                break
    elif re.match(r"^@[0-9a-f]{8}-[0-9a-f]{4}-", first):
        f["instrument"] = "Oxford Nanopore"
        out["facets"]["platform"] = "Oxford Nanopore"
    elif re.match(r"^@m\d+[eU]?_\d+_\d+/", first):
        f["instrument"] = "PacBio"
        out["facets"]["platform"] = "PacBio"
    base = os.path.basename(path)
    m = re.search(r"(_R?)([12])([_.])", base)
    if m:
        f["read"] = int(m.group(2))
        other = "2" if m.group(2) == "1" else "1"
        mate = os.path.join(os.path.dirname(path),
                            base[:m.start(2)] + other + base[m.end(2):])
        if os.path.exists(mate):
            f["mate"] = os.path.basename(mate)
            f["paired"] = True
    mean = f["read_length"]["mean"]
    if mean and len(lens) >= 10:
        # the file's bytes over a record's bytes: an estimate, and labelled as one
        size = os.path.getsize(path)
        if not path.lower().endswith(".gz"):
            per = len(first) + 1 + 2 * (mean + 1) + 2
            out["shape"] = {"reads_estimated": int(size / per)}


def _fasta(path: str, out: dict) -> None:
    f = out["fields"]
    fai = path + ".fai"
    if os.path.exists(fai):
        n = total = 0
        names = []
        with open(fai, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split("\t")
                if len(parts) >= 2:
                    n += 1
                    total += int(parts[1])
                    if len(names) < 30:
                        names.append(parts[0])
        out["shape"] = {"sequences": n, "bases": total}
        f["names"] = names
        f["indexed"] = True
        return
    with _open_text(path) as fh:
        h = fh.readline().decode("utf-8", "replace").strip()
    f["first_header"] = h[:200]
    f["indexed"] = False


def _vcf(path: str, out: dict) -> None:
    f = out["fields"]
    contigs = 0
    names = []
    info = fmt = 0
    with _open_text(path) as fh:
        for _ in range(100_000):
            line = fh.readline()
            if not line or not line.startswith(b"#"):
                break
            s = line.decode("utf-8", "replace").rstrip()
            if s.startswith("##fileformat="):
                f["fileformat"] = s.split("=", 1)[1]
            elif s.startswith("##reference="):
                f["reference"] = s.split("=", 1)[1][:300]
            elif s.startswith("##source="):
                f["source"] = s.split("=", 1)[1][:200]
            elif s.startswith("##contig="):
                contigs += 1
                m = re.search(r"ID=([^,>]+)", s)
                if m and len(names) < 30:
                    names.append(m.group(1))
                m = re.search(r"assembly=([^,>]+)", s)
                if m:
                    f.setdefault("assembly", m.group(1).strip('"'))
            elif s.startswith("##INFO="):
                info += 1
            elif s.startswith("##FORMAT="):
                fmt += 1
            elif s.startswith("#CHROM"):
                cols = s.split("\t")
                samples = cols[9:] if len(cols) > 9 else []
                out["shape"] = {"samples": len(samples), "contigs": contigs}
                f["samples"] = samples[:50]
    f["contigs"] = names
    f["info_fields"], f["format_fields"] = info, fmt
    org = organism_of_genome(f.get("assembly", "") + " " + f.get("reference", ""))
    if org:
        out["facets"]["organism"] = org
    for ext in (".tbi", ".csi"):
        if os.path.exists(path + ext):
            f["index"] = os.path.basename(path + ext)


def _bam(path: str, out: dict) -> None:
    from .genomics import BgzfReader, _bam_header
    bg = BgzfReader(path)
    try:
        text, refs = _bam_header(bg)[:2]
    finally:
        close = getattr(bg, "close", None)
        if callable(close):
            close()
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    f = out["fields"]
    out["shape"] = {"references": len(refs)}
    f["references"] = [r[0] if isinstance(r, (tuple, list)) else getattr(r, "name", str(r))
                       for r in list(refs)[:30]]
    samples, programs, platforms = [], [], []
    for line in str(text).splitlines():
        tags = dict(t.split(":", 1) for t in line.split("\t")[1:] if ":" in t)
        if line.startswith("@HD"):
            f["sort_order"] = tags.get("SO", "")
        elif line.startswith("@RG"):
            if tags.get("SM") and tags["SM"] not in samples:
                samples.append(tags["SM"])
            if tags.get("PL") and tags["PL"] not in platforms:
                platforms.append(tags["PL"])
        elif line.startswith("@PG"):
            name = tags.get("PN") or tags.get("ID")
            if name and name not in programs:
                programs.append(name + (f" {tags['VN']}" if tags.get("VN") else ""))
        elif line.startswith("@SQ") and tags.get("AS"):
            f.setdefault("assembly", tags["AS"])
    f["read_group_samples"] = samples[:50]
    f["programs"] = programs[:20]
    if platforms:
        f["platforms"] = platforms
        out["facets"]["platform"] = platforms[0].capitalize()
    for cand in (path + ".bai", path[:-4] + ".bai", path + ".csi"):
        if os.path.exists(cand):
            f["index"] = os.path.basename(cand)
            break
    org = organism_of_genome(f.get("assembly", ""))
    if org:
        out["facets"]["organism"] = org


def _table_text(path: str, out: dict) -> None:
    f = out["fields"]
    comments = []
    with _open_text(path) as fh:
        line = b""
        for _ in range(200):
            line = fh.readline()
            if not line.startswith(b"#"):
                break
            comments.append(line.decode("utf-8", "replace").rstrip()[:200])
    head = line.decode("utf-8", "replace").rstrip("\r\n")
    delim = "\t" if head.count("\t") >= head.count(",") and "\t" in head else \
        ("," if "," in head else "\t")
    cols = head.split(delim)
    f["delimiter"] = "tab" if delim == "\t" else "comma"
    kind = out["container"]
    if kind == "csv":
        f["columns"] = [c.strip('"')[:80] for c in cols[:MAX_COLUMNS]]
        out["shape"] = {"columns": len(cols)}
    else:
        f["first_record_columns"] = len(cols)
    for c in comments:
        m = re.match(r"#+\s*(genome-build|genome-version|species|provider|format-version|"
                     r"gff-version)\s+(.+)", c)
        if m:
            f[m.group(1).replace("-", "_")] = m.group(2).strip()
    org = organism_of_genome(str(f.get("genome_build", "")) + str(f.get("genome_version", "")))
    if org:
        out["facets"]["organism"] = org


def _count_lines(path: str, limit: int = 256 << 20) -> Optional[int]:
    if os.path.getsize(path) > limit:
        return None
    n = 0
    with _open_text(path) as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            n += chunk.count(b"\n")
    return n


def _tenx_mtx(path: str, out: dict) -> None:
    d = path if os.path.isdir(path) else os.path.dirname(path)
    f = out["fields"]
    names = os.listdir(d)

    def first(*stems):
        for n in names:
            if any(n.startswith(s) for s in stems):
                return os.path.join(d, n)
        return None

    mtx, feats, bcs = first("matrix.mtx"), first("features.tsv", "genes.tsv"), first("barcodes.tsv")
    if mtx:
        with _open_text(mtx) as fh:
            for _ in range(50):
                line = fh.readline()
                if not line.startswith(b"%"):
                    parts = line.split()
                    if len(parts) == 3:
                        out["shape"] = {"n_vars": int(parts[0]), "n_obs": int(parts[1])}
                        f["nnz"] = int(parts[2])
                    break
    if feats:
        kinds: set = set()
        with _open_text(feats) as fh:
            for i, line in enumerate(fh):
                parts = line.decode("utf-8", "replace").rstrip("\n").split("\t")
                if len(parts) >= 3:
                    kinds.add(parts[2])
                if i == 0:
                    f["first_feature"] = parts[:2]
                if i > 200_000:
                    break
        if kinds:
            f["feature_types"] = sorted(kinds)
        f["features_file"] = os.path.basename(feats)
    if bcs and not out["shape"]:
        n = _count_lines(bcs)
        if n is not None:
            out["shape"] = {"n_obs": n}
    out["facets"]["platform"] = "10x Chromium"


def _visium(path: str, out: dict) -> None:
    f = out["fields"]
    sp = os.path.join(path, "spatial")
    sf = os.path.join(sp, "scalefactors_json.json")
    if os.path.exists(sf):
        with open(sf, encoding="utf-8") as fh:
            f["scalefactors"] = json.load(fh)
    for name in ("tissue_positions.csv", "tissue_positions_list.csv"):
        p = os.path.join(sp, name)
        if os.path.exists(p):
            n = _count_lines(p)
            if n is not None:
                out["shape"] = {"spots": n - (1 if name == "tissue_positions.csv" else 0)}
            break
    if os.path.exists(os.path.join(sp, "tissue_positions.parquet")):
        import pyarrow.parquet as pq
        out["shape"] = {"spots": pq.ParquetFile(os.path.join(sp, "tissue_positions.parquet"))
                        .metadata.num_rows}
    f["images"] = sorted(n for n in os.listdir(sp) if n.lower().endswith((".png", ".jpg", ".tif",
                                                                           ".tiff")))[:12] \
        if os.path.isdir(sp) else []
    for n in os.listdir(path):
        if n.endswith("feature_bc_matrix.h5"):
            sub = _blank(os.path.join(path, n))
            try:
                _tenx_h5(os.path.join(path, n), sub)
                if sub["shape"]:
                    out["shape"].update({"n_vars": sub["shape"].get("n_vars")})
                out["facets"].update(sub["facets"])
                f["matrix"] = n
            except Exception as e:
                out["notes"].append(f"{n}: {e}")
            break
    out["facets"]["platform"] = "10x Visium HD" if "binned_outputs" in os.listdir(path) or \
        "square_" in " ".join(os.listdir(path)) else "10x Visium"
    out["facets"].setdefault("assay", "Visium / spot spatial")


def _xenium(path: str, out: dict) -> None:
    f = out["fields"]
    with open(os.path.join(path, "experiment.xenium"), encoding="utf-8") as fh:
        ex = json.load(fh)
    keep = ("run_name", "region_name", "panel_name", "panel_organism", "panel_tissue_type",
            "panel_num_targets_predesigned", "panel_num_targets_custom", "pixel_size",
            "num_cells", "transcripts_per_cell", "instrument_sw_version", "analysis_sw_version",
            "cassette_name", "slide_id", "preservation_method", "chemistry_version",
            "xenium_explorer_files")
    f["experiment"] = {k: ex[k] for k in keep if k in ex and not isinstance(ex[k], dict)}
    if "num_cells" in ex:
        out["shape"] = {"cells": int(ex["num_cells"])}
    tp = os.path.join(path, "transcripts.parquet")
    if os.path.exists(tp):
        import pyarrow.parquet as pq
        out["shape"]["transcripts"] = pq.ParquetFile(tp).metadata.num_rows
    if ex.get("panel_organism"):
        out["facets"]["organism"] = {"human": "Homo sapiens", "mouse": "Mus musculus"}.get(
            str(ex["panel_organism"]).lower(), str(ex["panel_organism"]))
    if ex.get("panel_tissue_type"):
        out["facets"]["tissue"] = str(ex["panel_tissue_type"]).lower()
    if ex.get("region_name"):
        out["facets"]["sample"] = str(ex["region_name"])
    out["facets"]["platform"] = "10x Xenium"
    out["facets"]["assay"] = "Xenium"


def _folder(path: str, out: dict) -> None:
    kinds: dict = {}
    n = 0
    for dp, _dn, names in os.walk(path):
        for name in names:
            n += 1
            k = container_of(os.path.join(dp, name)) if n <= 2000 else "unknown"
            kinds[k] = kinds.get(k, 0) + 1
        if n > 20000:
            out["notes"].append("more than 20,000 files; the count stopped there")
            break
    out["shape"] = {"files": n}
    out["fields"]["containers"] = dict(sorted(kinds.items(), key=lambda kv: -kv[1]))


_EXTRACTORS: dict = {
    "h5ad": _h5ad, "gef": _gef, "tenx-h5": _tenx_h5, "hdf5": _hdf5, "parquet": _parquet,
    "arrow": _arrow, "nifti": _nifti, "dicom": _dicom, "tiff": _tiff, "zarr": _zarr,
    "fastq": _fastq, "fasta": _fasta, "vcf": _vcf, "bam": _bam, "bed": _table_text,
    "gff": _table_text, "csv": _table_text, "gem": _table_text, "tenx-mtx": _tenx_mtx,
    "mtx": _tenx_mtx, "visium": _visium, "xenium": _xenium, "folder": _folder,
}


# ---------------------------------------------------------------------------
# Sidecars and names: what sits beside the file
# ---------------------------------------------------------------------------

#: BIDS sidecar fields about the acquisition (again: nothing about the person).
_BIDS = ("Modality", "MagneticFieldStrength", "Manufacturer", "ManufacturersModelName",
         "RepetitionTime", "EchoTime", "InversionTime", "FlipAngle", "PulseSequenceType",
         "ScanningSequence", "SeriesDescription", "ProtocolName", "SliceThickness",
         "TaskName", "PhaseEncodingDirection", "BodyPart")


def _sidecars(path: str, out: dict) -> None:
    d = path if os.path.isdir(path) else os.path.dirname(path)
    base = os.path.basename(path.rstrip("/"))
    stem = re.sub(r"(\.nii)?(\.gz)?$", "", base) if base.lower().endswith((".nii", ".nii.gz")) \
        else os.path.splitext(base)[0]
    side = out["sidecars"]
    js = os.path.join(d, stem + ".json")
    if not os.path.isdir(path) and os.path.exists(js) and os.path.getsize(js) <= MAX_SIDECAR:
        try:
            with open(js, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                keep = {k: _plain(data[k]) for k in _BIDS if k in data}
                side[os.path.basename(js)] = keep or {k: _plain(v) for k, v in list(data.items())[:24]
                                                       if not isinstance(v, (dict, list))}
                if keep.get("BodyPart"):
                    out["facets"].setdefault("tissue", str(keep["BodyPart"]).lower())
        except (OSError, ValueError):
            pass
    # a BIDS dataset names itself up to four folders above the scan
    up = d
    for _ in range(5):
        dd = os.path.join(up, "dataset_description.json")
        if os.path.exists(dd):
            try:
                with open(dd, encoding="utf-8") as fh:
                    data = json.load(fh)
                side["dataset_description.json"] = {
                    k: _plain(data[k]) for k in ("Name", "BIDSVersion", "DatasetDOI", "License",
                                                 "DatasetType") if k in data}
                out["fields"]["bids_root"] = up
            except (OSError, ValueError):
                pass
            break
        parent = os.path.dirname(up)
        if parent == up:
            break
        up = parent
    m = re.search(r"sub-([A-Za-z0-9]+)", path)
    if m and "bids_root" in out["fields"]:
        out["facets"].setdefault("donor", "sub-" + m.group(1))
        s = re.search(r"ses-([A-Za-z0-9]+)", path)
        if s:
            out["fields"]["bids_session"] = "ses-" + s.group(1)
    try:
        for n in sorted(os.listdir(d)):
            if n.lower().startswith("readme") and len(side) < 6:
                p = os.path.join(d, n)
                if os.path.isfile(p) and os.path.getsize(p) <= MAX_SIDECAR:
                    with open(p, encoding="utf-8", errors="replace") as fh:
                        side[n] = fh.read(600).strip()
                break
    except OSError:
        pass


def _accessions(path: str, out: dict) -> None:
    """Accessions named in the path or in a sidecar: the link from a file back to its archive."""
    try:
        from .mentions import _scan
    except Exception:                                    # pragma: no cover
        return
    text = re.sub(r"[/_\\.]", " ", path) + " " + " ".join(
        v if isinstance(v, str) else json.dumps(v, default=str) for v in out["sidecars"].values())
    try:
        hits = _scan(text)[0]
    except Exception:
        return
    seen = []
    for h in hits:
        acc = getattr(h, "acc", None) or getattr(h, "accession", None) or h
        ident = getattr(acc, "id", None) or getattr(acc, "accession", None) or str(acc)
        if ident and ident not in seen:
            seen.append(str(ident))
    out["accessions"] = seen[:20]


def _blank(path: str) -> dict:
    return {"schema": METADATA_SCHEMA, "path": path, "container": "", "bytes": 0, "modified": 0.0,
            "n_files": 1, "shape": {}, "fields": {}, "facets": {}, "accessions": [],
            "sidecars": {}, "notes": [], "seconds": 0.0}


def _size(path: str) -> tuple:
    if not os.path.isdir(path):
        st = os.stat(path)
        return st.st_size, st.st_mtime, 1
    total = n = 0
    newest = 0.0
    for dp, _dn, names in os.walk(path):
        for name in names:
            try:
                st = os.stat(os.path.join(dp, name))
            except OSError:
                continue
            total += st.st_size
            newest = max(newest, st.st_mtime)
            n += 1
            if n >= 50000:
                return total, newest, n
    return total, newest, n


def extract_metadata(path: str, *, sidecars: bool = True,
                     extractors: Optional[dict] = None) -> dict:
    """Everything `path` states about itself, from headers and sidecars. Never raises for a file
    that exists: what cannot be read becomes a line in `notes`.

    Keys: `schema`, `path` (absolute), `container`, `bytes`, `modified`, `n_files`, `shape`
    (the counts: cells, rows, voxels…), `fields` (format-specific detail), `facets` (catalog
    facets the file states: only values it is unambiguous about), `accessions` (named in the
    path or a sidecar), `sidecars`, `notes`, `seconds`.

    `extractors` adds or replaces readers: `{"myformat": fn(path, out)}`, with `container_of`
    naming the container (or pass a callable under the key `"*"` to run on everything).
    """
    t0 = time.perf_counter()
    p = os.path.abspath(os.path.expanduser(str(path)))
    out = _blank(p)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    try:
        out["bytes"], out["modified"], out["n_files"] = _size(p)
    except OSError as e:
        out["notes"].append(f"size not readable: {e}")
    kind = container_of(p)
    out["container"] = kind
    table = dict(_EXTRACTORS)
    table.update(extractors or {})
    fn: Optional[Callable] = table.get(kind)
    if fn is not None:
        try:
            fn(p, out)
        except ImportError as e:
            out["notes"].append(f"{kind} headers need {e.name or 'an optional package'}, "
                                f"which is not installed")
        except Exception as e:
            out["notes"].append(f"{kind} headers not readable: {type(e).__name__}: {e}")
    elif kind not in ("unknown", "text", "cram", "bcf"):
        out["notes"].append(f"no header reader for {kind}")
    star = table.get("*")
    if star is not None:
        try:
            star(p, out)
        except Exception as e:
            out["notes"].append(f"custom reader failed: {type(e).__name__}: {e}")
    if sidecars:
        try:
            _sidecars(p, out)
        except Exception as e:
            out["notes"].append(f"sidecars not readable: {e}")
        _accessions(p, out)
    out["facets"] = {k: str(v) for k, v in out["facets"].items() if v not in (None, "")}
    out["seconds"] = round(time.perf_counter() - t0, 4)
    return out


def compact(m: dict, columns: int = 150, categories: int = 12, text: int = 300) -> dict:
    """The record trimmed for storage in the catalog or for a model to read: fewer columns
    listed, fewer categories per column, long strings cut. The counts stay exact
    (`n_categories`, `shape`). `columns` caps the tables of columns (`obs_columns`,
    `var_columns`, `columns`); any other mapping is capped at 150 entries."""
    tables = ("obs_columns", "var_columns", "columns")

    def trim(v, cap=150):
        if isinstance(v, str):
            return v if len(v) <= text else v[:text] + "…"
        if isinstance(v, list):
            return [trim(x) for x in v[:64]]
        if isinstance(v, dict):
            out = {}
            for i, (k, x) in enumerate(v.items()):
                if i >= cap:
                    out["…"] = f"{len(v) - cap} more"
                    break
                if k == "categories" and isinstance(x, list):
                    x = x[:categories]
                out[k] = trim(x, columns if k in tables else 150)
            return out
        return v
    return trim({k: v for k, v in m.items() if k != "path"})


def summary_line(m: dict) -> str:
    """One line a person reads: '1,306,127 cells × 27,998 genes, 14 obs columns'."""
    s, f = m.get("shape") or {}, m.get("fields") or {}
    k = m.get("container", "")
    n = lambda v: f"{int(v):,}"                              # noqa: E731
    if "n_obs" in s and "n_vars" in s and s["n_vars"] is not None:
        t = f"{n(s['n_obs'])} cells × {n(s['n_vars'])} features"
        if "obs_columns" in f:
            t += f", {len(f['obs_columns'])} obs columns"
        return t
    if k == "gef" and s:
        return (f"{n(s.get('records', 0))} records, {n(s.get('genes', 0))} genes, bins "
                f"{', '.join(str(b) for b in s.get('bins', []))}")
    if "rows" in s:
        return f"{n(s['rows'])} rows × {n(s.get('columns', 0))} columns"
    if "shape" in s and s["shape"]:
        t = " × ".join(str(x) for x in s["shape"])
        if f.get("voxel_size"):
            t += f" at {' × '.join(str(x) for x in f['voxel_size'])} {f.get('voxel_unit', '')}".rstrip()
        if s.get("axes"):
            t += f" ({s['axes']})"
        return t
    if "read_length" in f:
        rl = f["read_length"]
        t = f"reads of {rl['min']}–{rl['max']} bases" if rl["min"] != rl["max"] else \
            f"reads of {rl['max']} bases"
        return t + (f", {f['instrument']}" if f.get("instrument") else "") + \
            (", paired" if f.get("paired") else "")
    if "samples" in s:
        return f"{n(s['samples'])} samples, {n(s.get('contigs', 0))} contigs"
    if "sequences" in s:
        return f"{n(s['sequences'])} sequences, {n(s['bases'])} bases"
    if "references" in s:
        return f"{n(s['references'])} references" + \
            (f", sorted by {f['sort_order']}" if f.get("sort_order") else "")
    if "cells" in s:
        return f"{n(s['cells'])} cells" + (f", {n(s['transcripts'])} transcripts"
                                           if s.get("transcripts") else "")
    if "spots" in s:
        return f"{n(s['spots'])} spots"
    if "columns" in s:
        return f"{n(s['columns'])} columns"
    if "files" in s:
        return f"{n(s['files'])} files"
    return ""


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m geminga.metadata",
                                 description="What a dataset says about itself, from its headers.")
    ap.add_argument("path", nargs="+")
    ap.add_argument("--json", action="store_true", help="the whole record as JSON")
    a = ap.parse_args(argv)
    for p in a.path:
        m = extract_metadata(p)
        if a.json:
            print(json.dumps(m, indent=1, default=str))
            continue
        print(f"{p}\n  {m['container']}, {m['bytes']:,} bytes: {summary_line(m)}")
        for k, v in m["facets"].items():
            print(f"  {k}: {v}")
        if m["accessions"]:
            print(f"  accessions: {', '.join(m['accessions'])}")
        for note in m["notes"]:
            print(f"  note: {note}")
    return 0


if __name__ == "__main__":                    # pragma: no cover
    import sys
    sys.exit(_main())
