"""What the interface may see of the file system, and what each file is at a glance.

The server only lists and opens paths under its roots (the home directory by default, plus
any `--root`). A path is resolved — symlinks and `..` included — before it is checked, so a
link out of a root is refused like any other path outside it.

`kind_of()` is the cheap guess the file browser shows: extension first, then a peek at a
directory's names (a 10x matrix triple, a DICOM series, a Space Ranger or Xenium bundle). The
real identification is `geminga.profile()`, which the browser runs on request.
"""
from __future__ import annotations

import os
import stat
from typing import Iterable, Optional

from .web import HTTPError

__all__ = ["Roots", "kind_of", "FAMILY", "OPENABLE"]

# kind -> the screen family that shows it. A Visium (Space Ranger) bundle is a map of its spots.
# Arrow IPC files are listed and profiled but not opened: the core has a streaming reader for
# them, not yet a navigable view (they can be converted to Parquet). Xenium bundles are listed;
# their transcripts.parquet opens as a table.
FAMILY = {
    "gef": "map", "gem": "map", "remote-gef": "map", "visium": "map",
    "h5ad": "rows", "parquet": "rows", "tenx": "rows",
    "image": "image", "volume": "volume", "fastx": "sequence",
}
OPENABLE = set(FAMILY)

_EXT = (
    (".gef", "gef"), (".gem.gz", "gem"), (".gem", "gem"),
    (".h5ad", "h5ad"), (".h5", "tenx"), (".hdf5", "tenx"),
    (".parquet", "parquet"), (".pq", "parquet"),
    (".arrow", "arrow"), (".feather", "arrow"), (".ipc", "arrow"),
    (".fastq.gz", "fastx"), (".fq.gz", "fastx"), (".fasta.gz", "fastx"), (".fa.gz", "fastx"),
    (".fastq", "fastx"), (".fq", "fastx"), (".fasta", "fastx"), (".fa", "fastx"), (".fna", "fastx"),
    (".ome.tiff", "image"), (".ome.tif", "image"), (".tiff", "image"), (".tif", "image"),
    (".nii.gz", "volume"), (".nii", "volume"), (".dcm", "volume"),
    # genomic files Look inside reads by region (variants, alignments, intervals): GEMINGA does not
    # open them in a screen of their own, but the index, the sky and the gallery show them
    (".vcf.gz", "variants"), (".vcf.bgz", "variants"), (".vcf", "variants"), (".bcf", "variants"),
    (".bam", "alignments"), (".cram", "alignments"), (".sam.gz", "alignments"), (".sam", "alignments"),
    ("fragments.tsv.gz", "intervals"), (".bed.gz", "intervals"), (".bed", "intervals"),
    (".bedgraph.gz", "intervals"), (".narrowpeak.gz", "intervals"), (".broadpeak.gz", "intervals"),
    (".gff3.gz", "intervals"), (".gff.gz", "intervals"), (".gtf.gz", "intervals"),
    (".gff3", "intervals"), (".gff", "intervals"), (".gtf", "intervals"),
    (".csv", "table"), (".tsv", "table"), (".xlsx", "table"), (".xlsm", "table"),
    (".jsonl", "log"), (".mtx", "mtx"), (".mtx.gz", "mtx"),
)


def kind_of(path: str, is_dir: Optional[bool] = None) -> str:
    """A one-word guess at what a path holds, from its name and, for a directory, its listing."""
    low = path.lower().rstrip("/\\")
    if is_dir is None:
        is_dir = os.path.isdir(path)
    if is_dir:
        if low.endswith(".zarr"):
            return "image"
        try:
            names = os.listdir(path)[:400]
        except OSError:
            return "folder"
        ln = {n.lower() for n in names}
        if any(n.startswith("matrix.mtx") for n in ln) and any(n.startswith("barcodes") for n in ln):
            return "mtx"
        if "experiment.xenium" in ln or "transcripts.parquet" in ln:
            return "xenium"
        if "spatial" in ln and any(n.endswith(".h5") for n in ln):
            return "visium"
        if sum(1 for n in ln if n.endswith((".dcm", ".ima"))) >= 3:
            return "volume"
        return "folder"
    for ext, kind in _EXT:
        if low.endswith(ext):
            return kind
    return "file"


class Roots:
    """The directories the interface may read and write under."""

    def __init__(self, roots: Iterable[str]):
        self.set(roots)

    def set(self, roots: Iterable[str]) -> None:
        out = []
        for r in roots:
            if not r:
                continue
            p = os.path.realpath(os.path.abspath(os.path.expanduser(str(r))))
            if p not in out:
                out.append(p)
        self.roots = out

    def resolve(self, path: str, must_exist: bool = True) -> str:
        """The real path, if it lies under a root; 403 otherwise, 404 if it must exist and doesn't."""
        if not path:
            raise HTTPError(400, "no path given")
        if "://" in str(path):
            return str(path)                       # URLs are not file-system paths
        p = os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))
        if not self.allowed(p):
            raise HTTPError(403, f"{path} is outside the folders this interface may use; add its "
                                 f"folder under Settings, or start it with --root")
        if must_exist and not os.path.exists(p):
            raise HTTPError(404, f"{path} does not exist")
        return p

    def allowed(self, real: str) -> bool:
        for r in self.roots:
            try:
                if os.path.commonpath([real, r]) == r:
                    return True
            except ValueError:                     # different drives on Windows
                continue
        return False

    def listing(self, path: str, show_hidden: bool = False, limit: int = 5000) -> dict:
        p = self.resolve(path)
        if not os.path.isdir(p):
            raise HTTPError(400, f"{path} is not a folder")
        entries = []
        try:
            names = sorted(os.listdir(p), key=lambda s: s.lower())
        except PermissionError:
            raise HTTPError(403, f"{path} cannot be read")
        truncated = len(names) > limit
        for name in names[:limit]:
            if not show_hidden and name.startswith("."):
                continue
            full = os.path.join(p, name)
            try:
                st = os.stat(full)
            except OSError:
                continue
            is_dir = stat.S_ISDIR(st.st_mode)
            kind = kind_of(full, is_dir)
            entries.append({"name": name, "path": full, "dir": is_dir,
                            "size": None if is_dir else int(st.st_size),
                            "mtime": int(st.st_mtime), "kind": kind,
                            "openable": kind in OPENABLE})
        # folders first, then files, each alphabetically
        entries.sort(key=lambda e: (not e["dir"] or e["kind"] not in ("folder",), e["name"].lower()))
        parent = os.path.dirname(p)
        return {"path": p, "parent": parent if self.allowed(parent) and parent != p else None,
                "entries": entries, "truncated": truncated,
                "crumbs": self._crumbs(p)}

    def _crumbs(self, p: str) -> list:
        out = []
        cur = p
        while True:
            if self.allowed(cur):
                out.append({"name": os.path.basename(cur) or cur, "path": cur})
            parent = os.path.dirname(cur)
            if parent == cur or not self.allowed(parent):
                break
            cur = parent
        return list(reversed(out))
