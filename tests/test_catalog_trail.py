"""Header metadata, catalog setup, projects, and the per-dataset access trail."""
import gzip
import json
import os
import struct

import numpy as np
import pytest

import geminga as g
from geminga.journal import Entry, Journal, use_project
from geminga.metadata import compact, extract_metadata, summary_line

h5py = pytest.importorskip("h5py")


@pytest.fixture()
def no_project():
    prev = use_project("")
    yield
    use_project(prev)


def _h5ad(path, n=120, genes=30, tissues=("brain",), organism="Homo sapiens"):
    """An AnnData 0.8+ layout written by hand: categoricals as groups with codes/categories."""
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        X = f.create_group("X")
        X.attrs["encoding-type"] = "csr_matrix"
        X.attrs["shape"] = np.array([n, genes])
        X["data"] = np.ones(n * 2, np.float32)
        X["indices"] = np.tile(np.arange(2, dtype=np.int32), n)
        X["indptr"] = np.arange(0, 2 * n + 1, 2, dtype=np.int64)
        obs = f.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.attrs["column-order"] = np.array(["organism", "tissue", "n_genes"], dtype=object)
        obs.create_dataset("_index", data=np.array([f"c{i}".encode() for i in range(n)]))
        for name, cats in (("organism", [organism]), ("tissue", list(tissues))):
            grp = obs.create_group(name)
            grp.attrs["encoding-type"] = "categorical"
            grp["categories"] = np.array([c.encode() for c in cats])
            grp["codes"] = (np.arange(n) % len(cats)).astype(np.int8)
        obs["n_genes"] = np.arange(n)
        var = f.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=np.array([f"g{i}".encode() for i in range(genes)]))
        f.create_group("obsm")["X_umap"] = np.zeros((n, 2), np.float32)
    return path


def _nifti(path, shape=(5, 6, 7), vox=(3.0, 1.0, 0.5)):
    hdr = bytearray(348)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, *shape, 1, 1, 1, 1)
    struct.pack_into("<hh", hdr, 70, 4, 16)
    struct.pack_into("<8f", hdr, 76, 1.0, *vox, 0, 0, 0, 0)
    hdr[123] = 2                                    # millimetres
    hdr[148:148 + 9] = b"FLAIR 3T\0"
    struct.pack_into("<hh", hdr, 252, 1, 1)
    hdr[344:348] = b"n+1\0"
    with gzip.open(path, "wb") as fh:
        fh.write(bytes(hdr) + b"\0" * 4 + np.zeros(shape, "<i2").tobytes())
    return path


# ---- what a file says about itself ---------------------------------------------------------------

def test_h5ad_headers_give_counts_columns_and_only_unambiguous_facets(tmp_path):
    d = tmp_path / "GSE131928"
    d.mkdir()
    m = extract_metadata(_h5ad(str(d / "one.h5ad"), tissues=("cortex", "striatum")))
    assert m["container"] == "h5ad" and m["shape"] == {"n_obs": 120, "n_vars": 30}
    cols = m["fields"]["obs_columns"]
    assert cols["tissue"] == {"type": "categorical", "n_categories": 2, "categories": ["cortex", "striatum"]}
    assert cols["n_genes"]["type"].startswith("int")
    assert m["fields"]["X"]["nnz"] == 240 and m["fields"]["obsm"] == {"X_umap": [120, 2]}
    # one organism is a fact about the file; two tissues are a set the analyst must name
    assert m["facets"] == {"organism": "Homo sapiens"}
    assert m["accessions"] == ["GSE131928"]           # the folder it sits in
    assert "120 cells × 30 features" in summary_line(m)
    json.dumps(m)                                     # plain data all the way down


def test_nifti_fastq_vcf_and_parquet_headers(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    m = extract_metadata(_nifti(str(tmp_path / "sub-01_FLAIR.nii.gz")))
    assert m["shape"]["shape"] == [5, 6, 7] and m["fields"]["voxel_size"] == [3.0, 1.0, 0.5]
    assert m["fields"]["voxel_unit"] == "mm" and m["fields"]["dtype"] == "int16"
    assert m["fields"]["description"] == "FLAIR 3T" and m["fields"]["decoded_bytes"] == 5 * 6 * 7 * 2

    for r in (1, 2):
        (tmp_path / f"s_R{r}.fastq").write_text(
            f"@A00123:45:HABC:2:1101:1000:2000 {r}:N:0:ACGT\nACGTACGTAC\n+\nIIIIIIIIII\n" * 30)
    m = extract_metadata(str(tmp_path / "s_R1.fastq"))
    f = m["fields"]
    assert f["read_length"] == {"min": 10, "max": 10, "mean": 10.0} and f["instrument"] == "NovaSeq 6000"
    assert f["flowcell"] == "HABC" and f["lane"] == 2 and f["paired"] and f["mate"] == "s_R2.fastq"
    assert m["facets"]["platform"] == "Illumina NovaSeq 6000"

    (tmp_path / "v.vcf").write_text("##fileformat=VCFv4.2\n##reference=file:///ref/GRCm39.fa\n"
                                    "##contig=<ID=1>\n##contig=<ID=2>\n##INFO=<ID=DP,Number=1>\n"
                                    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\tC\n")
    m = extract_metadata(str(tmp_path / "v.vcf"))
    assert m["shape"] == {"samples": 3, "contigs": 2} and m["facets"]["organism"] == "Mus musculus"

    pq.write_table(pa.table({"x": [1.0, 2.0], "y": [0.0, 1.0], "gene": ["a", "b"]}),
                   str(tmp_path / "t.parquet"))
    m = extract_metadata(str(tmp_path / "t.parquet"))
    assert m["shape"]["rows"] == 2 and m["fields"]["columns"]["gene"]["type"] == "string"
    assert m["fields"]["spatial_columns"] == ["x", "y"]


def test_a_broken_file_gives_a_note_not_an_exception(tmp_path):
    p = tmp_path / "bad.h5ad"
    p.write_bytes(b"\x89HDF\r\n\x1a\n" + b"garbage" * 10)
    m = extract_metadata(str(p))
    assert m["bytes"] == p.stat().st_size and m["shape"] == {}
    assert any("not readable" in n for n in m["notes"])
    with pytest.raises(FileNotFoundError):
        extract_metadata(str(tmp_path / "absent.h5ad"))


def test_dicom_reads_the_acquisition_and_nothing_about_the_person(tmp_path):
    pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    d = tmp_path / "series"
    d.mkdir()
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(str(d / "1.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName, ds.PatientID, ds.PatientBirthDate = "Doe^Jane", "ID-777", "19800101"
    ds.Modality, ds.BodyPartExamined, ds.MagneticFieldStrength = "MR", "BRAIN", 3.0
    ds.Rows, ds.Columns = 64, 48
    ds.save_as(str(d / "1.dcm"))
    m = extract_metadata(str(d))
    blob = json.dumps(m)
    assert "Doe" not in blob and "ID-777" not in blob and "19800101" not in blob
    assert m["facets"]["assay"] == "MRI" and m["facets"]["tissue"] == "brain"
    assert m["shape"]["shape"] == [1, 64, 48]


def test_compact_keeps_counts_and_trims_lists():
    m = {"path": "/x", "fields": {"obs_columns": {f"c{i}": {"type": "categorical", "n_categories": 50,
                                                           "categories": [str(j) for j in range(24)]}
                                                  for i in range(200)}}}
    c = compact(m, columns=10, categories=3)
    cols = c["fields"]["obs_columns"]
    assert "path" not in c and len(cols) == 11 and cols["…"] == "190 more"
    assert cols["c0"]["categories"] == ["0", "1", "2"] and cols["c0"]["n_categories"] == 50


# ---- setting a catalog up ----------------------------------------------------------------------------

def test_scan_catalogs_a_tree_once_and_rereads_only_what_changed(tmp_path):
    root = tmp_path / "data"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    _h5ad(str(root / "a" / "s.h5ad"))
    _h5ad(str(root / "b" / "s.h5ad"), n=50)            # the same name in another folder
    _nifti(str(root / "scan.nii.gz"))
    (root / "scan.json").write_text('{"MagneticFieldStrength": 3}')   # a sidecar, not a dataset
    (root / "notes.xyz").write_text("?")
    bundle = root / "store.zarr"
    (bundle / "0").mkdir(parents=True)
    (bundle / ".zgroup").write_text('{"zarr_format": 2}')
    (bundle / "0" / "chunk.parquet").write_bytes(b"")   # inside a bundle: never walked into

    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    seen = []
    rep = c.scan(str(root), project="atlas", on_progress=lambda i, p: seen.append(p))
    assert rep.found == 4 and len(rep.added) == 4 and not rep.errors and rep.skipped == 1
    assert rep.kinds == {"h5ad": 2, "nifti": 1, "zarr": 1} and len(seen) == 4
    keys = sorted(c.entries())
    assert keys == ["s", "s@b", "scan_", "store"]   # ("scan" is a route of the interface)        # the clash is told apart by its folder
    e = c.get("scan_")
    assert e.summary.startswith("5 × 6 × 7 at 3.0 × 1.0 × 0.5 mm") and e.projects == ["atlas"]
    assert e.metadata["extracted"]["sidecars"]["scan.json"] == {"MagneticFieldStrength": 3}
    from geminga.selections import dataset_key
    assert e.dataset_key == dataset_key(str(root / "scan.nii.gz"))["key"]     # the journal's key

    n_events = sum(1 for _ in c.events())
    rep2 = c.scan(str(root), project="atlas")
    assert len(rep2.unchanged) == 4 and not rep2.added and not rep2.updated
    assert sum(1 for _ in c.events()) == n_events + 4   # four one-line "seen" events, no re-read

    _h5ad(str(root / "a" / "s.h5ad"), n=300)             # the file changed
    rep3 = c.scan(str(root))
    assert rep3.updated == ["s"] and c.get("s").metadata["extracted"]["shape"]["n_obs"] == 300
    assert c.validate() == []


def test_a_facet_from_the_file_yields_to_the_analyst_and_never_comes_back(tmp_path):
    p = _h5ad(str(tmp_path / "x.h5ad"))
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    e = c.ensure(p)
    assert e.facets["organism"] == "Homo sapiens" and e.facets["tissue"] == "brain"
    assert sorted(e.metadata["facets_from_file"]) == ["organism", "tissue"]
    c.annotate(e.key, facets={"tissue": "temporal cortex"})
    assert c.get(e.key).metadata["facets_from_file"] == ["organism"]
    _h5ad(p, tissues=("cerebellum",), organism="Mus musculus")      # the file is replaced
    e2 = c.ensure(p, refresh=True)
    assert e2.facets == {"organism": "Mus musculus", "tissue": "temporal cortex"}
    # a fresh Catalog object folds the log to the same state
    assert g.Catalog(c.path).get(e.key).facets == e2.facets


def test_sheet_roundtrip_annotates_by_target_and_keeps_unknown_columns(tmp_path):
    a, b = _h5ad(str(tmp_path / "a.h5ad")), _h5ad(str(tmp_path / "b.h5ad"))
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    c.ensure(a)
    sheet = tmp_path / "sheet.csv"
    c.export_sheet(str(sheet))
    head = sheet.read_text().splitlines()[0].split(",")
    assert head == list(g.SHEET_COLUMNS)
    sheet.write_text("target,key,donor,condition,projects,tags,batch\n"
                     "a.h5ad,ignored,D1,treated,atlas;pilot,keep;qc,B7\n"
                     "b.h5ad,second,D2,,atlas,,B8\n"
                     ",,,,,,\n")
    rep = c.import_sheet(str(sheet))
    assert rep.updated == ["a"] and rep.added == ["second"] and len(rep.errors) == 1
    ea, eb = c.get("a"), c.get("second")
    assert ea.facets["donor"] == "D1" and ea.facets["condition"] == "treated"
    assert ea.facets["organism"] == "Homo sapiens"            # the empty cell changed nothing
    assert ea.projects == ["atlas", "pilot"] and ea.tags == ["keep", "qc"]
    assert ea.metadata["sheet"] == {"batch": "B7"} and "extracted" in ea.metadata
    assert eb.target == b and eb.projects == ["atlas"]
    assert sorted(c.projects()["atlas"]["datasets"]) == ["a", "second"]
    c.unlink("a", "atlas")
    c.forget("second")
    # a project nobody defined exists only through its datasets
    assert "atlas" not in c.projects() and c.get("second") is None and c.key_for(b) is None


def test_projects_can_be_defined_before_anything_is_read(tmp_path):
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    p = c.define_project("atlas", "the mouse brain atlas", lead="SM")
    assert p["description"] == "the mouse brain atlas" and p["lead"] == "SM" and p["datasets"] == []
    c.define_project("atlas", "renamed purpose")
    assert c.projects()["atlas"]["description"] == "renamed purpose"
    with pytest.raises(ValueError):
        c.define_project("  ")


# ---- where a dataset was accessed -------------------------------------------------------------------

def _journal(tmp_path):
    return Journal(str(tmp_path / "j.jsonl"))


def test_records_carry_project_where_and_an_id(tmp_path, no_project):
    j = _journal(tmp_path)
    p = str(tmp_path / "v.nii.gz")
    open(p, "wb").close()
    prev = use_project("ms")
    try:
        a = j.record("load", p, window=[0, 4, 0, 8, 2, 3], where={"axis": 2, "index": np.int64(2)})
        with g.in_project("other"):
            b = j.record("load", p, window=[0, 4, 0, 8, 3, 4], where={"axis": 2, "index": 3})
        c = j.record("load", p, project="explicit")
    finally:
        use_project(prev)
    assert (a.project, b.project, c.project) == ("ms", "other", "explicit")
    assert a.where == {"axis": 2, "index": 2} and len({a.id, b.id, c.id}) == 3
    back = list(j.entries())
    assert [e.id for e in back] == [a.id, b.id, c.id] and back[0].where == {"axis": 2, "index": 2}
    assert [e.id for e in j.search(project="other")] == [b.id]
    assert j.find(b.id).window == [0, 4, 0, 8, 3, 4]
    assert "project=" not in " ".join(back[1].tags)          # a field now, not a tag


def test_older_records_read_with_a_stable_id_and_their_project_tag(tmp_path):
    j = _journal(tmp_path)
    old = {"t": 100.5, "op": "load", "dataset": {"path": "/d/x.gef", "kind": "gef", "key": "k" * 16},
           "window": [0, 10, 0, 10], "tags": ["project=legacy", "frame=3"], "pid": 7, "session": "s1"}
    with open(j.path, "w") as fh:
        fh.write(json.dumps(old) + "\n")
    a, b = list(j.entries())[0], list(j.entries())[0]
    assert a.id and a.id == b.id and a.project == "legacy" and a.where == {}
    n = j.annotate(a.id, "seen before ids existed")
    assert n.ref == a.id and n.window == [0, 10, 0, 10]
    assert [x.note for x in j.search(ref=a.id)] == ["seen before ids existed"]
    assert Entry.from_json(json.loads(a.to_json())).id == a.id


def test_trail_folds_visits_places_and_notes(tmp_path, no_project, monkeypatch):
    import sys
    jm = sys.modules["geminga.journal"]             # (the attribute g.journal is the function)
    j = _journal(tmp_path)
    p = str(tmp_path / "chip.gef")
    open(p, "wb").close()
    clock = [1_000_000.0]
    monkeypatch.setattr(jm.time, "time", lambda: clock[0])

    def rec(dt, *a, **kw):
        clock[0] += dt
        return j.record(*a, **kw)

    rec(0, "open", p, genes=["A", "B"], project="atlas")
    r1 = rec(10, "load", p, window=[0, 100, 0, 100], level={"bin": 50}, nbytes=1000, project="atlas")
    rec(10, "load", p, window=[0, 100, 0, 100], level={"bin": 50}, nbytes=1000, genes=["A"], project="atlas")
    rec(10, "load", p, window=[0, 100, 0, 100], level={"bin": 1}, nbytes=5000, project="atlas")
    clock[0] += 5
    j.annotate(r1, "edge artefact in this corner")
    rec(4000, "load", p, window=[500, 600, 500, 600], level={"bin": 50}, nbytes=10, project="atlas")
    rec(5, "load", p, window=[0, 100, 0, 100], level={"bin": 50}, nbytes=10, project="pilot")
    clock[0] += 5
    j.note(p, "whole chip: keep", project="atlas")
    j.note(p, "check this", window=[900, 950, 900, 950], level={"bin": 50}, project="atlas")
    j.record("load", str(tmp_path / "other.gef"), window=[0, 1, 0, 1], project="atlas")

    t = j.trail(p)
    assert t.n == 9 and t.opened == 1 and t.projects == ["atlas", "pilot"] and t.bytes == 7020
    # the hour's pause splits atlas into two visits; pilot, in the same process, is its own
    assert [(v.project, v.reads) for v in t.visits] == [("atlas", 3), ("atlas", 1), ("pilot", 1)]
    first = t.visits[0]
    assert first.places == 2 and first.bbox == [0, 100, 0, 100] and first.genes == ["A"]
    assert first.levels == [{"bin": 50}, {"bin": 1}] and [n.note for n in first.notes] == ["edge artefact in this corner"]
    places = t.places()
    by_text = {pl.text: pl for pl in places}
    corner = by_text["x 0–100, y 0–100 at bin 50"]
    assert corner.n == 3 and corner.projects == ["atlas", "pilot"] and corner.genes == ["A"]
    assert [n.note for n in corner.notes] == ["edge artefact in this corner"]
    noted = by_text["x 900–950, y 900–950 at bin 50"]
    assert noted.n == 0 and [n.note for n in noted.notes] == ["check this"]
    assert [n.note for n in t.dataset_notes()] == ["whole chip: keep"]
    assert t.last_place()["project"] == "pilot" and t.last_place("atlas")["window"] == [500, 600, 500, 600]
    # two projects interleaved in one sitting: "last" is the newest read, whichever visit began last
    rec(5, "load", p, window=[7, 8, 7, 8], level={"bin": 50}, project="atlas")
    assert j.trail(p).last_place()["window"] == [7, 8, 7, 8]
    assert j.trail(p).last_place("pilot")["window"] == [0, 100, 0, 100]
    assert [pl.window for pl in t.places(project="pilot")] == [[0, 100, 0, 100]]
    only = j.trail(p, project="pilot")
    assert only.n == 1 and len(only.visits) == 1
    md = t.to_markdown()
    assert "edge artefact in this corner" in md and "| atlas |" in md and "x 500–600, y 500–600" in md
    json.dumps(t.to_dict())

    pr = j.projects()
    assert set(pr) == {"atlas", "pilot"} and len(pr["atlas"].datasets) == 2 and pr["atlas"].notes == 3
    d = j.datasets()[t.key]
    assert d.projects == ["atlas", "pilot"] and d.notes == 3
    assert j.trail(str(tmp_path / "never.gef")).n == 0


def test_a_parked_cell_takes_no_slice_until_touched(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    p = str(tmp_path / "t.parquet")
    pq.write_table(pa.table({"a": list(range(100))}), p)
    ws = g.Workspace(ram="64MB")
    a = ws.add("a", p, ram="48MB")
    b = ws.add("b", p, ram="48MB", parked=True)              # would not fit beside a
    assert b.state == "suspended" and b.reserved("ram") == 0 and ws.total_reserved("ram") == 48 << 20
    with pytest.raises(MemoryError):
        _ = b.view
    assert b.state == "suspended"                            # the refusal left it parked
    a.suspend(release_reservation=True)
    assert b.view is not None and b.state == "open" and b.reserved("ram") == 48 << 20
    ws.close()


def test_compact_rewrites_the_log_to_the_same_catalog(tmp_path):
    p = _h5ad(str(tmp_path / "x.h5ad"))
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    c.define_project("atlas", "first words")
    c.define_project("atlas", "the atlas")
    for _ in range(6):
        c.ensure(p, refresh=True, project="atlas")
    c.annotate("x", facets={"donor": "D1"}, note="mine")
    c.ensure(_h5ad(str(tmp_path / "gone.h5ad")))
    c.forget("gone")
    before, projects = c.entries(), c.projects()
    r = c.compact()
    assert r["events_after"] == 2 and r["events_before"] > 10 and r["after"] < r["before"] / 3
    fresh = g.Catalog(c.path)
    assert fresh.entries() == before and fresh.projects() == projects
    assert fresh.get("x").facets["donor"] == "D1" and fresh.get("gone") is None
    assert fresh.get("x").metadata["facets_from_file"] == ["organism", "tissue"]
    assert os.path.exists(c.path + ".bak") and c.validate() == []
    c.ensure(p)                                          # and it goes on working
    assert c.get("x").projects == ["atlas"]


def test_a_file_named_like_a_route_gets_a_key_the_interface_can_reach(tmp_path):
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    assert c.ensure(_h5ad(str(tmp_path / "scan.h5ad"))).key == "scan_"
    assert c.ensure(_h5ad(str(tmp_path / "sheet.h5ad"))).key == "sheet_"


def test_facet_columns_are_found_under_their_usual_spellings():
    from geminga.metadata import suggest_facets
    one = lambda v: {"type": "categorical", "n_categories": 1, "categories": [v]}   # noqa: E731
    cols = {"Species Name": one("Mus musculus"), "donorId": one("M7"), "tissue-type": one("liver"),
            "Sample.ID": one("S1"), "timepoint": {"type": "categorical", "n_categories": 2,
                                                  "categories": ["0h", "4h"]}}
    assert suggest_facets(cols) == {"organism": "Mus musculus", "donor": "M7", "tissue": "liver",
                                    "sample": "S1"}


def test_earlier_reads_can_be_filed_under_a_project_afterwards(tmp_path, no_project, monkeypatch):
    import sys
    jm = sys.modules["geminga.journal"]
    j = _journal(tmp_path)
    p, q = str(tmp_path / "a.gef"), str(tmp_path / "b.gef")
    open(p, "wb").close(), open(q, "wb").close()
    clock = [2_000_000.0]
    monkeypatch.setattr(jm.time, "time", lambda: clock[0])

    def rec(dt, *a, **kw):
        clock[0] += dt
        return j.record(*a, **kw)

    r1 = rec(0, "load", p, window=[0, 1, 0, 1])
    r2 = rec(100, "load", p, window=[1, 2, 1, 2])
    r3 = rec(100, "load", p, window=[2, 3, 2, 3], project="kept")
    rec(100, "load", q, window=[0, 1, 0, 1])
    size = os.path.getsize(j.path)
    clock[0] += 50
    j.assign(p, "pilot", until=r1.t + 50)                # only the first read
    clock[0] += 50
    j.assign(p, "atlas")                                 # everything else unfiled, up to now
    r5 = rec(100, "load", p, window=[4, 5, 4, 5])        # after the assignment: not swept in
    with open(j.path, "rb") as fh:
        assert fh.read(size) and fh.seek(0) == 0 and len(fh.read()) > size   # appended, not rewritten
    by_id = {e.id: e.project for e in j.entries()}
    assert (by_id[r1.id], by_id[r2.id], by_id[r3.id], by_id[r5.id]) == ("pilot", "atlas", "kept", "")
    assert [e.id for e in j.search(project="atlas")] == [r2.id]
    t = j.trail(p)
    assert t.n == 4 and t.projects == ["pilot", "atlas", "kept"]           # assign records are not accesses
    pr = j.projects()
    assert pr["atlas"].n == 1 and "" in pr and len(pr[""].datasets) == 2    # b.gef and the late read
    assert j.datasets()[t.key].n == 4
    assert Journal(j.path).search(project="pilot")[0].id == r1.id          # another reader sees the same
    with pytest.raises(ValueError):
        j.assign(p, " ")


def test_a_wished_key_never_takes_over_another_file(tmp_path):
    a, b = _h5ad(str(tmp_path / "a.h5ad")), _h5ad(str(tmp_path / "b.h5ad"), n=40)
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    c.ensure(a, key="ref")
    c.annotate("ref", facets={"donor": "D1"})
    e = c.ensure(b, key="ref")                      # the name is taken by another file
    assert e.key == "b" and c.get("ref").target == a and c.get("ref").facets["donor"] == "D1"
    # the same through a sheet, whose key column is typed by hand
    sheet = tmp_path / "s.csv"
    (tmp_path / "c.h5ad").write_bytes(open(a, "rb").read())
    sheet.write_text("key,target\nref,c.h5ad\nodd/na#me?,d.h5ad\n")
    rep = c.import_sheet(str(sheet))
    assert c.get("ref").target == a and rep.added == ["c", "odd_na_me_"]
    assert all(ch not in k for k in c.entries() for ch in "/#?%")


def test_a_semicolon_sheet_from_a_spreadsheet_reads(tmp_path):
    a = _h5ad(str(tmp_path / "a.h5ad"))
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    sheet = tmp_path / "s.csv"
    sheet.write_text('target;donor;tags;projects\na.h5ad;D4;"x;y";"p1;p2"\n', encoding="utf-8-sig")
    rep = c.import_sheet(str(sheet))
    e = c.get("a")
    assert rep.added == ["a"] and not rep.errors and e.target == a
    assert e.facets["donor"] == "D4" and e.tags == ["x", "y"] and e.projects == ["p1", "p2"]


def test_finding_an_entry_by_path_stays_right_as_the_log_changes(tmp_path):
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    paths = [str(tmp_path / f"f{i}.bin") for i in range(300)]
    for i, p in enumerate(paths):
        c.record(f"k{i}", p)
    assert [c.key_for(p) for p in paths[::50]] == [f"k{i}" for i in range(0, 300, 50)]
    c.record("twin", paths[7])                       # a second entry naming the same file
    assert c.key_for(paths[7]) == "k7"               # the older one is found
    c.forget("k7")
    assert c.key_for(paths[7]) == "twin"             # ...until it is forgotten
    c.record("k8", str(tmp_path / "moved.bin"))      # an entry's file changes
    assert c.key_for(paths[8]) is None and c.key_for(str(tmp_path / "moved.bin")) == "k8"
    c.note_local("k9", str(tmp_path / "copy.bin"))
    assert c.key_for(str(tmp_path / "copy.bin")) == "k9"
    other = g.Catalog(c.path)                        # another process writes
    other.record("late", str(tmp_path / "late.bin"))
    assert c.key_for(str(tmp_path / "late.bin")) == "late"
    assert c.key_for(str(tmp_path / "never.bin")) is None


def test_compaction_refuses_when_someone_else_is_writing(tmp_path, monkeypatch):
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    for i in range(5):
        c.record("k", str(tmp_path / "f.bin"), note=f"n{i}")
    real = g.Catalog.projects
    def projects_then_a_write(self):                 # an append lands in the middle of compact()
        out = real(self)
        if self is c and not getattr(c, "_poked", False):
            c._poked = True
            g.Catalog(c.path).record("intruder", str(tmp_path / "i.bin"))
        return out
    monkeypatch.setattr(g.Catalog, "projects", projects_then_a_write)
    with pytest.raises(RuntimeError, match="written to during compaction"):
        c.compact()
    monkeypatch.undo()
    assert c.get("intruder") is not None and not os.path.exists(c.path + ".compact")
    r = c.compact()
    assert r["events_after"] == 2 and c.get("k").note == "n4" and c.get("intruder") is not None


def test_only_what_the_profiler_was_unsure_of_is_unsettled(tmp_path):
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    c.ensure(_h5ad(str(tmp_path / "a.h5ad")))        # cataloged from headers; never profiled
    assert c.unsettled() == []
    c.record("a", str(tmp_path / "a.h5ad"), confident=False)
    assert [e.key for e in c.unsettled()] == ["a"]


def test_two_ways_to_one_file_are_one_entry_and_a_changed_bundle_is_seen(tmp_path):
    real = tmp_path / "data"
    real.mkdir()
    p = _h5ad(str(real / "a.h5ad"))
    os.symlink(str(real), str(tmp_path / "link"))
    c = g.Catalog(str(tmp_path / "cat.jsonl"))
    e = c.ensure(p)
    assert c.key_for(str(tmp_path / "link" / "a.h5ad")) == e.key
    assert c.ensure(str(tmp_path / "link" / "a.h5ad")).key == e.key and len(c.entries()) == 1
    # a dataset that is a folder: a rescan notices a change at its top level, without a walk
    store = real / "img.zarr"
    (store / "0").mkdir(parents=True)
    (store / ".zgroup").write_text('{"zarr_format": 2}')
    (store / ".zattrs").write_text('{"multiscales": [{"version": "0.4", "axes": ["y", "x"], "datasets": [{"path": "0"}]}]}')
    r1 = c.scan(str(real))
    assert "img" in r1.added and c.get("img").metadata["extracted"]["fields"]["levels"] == 1
    assert c.scan(str(real)).unchanged == ["a", "img"]
    (store / "1").mkdir()
    (store / ".zattrs").write_text('{"multiscales": [{"version": "0.4", "axes": ["y", "x"], "datasets": [{"path": "0"}, {"path": "1"}]}]}')
    future = os.stat(str(store / ".zattrs")).st_mtime + 5
    os.utime(str(store / ".zattrs"), (future, future))
    r3 = c.scan(str(real))
    assert r3.updated == ["img"] and c.get("img").metadata["extracted"]["fields"]["levels"] == 2
