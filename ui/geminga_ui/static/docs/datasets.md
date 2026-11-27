# Managing datasets: the catalog, what a file says, projects, and where you were

Three questions come back every week of a project:

1. *What datasets do I have, and what is in each?* The **catalog** answers, from each file's own
   headers.
2. *Where exactly did I look in this one, when, and for which project?* The **journal** answers,
   folded into a **trail**.
3. *How do I keep twenty of them open on a laptop?* The **workspace** answers, by letting
   datasets take turns.

To let a language model ask these questions for you, see [Working with language models](llm.md).

This page covers all three from Python and the command line. The interface's side of it (the
Open datasets screen, the project switcher, the Trail tab) is in the [interface guide](ui.md).

```python
import geminga as g

cat = g.catalog()                                  # ~/.geminga/catalog.jsonl
cat.scan("~/data/glioma", project="glioma-atlas")  # every dataset under it, from its headers

g.use_project("glioma-atlas")                      # every read from now on is filed under it
v = g.view("~/data/glioma/MGH101.h5ad")
v.select(0, 5000); cells = v.load()                # recorded: window, level, time, project

j = g.journal()
j.note(v, "macrophage cluster is large here", window=[0, 5000])
t = j.trail("~/data/glioma/MGH101.h5ad")
t.print()                                          # visits, places and notes, newest first
t.last_place()                                     # the answer to "take me back"
```

[![From a folder to a trail](_static/architecture/l3-dataset-memory.svg)](_static/architecture/l3-dataset-memory.svg)

## What a file says about itself: `extract_metadata`

`g.extract_metadata(path)` reads **headers, footers and sidecar files, never the data**. It
takes no memory budget and runs in milliseconds on a file of any size, which is what makes
cataloging a whole disk practical.

```python
m = g.extract_metadata("atlas.h5ad")
m["container"]                # "h5ad"
m["shape"]                    # {"n_obs": 1306127, "n_vars": 27998}
m["fields"]["obs_columns"]    # {"tissue": {"type": "categorical", "n_categories": 2,
                              #             "categories": ["cortex", "striatum"]}, ...}
m["facets"]                   # {"organism": "Mus musculus"}: only what the file is unambiguous about
m["accessions"]               # ["GSE131928"]: named in the path or a sidecar
```

```console
$ python -m geminga.metadata sub-01_ses-1_FLAIR.nii.gz
sub-01_ses-1_FLAIR.nii.gz
  nifti, 210,009 bytes: 48 × 64 × 64 at 3.0 × 1.0 × 1.0
  assay: MRI
  donor: sub-01
```

The result is a plain dict with fixed top-level keys (`METADATA_SCHEMA = "geminga.metadata/1"`):

| key | what it holds |
|---|---|
| `container` | which reader applied (the table below) |
| `bytes`, `modified`, `n_files` | on disk; a folder is summed |
| `shape` | the counts: cells and features, rows and columns, voxels, samples, reads |
| `fields` | format-specific detail: columns with their types, voxel size, reference, instrument |
| `facets` | catalog facets the file *states*: a value appears only when it is unambiguous |
| `accessions` | archive accessions named in the path or in a sidecar (`GSE…`, `PRJNA…`, a DOI) |
| `sidecars` | what sits beside it: a BIDS JSON, `dataset_description.json`, the start of a README |
| `notes` | what could not be read, in words. A file that exists never raises |

What is read from each container:

| container | read from | gives |
|---|---|---|
| `h5ad` | HDF5 group attributes and the categories of categorical columns | cells × features, nnz and density, every `obs`/`var` column with its type and categories, layers, `obsm`, `uns` keys, `uns["title"]`/`schema_version`, whether `raw` and a spatial embedding exist |
| `gef` | group attributes of each bin level | records and genes per bin, the extent, resolution in nm, the chip serial |
| `tenx-h5`, `tenx-mtx` | the `matrix` group; the `.mtx` size line and `features.tsv` | cells × features, feature types (Gene Expression, Peaks, Antibody Capture), genome, chemistry |
| `visium`, `xenium` | `scalefactors_json.json`, tissue positions; `experiment.xenium` | spots; cells, transcripts, panel organism and tissue, region name |
| `parquet`, `arrow` | the footer | rows, row groups, every column and type, compression, writer, key-value metadata, likely x/y columns |
| `nifti` | the 348-byte header | shape, voxel size and unit, data type, time step, space (scanner, MNI…), description, decoded size |
| `dicom` | the first file's acquisition tags | modality, sequence, field strength, TR/TE, pixel spacing, body part, scanner |
| `tiff`, `zarr` | IFDs and OME-XML; `.zattrs`/`.zarray`/`zarr.json` | shape and axes, pyramid levels, tile size, pixel size, channel names, magnification |
| `fastq` | the first 2,000 records | read length, quality offset, instrument (from the header), flowcell, lane, the mate file |
| `fasta` | the `.fai` if there is one | sequences, total bases, names |
| `vcf` | the header | samples, contigs, reference and assembly, INFO/FORMAT counts, the index beside it |
| `bam` | the BGZF-inflated header | references, sort order, read-group samples and platforms, programs, the index |
| `bed`, `gff`, `csv`, `gem` | the first lines | columns, delimiter, `##genome-build` |

**Column names are matched loosely.** `Donor ID`, `donor-id`, `donorId` and `donor_id` are one
name, and each facet knows several (`organism`, `species`, `organism_name`, `species_name`;
`tissue`, `organ`, `anatomical_site`, `brain_region`; `donor_id`, `patient`, `subject_id`,
`animal_id`; …: `_FACET_COLUMNS` in `metadata.py`).

**Facets are only suggested when the file leaves no doubt.** An `obs` column `organism` with one
category is a fact about the file. A `tissue` column with two is a *set*: it is listed in
`fields`, and the facet is left for you. A genome build maps to its organism (`GRCh38` → *Homo
sapiens*). A DICOM `BodyPartExamined` becomes the tissue.

**Identifying fields are never read.** A DICOM header holds the patient's name, id and birth
date. The reader asks pydicom for a fixed list of acquisition tags and nothing else
(`_DICOM_FIELDS` in `metadata.py`); a test writes a patient into a file and checks none of it
appears in the result. The same holds for BIDS sidecars.

**Adding a format.** `extract_metadata(path, extractors={"myformat": fn})` where
`fn(path, out)` fills `out["shape"]`, `out["fields"]` and `out["facets"]`; the key `"*"` runs on
every file. To make it permanent, add the function to `_EXTRACTORS` and the extension to `_EXT`.

## Setting a catalog up

The catalog is one entry per dataset in an append-only JSONL file
(`~/.geminga/catalog.jsonl`, schema `geminga.catalog/1`). There are three ways to fill it, and
they combine.

### 1. Scan a folder

```python
rep = cat.scan("~/data", project="atlas")
print(rep.line())
# 412 found under /home/me/data: 412 added, 0 updated, 0 unchanged, 0 problems, 1.9 s
#   (220 fastq, 96 h5ad, 60 nifti, 24 parquet, 12 gef)
```

```console
$ python -m geminga.catalog scan ~/data --project atlas
$ python -m geminga.catalog list glioma
$ python -m geminga.catalog show MGH101
```

- Every file of a kind GEMINGA knows gets an entry with its headers read. Index and sidecar
  files (`.fai`, `.tbi`, `.bai`, `.json`, images, logs) are not datasets.
- A folder that **is** a dataset is one entry and is not walked into: a Zarr store, a Visium or
  Xenium bundle, a 10x matrix folder, a DICOM series.
- **Run it again whenever you like.** A file whose size has not changed costs one `stat` and one
  short line in the log; only changed files are read again (`refresh=True` forces it).
- `profile=True` also runs the assay profiler on each (slower: it looks at content).
- `facets={"donor": "D7"}` and `tags=[...]` apply to everything found: a folder of one donor's
  scans, say.
- `include=["h5ad", "gef"]` and `exclude=["*/tmp/*"]` take container names or glob patterns.
- Two paths to one file (a symlink) find one entry. A dataset that is a folder is read again
  when anything at its top level changed (one listing, not a walk); a change deep inside a
  store that touches nothing at the top needs `refresh=True`.

**Keys.** An entry's key is the file's stem (`MGH101`). When two files share a stem, the later
one is told apart by its folder: `s` and `s@b`, then `s@a.b`. A key is one segment of a URL:
`/`, `\`, `#`, `?` and `%` in a name become `_`. A file called `scan`, `sheet`, `facets` or
`projects` gets a trailing underscore (`scan_`), because those names are routes of the
interface. A key you ask for (`ensure(key=)`, a sheet's `key` column) is a wish: if it already
belongs to another file, the new entry gets a name of its own and the other is left alone.

**Cost.** Finding a file's entry is one dictionary lookup (`key_for`), so a scan stays linear.
Measured here on 3,000 small VCFs in 30 folders: 1.1 s the first time, 0.24 s for a rescan
that finds nothing changed.

**Keeping the log small.** The catalog is a log of every change, and a full record is written
whenever a file changes or `refresh=True` is used. `cat.compact()` (or `python -m geminga.catalog
compact`) rewrites it as its current state: one event per entry and per defined project. The
result is read back and compared with the original before anything is replaced, and the old log
is kept as `catalog.jsonl.bak`. Only the history goes.

### 2. Fill a sheet in

Facets that no header states (donor, condition, the tissue of a mixed file) are quickest typed
into a spreadsheet:

```python
cat.export_sheet("catalog.csv")          # one row per dataset, a column per facet
# ... fill organism, tissue, donor, condition in Excel or LibreOffice ...
cat.import_sheet("catalog.csv")          # rows are matched by target
```

Columns (`g.SHEET_COLUMNS`): `key, target, kind, summary, size_bytes, projects, organism, tissue,
assay, disease, sample, donor, condition, platform, accessions, url, tags, note`. Lists use `;`.
An **empty cell changes nothing**, so a half-filled sheet is safe to import. The delimiter is
read from the header line: comma, tab, or the semicolon a spreadsheet writes where the comma is
the decimal mark (Romanian, German, French settings). Columns the catalog
does not know (a `batch`, a `flowcell`) are kept under `metadata["sheet"]`. A sample sheet from a
sequencing run works as it is if it has a `path` or `target` column; rows whose file is not on
this machine are kept and reported.

### 3. Open things

Opening a dataset in the interface, or adding a cell to a `Workspace` that was given a catalog,
records it. `cat.ensure(path, project=...)` is the call: it finds the entry by path (whatever its
key), makes one if there is none, reads the headers the first time and when the file's size
changes, and adds the project.

### Whose value is it: the file's, the profiler's, or yours

An entry's `facets` can come from three places, and the catalog remembers which:

| source | recorded in | overwritten by |
|---|---|---|
| the file's headers | `metadata["facets_from_file"]` lists the keys | a newer read of the headers, or you |
| the profiler (the `assay` facet only) | `metadata["assay_from_profiler"]` is `True` | a newer profile, or you |
| you (`annotate`, `record(facets=)`, a sheet) | nothing: it is simply the value | only you |

Once you set a facet, no later scan or profile changes it. This is tested: a file is replaced
with one stating another tissue, and the tissue you typed survives.

### Entry fields added in 0.21

`projects`, `dataset_key` (the same key the journal uses, so the two files join), `accessions`,
`size_bytes`, `summary`. They are additive; the schema number is unchanged, and
`CatalogEntry.from_event` ignores fields it does not know, so older readers of the file keep
working. `cat.forget(key)` drops an entry from the current view (the log keeps its history).

## Projects

A project is a name. Nothing needs to be created before it is used:

```python
g.use_project("glioma-atlas")            # process-wide, until changed
with g.in_project("pilot"):              # for the records written inside
    ...
```

```console
$ GEMINGA_PROJECT=glioma-atlas python my_analysis.py
```

Every journal record written while a project is set carries it in its `project` field. A
project *can* also be defined, which gives it a description and lists it before anything was
read for it:

```python
cat.define_project("glioma-atlas", "Tumour and immune programs across GBM donors", lead="SM")
cat.link("MGH101", "glioma-atlas")       # membership without a read
cat.projects()                           # {name: {description, created, datasets: [keys]}}
j.projects()                             # {name: ProjectTrail}: what was read, how much, when
```

**Reads made before you set a project** can be filed afterwards:

```python
j.assign("chip.gef", "glioma-atlas")                       # every earlier read without a project
j.assign("chip.gef", "pilot", since=t0, until=t1)          # only those in a span
```

Nothing is rewritten. One `assign` record is appended, and every reader of the journal
(`entries`, `search`, `trail`, `projects`) shows the earlier reads with that project from then
on. A read that already has a project keeps it, and reads made after the call are not swept
in. A tool that reads `journal.jsonl` without GEMINGA applies the same rule: a record whose
`project` is empty takes the project of the first `assign` record with the same `dataset.key`
whose `where.since ≤ t ≤ where.until`. This is how a journal written before 0.21 gets its projects.

So "which datasets belong to this project" has two honest answers that the interface merges:
the ones you *put* in it (the catalog) and the ones you *read* for it (the journal).

```console
$ python -m geminga.journal projects
glioma-atlas               14 datasets   1,204 records    2.1 GB  2026-10-02…2026-11-10
ms-lesions                  6 datasets     310 records  640.0 MB  2026-11-03…2026-11-09
```

## Where exactly a dataset was accessed

Every piece a reader hands out is one journal record. Since 0.21 a record holds everything
needed to say *where*:

| field | meaning |
|---|---|
| `t` | when (unix time) |
| `dataset` | path, kind, key (blake2b of path and size), fingerprint |
| `window` | the exact half-open window, in the dataset's own coordinates |
| `level` | the resolution: `{"bin": 50}` for a GEF, `{"zoom", "stride"}` for a decimating view |
| `where` | **coordinates a window cannot hold** (new) |
| `genes` | the gene filter in force |
| `project` | what it was read for (new; a first-class field, not a tag) |
| `id` | the record's own id, so a later note can point at it (new) |
| `ref` | on a note: the id of the record it is about (new) |
| `via`, `selection`, `session`, `host`, `pid` | who asked, and from which sitting |

`where` is a small dict. Any key is accepted; these are the ones GEMINGA's readers and the
interface write (`journal.WHERE_KEYS`), so their meaning is fixed:

| key | example | for |
|---|---|---|
| `axis`, `index` | `{"axis": 2, "index": 88}` | the plane of a volume that was shown |
| `point` | `{"point": [1200.5, 880.0]}` | a place looked at, not a range |
| `locus` | `{"locus": "chr7:55019017-55211628"}` | a genomic region |
| `rows`, `cells` | `{"cells": 412}` | named records, or a count of them |
| `channel`, `frame` | `{"channel": 2}` | an image channel, a time frame |
| `columns`, `pattern` | `{"pattern": "ACGTNN"}` | what was read or searched for |

```python
with g.journal_recording(where={"locus": "chr7:55019017-55211628"}, via="my-pipeline"):
    reads = bam.fetch("chr7", 55019017, 55211628)

j.search(project="glioma-atlas", overlaps=(1000, 2000, 1000, 2000))
```

**Older journals keep working.** A record written before 0.21 has no `id`; one is derived on
read from fields that do not change (time, process, operation, dataset, window), so it is the
same every time and a note can still point at it. A record that carried `project=x` as a tag is
read as project `x`.

### Notes

```python
j.note(v, "edge artefact in this corner", window=[0, 100, 0, 100], level={"bin": 50})
j.note("scan.nii.gz", "lesion 3 is new", where={"axis": 2, "index": 88})
j.note(v, "use as the reference donor")            # about the dataset as a whole

e = j.tail(1)[0]
j.annotate(e, "this is the window in figure 2")    # about one earlier access
```

The journal is append-only, so `annotate` does not edit the access: it writes a `note` record
carrying the same dataset, window, level and `where`, with `ref` set to the access's id.

```console
$ python -m geminga.journal note chip.gef "check the left edge" --window 0,100,0,100
$ python -m geminga.journal note chip.gef "figure 2" --ref 3fa9c1d2e07b
```

### The trail

`j.trail(dataset, project=None)` folds one dataset's records into an `AccessTrail`:

- **`visits`** — a visit is one sitting: one process, one project, no pause longer than half an
  hour (`gap=1800`). Each has its start and end, the project, how many reads and distinct
  places, the bytes, the union of its windows, the levels and gene filters used, its notes, and
  `last`: where it ended.
- **`places()`** — each distinct place read (window + level + `where`), newest first, with how
  often it was read, by which projects, and the notes written there. A note belongs to a place
  when it points at a record of it or was written with the same coordinates. A note at a place
  nothing was read from is listed too, with `n == 0`.
- **`dataset_notes()`** — the notes about the dataset as a whole.
- **`last_place(project=None)`** — `{"window", "level", "where", "genes", "t", "entry",
  "project"}`: the single answer to "take me back". `j.replay(j.find(lp["entry"]))` reopens
  exactly that window.
- **`to_markdown()`** — the trail as a page for a lab notebook.

```console
$ python -m geminga.journal trail MGH101.h5ad
MGH101.h5ad  (4f7c2f636d1fe6de)  /data/glioma/MGH101.h5ad
  212 records, 5 visits, 1.4 GB; projects: glioma-atlas, pilot
  2026-11-10 14:02–14:40 [glioma-atlas]  88 reads, 31 places, 610.2 MB  cells 0–8000
      note at cells 0–400: macrophage cluster is large here
  2026-11-08 09:15–09:31 [pilot]  12 reads, 4 places, 80.1 MB  cells 0–2000
  last place: cells 6000–8000 at zoom 0, stride 1

$ python -m geminga.journal trail MGH101.h5ad --markdown > MGH101.trail.md
```

Nothing in the trail is stored. It is always derived from the journal, so it cannot disagree
with it, and deleting the trigram index or moving the journal loses nothing.

**Cost.** `trail()` scans the journal for one dataset's records: linear in the journal's size
without an index, and through the trigram index when one is built (`j.index()`). On a journal
of a million records, build the index once; the interface does this in the background.

## Many datasets open at once

In the library, a `Workspace` gives each dataset a slice of one budget. Two additions in 0.21
make a long list practical:

```python
ws = g.Workspace(ram="4GB")
for p in paths[:40]:
    ws.add(os.path.basename(p), p, ram="256MB", parked=True)   # listed, nothing reserved yet

cell = ws["MGH101.h5ad"]
cell.view            # takes its 256 MB now, or raises MemoryError and stays parked
cell.suspend(release_reservation=True)                          # gives it back, keeps its place
```

`parked=True` declares a cell without taking its slice. The cell is listed, keeps its window and
zoom, and takes the slice the first time it is touched. If the workspace cannot give it then,
`MemoryError` is raised and the cell stays parked: the caller decides who steps aside.

The interface makes that decision for you (least recently used first, never a pinned dataset,
never one in the middle of a read); the policy is in `ui/geminga_ui/manage.py` and described in
the [interface guide](ui.md#open-datasets-twenty-fifty-a-hundred) and the
[maintainer's map](architecture.md#many-datasets-open-who-is-resident). The budget only ever
counts datasets that hold their slice, so the ceiling is as hard with a hundred open as with one.

## Reference

| call | does |
|---|---|
| `g.extract_metadata(path)` | headers and sidecars as a dict; `python -m geminga.metadata` |
| `g.container_of(path)` | the container name, from the name and a look inside |
| `Catalog.scan(root, project=, profile=, refresh=, include=, exclude=)` | catalog a tree → `ScanReport` |
| `Catalog.ensure(target, project=)` | the entry for a path, made or refreshed as needed |
| `Catalog.record(key, target, extract=True, project=)` | an explicit record |
| `Catalog.export_sheet(path, project=)`, `import_sheet(path)` | the catalog as a spreadsheet, and back |
| `Catalog.key_for(target)`, `forget(key)` | find by path; drop from the view |
| `Catalog.define_project`, `link`, `unlink`, `projects`, `in_project` | projects in the catalog |
| `g.use_project(name)`, `g.in_project(name)`, `g.current_project()` | what reads are filed under |
| `Journal.note(dataset, text, window=, level=, where=, project=)` | a note, at a place or not |
| `Journal.annotate(entry_or_id, text)`, `find(id)`, `notes(dataset)` | notes about one access |
| `Journal.trail(dataset, project=, gap=)` | → `AccessTrail` |
| `Journal.projects()` | → `{name: ProjectTrail}` |
| `Journal.assign(dataset, project, since=, until=)` | file earlier reads under a project, by appending |
| `Journal.search(..., project=, ref=)` | the two new filters |
| `Catalog.compact()` | rewrite the log as its current state (verified, keeps a `.bak`) |
| `Workspace.add(..., parked=True)` | declare without reserving |
