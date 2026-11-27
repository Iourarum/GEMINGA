# Bundling GEMINGA UI with the GEMINGA repository

The UI is a separate Python package that depends on `geminga`. Where it reaches past the public
API, it does so on purpose and a test holds it to the core's behaviour:

* the explorer's navigation methods (`_plan`, `_choose_rung`, `_set_rung`, `_expand`, `_inside`),
  inherited, not copied — `tests/test_units.py::test_navigator_is_the_explorer`;
* `geminga.journal._parse`, to fold the journal's trails as it grows rather than from the start —
  `tests/test_units.py::test_the_incremental_trail_fold_matches_the_journal`;
* `View._full_window`, `View._describe`, the Parquet view's `_pq_layout`, `geminga.view._Hold`,
  `geminga.workspace._apply_position` and `StereoSeqDataset._morphology_grid` — exercised by the
  API tests;
* 0.3.0: `geminga_ui.spots.SpotView` subclasses `geminga.view.View` (its documented hooks:
  `_extent`, `_full_window`, `_overview`, `_load`, `_chunk_plan`, `_kept_units`, `_units`) over
  `geminga.spatial.VisiumBundle` (and its `_m`, the matrix once opened); the volume analyses read
  through `VolumeView.chunks()` and use `geminga.neuro.Cohort` and `geminga.neuro._natural`;
  a PNG tissue image replaces `StereoSeqDataset._img` for the morphology grid; the conversion
  writes with `geminga.formats.ParquetSink` and reads Arrow IPC with `geminga.ArrowIPCReader` —
  all exercised by `tests/test_volumes.py`, `tests/test_spots.py` and `tests/test_api.py`;
* 0.4.0: registration and lesion measurements read through `VolumeView.chunks()` and lease with
  `geminga.view._Hold`; jobs that measure a study or a cohort build their own
  `geminga.neuro.VolumeView(open_volume(path), budget=workspace.budget)` for files that are not
  open, so a read leases only what it needs from the ceiling; transforms are kept by
  `geminga.selections.dataset_key` — exercised by `tests/test_study.py`;
* 0.5.0: Look inside reads files directly (h5py, pyarrow, tifffile, zarr, openpyxl, PIL, nibabel
  through `geminga.neuro.open_volume`) without opening a dataset, and leases 192 MB of the ceiling
  while it runs; it uses `geminga.spatial.sniff_bundle`, `geminga.stereoseq.GefFile.extent` (when a
  GEF lacks the extent attributes), `geminga.remote.RemoteFile` for files on a server,
  `geminga.acquire.plan` to resolve an accession and `geminga.acquire._gunzip_prefix` to read the
  start of a gzip stream; transfers build on `geminga.acquire.command_for` and
  `geminga.acquire._one_per_run` — exercised by `tests/test_peek.py` and `tests/test_peek_api.py`
  (against a local Range server, `tests/rangeserver.py`, so no network is needed);
* 0.6.0: pictures (`geminga_ui.thumbs`) are drawn from what Look inside finds and lease with
  `geminga.view._Hold`, checking `Budget.available` and `Budget.stats` first so they yield to
  foreground work; genomic looks and karyograms use `geminga.genomics` (`open_genomic`,
  `TabixFile`, `BamFile`, `GenomicIndex.refs[].linear`, `_parse_block`) — exercised by
  `tests/test_gallery.py` and the browser tests in `tests/test_e2e.py`.

## 1. Drop it in

```
geminga/                 your repository
├── python/geminga/      the core, 0.19 or later
├── src/                 Rust core
├── ui/                  <- this folder, as is
│   ├── geminga_ui/
│   ├── tests/
│   ├── docs/ui.md
│   └── pyproject.toml
└── docs/
```

```bash
pip install -e .                  # the core (maturin)
pip install -e "ui[test]"         # the UI, editable
cd ui && pytest -q
geminga-ui
```

## 2. The core patch (0.18.1)

Part of GEMINGA 0.19 (`formats.read_index`, `prep._h5ad_obs_names`): the `core-0.18.1.patch`
that came with 0.5.0 is no longer needed, and can be deleted from `ui/`.

## 3. CI

The repository's workflow runs the interface's tests in a job of its own (`ui` in
`.github/workflows/ci.yml`): it builds the core wheel, installs `./ui[all,test]` and Playwright's
Chromium, and runs `pytest -q ui/tests`. (`tests/test_wgsl.py` skips itself when no wgpu adapter
exists; GitHub's runners find the software Vulkan adapter only with `mesa-vulkan-drivers`.)

## 4. Docs

`docs/ui.md` is the page of the documentation (a copy of `ui/docs/ui.md`, in the toctree after
`explorer`); keep the two the same.

## 5. Release

`cd ui && python -m build` gives `geminga_ui-0.7.0-py3-none-any.whl` (pure Python; the page and its
fonts are package data); the workflow's `sdist` job builds it too and a `v*` tag attaches it to the
GitHub release. Replace `OWNER` in `pyproject.toml` and `SURNAME` in the author field.

## 6. What the UI writes

Under `~/.geminga/ui/` (or `GEMINGA_UI_HOME`): `settings.json`, `index.json` (the walk of the
folder roots with each folder's modification time, refreshed on request), `bookmarks.json`
(named places, by dataset journal key), `registrations.json` (the transforms found between pairs of
scans, by both files' journal keys) and `lesion-cache.json` (each mask's lesion count and volume,
and what changed between two, by file path, size and time), `sheets/` (inventory sheets sent
from the browser, named by when they came) and `thumbs/` (the pictures of datasets, PNG, the
4,000 most recent kept). The journal, library, selection book and catalog stay
where the core keeps them. Beside your data, only when you ask: the Parquet a conversion writes
(`<name>.parquet` next to the CSV, TSV or Arrow file; nothing is overwritten unless you tick it),
and what a fetch moves (`<folder>/<accession>/`, with `.geminga-transfer.log`).

## 7. Optional dependencies

Visium maps need `h5py`, `scipy` and, for PNG tissue images, `pillow` (the core's `spatial` and
`stage` extras); lesion counts use `scipy` when it is there and an exact numpy fallback when it is
not (the core's `neuro` extra brings only `nibabel` and `pydicom`). Registration, resampling and
lesion measurements need nothing beyond numpy. Joining a Parquet table to a cohort needs `pyarrow`,
an Excel one `openpyxl`; CSV and TSV need nothing. `examples/pseudo_subject.py` needs `scipy`.

Look inside uses what each format needs, and says so when it is missing: `h5py` (h5ad, 10x, h5mu,
Loom, h5Seurat, GEF), `pyarrow` (Parquet, Arrow, Xenium), `openpyxl` (Excel; with `defusedxml`
installed it parses workbooks safely), `tifffile` and `zarr` (TIFF, OME-TIFF, OME-Zarr, SpatialData),
`pillow` (PNG, JPEG). `pip install "geminga-ui[all]"` brings them all. Transfers use whatever
transfer tools are installed (aria2c, curl, wget, s5cmd, the AWS CLI, prefetch, IBM Aspera's
`ascp`); none is needed to look inside a file on a server.
