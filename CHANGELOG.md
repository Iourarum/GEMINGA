# Changelog

## 0.22.0 — 2026-11-13

GEMINGA for language models, and a catalog that is harder to fool.

### Added
- `geminga.llm` — tools any model can call, with nothing else to install and no server to run.
  `ToolBox(roots, allow_write=False, allow_network=False)`; `tools("openai" | "anthropic" |
  "mcp" | "json")`; `call(name, args)`; `answer_openai`, `answer_anthropic`; `run(complete,
  messages)`, the whole tool loop; `system_prompt()`, generated from what the box may do.
  Eleven tools: `list_datasets`, `describe_file`, `peek`, `catalog_search`, `dataset_trail`,
  `journal_search`, `datasets_in_text`, `look_up_accessions` (network), `write_note`,
  `catalog_annotate`, `catalog_scan` (the last three write). Four rules hold for every one:
  a tool never raises (a failure is `{"error", "hint"}`); every answer is capped and says what
  it left out; every path is resolved, symlinks followed, and must lie under `roots`; a tool the
  box may not use is not listed to the model at all. Numbers sent as text and one string where
  a list is asked are accepted; a wrong argument name gets "did you mean". `Refusal`, `Tool`,
  `extra=` for tools of your own.
- `python -m geminga.llm list | tools --format … | prompt | call NAME JSON | mcp`, with
  `--root`, `--write`, `--network`. `mcp` serves the box over the Model Context Protocol
  (stdio; protocol versions 2025-11-25 to 2024-11-05) for Claude Desktop, Claude Code, Cursor
  and Zed.
- `llms.txt` at the repository root: the one-page map of the API for a model that writes
  GEMINGA code. `tests/test_llm.py` executes every Python block in it.
- `docs/llm.md` (working with language models), `docs/start.md` (the interface in ten
  minutes); `docs/architecture.md` gained "Language models: five ways in, one gate" and "The
  guides inside the interface", with a diagram; `docs/diy.md` gained exercises 13 (a tool a
  model can call) and 14 (a page in the interface's Docs).
- `metadata.h5_len`, `h5_take`: the length and first values of an AnnData column whatever its
  encoding (plain, categorical, nullable).

### Fixed
- **h5ad files whose index is not a plain dataset** (categorical or nullable-string indexes,
  which newer anndata writes) reported `n_obs` only when `X` carried a shape; the frame's own
  length is now read for every encoding.
- **Two paths to one file are one catalog entry.** `Catalog.key_for` follows symlinks, so a
  dataset reached through a link is no longer cataloged twice.
- **A rescan notices a changed bundle.** A dataset that is a folder (Zarr, Visium, Xenium, a
  10x matrix folder, a DICOM series) was never re-read unless `refresh=True`, because only a
  file's size was compared. Its top level's newest modification time is now kept
  (`metadata["bundle_mtime"]`) and compared: one listing, never a walk.
- `metadata.compact(columns=)` capped every mapping, the record's own top level included, so a
  small cap cut `shape` and `facets` away. It now caps only the tables of columns.

## 0.21.0 — 2026-11-11

Dataset management: what a file says about itself, a catalog that sets itself up, projects, and
an exact memory of where each dataset was accessed. All additive: files written by 0.20 read
unchanged, and the schema numbers do not move.

### Added
- `geminga.metadata` — `extract_metadata(path)` reads **headers, footers and sidecars, never
  the data**: counts, every column with its type and categories, voxel size and space, pyramid
  levels and pixel size, reference genome, instrument and flowcell, read-group samples, the
  accessions a path names. Twenty containers: h5ad, GEF, GEM, 10x HDF5 and matrix folders,
  Visium, Xenium, Parquet (files and folders), Arrow, NIfTI, DICOM, TIFF/OME-TIFF/SVS, Zarr and
  OME-NGFF, FASTQ, FASTA, VCF, BAM, BED, GFF/GTF, CSV/TSV. Milliseconds per file whatever its
  size; no memory budget involved. A file that exists never raises: what cannot be read is a
  line in `notes`. Facets are suggested only where the file is unambiguous (one organism in an
  `obs` column is a fact; two tissues are a set left to you). DICOM and BIDS readers take a fixed
  list of acquisition fields and nothing about the person (tested). `container_of`,
  `summary_line`, `compact`, `suggest_facets`; `python -m geminga.metadata FILE [--json]`;
  custom readers through `extractors=`.
- **Catalog setup.** `Catalog.scan(root, project=, profile=, refresh=, include=, exclude=,
  facets=, tags=)` catalogs every dataset under a folder and returns a `ScanReport`; bundle
  folders (Zarr, Visium, Xenium, 10x, DICOM series) are one dataset each; a rescan rereads only
  files whose size changed. `Catalog.ensure(target)` finds an entry by path or makes one.
  `export_sheet`/`import_sheet` round-trip the catalog through a CSV or TSV (`SHEET_COLUMNS`):
  rows are matched by target, an empty cell changes nothing, unknown columns are kept.
  `key_for`, `forget`, `seen`. `python -m geminga.catalog scan|list|show|export|import|projects`.
- Catalog entries gained `projects`, `dataset_key` (the journal's key, so the two files join),
  `accessions`, `size_bytes` and `summary`. `metadata["extracted"]` holds the headers;
  `metadata["facets_from_file"]` says which facets the file stated. A facet you set is never
  overwritten by a later scan or profile.
- **Projects.** `use_project(name)`, `in_project(name)`, `current_project()`, the environment
  variable `GEMINGA_PROJECT`. Every journal record carries its project as a field.
  `Catalog.define_project`, `link`, `unlink`, `projects`, `in_project`; `Journal.projects()`
  folds what was read for each (`ProjectTrail`). `Workspace` passes the project to the catalog.
- **Where exactly a dataset was accessed.** Journal records gained `where` (coordinates a
  window cannot hold: a volume's plane, a point, a locus, a channel, a frame, a pattern;
  `WHERE_KEYS`), `id` and `ref`. `recording(where=...)`. `Journal.note(dataset, text, window=,
  level=, where=, project=)` writes a note at a place; `Journal.annotate(entry_or_id, text)`
  writes one about an earlier access without editing it; `find(id)`, `notes()`,
  `search(project=, ref=)`.
- `geminga.trail` — `Journal.trail(dataset, project=, gap=)` folds a dataset's records into an
  `AccessTrail`: **visits** (one process, one project, no pause over half an hour) with their
  reads, places, bytes, bounding window and notes; **places** (each distinct window, level and
  `where`, with how often, when, for which projects, and the notes there); `dataset_notes()`;
  `last_place(project=)`; `to_markdown()` for a lab notebook; `to_dict()`.
  `python -m geminga.journal trail DATASET [--project P] [--markdown]`, `projects`, `note`.
- `Workspace.add(..., parked=True)` and `Cell(parked=True)`: declare a dataset without taking
  its slice. It is listed, keeps its place, and takes the slice when first touched (or raises
  `MemoryError` then and stays parked). What lets a session hold more datasets than fit.
- `docs/datasets.md`; `docs/architecture.md` gained "Records: the catalog, projects and the
  trail", "Many datasets open: who is resident", two hot paths and two diagrams.

- `Journal.assign(dataset, project, since=, until=)` files earlier reads under a project after
  the fact, for journals written before projects existed. Nothing is rewritten: one `assign`
  record is appended and every reader shows the earlier reads with the project. `assignments()`.
- `Catalog.compact()` and `python -m geminga.catalog compact` rewrite the log as its current
  state. The result is read back and compared before the old log is replaced (kept as `.bak`).
- Facet columns are matched loosely (`Donor ID`, `donor-id`, `donorId`) and under more names
  (`species_name`, `organ`, `anatomical_site`, `subject_id`, `animal_id`, `specimen`, …).
- `docs/diy.md`: twelve exercises for changing GEMINGA by hand, from a facet spelling to a Rust
  function Python can call. Every edit in it was compiled and run.

### Changed
- An automatic catalog key never takes a name the interface uses as a route: a file called
  `scan` is `scan_`.
- `Catalog.validate` knows boolean fields.
- **`Catalog.key_for` is one lookup**, through a path index kept beside the fold. A scan of
  n files over n entries used to compare n × n paths; 3,000 files now rescan in 0.24 s.
- **A key you ask for never takes over another file's entry.** `ensure(key="ref")`, or a sheet
  row with `key` = `ref`, used to replace the entry `ref` when it belonged to a different file;
  the new entry now gets a name of its own.
- Keys are safe in a URL: `/ \ # ? %` in a file's name become `_`, and the last-resort suffix
  is `~hash`, not `#hash`.
- `import_sheet` reads semicolon-separated sheets (what Excel writes under Romanian, German or
  French settings) and merges unknown columns into `metadata["sheet"]` instead of replacing it.
- A new profile keeps `metadata["sheet"]` and `extract_error` as well as the headers.
- `Catalog.unsettled()` lists only what the profiler looked at and could not decide. An entry
  cataloged from its headers alone was never asked and is no longer in it.
- `Catalog.compact()` refuses, changing nothing, if the log was written to while it worked.
- Records written before 0.21 read with a **derived id** (a hash of fields that never change,
  the same on every read) and with a `project=x` tag promoted to the field.
- `Journal.to_parquet` writes `where` as JSON text.
- `DatasetTrail` (from `Journal.datasets()`) lists `projects` and counts `notes`.
- `Catalog.find` also matches summaries, projects and accessions.
- `python -m geminga.journal` (and `.catalog`, `.metadata`, `.lookup`) no longer print runpy's
  "found in sys.modules" warning on every call.

## 0.20.0 — 2026-11-04

### Added
- `geminga.mentions` — the datasets named in a conversation. `datasets_in(source, roles=None)`
  reads Claude and ChatGPT `conversations.json` exports (or their zip; ChatGPT along the branch
  the conversation ended on), Google Takeout's Gemini activity, `{"role", "content"}` message
  lists, saved chat pages (HTML tables and lists kept) and text or Markdown pasted from a chat
  window, and returns one `Lead` per dataset: its accessions (the study first, its samples and
  runs with it), the organism, tissue, assay, disease and platform the text gave (harmonised),
  cells, samples, year, authors, the paper's DOI or PMID, what was said and who said it.
  Accessions from the orchestrator's table plus CELLxGENE and HCA UUIDs, TCGA project codes, SRA
  submissions and data-host URLs; data DOIs told apart from papers' by prefix. `write_sheet()`
  writes a CSV the Inventory reads; `leads_table()` an Arrow table. `read_chats()`, `read_chat()`,
  `html_to_text()`.
- `geminga.lookup` — is an accession real, and the dataset that was meant? `look_up()` asks the
  archive itself: GEO's text record, the ENA browser's XML (SRA, BioProject, BioSample),
  BioStudies (ArrayExpress), DataCite and the doi.org handle service (data DOIs), the CELLxGENE
  curation API and HCA's Azul index — title, organism, samples, status, its page.
  `check_leads()` compares each with what was said: `found`, `differs` (another organism, or a
  title with no word in common), `missing`, `private`, `unknown`. An archive that cannot be
  reached is `unknown`, never `missing`. Tested on recorded answers.
- `geminga.topics` — keywords (TF-IDF, domain words weighted up, authors left out) and topics
  by Latent Dirichlet Allocation, batch variational Bayes with the same perplexity as
  scikit-learn's (checked when it is installed; not needed). Two-word terms when they recur;
  the number of topics chosen when not given; each topic's features (the organisms, assays,
  tissues of its datasets). `describe_leads()`, `topic_model()`, `TopicModel.rank()` for a niche,
  `keywords()`, `tokenize()`. `docs/mentions.md`.
- Vocabulary: tissues and platforms (`Vocabulary.tissues()`, `.platforms()`).
- Rust unit tests for the governor (`budget.rs`: grants, waits, timeouts, fail-fast, leases on
  drop, the chunk floor rule, sizes); CI runs `cargo test --lib`.
- `docs/architecture.md` — GEMINGA from the inside: diagrams at four levels (in a pipeline, the
  parts, every module, the hot paths step by step), the archives and what is done with each,
  the memory model and its invariants, measured performance, a guided path through the Rust,
  how to extend and adopt it, design decisions, and the maintainer's watch list. Diagram
  sources in `docs/diagrams/`.

- **An R package** (`clients/r/geminga`): the tools of a running `geminga-ui` from R
  (`pick_up_datasets`, `check_accessions`, `keep_datasets`, `kept_datasets`, `basket`,
  `dataset_topics`, `find_datasets`, `look_inside`, `plan_fetch`, `geminga_call`), and
  GEMINGA's files read without Python or a server (`read_journal`, `read_harvest`,
  `harvest_region` — Parquet/Arrow with `arrow`, NDJSON, CSV, `.npy` — and `read_leads`).
  `R CMD check` clean but for unavailable suggestions; its tests start a server of their own.
  CI checks it. `docs/r.md`.
- `Budget(..., fair=True)`: waiting requests are served in arrival order, so a large request is
  never passed over by smaller ones (`try_acquire` says no while others wait;
  `stats()["ram"]["waiting"]`). Opt-in, because nested holds can then wait on each other.

### Changed
- **A Parquet batch is leased before it is fetched.** `MultiFileIter` leases the batch's
  expected size (rows × the projected bytes per row from the footer) first, so a stream that
  waits for room waits with nothing fetched or decoded, then adjusts the lease to what the batch
  really holds. Until now the batch was decoded first and leased after, so a waiting stream held
  one unaccounted batch.
- **gzip is inflated on a thread of its own**, four 1 MB blocks ahead of the parser
  (`src/readahead.rs`): gzipped FASTQ 189 → 296 MB/s on the same file and machine; gzipped GEM,
  `search_fastx` and the sequence index read the same way.
- **BGZF is inflated on several threads** when there are cores for it (`BgzfReader`: cores − 1,
  at most 4; `GEMINGA_INFLATE_THREADS`), every block's size and CRC-32 checked, so a damaged or
  truncated bgzip file is an error. Correct on two cores; its gain on more is not yet measured.
- `python -m geminga.lookup`: a live check of every archive (one accession that exists, one that
  cannot), marking answers that are not the ones expected; with accessions, prints their records.
- `parse_size` takes one-letter units ("1.5g", "512M", "64k", "2 Gi") and refuses NaN and
  infinity.

### Fixed
- Counts written with a unit after a separator ("~24,000 cells", "1.2 M cells") are read as
  counts in the orchestrator's descriptions.
- A table's "Size" column saying "16 sections" is read as 16 samples, not 16 cells.
- Keywords and topics leave out table column names and authors' names.
- An archive title is compared with the title a dataset was given, not with the sentence around
  it, before a check says *Differs*.

## 0.19.0 — 2026-11-03

### Added
- `geminga.genomics` — VCF, BED, GFF, fragment and BAM files by region, without htslib, pysam
  or samtools (so on Windows too). `open_genomic()` (and `g.open()` for `.bam`, `.vcf.gz`,
  `.bed.gz`, `.gff.gz`, …, local or at an http(s)/ftp URL) gives a `TabixFile` or a `BamFile`:
  `fetch(region)` with samtools-style region strings or 0-based numbers, `head()`, `tail()`
  (BGZF text from its last blocks; BAM records re-synchronised from the last blocks, with no
  index), `counts()` and `BamFile.idxstats()` from the index alone, `cost(region)` (chunks,
  a bound and a linear-index estimate of the compressed bytes), `region()` → `GenomicRegion`.
  The reading follows htslib's `hts_itr_query`/`hts_itr_next` step for step; records are
  placed by htslib's rules (VCF REF or INFO END, BAM CIGAR reference length, BED 0-based, GFF
  1-based). `BamRecord` decodes every field and tag type, `to_sam()` writes htslib's SAM line.
  `BgzfReader` (virtual offsets as htslib spells them), `BgzfWriter`, `bgzip()`,
  `read_index()` (TBI, CSI, BAI → `GenomicIndex`), `index_tabix()` (vcf/bed/gff/sam presets
  or a `TabixConf`; TBI or CSI, depth from declared contig lengths as htslib does),
  `index_bam()` (BAI or CSI), `parse_region()`, `reg2bin()`, `reg2bins()`. Remote files
  prefetch a region's chunks up to where the linear index says reading stops. Regions are
  journaled (`level={"contig": …}`, `unit="bases"`) and `Journal.replay()` reopens them.
  Checked against pysam 0.24 / htslib 1.24: indexes field by field, regions, head, tail,
  idxstats, SAM text; and, without pysam, against a brute-force reading of the same rules.
  `docs/genomics.md`.
- `RemoteFile` in fewer round trips: HTTP(S) connections kept alive across ranges and the
  size probe (through the environment's proxy; `GEMINGA_HTTP_KEEPALIVE=0` turns it off),
  redirects followed once and remembered, read-ahead that doubles on a sequential run (up to
  8×), `prefetch(ranges, parallel=4)`, `connections` and prefetch counts in `stats()`. On a
  40 ms / 80 ms-handshake link: an h5ad look 1.42 s → 0.55 s, a 64 MB scan 18 → 7 requests
  (2.35 s → 0.54 s). `examples/bench_remote.py`; `examples/range_server.py` now speaks
  HTTP/1.1, serves threads and can add latency.
- `RowDeltaCodec` ("rowdelta") — CSR indices coded within their rows (first index from 0,
  the rest as gaps; per block the narrowest of frame of reference, gaps, zigzagged gaps), row
  lengths packed into the payload. `encode_csr(X, row_aware=True)`,
  `compressed_store(budget, codec="rowdelta")`. CSR indices at ~300 nnz per row: 2.41× →
  3.04× (12.3 → 9.5 bits a lane). Host decoding only. `docs/codec.md` corrects its own
  earlier forecast ("roughly double").
- CI: the interface's tests run in their own job; a `v*` tag builds wheels for Linux, macOS
  (Apple Silicon, and Intel on `macos-15-intel` — `macos-13` was retired) and Windows plus the
  sdists, checks that each wheel imports, and attaches them to a GitHub release.

### Fixed
- `formats.read_index` reads AnnData's nullable-string index groups, and `prep` takes cell
  names through it (shipped as `core-0.18.1.patch` with geminga-ui 0.5.0).
- CI built the Stereo-seq fixture at half size and skipped the glioma, MS, phantom and culture
  fixtures, so a dozen tests calibrated on the defaults could not pass there; it now builds
  every fixture at its default size, and installs pysam for the genomics cross-checks.
- The GEF fixture clipped coarse-level counts above 65,535 to fit a 16-bit field, so on a
  small chip the levels disagreed about the total; it widens the field when it must.
- `ruff` 0.16 enabled a much larger default rule set; the project now names the rules it is
  written to (`E4`, `E7`, `E9`, `F`), and CI lints the interface (`ui/`) too.
- The README's licence badge pointed to a `LICENSE` file the repository did not have; it now has
  the Apache-2.0 text.

## 0.18.0 — 2026-10-13

### Added
- `geminga.journal` — the durable trail of streamed pieces. Every `View.load()`, `chunks()`
  stream, `overview()`, `GefFile.read_window()` / `rasterize()`, `select()` / `select_polygon()`
  / `select_values()` and `similar()` appends one JSON record to `~/.geminga/journal.jsonl`
  (schema `geminga.journal/1`): the exact half-open window in the dataset's own coordinates,
  the level (`{bin}` or `{zoom, stride}`), the dataset key with the file's fingerprint, rows,
  bytes, seconds, and who asked. The explorer tags its reloads with the frame, `describe()` with
  the selection id, `Staging.extract` with the region key, `handoff` with the ROI and targets,
  the `Stage` with `stage`; `recording(**tags)` does the same for your own code and `quiet()`
  silences internal reads. The first opening of a GEF against a journal records its extent,
  bin levels and gene list, so a gene name grepped in the journal says which chips carried it.
  `Journal.search(text, overlaps, within, dataset, op, selection, since, until, genes)`,
  `grep()` (through `rg`, `grep` or Python), `datasets()` (per-dataset fold: pieces, bytes,
  levels, union of windows), `visited()`, `coverage()` (how many times each part of a chip was
  streamed), `replay(entry)` (the same file, level and window reopened; refuses a file whose
  size no longer matches), `duckdb()`, `to_parquet()`, `tail()`, `print_table()`;
  `python -m geminga.journal tail|grep|datasets|where|coverage|index|engine`;
  `GEMINGA_JOURNAL=path|0`, `g.use_journal()`. The test suite journals into a temporary file.
- `TrigramIndex` in the Rust core and `Journal.index()` — a trigram index over a line-oriented
  file in the shape of Microsoft's tgrep: blocks of 64 lines, delta-varint posting lists of
  block ids, trigrams present in every block kept as a one-byte mark, a literal query touches
  only the blocks holding all of its trigrams, lines appended since the last `update()` are
  scanned so results are complete while the index lags. Saved beside the file as `<file>.tgx`,
  extended incrementally. `Journal.search()`/`grep()` use it when it exists (`Journal.engine`).
  Numbers against grep, ripgrep, Python and DuckDB in `docs/benchmarks.md`
  (`examples/bench_journal.py`). `docs/journal.md`.

## 0.17.0 — 2026-10-11

### Added
- `geminga.prep` — the standard single-cell preprocessing out of core, under the budget:
  `Prep`/`prep()` with `qc()`, `filter_cells()`, `filter_genes()`, `hvg()` (Seurat flavour),
  `pca()` (exact, from the HVG covariance accumulated in one pass) and `run()`; `PrepResult`
  with `to_anndata()` (obs/var/obsm/varm, no X) and `write()`. Three passes over budget-sized
  blocks; checked against a dense float64 implementation and against scanpy 1.11 (totals and
  mitochondrial fractions equal, 99/100 HVGs). 200 k cells × 20 k genes under 512 MB in 15 s
  (`examples/bench_prep.py`). `docs/prep.md`.
- `geminga.codec` — compressed resident blocks (from the 2026-10-10 review session, now
  shipped): `BitpackCodec` (per-block frame-of-reference / zigzag-delta packing of 32-bit
  integers, host decoder vectorised over all blocks, GPU decoder in WGSL tested bit for bit
  against it), `BytesCodec` (zstd/lz4/zlib), `encode_csr`/`decode_csr`, `CompressedStore`
  (`put`/`get`/`get_device`/`evict`/`report`; packed bytes leased while stored, raw bytes only
  while held; `tier="vram"` keeps payloads in device buffers), `ratio_report`. New in this
  release: the plug-in contract — `check_codec()` conformance harness, `register_codec()` /
  `get_codec()` / `available_codecs()` with `geminga.codecs` entry points, `device_layout`
  (`lanes-u32` or `native`) on `Encoded`/`DeviceArray` — plus tables: `put_table()`,
  `get_table()` and `duckdb()` register packed tables as DuckDB views. `examples/plugin_codec.py`
  is the template. `docs/codec.md`.
- `geminga.reserve` — the shared-GPU reservation server and client (from the same session, now
  shipped): `ReservationServer`/`serve()`, `reserve()`, `Reservation` (budget whose `vram`
  capacity is the grant; heartbeat; `store()`), `Policy` (ttl, idle reclaim, share cap, queue).
  `python -m geminga.reserve --serve ...`. `docs/reserve.md`.
- `Budget.try_acquire(tier, size)` — one locked check-and-take; `workspace.try_acquire` uses it.
- `docs/honest.md` — what the library is and is not, written for someone deciding whether to
  adopt it; now the first page of the reference section.
- `tests/test_fixes_core.py`, `tests/test_fixes_audit.py`, `tests/test_prep.py`; the six
  `tests/test_fixes_*.py` suites and `CHANGES-A..F.md` notes from the review session (388
  regression tests: orchestrate/harmonize/handoff, stores and planners, infrastructure,
  visual/neuro/NGFF/spatial, readers, views/Stereo-seq/GEF index).

### Fixed (core, from an independent audit of 0.16.1)
- `Budget.acquire` (and the FASTQ/GEM streams) waited on the tier **holding the GIL**, so no
  Python thread could ever release the bytes being waited for: every wait froze the
  interpreter for the whole timeout and then failed. The wait now releases the GIL.
- The wait deadline restarted on every `release` (each one wakes every waiter), so a tier with
  sibling churn could block far beyond `timeout_s`. The deadline is measured from the first wait.
- Chunks were materialised first and leased afterwards; the planned chunk is now leased before
  it is read (waiting without the GIL) and the lease resized to what was materialised, so an
  oversize chunk is refused with nothing resident and backpressure applies before the read.
- The default chunk for Parquet streaming used a quarter of the tier's *capacity*; it now uses
  a quarter of what is *free*, floored at 1 MB but never above what is free (the chunk floor
  rule every other reader applied).
- `Dataset.sample()` read outside the attached budget; it is now governed batch by batch.
  `sample()` and `search()` return lists that are the caller's and are not leased — now said in
  their docstrings.
- `Budget(timeout_s=float("inf"))` panicked (`Duration::from_secs_f64`); it now means "wait as
  long as it takes" (capped at ten years).
- `GemIndex.build` ignored `#OffsetX`/`#OffsetY`, so on any GEM with offsets (normal SAW output)
  every window landed in cell (0, 0) and `GemView.cost()/overview()` were wrong; it now applies
  the offsets like `GemStream` and `gem_extent`. The sidecar carries a version and an older
  one is rebuilt rather than trusted.
- `TenXView`: a decimated stream kept the full column block alive beside its released lease;
  the block is now dropped inside the lease. A decimated `load()` leases the kept parts as they
  accumulate, and `cost()` prices it as the output plus one block (it priced the larger of the
  two). `cost()["peak_read_bytes"]` reports the transient a modality slice adds.

### Fixed (Python, same audit)
- `ProgressiveCanvas.add` binned by `(w-1)` and truncated (the last row and column got a sliver
  of the range, the first a double share) and binned non-finite coordinates into cell (0, 0).
  It now floors into `w` equal cells; rows with a null coordinate or weight are dropped and
  counted in `n_dropped`.
- `Staging.extract` left the view's lease held after the region was written.
- `RemoteFile.read` grew a bytearray block by block; it now fills one preallocated buffer.
- `H5adReader` and `TenXMatrix` kept int64 index arrays alive beside the int32 copies scipy
  made, across the yield (`ObsmReader` and `RowView` already did not).
- `index_gem` swallowed a failed sidecar save, so every open rebuilt the index; it now falls back
  to the private index home (`~/.geminga/gefidx/<hash>/`, the same key the vault uses) and warns
  once with both paths.
- `GefFile.rasterize` accumulated MID counts in float32 (exact only to 2^24 per pixel); the
  accumulator is now an exact uint32, widened to float64 only if a window's total would pass
  2^32, at the same four bytes per pixel.
- GEF `maxX`/`maxY` are read as the inclusive maxima SAW writes, so `extent` is one past them;
  before, the last column and row of a chip fell outside its own extent. Without the
  attributes the extent still comes from the coarsest level. Fixture writers and tests follow
  the SAW convention.
- `view._acquire` (every view and `_Hold` lease) used `available()` then `acquire()`, two calls
  between which another thread could take the bytes; it uses `Budget.try_acquire` when the
  core offers it.

## 0.16.1 — 2026-10-04
Performance (numbers in docs/benchmarks.md, script `examples/bench_orchestrate.py`)
- `Vocabulary`: one compiled alternation per table — `describe()` on 5,000 rows 140 s → 1.7 s.
- `Catalog` and `SelectionBook`/`Library`: the JSONL fold is cached against the file's size and
  mtime and advanced on the object's own appends; `get()` copies one entry — `annotate()` on
  2,000 pieces 48 s → 0.5 s. Other handles still see every append (the signature is re-checked
  on each call).
- `resolve_pieces`: catalog entries indexed by accession — 1.6 s → 0.2 s at 2,000 × 2,000.
- `GeneMap`: set-backed de-duplication in `expand()`/`align(panel=)`, a no-separator fast path
  in `_split` — `expand()` of 20,000 names 2.5 s → 26 ms.
- `Orchestrator.build()`: X and obs are streamed block by block into Parquet/Arrow writers
  (nothing larger than a block is held); COO mapping is one gather through a lookup table;
  intermediates are released before each block is handed over — 362 MB → 75 MB Python heap
  for a 200k-cell piece under a 64 MB budget, 6.4 s → 3.2 s.
- `MtxTriple`: SciPy's C reader when the matrix fits half the budget (10×), otherwise a
  block-wise `numpy.fromstring` parse (4×); the chunk floor rule now applies to it too;
  `pattern` matrices read as ones.
- Precompiled regexes for counts, gene tokens and host names; cells shorter than an accession
  are skipped.
Changed
- `Orchestrator.annotate()` is idempotent: a hole that already has an open `need-data` flag gets
  the flag updated rather than a duplicate, and a piece that has since arrived gets its flag
  resolved (`{"library_resolved": True}` in the result).
Added
- `examples/bench_orchestrate.py`; tests for the mtx fast/streaming paths, pattern files, and
  annotate() idempotency.

## 0.16.0 — 2026-09-26
Added
- `geminga.orchestrate`: `Orchestrator` / `orchestrator()`, `Piece`, `Resolution`, `Blueprint`,
  `Puzzle`, `Coverage`, `read_descriptions`, `find_accessions`, `resolve_pieces`,
  `RESOLUTION_STATUSES`, `BLUEPRINT_SCHEMA` (`geminga.blueprint/1`). Descriptions in CSV/TSV,
  workbook tabs (auto-picked by accession density), Parquet, JSONL, frames or dicts become pieces
  with accessions pulled from every text cell (GEO, SRA/ENA, BioProject, BioSample, EGA, dbGaP,
  ArrayExpress, GSA, CNGB, STOmics, SCP, DUOS, OpenNeuro, Zenodo, figshare, Mendeley, DOIs,
  URLs), facets in the catalog vocabulary, genes by role, counts read from prose. Resolution
  is offline by default and never transfers: local (catalog, vault, `search_dirs`, `attach()`),
  streamable, fetchable, controlled, manual, unresolved — with the earning route, price, and
  the controlled-access components of otherwise open pieces. `annotate()` writes catalog records
  and `need-data` library flags for holes; `coverage()` recomputes a gene × piece P/X/x/F/R
  evidence matrix and reports names the gene map cannot place. `build()` executes a blueprint
  under the budget into a `Harvest` — `.h5ad`, Cell Ranger `.h5`, mtx triples aligned on one key
  (or a gene panel) as COO per piece with shared `obs`/`var`; CSV/TSV/Parquet pieces streamed
  with gene columns harmonised — and writes `blueprint.json` provenance; holes are recorded,
  never fatal. `Puzzle.to_anndata()`, `.measured()`; `Orchestrator.save()/load()`.
- `geminga.harmonize`: `Vocabulary` (assay, perturbation, organism, access, disease, context
  synonyms; token-boundary matching; extensible), `GeneMap` (`from_table` with `members=` for
  complexes and `group=` for designations, `from_hgnc`, `from_features`; `to`, `expand`,
  `canonical`, `members`, `ambiguous`, `align` → `Alignment` with a per-piece loss report and
  `take()`, `panel_table`), `ColumnMap` (canonical obs columns), `Harmonizer`, `id_type`.
- `KINDS` gains `piece` and `piece-table` (additive; `geminga.harvest/2` unchanged).
- `examples/orchestrate_inokan.py`, `examples/orchestrate_figure.py`, `docs/orchestrate.md`,
  `tests/test_orchestrate.py` (36 tests).
Fixed
- `Dataset.search` now applies the range predicate to rows; it returned whole candidate row
  groups before, and its docstring promised otherwise. Nulls never match; a non-numeric column
  raises. `tests/test_navigation.py` covers exact counts, floats and nulls.
- The Rust core passes `cargo clippy --all-targets -- -D warnings` and `cargo fmt --check`
  (doc-comment tabs, `map_or(true, …)`, dead-code annotations with reasons, PyO3 argument
  counts); a `[tool.ruff]` section makes `ruff check python examples` pass, so the CI lint job
  can go green for the first time.
- `examples/range_server.py` no longer `chdir`s the whole process; it broke every relative
  fixture path in tests that ran after `test_remote.py`.
- `Library.query` used a lambda assignment; `harmonize`/`orchestrate` imports trimmed.
Notes
- Wheel built for CPython 3.11 this time (the sandbox moved); the source builds on 3.9+.

## 0.15.0 — 2026-09-25
Added
- `ObsmReader`, `obsm_keys`, `open_obsm`; `g.open(path, obsm=key)` and the `path::obsm/key` form
  (from the HyVESTA work).
- `CATALOG_SCHEMA`, `FACETS`; `CatalogEntry.facets`, `.local_paths`, `.SCHEMA`, `.from_event`;
  `Catalog.facets_for`, `.facet_table`, `.validate`, `.note_local`; `record(facets=, local_paths=)`,
  `annotate(facets=)`; every catalog event carries `schema`.
- `ROI.kind`, `ROI.stat`; `Harvest.add_table`, `.for_kind`, `.significant`; `KINDS`; manifests
  `geminga.harvest/2`, dispatch `geminga.dispatch/2` (additive; `/1` files load).
- `docs/interop.md`.
Fixed
- The 1 MB chunk floor could exceed a small budget in `H5adReader`, `TenXMatrix`, the Arrow reader
  and every `View`; it is now capped at what is free.
- `__version__` now reports the installed distribution rather than the Rust core's compile stamp.
- Static-analysis pass: unused imports, empty f-strings, over-broad exception asserts in tests.

## 0.14.0 — the library: flags of every kind, workflow, queries, links, BED/GeoJSON/PRISM export
## 0.13.0 — selections: mark, describe, similar-region search, leads
## 0.12.0 — remote listing, selective fetch, GEFs opened over FTP/HTTP, CNGB accessions
## 0.11.0 — GEF spatial index (Z-order sidecar), per-location aggregation, glioma phantom
## 0.10.0 — HUD, interactive explorer, OME-Zarr export
## 0.9.0  — Polars integration, wgpu stage
## 0.8.0  — 10x by feature type, Visium/Xenium bundles, multiplexed OME-TIFF, modality overview
## 0.7.0  — MRI volumes and cohorts; budget accounting on every view
## 0.6.0  — acquisition route planning and remote peeking
## 0.5.0  — vault, staging, device pools, pipeline handoff
## 0.4.0  — workspaces and cells, profiling, catalog, assistant
## 0.3.0  — Stereo-seq GEF/GEM, multimodal registration, Sphinx docs
## 0.2.0  — navigation, cost before load, search, progressive rendering
## 0.1.0  — the budget governor and the first readers
