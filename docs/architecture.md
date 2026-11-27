# GEMINGA from the inside: a maintainer's map

This page is for whoever keeps GEMINGA working: what it does, where in the code each part lives,
how a byte moves from a server to your screen, what it costs, and which design decisions
everything else rests on. It is written from the sources of **0.22.0** (core) and **0.9.0**
(interface). Where it gives a file and a function name, open them side by side.

It goes from far to near:

| level | question | section |
|---|---|---|
| 0 | Where does GEMINGA sit in a pipeline? | [Level 0](#level-0-geminga-in-a-pipeline) |
| 1 | What are its parts, and why are they split this way? | [Level 1](#level-1-the-four-parts) |
| 2 | What is in each part, and what calls what? | [Level 2](#level-2-module-by-module) |
| 3 | What happens, step by step, on the paths that matter? | [Level 3](#level-3-the-hot-paths-step-by-step) |
| — | Which archives and portals, and what is done with each | [Portals](#the-portals-and-archives) |
| — | The catalog, what a file says about itself, projects, the access trail | [Records](#records-the-catalog-projects-and-the-trail) |
| — | The memory model, its invariants and its known gaps | [Memory](#the-memory-model-in-depth) |
| — | Twenty to a hundred datasets open: who holds memory, who waits | [Resident set](#many-datasets-open-who-is-resident) |
| — | How a language model reaches GEMINGA, and what it may do | [Models](#language-models-five-ways-in-one-gate) |
| — | The guides inside the interface: Docs, Help, the tour | [Docs](#the-guides-inside-the-interface) |
| — | Measured performance, and where the time goes | [Performance](#performance-what-is-measured-and-where-the-time-goes) |
| — | Reading and editing the Rust | [Rust](#reading-the-rust-a-guided-path) |
| — | Extending it, adopting it in pipelines | [Extending](#extending-geminga), [Adopting](#adopting-geminga-in-a-pipeline) |
| — | Decisions, risks, what to watch | [Decisions](#design-decisions-and-why), [Watch list](#the-maintainers-watch-list) |

The diagram sources are in `docs/diagrams/*.mmd` (Mermaid); the pictures in
`docs/_static/architecture/` are rendered from them with `mmdc -i x.mmd -o x.svg -b white`.
Change the source, render again, commit both. Click a diagram to open it full size.

---

## Level 0: GEMINGA in a pipeline

[![GEMINGA between the archives and the analysis](_static/architecture/l0-pipeline.svg)](_static/architecture/l0-pipeline.svg)

GEMINGA is the layer **between where data is and the tools that analyse it**. It does four
things, all under one memory budget you declare:

1. **Find and price.** Turn an accession, a spreadsheet row or a chat with a model into a list
   of datasets, each with every route to its files, their sizes and costs, and whether the
   archive says it exists (`acquire`, `orchestrate`, `mentions`, `lookup`).
2. **Read in governed chunks.** Parquet, FASTQ/FASTA, h5ad, Cell Ranger h5 and mtx, Stereo-seq
   GEF and GEM, TIFF/OME-TIFF/Zarr, NIfTI/DICOM, BAM/VCF/BED by region — local, on a NAS, or on
   a server over HTTP Range or FTP REST. Every chunk is leased from the budget.
3. **Navigate before loading.** Every dataset is a *view*: an overview from metadata, a window,
   a zoom level, and `cost()` before `load()`.
4. **Record.** Every window read goes into a journal; datasets into a catalog; what you flagged
   into a library — so a figure can be traced back to its bytes months later.

What it is **not**: an analysis package. It does not cluster, integrate or test. `prep` runs
the standard QC → HVG → PCA out of core and hands the result to scanpy or Seurat; everything
after that is theirs. Keep this boundary — it is what keeps the project maintainable by one
person.

---

## Level 1: the four parts

[![The four parts](_static/architecture/l1-parts.svg)](_static/architecture/l1-parts.svg)

| part | language | size | what it is for |
|---|---|---|---|
| `geminga._core` (`src/`) | Rust, PyO3 | ~5,300 lines, 11 files | the governor (budget, leases) and the loops where Python is too slow: Parquet over HTTP, FASTQ parsing, GEM text, multi-pattern search, the trigram index |
| `geminga` (`python/geminga/`) | Python | ~33,000 lines, 36 modules | every format reader that can lean on a mature library (h5py, tifffile, zarr, nibabel), views, workspace, records, acquisition, orchestration |
| `geminga_ui` (`ui/`) | Python + JS | ~18,000 + ~11,500 lines | a local web interface: the stdlib HTTP server, a session holding a workspace, screens drawn with WebGPU/WebGL2 |
| the doors | Python | in `ui/` | the same tools for models and agents: the Console, HTTP + OpenAPI, Arrow Flight, MCP |
| `geminga` for R (`clients/r/geminga/`) | R | ~420 lines | a thin client of the HTTP tools, and readers for the journal, harvest folders and sheets that need no Python — for the Seurat and Bioconductor side of a pipeline |

**Why the split falls where it does.** Rust is used where a hot loop touches every byte
(decoding Parquet pages, parsing 40 million FASTQ records, scanning GEM text, Aho-Corasick) or
where correctness under concurrency is the point (the governor). Python is used where the
expensive part is a *plan* rather than a decode: h5py already reads HDF5 chunks in C, tifffile
already decodes tiles, so a Python reader's job is to decide which chunks, lease them, and give
them back. Both meet at one object: **`geminga.Budget` is a Rust object, and every Python reader
leases from it**. That is why one ceiling holds across formats.

**The boundary is the Arrow C Data Interface.** A `RecordBatch` decoded in Rust becomes a
`pyarrow.RecordBatch` with no copy (`to_pyarrow`, `arrow-pyarrow` crate). Python readers hand
out numpy arrays or pyarrow objects. Nothing serialises between the two.

---

## Level 2: module by module

### The Rust crate

[![The Rust crate](_static/architecture/l2-rust.svg)](_static/architecture/l2-rust.svg)

| file | lines | what lives there | read it for |
|---|---|---|---|
| `lib.rs` | 1,620 | every `#[pyclass]` and `#[pyfunction]`, the `#[pymodule] _core` that registers them, the tokio runtime (2 I/O threads) | how Rust becomes Python: `py.detach` (GIL released), `rt.block_on`, `to_pyarrow` |
| `budget.rs` | ~560 | `Tier` (a `Mutex<TierState>` + `Condvar`, optionally fair: a FIFO of tickets), `BudgetInner` (ram, vram, spill, timeout), `Lease` (gives back on `Drop`, `adjust`), `parse_size`, `human`; 13 unit tests at the bottom | the one invariant |
| `reader.rs` | 661 | `RangeReader` (`AsyncFileReader` over any `ObjectStore`), `Source`, `StreamOptions`, `MultiFileIter`, footer statistics (`describe_file`, `column_stats`), `rows_for_bytes` | how Parquet is read remotely without downloading |
| `hub.rs` | 192 | Hugging Face datasets-server `/parquet` listing; `StoreCache` builds HTTP or local stores | adding another remote store |
| `search.rs` | 254 | `prune` (row groups ruled out by min/max), `filter_range`, `SeqSearcher` (Aho-Corasick, both strands), `revcomp` | search that skips what it can prove irrelevant |
| `fastx.rs` | 156 | `FastxChunker`: needletail records into Arrow builders until a byte target | byte-sized chunking |
| `readahead.rs` | ~190 | `ReadAhead`: inflates gzip on a thread of its own, four 1 MB blocks ahead of the parser; `fastx_reader`, `open_inflated` (FASTQ, GEM, search, the sequence index) | threads and channels: `std::thread`, `mpsc::sync_channel`, `impl Read` |
| `index.rs` | 287 | `SeqIndex`: one pass gives zoom buckets (GC, length, quality) and seek checkpoints | the level-of-detail idea |
| `gem.rs` | 575 | GEM header, `GemChunker`, `gem_extent`, `GemIndex` (grid of counts per gene) | Stereo-seq text |
| `trigram.rs` | 683 | `TrigramIndex`: block posting lists, varint deltas, "everywhere" marks; unit tests | the journal's search |
| `error.rs` | 38 | `GemingaError` and its mapping to Python exceptions | what Python sees when Rust fails |

The Python names: `geminga.Dataset` (Parquet), `BatchIterator`, `Budget`, `Lease`,
`FastxStream`, `GemStream`, `SeqIndex`, `GemIndex`, `TrigramIndex`, and the functions
`search_fastx`, `gem_header`, `gem_extent`, `revcomp`, `parse_size`, `human`.
`python/geminga/__init__.py` imports them from `._core` and adds everything else.

### The Python package, in layers

[![The Python package in layers](_static/architecture/l2-python.svg)](_static/architecture/l2-python.svg)

Each layer depends only on the ones below it. If you find yourself importing upward (a reader
importing the journal is the one sanctioned exception — readers write their own records), stop
and think.

| layer | modules | the contract |
|---|---|---|
| **Rust core** | `_core` | leases; Parquet, FASTX, GEM, indexes |
| **Readers** | `formats` (h5ad, Arrow IPC, TIFF/Zarr tiles, sinks), `tenx`, `stereoseq`, `neuro`, `genomics`, `obsm` | (1) make a `Plan` without reading data, (2) lease *before* materialising a chunk, (3) release when the next chunk is asked for. The chunk floor rule decides chunk sizes nobody chose. |
| **Views** | `view` (`View`, `RowView`, `SeqView`, `ImageView`, `CostError`) | `cost()` prices exactly what `load()` and `chunks()` do; decimation is one global grid, so zoom levels agree |
| **Navigation, storage, devices** | `workspace`, `explorer`, `render`, `stage`, `gefindex`, `staging`, `vault`, `codec`, `devices`, `reserve` | nested budgets (workspace → cell); a Z-order sidecar for GEF windows; bounded staging of *regions*, not file copies; a compressed resident store; shared-GPU reservations |
| **Records** | `journal`, `trail`, `catalog`, `metadata`, `library`, `selections` | append-only JSONL, readable without GEMINGA; every record carries the dataset key (blake2b of path and size, or the URL); new fields are additive and the schema numbers do not move; `metadata` reads headers only and never raises for a file that exists; `trail` only derives, it stores nothing |
| **Getting data** | `acquire`, `remote`, `orchestrate`, `harmonize`, `profile`, `mentions`, `lookup`, `topics`, `assist` | never transfer to answer a question that metadata can answer; an unreachable archive is "unknown", never "missing" |
| **Out** | `handoff`, `ngff`, `prep`, `frames` | results leave in open formats with manifests and checksums |

The biggest modules, in the order to read them when learning: `view.py` (1,845 lines, the
contract), `workspace.py` (627), `formats.py` (1,202), `stereoseq.py` (1,397), `acquire.py` (855),
`orchestrate.py` (2,279), `genomics.py` (2,035, pure-Python BGZF/tabix/BAI). For the record-keeping
side read `journal.py` (the record and its search), then `trail.py` (350 lines: the folds), then
`catalog.py` (the event log and `_apply`, its one fold), then `metadata.py` (one small function
per container).

### The interface

[![The interface](_static/architecture/l2-ui.svg)](_static/architecture/l2-ui.svg)

| piece | file | notes |
|---|---|---|
| HTTP server | `server.py` | `ThreadingHTTPServer`; a random token traded for an HttpOnly cookie; Host must be loopback when bound to loopback; state changes need `X-Geminga-UI: 1` or a Bearer token; no CORS |
| routes | `api/*.py`, `web.py` | one module per screen family; a route is `fn(req) -> dict | Response | None`; errors are `HTTPError`, and `CostError` becomes a 409 carrying the cost |
| session | `session.py` | one `geminga.Workspace` whose ceiling is the RAM setting; datasets `d1, d2 …` each a `Cell`; the active project (`use_project`) |
| many datasets | `manage.py`, `api/workspace.py` | `ManageMixin`, mixed into `Session`: adaptive slices, `trim`, `make_room` (least recently used), `bulk`, `rebalance`, `open_many`, the remembered list (`workspace.json`), projects. See [Resident set](#many-datasets-open-who-is-resident) |
| jobs | `jobs.py` | thread pools: general (2), `transfer` (2), `console` (4); cancellation is cooperative (`job.check()`) because readers hold leases that must be given back |
| events | `bus.py` | Server-Sent Events, bounded queue per page (oldest dropped); topics `budget`, `job`, `dataset`, `journal`, `notice`, `console` |
| binary frames | `frames.py`, `static/js/frame.js` | GMF1: a JSON header then 8-byte-aligned arrays, `raw` or `bitpack` (decoded on the GPU with the library's own WGSL kernel) |
| look inside | `peek/` | head and tail of anything, local or remote, reading only what it shows |
| the Console | `console.py`, `tools.py`, `api/console.py`, `api/agents.py` | models over OpenAI-compatible or Anthropic APIs; one tool registry for the model, HTTP, Flight and MCP |
| Flight, MCP | `flight.py`, `mcp.py` | gRPC tables and actions on `--flight-port`; JSON-RPC over stdio with `--mcp` |
| open datasets, trails | `static/js/screens/workspace.js`, `components/trailview.js`, `components/projects.js` | the manager for 20–100 open datasets (follows the `budget` event stream, asks nothing on a timer); the trail of a dataset with its notes; the project switcher in the rail |
| the page | `static/js/` | no framework: `dom.js` builds elements; `router.js` routes the fragment; each screen exports `render(root, route)` returning `{cleanup, update}` |

---

## Level 3: the hot paths, step by step

### A governed Parquet stream (Rust)

[![A governed Parquet stream](_static/architecture/l3-parquet.svg)](_static/architecture/l3-parquet.svg)

Follow it in `src/lib.rs` → `BatchIterator::__next__` and `src/reader.rs` →
`MultiFileIter::next_batch`:

1. `__next__` releases the GIL (`py.detach`) and drives the async iterator with
   `rt.block_on` on the calling thread.
2. `next_batch` first **releases the lease of the previous batch** — the consumer asking for
   the next one is the signal that it is done with the last.
3. On a file's first batch, the footer comes from `Dataset.metas()`, loaded once for all files
   concurrently (8 at a time) and cached. A footer is usually one suffix request (64 KB
   prefetch).
4. The batch size in rows is derived from a byte target (`rows_for_bytes`, using the footer's
   bytes-per-row), so a "64 MB chunk" means 64 MB whatever the row width.
5. Only the selected columns and row groups are fetched; `object_store::get_ranges` coalesces
   adjacent ranges.
6. **Before** the batch is fetched, its expected size (rows × the projected bytes per row from
   the footer, `est_batch_bytes`) is leased from the `ram` tier. A stream that has to wait for
   room waits with nothing fetched and nothing decoded. When the batch arrives, the lease is
   adjusted to what it really holds (`Lease::adjust`): surplus goes back, a shortfall is acquired.
   Only an underestimate is ever resident unaccounted, and only while that shortfall waits.
   (Until 0.19 the batch was decoded first and leased after.)
7. The batch crosses into Python through the C Data Interface, no copy.

### A Stereo-seq window (Python)

[![A GEF window](_static/architecture/l3-gef.svg)](_static/architecture/l3-gef.svg)

`python/geminga/stereoseq.py` → `GefFile.read_window`. A GEF stores each bin level in **gene
order**, which makes one gene one contiguous slice and makes a spatial window scattered across
the whole level. Three ways to answer, cheapest first: genes given → their slices; a Z-order
sidecar exists (`gefindex.py`) → only row groups whose box meets the window; otherwise the
whole level in leased blocks, filtered. `cost()` reports rows kept *and* bytes read, so the
difference is visible. Each block is leased before it is read (`_Hold`), and the read is
journalled.

### The same GEF on a server

`python/geminga/remote.py` → `RemoteFile`: a seekable file over FTP `REST` or HTTP `Range`
with a bounded block cache (1 MB blocks, 64 MB cache by default; read-ahead doubles while a run
of sequential misses lasts, up to 8×). h5py accepts any seekable file object, so the same
`GefFile` code reads a chip on `ftp.cngb.org` through a few hundred kilobytes of metadata plus
the blocks a window touches. `open_remote_gef(url, budget)` puts the two together.

### A map frame on the page

[![A map frame](_static/architecture/l3-frame.svg)](_static/architecture/l3-frame.svg)

`static/js/screens/map.js` asks for a frame; `api/maps.py` holds the dataset's lock and asks
`datasets.py`, which applies the explorer's rules (which bin fits the point cap and the cell's
slice), reads the window under the cell's own `Budget`, and encodes a GMF1 frame — raw on
localhost, bit-packed across a network (integer coordinates pack 4–10×). The page decodes with
the WGSL kernel when WebGPU is present, or a JavaScript port of it, and draws.

### A Console turn

[![A Console turn](_static/architecture/l3-console.svg)](_static/architecture/l3-console.svg)

`ui/geminga_ui/console.py` → `Console.send`. Your text is read for datasets first (source
"you"). Then up to `max_steps` rounds: the model streams text and tool calls; tool calls run
through `tools.call` (the same registry HTTP, Flight and MCP use); results go back in each API's
own shape (OpenAI `role: tool`, Anthropic `tool_result` blocks). Deltas reach the page on the
bus, coalesced to about 50 ms. When it ends, the model's whole answer is read for datasets too
(source "model"). A model that refuses tools is retried once without them. A turn stopped half
way leaves tool calls without results; `_sanitize` drops them before the next request, because
both APIs refuse such a history.

### From an accession to files

[![From an accession to files](_static/architecture/l3-acquire.svg)](_static/architecture/l3-acquire.svg)

`python/geminga/acquire.py`: `classify` (regular expressions) → `resolve` (routes, each with
bytes, tool, cost class, whether it can be streamed, whether it needs approval) → `plan` (an
`AcquisitionPlan` with the cheapest cost and the best route) → `peek` (a Range read of the
first bytes) or `fetch` (the command for the best tool). Separately, `lookup.look_up` asks the
archive whether the accession exists and what it is, and `check_lead` compares that with what a
conversation said.

### Cataloging a file: headers only

[![From a folder to a trail](_static/architecture/l3-dataset-memory.svg)](_static/architecture/l3-dataset-memory.svg)

`python/geminga/metadata.py` → `extract_metadata(path)`:

1. `container_of(path)` names the container from the extension, then looks inside where the
   name cannot say: an `.h5` is opened to tell a GEF from an AnnData from a 10x matrix; a folder
   is a Zarr store, a Visium or Xenium bundle, a 10x matrix folder or a DICOM series by what it
   holds.
2. One function per container (`_EXTRACTORS`) fills `shape`, `fields` and `facets`. Each reads
   only what a header holds: HDF5 attributes and the *categories* of categorical columns (never
   the codes), a Parquet footer, the first 348 bytes of a NIfTI, a VCF's `##` lines, the BGZF
   blocks holding a BAM header, the first 2,000 FASTQ records. No lease is taken, because nothing
   that scales with the data is read.
3. `_sidecars` reads what sits beside the file (a BIDS JSON, `dataset_description.json` up to
   five folders above, the start of a README); `_accessions` runs the conversation harvester's
   own scanner (`mentions._scan`) over the path and the sidecars, so a folder called
   `GSE131928` links its files to the archive.
4. Every extractor is wrapped: a failure becomes a line in `notes`. `extract_metadata` raises
   only `FileNotFoundError`.

`catalog.py` → `Catalog.ensure(target)` is what callers use. It finds the entry by path
(`key_for`), and decides whether to read headers again from one `stat`: the size is compared
with the entry's `size_bytes`. Unchanged → a one-line `seen` event. Changed or new → a full
`record` event with `metadata["extracted"]` (trimmed by `metadata.compact`: at most 150 columns
and 12 categories each, counts exact) and the facets the file states.

`Catalog.scan(root)` is `ensure` over a walk. Measured here: 28 files of four kinds cataloged
in 0.08 s; 3,000 small VCFs in 1.1 s, and again unchanged in 0.24 s. `key_for` is a lookup in
a path index (`_path_index`) that lives beside the fold and is advanced by the same `_append`
that advances the fold; it is rebuilt only when another process wrote or an entry was forgotten.
(Before this index a scan compared every file with every entry.) A bundle folder is one dataset and is not walked into; a rescan sees a change at its top level
(`_bundle_mtime`: one listing, never a walk). `_norm` follows symlinks, so two paths to one file
are one entry.

**The one fold.** The catalog is an event log; `Catalog._apply(out, ev)` is the only place its
meaning lives. Events: `record` (replaces the entry), `annotate` (sets fields, updates facets,
and takes those facets out of `facets_from_file`), `open`, `seen`, `link`, `unlink`, `stream`,
`local`, `forget`, `project`. `_folded()` caches the fold against the file's size and mtime and
advances it across this object's own appends (`_append_line` proves no other process wrote in
between), so `scan` over ten thousand files folds the log once, not ten thousand times.

### A read becomes a place in a trail

`journal.py` → `Journal.record(op, dataset, window=, level=, ...)` is the hook every reader
calls. What 0.21 added to it, in the order the code does it:

1. `project` — from the call, else the enclosing `recording(project=)` block (a `ContextVar`,
   so it follows a thread or a task), else `use_project()` (process-wide), else
   `GEMINGA_PROJECT`. `current_project()` is that chain.
2. `where` — the block's dict merged with the call's, cleaned to plain JSON by `_where`.
3. `id` — twelve hex digits from `uuid4`. `ref` — only on notes.

`Entry.from_json` is where old files are made to look new: a missing `id` is derived
(`_derive_id`: blake2b of time, pid, session, op, key, window, units — all immutable, so the id
is the same on every read), and a `project=x` tag becomes the field.

`trail.py` → `build_trail(journal, dataset)`:

1. `journal.search(dataset=...)` gives the dataset's records (through the trigram index when
   one is built, else `rg`, `grep` or Python).
2. One pass assigns each record to a **visit**, keyed by `(session, project)` and closed by a
   gap over `gap` seconds. Notes join the visit they were written in.
3. `AccessTrail.places()` groups reading records by `_place_key` (window rounded to 3 decimals,
   level, `where` without the `tab` key) and attaches notes: by `ref` first, by equal
   coordinates second. A note at coordinates nothing was read from makes a place with `n == 0`.

`Journal.assign` is the one place a later line changes how an earlier one reads: an `assign`
record names a dataset, a project and a time span, and `_assigned` (called on every record that
`entries` and `search` yield) gives a record with no project of its own the first assignment
that covers it. `assign` records are not accesses: the folds skip them, and `search` returns
them only when asked for `op="assign"`.

`fold_projects` is the same idea over the whole journal, in one pass with constant memory per
dataset. `DatasetTrail` (the older, cheaper fold behind the Datasets screen) gained `projects`
and `notes`; the interface keeps it incrementally (`navigation.TrailFold`, a test holds it
equal to `Journal.datasets()`).

**Why notes are records, not edits.** An append-only log can be tailed, grepped, synced with
`rsync` and merged across machines by concatenation. An editable one cannot. So a note about an
access is a new line that points at it.

---

## The portals and archives

What GEMINGA does with each source. "Resolve" means listing files and prices; "in place" means
reading without downloading; "check" means `look_up` asks whether it exists and what it is.

| source | accessions | resolve and price | read in place | check (`lookup`) | notes |
|---|---|---|---|---|---|
| **ENA / SRA** | `SRR/ERR/DRR`, `SRX`, `SRP/ERP`, `SRS` | ENA filereport: FASTQ over HTTPS, FTP, **Aspera**; `.sra` containers; md5 and sizes | yes, HTTPS Range (`peek`, FASTQ head) | ENA browser XML | the same run as FASTQ or SRA is counted once |
| **SRA on AWS** | runs | `aws-odp` (Open Data, free egress), `sra-prefetch` | — | — | requester-pays buckets are priced as metered |
| **BioProject / BioSample** | `PRJNA/PRJEB/PRJDB`, `SAMN/SAME/SAMD` | through ENA | — | ENA XML | NCBI accessions are mirrored by ENA |
| **GEO** | `GSE`, `GSM`, `GPL`, `GDS` | the `suppl/` folder over HTTPS | yes (supplementary matrices) | GEO's text record: title, organism (or taxon), samples, status | raw reads of human cohorts usually live in dbGaP or EGA |
| **ArrayExpress / BioStudies** | `E-MTAB-…` | BioStudies files over HTTPS | yes | BioStudies JSON | |
| **CNGB / CNSA** | `CNP…`, `CNS…` | anonymous FTP | yes: `list_tree`, `RemoteFile`, `open_remote_gef` over FTP REST | — | never mirror a 2 TB tree to look at one chip |
| **STOmics DB** | `STDS…` | HTTPS | GEF/GEM natively | — | |
| **GSA (CNCB-NGDC)** | `CRA`, `HRA`, `PRJCA`, `OMIX` | HTTPS (GSA-Human needs an application) | — | — | |
| **Zenodo, figshare, Mendeley Data, Dryad, other data DOIs** | `10.5281/zenodo.N`, `10.6084/m9.figshare.N`, `10.17632/…`, `10.5061/…` | record APIs over HTTPS | yes where the host honours Range | DataCite; any other DOI via the doi.org handle service | a DOI that exists but is not DataCite is probably the paper's |
| **OpenNeuro** | `ds00NNNN` | the AWS Open Data bucket (free) and HTTPS | — | — | |
| **Hugging Face** | `org/name` | the datasets-server `/parquet` listing (`hub.rs`) | yes: Parquet over Range, footers only for `describe()` | — | the Rust path end to end |
| **CELLxGENE, Human Cell Atlas** | collection and project UUIDs (from their URLs) | — | — | CELLxGENE curation API; HCA Azul | picked up from chats as leads |
| **EGA, dbGaP, DUOS** | `EGAS/EGAD`, `phs…` | routes marked `needs_auth`: a DAC approval first | — | — | GEMINGA tells you, it cannot get you in |
| **Kaggle, NITRC, S3, GS, any URL** | URLs, `s3://`, `gs://` | `kaggle` CLI, HTTPS, `aws`/`gcloud` (requester-pays priced) | HTTPS Range where supported | — | |
| **Chats and sheets** | anything above, in prose, tables, exports | `mentions.datasets_in`, `orchestrate.describe` | — | `check_leads` | Claude/ChatGPT exports, Gemini Takeout, HTML, Markdown, CSV/XLSX |

Every online path is tested on recorded responses (`tests/test_lookup.py`,
`tests/test_acquire.py`), not live. The first live run against each archive is worth doing
by hand before a release that touches it.

---

## The memory model in depth

[![Nested budgets](_static/architecture/budget-nesting.svg)](_static/architecture/budget-nesting.svg)

**Tiers.** `ram` (host memory), `vram` (device memory — accounting only; GEMINGA does not
allocate on the GPU, it refuses to let its own readers over-commit), `spill` (scratch disk).
Each is an independent pool: `Tier` in `budget.rs`.

**Three outcomes of an acquire** (on a default tier):

| situation | result | code |
|---|---|---|
| fits now | granted at once | `Tier::acquire`, first branch |
| does not fit now, could fit | **waits** on the `Condvar` until a release, up to the timeout (120 s by default in `Budget`, 10 s in the interface) | the `loop` with `wait_timeout` |
| larger than the whole tier | **fails at once** with `MemoryError` naming the fix | the first `if` |

`try_acquire` never waits — used where waiting makes no sense (a workspace slice that is not
free now will not be freed by waiting).

**Who goes first.** By default a request that fits is granted at once, even while an older,
larger one waits; the larger one can be passed over until it times out. `Budget(..., fair=True)`
serves waiters in arrival order instead: while anyone waits, a newcomer queues behind them even
when it would fit, and `try_acquire` says no. That ends starvation, and it has a price: a thread
that holds bytes and asks for more, while an older request waits for those very bytes, now waits
too — until the timeout. Readers that nest holds (`GefFile.rasterize` holds its image while it
leases blocks) are why the default stays as it is. `stats()["ram"]["waiting"]` counts the queue.

**Leases.** A `Lease` is ownership of bytes. It is released when the next chunk is asked for,
when a stream is closed (a Python `break` closes it), on `release()`, or when it is dropped —
`impl Drop for Lease` makes forgetting impossible in Rust. `adjust()` resizes a lease to what
was actually made.

**Nesting.** The workspace has a `Budget`; each `Cell` takes its whole slice from it with
`try_acquire` (all tiers or none), then gets **its own** `Budget` of that size, which its readers
lease from. Parking a cell can give the slice back; touching it again takes it again or raises.

**The chunk floor rule.** A chunk size nobody chose is `max(min(1 MB, free), free // 4)` — a
quarter of what is free, at least 1 MB, never more than what is free (`default_chunk` in Rust,
`resolve_chunk_bytes` in `formats.py`). A size the caller *did* choose is honoured, and refused
at construction if it cannot fit.

**What the budget does not count.** Transient copies inside a reader: a CSR block's COO
expansion, an index array, a mask. `docs/benchmarks.md` measures the build path's Python heap at
four to five times the lease. The budget governs the bytes handed to you and the blocks being
read; it is not an allocator hook. Keep claims in the docs worded that way.

**The invariants** (break one and it is a bug):

1. Peak *leased* bytes never exceed a tier's capacity. Tested in Rust (`budget.rs` tests) and on
   every format by `examples/all_formats.py` in CI.
2. `cost()` prices exactly what `load()`/`chunks()` hand out (`view.py` docstring; tested per
   view).
3. A lease is released exactly once (idempotent `release`, `Drop`).
4. An archive that cannot be reached is "unknown", never "missing" (`acquire.resolve`,
   `lookup.look_up`).
5. Nothing the page receives contains an API key (`tests/test_console.py`).
6. Peak *reserved* slices never exceed the workspace ceiling, however many datasets are open
   (`ui/tests/test_manage.py` opens 24 in a ceiling that held two and checks it after every
   step).
7. Parking never loses a place: window, zoom and gene selection survive park, trim, resize and
   a restart.

---

## Records: the catalog, projects and the trail

Four files hold what GEMINGA remembers. All are JSONL, all append-only, all readable without it.

| file | one line is | written by | folded by |
|---|---|---|---|
| `journal.jsonl` (`geminga.journal/1`) | one piece read, or one note | every reader, `Journal.note` | `Journal.datasets`, `trail.build_trail`, `trail.fold_projects` |
| `catalog.jsonl` (`geminga.catalog/1`) | one event about one dataset | `Catalog.record/ensure/annotate/link…` | `Catalog._apply` |
| `library.jsonl`, `selections.jsonl` | one saved region or selection | `Library`, `SelectionBook` | their own readers |

**How they join.** `selections.dataset_key(path)` is `blake2b(path | size)`, 16 hex digits. The
journal stores it in every record (`dataset.key`), the catalog in `dataset_key`, selections in
theirs. A file that is replaced by one of another size gets another key on purpose: a window
recorded on the old bytes is not silently applied to new ones (`Journal.replay(check=True)`
refuses it).

**What "where" means, exactly.** `window` is the half-open range in the dataset's own
coordinates (x0, x1, y0, y1 for a map; lo, hi for rows; z, y, x for a volume). `level` is the
resolution it was read at. `where` holds what a window cannot: a volume's plane, a locus, a
channel, a pattern. The three together are a *place*; `trail.place_text` writes one as a phrase
and `_place_key` decides when two are the same.

**Projects are a field, not a folder.** Nothing is moved or copied when a project is set. The
journal says what was *read* for a project; the catalog says what was *put* in it
(`link`, `scan(project=)`); the interface shows the union. A project needs no definition;
`Catalog.define_project` only adds a description.

**Three owners of a facet.** The file (`metadata["facets_from_file"]`), the profiler
(`metadata["assay_from_profiler"]`, the assay only) and the analyst. The analyst always wins and
is never overwritten. `Catalog.record` and `_apply` are the two places that enforce it.

**Costs to keep in mind.**

| operation | cost | note |
|---|---|---|
| `extract_metadata` | 0.4–8 ms per file here | independent of file size; an h5ad with thousands of categorical columns is the slow case |
| `Catalog.ensure`, unchanged file | one `stat`, one short append | the fold cache is advanced, not rebuilt |
| `Catalog.entries()` first call | parses the whole log | a log of 100,000 events is about a second; `record` events are large (they carry `metadata["extracted"]`) |
| `Journal.record` | one `write` of ~300 bytes | never raises; warns once if the file cannot be written |
| `Journal.trail(dataset)` | a search of the journal | build the trigram index (`Journal.index()`) once it passes ~100 MB |
| `Journal.projects()` | reads the whole journal | the interface calls it only when the projects dialog opens |

---

## Many datasets open: who is resident

[![A dataset's life in a session](_static/architecture/resident-set.svg)](_static/architecture/resident-set.svg)

Before 0.8 the interface gave the first dataset half the ceiling, the second half of the rest,
and so on. The tenth got a thousandth and the open failed. Twenty datasets were out of reach on
any ceiling.

The fix is the one operating systems use: **more can be open than fit, because they take
turns.** The vocabulary:

- **open** — in the list, with its place kept;
- **resident** — holding its slice of the ceiling now;
- **parked** — reader closed, slice given back, place kept. Costs nothing.

Only residents count against the budget, so the ceiling is exactly as hard as before. The
policy is all in `ui/geminga_ui/manage.py` (`ManageMixin`), and it is three rules.

**1. Slices shrink as the list grows** (`default_slice`, `slice_policy = "adaptive"`). A new
dataset asks for `ceiling / (open + 2)`, at most a half, at least `min_slice` (64 MB). If that
much is not free but half of it is, it takes what is free. `open_many` knows the count up
front and gives each an even share, `0.9 × ceiling / n` (`fair_slice`).

**2. Before parking anyone, take back what was never used** (`trim`). A dataset that was given
1 GB and has peaked at 30 MB gives the surplus back and stays resident. Its new slice is the
larger of one and a half times its peak and the fair share, so trimming never leaves a dataset
unable to do what it has been doing. Trimming reopens the reader (the cost of a park and a
resume) but the dataset never leaves the resident set. A trim is remembered
(`Dataset.trimmed_from`): when a later row read costs more than the trimmed slice,
`Session.grow` raises it again, making room the usual way. A slice you set by hand is never
grown.

**3. Then the least recently used steps aside** (`make_room`). Datasets are parked in order of
`Dataset.touched` until the request fits. Three kinds are never chosen: a **pinned** dataset,
one named in `keep` (the one asking), and one whose lock is held (it is reading; the lock is
tried without waiting, which is also what makes two requests parking each other impossible to
deadlock).

`make_room` is called from two places: `Session.open` (a new dataset needs a slice) and
`Dataset.view` (a parked dataset was touched). The second is why nothing else in the interface
had to change: every route that reaches a dataset goes through `.view`, so every route brings a
parked dataset back, making room first.

**Measured** (this machine, two cores; 50 h5ad of 3,000 × 2,000 and 50 Parquet tables of
200,000 rows; `min_slice` 64 MB):

| ceiling | open 100 | resident / parked | peak reserved | resume when touched | restore 100 after a restart |
|---|---|---|---|---|---|
| 2 GB | 0.45 s | 31 / 69 | 2,048 MB of 2,048 | median 11 ms, worst 67 ms | 0.29 s, nothing reserved |
| 512 MB | 0.43 s | 7 / 93 | 512 MB of 512 | median 11 ms, worst 16 ms | 0.25 s, nothing reserved |

Every one of the hundred was then read twice in turn; no read failed, and the reserved total
never passed the ceiling. So the number that can be *open* is not bounded by RAM at all; RAM
bounds how many are *resident* (`ceiling / min_slice` at most), and so how often a touch has to
wait those 11 ms.

**What it costs.** Resuming a parked dataset reopens its file and re-reads its header: the
11 ms above for local Parquet and h5ad, more for a remote GEF (a few range requests). A workload that
alternates between two datasets that do not fit together thrashes exactly as swapping does; the
manager shows it (the two take turns being parked) and the remedy is a larger ceiling, smaller
slices (`Rebalance → Fit slices to use`) or pinning one.

**What `auto_park = False` does.** The old behaviour: no trimming, no parking, and a refusal
that says what to close. For shared machines where nothing should be closed behind the user's
back.

**The remembered list.** `save_state` writes `workspace.json` (targets, slices, projects, pins,
each cell's saved window and zoom) on every change to the list and at shutdown. `restore_state`
reopens each **parked** (`Workspace.add(..., parked=True)`, new in the core for this): a
restart with fifty datasets costs fifty `stat` calls and no RAM, and each comes back at its
place when looked at.

**On the page.** `screens/workspace.js` is one table for the whole list. It does not poll: the
`budget` event stream already carries every dataset's state, slice, use and last-touched time
twice a second, and the screen redraws only when a number a person can see has changed (a
signature of state and megabytes per dataset). The rail switches to a filtered, scrolling,
project-grouped list past eight datasets.

**Limits, honestly.** VRAM is accounted but not managed by this policy (frames on the GPU are
dropped when a dataset parks; there is no per-dataset VRAM slice to trim). The policy is
per-process: two interface servers on one machine do not know of each other (use the reservation
server for that). And 100 open datasets have been run here only as the small synthetic files in the table above,
not as a hundred real chips.

---

## Language models: five ways in, one gate

[![How a model reaches GEMINGA](_static/architecture/l2-llm.svg)](_static/architecture/l2-llm.svg)

A model cannot read a 40 GB file and should not try. What it can do is ask small questions.
`python/geminga/llm.py` (about 700 lines) is those questions as tools, and the design problem
it solves is not "how do I expose functions" but **"what happens on the hundredth call, made by
something that does not read tracebacks"**.

**The gate.** Every call goes through `ToolBox.call`, and four things happen there, in this
order, for every tool:

1. **Arguments are checked** against the tool's JSON Schema by `_check` (60 lines; it covers
   exactly what the schemas here use). It is forgiving where models are sloppy — `"10"` for an
   integer, one string where a list is asked — and precise where they are wrong:
   `unknown argument 'colums' (did you mean 'columns'?)`.
2. **Paths are confined.** `ToolBox.resolve` expands the path, follows symlinks
   (`os.path.realpath`) and then checks it lies under a root. Checking after resolving is the
   point: a link inside an allowed folder that points outside does not lead a model outside
   (`tests/test_llm.py` plants one). A missing file is refused with the names that are there.
3. **Nothing escapes as an exception.** `Refusal(error, hint)` is the tools' own way to say no;
   every other exception is caught and turned into `{"error", "hint"}`.
4. **The answer is capped.** Each tool caps its own lists and says what it left out
   (`not_shown`, a `hint` to narrow); `call_json` then cuts the whole text to `max_chars`.

**What a model is told is what it may do.** Tools with `writes=True` or `network=True` are not
in the box at all unless it was made with `allow_write` / `allow_network`, and
`system_prompt()` is generated from the box, so it never mentions a tool that is not there. A
model cannot be argued into calling what it was never shown.

**Three shapes, one definition.** `ToolBox.tools(format)` emits OpenAI's
(`{"type": "function", ...}`), Anthropic's (`input_schema`) or MCP's (`inputSchema`,
`annotations.readOnlyHint`) from the same `Tool`. `answer_openai` / `answer_anthropic` run one
call and build the message each API wants back; `run(complete, messages)` is the loop.
`serve_mcp` is 60 lines of JSON-RPC over stdio.

**Where it sits beside the interface.** The interface has its own registry
(`ui/geminga_ui/tools.py`) with tools that need a session (the basket, pricing a fetch, open
datasets). It does not duplicate the library's file tools: `_add_library_tools` wraps
`describe_file` and `list_datasets` from `geminga.llm`, confined to the session's folders. So
the dependency runs one way (interface → library), and a tool about files is written once.

**`llms.txt`** (repository root) is the page for a model that will *write* GEMINGA code: the
rules, the calls that matter, complete snippets. `tests/test_llm.py` executes every Python
block in it, because a snippet that does not run teaches a model to write code that does not
run.

**Not done.** No real provider has been called from this code (no key and no route here). The
loop was tested against played-back responses in both shapes.

---

## The guides inside the interface

`docs/` is the only place a guide is edited. `ui/tools/sync_docs.py` copies nine of them
(`PAGES`) into `ui/geminga_ui/static/docs/` with the pictures they use (screenshots halved),
and writes `index.json`. The wheel therefore carries its own documentation, matching its
version, readable with no network.

| piece | file | what it does |
|---|---|---|
| Docs screen | `static/js/screens/docs.js` | page list, the article, "on this page", search over every guide by section, exercise ticks on the DIY guide (kept in the browser) |
| rendering | `static/js/components/markdown.js` | the same renderer the Console uses for a model's answer, with three options the Console leaves off: `image`, `link`, `headings`. It builds DOM nodes, never HTML |
| links and pictures | `static/js/components/docs.js` → `docOptions` | `other.md#anchor` becomes `#/docs/other?h=anchor`; `_static/x` becomes `docs/img/x` |
| Help | `components/docs.js` → `HELP`, `openHelp` | route → (guide, heading). `F1` cuts that section out (`section()`) and shows it in a drawer beside the screen |
| the tour | `components/tour.js` | six stops, each a CSS selector of a real control and two sentences |

Three tests in `ui/tests/test_docs_bundle.py` keep this honest: the bundle equals `docs/`;
every link, anchor and picture in every guide leads somewhere; every `HELP` entry names a
heading that exists. Renaming a heading in a guide fails the third until `HELP` follows.

**Why Markdown is rendered in the browser and not shipped as HTML.** One renderer already
existed and was already safe against hostile input (a model's answer). Shipping Sphinx's HTML
would add its theme, its JavaScript and a second set of styles, and the guides would look like
another site.

---

## Performance: what is measured, and where the time goes

All numbers come from `docs/benchmarks.md`, produced by scripts in `examples/`.

| path | measured | what limits it |
|---|---|---|
| budget invariant, 5 formats under 256 MB | peak 18 MB, 0 waits, 0 denials | — |
| FASTQ parse, plain / gzipped | ~525–710 MB/s / ~295 MB/s | gzip: inflating one stream (zlib-rs), now on a thread of its own ahead of the parser (`readahead.rs`); 0.19 did both on one thread, ~190 MB/s |
| sequence search, 300 patterns | 80 Mbase/s, one core | Aho-Corasick, one pass whatever the pattern count |
| remote Parquet `describe()` + `stats()` on 2 M rows | 64 KB moved, 1 request | footers only |
| Parquet pruning on a sorted column | 2 of 20 row groups | only as good as the data's sort order |
| `prep` on 200 k cells × 20 k genes, 512 MB | 15 s, budget peak 224 MB | linear in non-zeros |
| Stereo-seq: one gene vs all genes at bin10 | 0.007 s vs 0.99 s (139×) | gene order of GEF levels |
| GEF window without the sidecar | reads the whole level | build the Z-order sidecar for spatial work |
| journal search, a rare term in 1 M records | 3 ms (grep 518 ms, rg 174 ms) | loses to ripgrep on terms in every record |
| genomics by region | 3–7× slower than htslib | pure Python (`genomics.py`) |

**Concurrency, as it is today.**

- The Rust runtime has **2** tokio worker threads (`runtime()` in `lib.rs`); footer loading runs
  8 requests at once (`META_CONCURRENCY`). Each `__next__` blocks its calling thread in
  `block_on` with the GIL released, so two Python threads can stream two datasets in parallel.
- numpy and tifffile release the GIL in their C loops; h5py serialises its calls behind a lock
  of its own, so two threads reading HDF5 take turns; pure-Python loops (`genomics.py`,
  `mentions.py`) hold the GIL throughout.
- The interface runs requests on threads (one per connection), jobs on 2 general workers, 2
  transfer workers and 4 console workers. A view is not thread-safe; every call that touches one
  holds the dataset's lock.

**Where to look first if something is slow.** (1) Is it reading more than the window? Look at
`cost()`'s bytes read vs rows kept, and the journal's `bytes`. (2) Is it decompressing? A
gzipped FASTQ runs at about half the plain rate even with the inflater on its own thread. (3) Is
it Python looping over records? That is the case for moving a
loop into Rust.

---

## Reading the Rust: a guided path

You can be productive in this crate knowing about a dozen Rust ideas. Read the files in this
order; each introduces what the next relies on.

| step | file | the Rust you meet | what to check you understood |
|---|---|---|---|
| 1 | `error.rs` | `enum` with data, `#[derive(Error)]` (thiserror), `#[from]`, `impl From<A> for B`, the `?` operator | why `?` on an `std::io::Error` inside a function returning `Result<T>` turns into `GemingaError::Io`, then into Python's `IOError` |
| 2 | `budget.rs` | `struct`, `impl`, `Mutex` + `Condvar`, atomics, `Arc`, `Drop` (RAII), `Duration`/`Instant`, `#[cfg(test)]` | why `Lease` cannot leak; why `wait_timeout` is in a loop (spurious wake-ups, and every release wakes every waiter) |
| 3 | `fastx.rs` | iterators, `Box<dyn Read>`, Arrow builders, `RecordBatch` | how a chunk ends on a whole record |
| 4 | `reader.rs` | `async fn`, `.await`, traits (`AsyncFileReader`), trait objects (`Arc<dyn ObjectStore>`), `Pin<Box<…>>`, `futures::StreamExt` | why `RangeReader` only implements "give me these byte ranges" and Parquet does the rest |
| 5 | `lib.rs`, one class: `Budget` then `Dataset` | PyO3: `#[pyclass]`, `#[pymethods]`, `#[new]`, `#[pyo3(signature = …)]`, `Bound<'py, PyAny>`, `py.detach`, `PyResult` | which methods release the GIL (20 `py.detach` sites) and why the others need not |
| 6 | `search.rs`, `index.rs`, `trigram.rs` | slices, `Vec<u8>`, binary search, varints, `serde` for sidecars | how an index answers without rescanning |

**Build and test loop.**

```bash
maturin develop --release        # build the extension into your environment (about a minute)
cargo test --lib                  # Rust unit tests: the budget and the trigram index
cargo clippy --all-targets -- -D warnings && cargo fmt --check   # what CI runs
pytest -q tests                   # the Python suite exercises every Rust path
python examples/all_formats.py fixtures   # the budget invariant across formats
```

`cargo test --lib` works with PyO3 in this crate; code that needs a Python interpreter is tested
from `pytest` instead.

**First exercises**, each small, each with a test to prove it:

1. Read the fair-tier tests in `budget.rs` (`a_fair_tier_serves_waiters_in_order`,
   `a_fair_waiter_that_times_out_lets_the_next_one_move_up`) and predict each assertion before
   running `cargo test --lib budget`. Then write the test that shows the price of fairness: one
   thread holds 60 of 100 and asks for 30 more while another waits for 70.
2. Add a `telemetry` getter to `FastxStream` like `Dataset.transfer_stats`.
3. Count the read-ahead's blocks: make `ReadAhead` report how often the parser waited for the
   inflater and how often the inflater waited for the parser — that tells you which side to
   speed up next.
4. Measure the parallel BGZF reader (`BgzfReader` in `readahead.rs`) on a machine with four or
   more cores: `GEMINGA_INFLATE_THREADS=1`, then 2, 3, 4, on a bgzipped FASTQ. It was written and
   checked for correctness on two cores, where it cannot show a gain; the number belongs in
   `docs/benchmarks.md`.

**Safe and risky edits.**

| kind of edit | risk | why, and what to run |
|---|---|---|
| messages, docstrings, `human()` formatting | low | `pytest` (some tests match message text) |
| a new `#[pyfunction]` that only reads | low | register it in `_core`, export it in `__init__.py`, add a test |
| chunk sizing (`rows_for_bytes`, `default_chunk`) | **medium** | changes peak memory everywhere: run `examples/all_formats.py` and the budget tests |
| anything in `Tier::acquire` / `release` / `Lease` | **high** | the one invariant; run `cargo test --lib` and the whole Python suite; think about two threads |
| holding the GIL across I/O, or calling Python while holding a Rust `Mutex` | **high** | deadlocks under threads: release the GIL (`py.detach`) before blocking, never call back into Python under a lock |
| tokio runtime size, `block_on` placement | **high** | never block inside a task running on the runtime; `block_on` belongs on the caller's thread |
| bumping `arrow`/`parquet`/`pyo3` | **medium** | APIs move between majors; pin both arrow crates to the same version; rebuild wheels for all Pythons |

---

## Extending GEMINGA

**A new format reader** (Python). Copy the shape of `formats.py`'s `H5adReader`:

1. a `plan()` that reads only metadata and names the largest chunk it will hand out;
2. leases before each chunk (`budget.acquire(tier, nbytes)` returns a lease; release it when the
   next is asked for);
3. the chunk floor rule for sizes nobody chose (`resolve_chunk_bytes`);
4. a `View` around it so `cost()` agrees with `load()`;
5. a journal record per read (`journal.record`);
6. a case in `examples/all_formats.py` so CI checks the budget on it;
7. a branch in `geminga.view()`/`geminga.open()` (`__init__.py`) and in the interface's
   `fsaccess.kind_of` and `peek/` if it should appear there.

Each of the recipes below is worked through, with code that was run, in the [DIY docs](diy.md).

**A new container for the catalog.** One function `_myformat(path, out)` in `metadata.py` that
fills `out["shape"]`, `out["fields"]` and (only where unambiguous) `out["facets"]`; an entry in
`_EXTRACTORS` and in `_EXT`; a case in `summary_line` for its one-line description; a test with
a hand-written file. Read headers only: if the function would have to scan the data, it does not
belong there.

**A new kind of coordinate.** Nothing to change in the journal: pass `where={"mykey": ...}`.
Add the key to `WHERE_KEYS` and a phrase for it in `trail.place_text` if it should read well,
and a branch in the interface's `api/journal._go` if a screen can go back to it.

**A new tool for models.** One function `(box, args) -> dict` and one `Tool(...)` in
`llm.TOOLS`: use `box.resolve` for every path, return a small dict, `raise Refusal(what, hint)`
to say no, and write the description as if it were the only documentation (for the model, it
is). DIY exercise 13 walks through it.

**A new guide in the interface.** A Markdown file in `docs/`, a line in `PAGES`
(`ui/tools/sync_docs.py`), run the script. DIY exercise 14.

**A new archive.** A pattern in `acquire._ACC` and a branch in `resolve()` (return routes; never
raise for "cannot reach"), a pattern in `orchestrate._ACC_PATTERNS` so sheets and chats find
it, a page in `lookup.landing_page`, and a checker in `lookup.look_up` if the archive has a
record API. Test against a recorded response.

**A new tool for agents.** One `Tool(...)` in `ui/geminga_ui/tools.py` with a JSON Schema. It
appears at once in the Console, `/api/tools`, the OpenAPI document, Flight's actions and MCP's
`tools/list`. Keep results small (a model's context is the budget there).

**A new screen.** A module in `static/js/screens/` exporting `render(root, route)` and returning
`{cleanup, update}`; a route and a rail entry in `main.js`; API routes in a new `api/*.py` listed
in `api/__init__.py`'s `MODULES`; an entry in `tests/test_e2e.py`'s screen list.

---

## Adopting GEMINGA in a pipeline

| way in | when | how |
|---|---|---|
| **Python, in process** | notebooks, Snakemake/Nextflow Python steps | `b = g.Budget(ram="6GB")`; `v = g.view(path, budget=b)`; `for chunk in v.chunks(): …` — chunks are pyarrow or numpy, handed to polars/DuckDB/torch without a copy |
| **A file for the next tool** | R, Seurat, napari, any language | `g.harvest(folder)` writes regions as Parquet/Arrow with a manifest and checksums; `ngff` writes OME-Zarr; `prep` writes the embedding scanpy needs |
| **A shopping list** | planning a project | `o = g.Orchestrator(); o.describe("wanted.xlsx"); o.resolve()`; or `leads = g.datasets_in(chat)`, `g.check_leads(leads)`, `g.write_sheet(leads, "wanted.csv")` |
| **HTTP** | any program, GPT actions, LangChain, Dify, n8n | `geminga-ui`, then `POST /api/tools/<name>` with `Authorization: Bearer <token>`; `/api/openapi.json` describes them |
| **Arrow Flight** | services that want tables (Python, R, Rust, Go, Java, C++) | `geminga-ui --flight-port 8815`; `DoGet("leads/<conversation>")`, `DoAction("find_datasets", …)` |
| **MCP** | Claude Desktop, Claude Code, Cursor, VS Code | `geminga-ui --mcp --connect http://127.0.0.1:8765` with `GEMINGA_UI_TOKEN` |
| **R** | Seurat, Bioconductor, R Markdown | the `geminga` R package (`clients/r/geminga`): `pick_up_datasets()`, `check_accessions()`, `basket()` against a running interface; `read_journal()`, `read_harvest()`, `harvest_region()` with no server at all |

**What is stable.** GEMINGA is pre-1.0. The budget API (`Budget`, `acquire`, leases), `view()`
with `cost()/load()/chunks()`, the journal's `geminga.journal/1` schema and the harvest
manifest are the parts others build on; treat changes to them as breaking and say so in the
changelog. Everything else may still move.

---

## Design decisions and why

| decision | why | what it costs |
|---|---|---|
| The budget is the input, declared up front | the failure this tool exists to prevent is the kernel killing a job halfway | callers must think in bytes; the readers must be honest about chunk sizes |
| Backpressure (wait) vs fail fast (larger than the tier) | waiting helps only when something will be freed | a timeout to choose; a stuck consumer looks like a slow one until the timeout |
| Rust for hot loops, Python for plans | h5py, tifffile and zarr already decode in C; re-implementing them would be risk without speed | two languages to maintain; the budget object must cross the boundary |
| Arrow across the boundary | zero-copy into the whole Python data ecosystem | Arrow versions must match between `arrow-pyarrow` and the user's `pyarrow` (the C Data Interface keeps this loose in practice) |
| Partitions, not containers, for several datasets | containers would copy every batch across a boundary and take 100 ms to start | no OS-level isolation by default (`run_isolated()` is opt-in) |
| Plain JSONL for records | readable with `rg`, DuckDB, `jq`; survives GEMINGA | larger than a database; the trigram index exists for search |
| Regions in staging, not file copies | copying a 400 GB GEF to work on 2 GB of it is the mistake | readers must be able to write analysis-ready regions |
| The interface on the standard library | no dependency to break on a lab machine; one process | everything (routing, SSE, security) is ours to maintain |
| One tool registry, four doors | a tool added once works for the Console, HTTP, Flight and MCP | the registry's schemas must stay JSON Schema that every model API accepts |
| Arrow Flight over Cap'n Proto | ships inside pyarrow (no new dependency), carries tables natively, clients in every data language | gRPC; not for browsers |
| A third language only where users are: an R *client*, not a port | most people who take GEMINGA's output next work in R; they need its tools and files, not a second implementation of its readers | one more package to keep in step with the HTTP tools (CI checks it against a live server) |
| Gzip inflated on a thread of its own | the rate becomes the slower of inflating and parsing, not their sum (1.6× measured) | 4 MB of read-ahead per open compressed file, outside the budget |
| Open is not resident: datasets take turns under the ceiling | twenty datasets must be usable on a 4 GB budget; a slice is a reservation and most reservations sit idle | a parked dataset pays a reopen (ms to tens of ms) when touched; a thrashing pair is possible and visible |
| Trim before parking | most slices are far larger than what the dataset has ever held; taking the surplus back keeps it resident | a trimmed dataset may later be refused a larger read and need its slice raised |
| The catalog reads headers, the profiler guesses assays, and they are separate calls | headers are fast and certain, assay inference is slow and uncertain; a scan of a disk needs the first and can skip the second | two sources of facets, so the catalog must record whose each value is |
| Notes are new records that point at an access (`ref`) | the journal stays append-only: tail it, grep it, merge two by concatenation | a trail must be folded to show a note beside its access |
| A project is a field on a record | nothing to create, move or keep in step; works from a script with one environment variable | a typo makes a second project (the interface offers the known names) |
| A tool for a model never raises and never returns much | the caller cannot read a traceback and has a finite context; a failure with a hint is retried, an exception ends the conversation | every tool must cap its own output and say what it left out |
| Tools a box may not use are not listed to the model | a model cannot be talked into a tool it was never shown; the prompt is generated from the same box | two boxes are needed to offer reading to one model and writing to another |
| The guides ship inside the interface, rendered by its own Markdown code | help that matches the installed version, offline, in the interface's own look | a second copy of nine files, held equal to `docs/` by a script and a test |
| Fairness opt-in (`Budget(fair=True)`) | FIFO ends starvation but can make nested holds wait on each other | the default can still pass a large request over |

---

## The maintainer's watch list

Ranked by how much harm they could do; each is a known property of the code today, not a
guess. Items marked *fixed in 0.20* were found while writing this page and changed since; what
is left of them is said.

1. **The footer's estimate of a Parquet batch can be low** (fixed in 0.20 to lease before
   fetching; see Level 3). The estimate comes from Parquet's uncompressed page sizes, and Arrow
   can need more (dictionary-decoded strings). The shortfall is acquired after decoding, so it is
   the only memory resident unaccounted while it waits. If a format shows large shortfalls,
   multiply its estimate rather than give up the order.
2. **Fairness is opt-in** (fixed in 0.20 with `fair=True`). On a default budget a large request
   can still be passed over by smaller ones until it times out; on a fair one, nested holds can
   wait on each other until the timeout. Choose per budget, and say which in the code that
   creates it.
3. **Transient copies are outside the budget** (4–5× the lease on the build path). Document it
   wherever peak memory is promised, and prefer in-place numpy operations in readers.
4. **Online paths are tested on recorded responses only** — ENA, GEO, BioStudies, DataCite,
   CELLxGENE, HCA, CNGB. Archives change their formats; a scheduled live smoke test (one
   accession per archive, weekly, not in CI's critical path) would catch it.
5. **Spatial readers have only seen synthetic chips.** The first real SAW, Space Ranger or
   Xenium output will find something.
6. **gzip throughput** (~295 MB/s since 0.20, inflating ahead on its own thread) still bounds
   every compressed FASTQ and GEM path. BGZF files (bgzip) are inflated on several threads when
   there are cores for it (`BgzfReader`, cores − 1, at most 4; `GEMINGA_INFLATE_THREADS`), every
   block's size and CRC checked — correct on two cores, its gain on more not yet measured.
7. **Pure-Python genomics** is 3–7× slower than htslib; acceptable for looking, not for
   whole-genome passes.
8. **The interface is single-user by design.** The token is the lock; bound beyond loopback
   without TLS, the token travels in clear. Recommend an SSH tunnel; do not add accounts.
9. **Model APIs drift.** The Console speaks two wire formats; when providers change streaming
   details, `openai_turn`/`anthropic_turn` are the only places to fix, and
   `ui/tests/fakemodels.py` is where to record the new shape.

10. **Trimmed slices grow back only for row reads.** `trim` sizes a slice from the dataset's
    *past* peak. `Dataset.rows_window` asks `Session.grow` when its cost check fails, and a
    slice the session trimmed is raised (never one set by hand). Maps step down a resolution
    rung instead, which is right for them. Volume and image reads do neither yet: after a trim
    they can still answer 409 until the slice is raised. `grow` is the function to call from
    them.
11. **`Dataset.view` is where parked datasets wake.** Any new route that touches `.view` for a
    reason the user did not ask for (a status poll, a tooltip) will silently resume datasets and
    park others. Routes that only *describe* must check `cell._view is None` first, as
    `api/journal._dataset_arg` and the note route do.
12. **The catalog's `record` events are large** (each carries the trimmed headers). A catalog
    of tens of thousands of datasets rescanned with `refresh=True` many times grows by the same
    amount each time. `ensure` avoids this (unchanged files write one short line), and
    `Catalog.compact()` rewrites the log as its fold, checking the result reads the same before
    it replaces anything. Nothing calls it automatically.
13. **`assign` records are applied on read.** `Journal._assigned` gives a record without a
    project the project of the first `assign` span that covers it. The spans are cached and
    only the bytes appended since the last look are scanned, but the first look at a journal
    reads all of it once. A tool that reads `journal.jsonl` without GEMINGA must apply the
    same rule or it will not see assigned projects (the rule is three lines; `docs/datasets.md`
    states it).
14. **Header readers have seen hand-made files** for DICOM, BAM, VCF, Xenium and Visium, and
    real writers' output only for h5ad (anndata), Parquet (pyarrow), NIfTI (nibabel) and TIFF
    (tifffile). Every reader fails into a note, so the risk is a missing field, not a crash.

**Two commands that try the untried.** `python -m geminga.lookup` asks every archive about an
accession that exists and one that cannot, and marks each answer that is not the one expected.
`geminga-ui --check-model` has one real exchange with the model the Console is set to — model
list, a streamed answer, a tool call, the tool's result going back — and reports each. Run both
on the first machine with a network and a key, and again whenever an archive or a provider may
have changed.

---

## Glossary

**budget** — the declared bytes per tier (`Budget`). **tier** — `ram`, `vram` or `spill`.
**lease** — bytes held for one resident chunk. **cell** — one dataset with its own slice of the
workspace budget. **view** — a dataset as a navigable thing with `cost()`, `load()`, `chunks()`.
**window** — a half-open range in the dataset's own coordinates. **zoom / stride / bin** — the
resolution a window is read at. **sidecar** — an index file beside a dataset (`x.fastq.gemidx.json`
for sequences and GEM, the `chip.gef.gemidx/` Z-order folder for GEF windows). **route** — one way to get one file, with its price.
**resident** — an open dataset that holds its slice now. **parked** — open, its reader closed
and its slice given back, its place kept. **trim** — shrinking a resident dataset's slice to
what it has used. **place** — a window, a level and a `where` together. **visit** — one sitting
with a dataset: one process, one project, no pause over half an hour. **trail** — a dataset's
visits, places and notes, folded from the journal. **project** — the name reads are filed under.
**piece** — a row of a sheet describing a wanted dataset. **lead** — a dataset named in a
conversation. **harvest** — regions written out for other tools, with a manifest. **frame** — a
GMF1 binary message from the server to the page. **door** — a way in for agents: HTTP, Flight,
MCP.
