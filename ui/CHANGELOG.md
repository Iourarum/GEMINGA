# Changelog — GEMINGA UI

## 0.9.0 — 2026-11-13

Finding your way without being told: Docs and Help inside the interface, tasks on Home, a tour.
Needs GEMINGA 0.22.

### Added
- **Docs** (`#/docs`): nine guides inside the interface, for the version you are running, with
  no network: *Start here* (ten minutes, eight steps), the interface screen by screen, managing
  datasets, language models, datasets from a conversation, the journal, workspaces, the
  maintainer's map, and DIY. A page list, "on this page", search across every guide by section,
  links between guides, pictures that open at full size, a Copy button on every code block,
  previous/next. Works at phone width.
- **The DIY guide keeps count**: a box to tick on each of its fourteen exercises and a progress
  bar, kept in the browser.
- **Help for this screen** (`F1`, the button at the bottom of the rail, the `?` in the phone's
  top bar): the section of the guide about the screen on show, in a drawer beside it, with
  *Open in Docs*. Every screen and every kind of dataset has one.
- **Home asks "What do you want to do?"**: seven tasks, one click each. Its heading is now
  *Home* (it said *Workspace*, which is also what *Open datasets* is).
- **A first visit asks "Where is your data?"** on *Home* and on *Open*: one field, one button.
  Before, *Home* offered to look through folders that did not exist yet and *Open* showed a red
  "no folders configured".
- **Docs and Help sit side by side at the bottom of the rail**, pinned, so neither scrolls out
  of view under a long list of open datasets.
- **The tour**: six stops, each pointing at the real control (find, the ceiling, the project,
  open datasets, Docs, Help). Offered once on Home; `Ctrl K` → "Take the tour". Arrow keys
  step, Escape leaves.
- Two more tools for agents through every door, taken from the library (`geminga.llm`) and
  confined to your folders: `describe_file`, `list_datasets`.
- `ui/tools/sync_docs.py` builds the bundle from `docs/`; `--check` fails when it is stale.

### Changed
- **The rail's top and bottom stay put.** Find and the project above; Docs, Help and the
  connection below; only the list between them scrolls. Its entries are grouped: where you
  work, your open datasets, records, this machine.
- The Markdown renderer (shared with the Console) draws bold around code (`**press `Ctrl K`**`),
  and has options for pictures, in-guide links and heading ids. They are off for a model's
  answer, which is still built as DOM nodes and never as HTML.

## 0.8.0 — 2026-11-11

Twenty, fifty, a hundred datasets open at once; projects; trails with notes; a catalog that
sets itself up. Needs GEMINGA 0.21.

### Added
- **Open datasets** (`#/workspace`): one table for everything open. Filter; group by project,
  type, state or folder; sort by order, last use, name, slice or memory in use; compact or roomy
  rows; a memory meter per row (in use, peak, slice). Select many (Shift for a range, or a whole
  group) and park, resume, resize, file under a project, pin or close in one step; each is tried
  on its own and failures are named. **Rebalance** (equal slices, or fitted to one and a half
  times each one's peak) and **Park idle**. A side panel with the chosen dataset's trail and
  notes. The screen follows the budget event stream and asks nothing on a timer.
- **More open than fits.** Slices shrink as the list grows (`slice_policy: adaptive`); when a
  dataset needs room, idle slices are **trimmed** to what they have used (`auto_trim`), then the
  dataset used longest ago is **parked** (`auto_park`): reader closed, slice given back, window,
  zoom and genes kept. Looking at a parked dataset brings it back, making room first. Pinned
  datasets and ones in the middle of a read are never chosen. Measured: 100 datasets open in a
  2 GB ceiling in 0.45 s, 31 resident, a touch of a parked one 11 ms at the median.
  `auto_park: false` restores the old refusal.
- **Open many**: on Datasets, "Open the N shown" opens everything the filter shows; those there
  is no room for are listed parked. `POST /api/workspace/open`.
- **The list is remembered** (`workspace.json`): after a restart every dataset is offered back
  parked, at its place, holding nothing until looked at (`restore_session`).
- **The rail** past eight open datasets: a filter (Enter goes to the first match), its own
  scroll, groups by project, parked ones dimmed, and "resident/open" in its head.
- **Projects**: a button under the search box names the project every read, note and opened
  dataset is filed under; a dialog to choose, define or clear it, with what was read for each.
  `GET/POST /api/projects`, `/api/projects/active`.
- **Trail** (the tab of every dataset, the manager's side panel, each catalog entry): visits,
  the places read with their resolution, notes beside the place or access they are about, a note
  box ("at the place on show now"), one click back to any place or the last one, a project
  filter, and the trail as a Markdown page. `GET /api/journal/trail`, `POST
  /api/journal/annotate`; notes take `window`, `level`, `where`, `here`, `ref`, `project`.
- **Catalog**: Scan a folder (a background job); a Set up tab (scan your folders, download the
  catalog as a sheet, read a filled-in sheet back); entries show what the file's headers say,
  which facets came from the file, their projects (add, remove) and where they were used;
  Refresh and Forget. `/api/catalog/scan`, `/sheet`, `/{key}/refresh|link|forget`.
- Three tools for agents, through all four doors: `catalog`, `dataset_trail`, `write_note`.
- Reads of a volume's plane record `where: {axis, index}`; of an image channel, `{channel}`.

- A slice the session trimmed **grows back** when a row read needs more than it (`Session.grow`);
  a slice set by hand is never grown.
- Trail: visits with no project have **File under a project** (`POST /api/journal/assign`): for
  that visit, or for every earlier read of the dataset that has none.
- Catalog → Set up → **Compact the catalog** (`POST /api/catalog/compact`).

### Changed
- **Catalog entries are named after the file**, not `d1`, `d2`. The interface used to hand the
  catalog to the workspace, which filed each dataset under its session id; the id meant another
  file after every restart. Entries named `d1`… in an older catalog can be forgotten.
- A new dataset's default slice is `ceiling / (open + 2)` instead of half of what is free.
- A dataset the session parked to make room resumes when you go to it, without the "Parked"
  page; one you parked by hand still asks.
- Writing a note about a parked dataset, or asking for its trail, no longer wakes it.
- Find anything lists a cataloged file once when it is also open.

### Fixed
- The index test helper waited for the scan's state, not the scan; it could read a list one walk
  old.

## 0.7.0 — 2026-11-04

A console that talks to a model of your choice about datasets, and doors for agents. Needs
GEMINGA 0.20 (its conversation reader, archive checks and topics).

### Added
- **The Console** (Console in the rail). Ask a model for datasets on a topic or a niche — or
  paste what Claude, Gemini or ChatGPT already told you, or drop its export — and every dataset
  either side names lands in the conversation's **basket**, with what was said and who said it.
  Answers stream as they are written, tables and all; accessions in them are chips that find
  their card. Models behind the OpenAI-compatible API (OpenAI, Google Gemini, OpenRouter, Ollama,
  LM Studio, vLLM, an app hosting an agent) or Anthropic's. The model has GEMINGA's tools: find
  what is here, look inside, pick up datasets from a text, price a fetch, **check accessions
  against the archives**, keep, group into topics; each call shows under its answer. A model that
  takes no tools is answered without them. The basket is checked against GEO, ENA, BioStudies,
  DataCite, CELLxGENE and HCA (each card stamped Found, Differs, Missing, Private or Unchecked),
  grouped into LDA topics with their words and features, downloaded as CSV, or read into the
  Inventory. Exports of many conversations list them first. Keys come from an environment
  variable or are kept in `console/keys.json` (mode 600) and never reach the page.
- **Agents' doors**, one tool registry behind all of them (`geminga_ui.tools`):
  `GET /api/tools`, `POST /api/tools/<name>` and `GET /api/openapi.json` (OpenAPI 3.1);
  **Arrow Flight** (`--flight-port 8815`): tools as actions, conversations, baskets, topics,
  open datasets and tools as Arrow tables, `DoPut` a table of datasets into a basket, the same
  Bearer token (`geminga_ui.flight.connect()` is a small client); **MCP** (`geminga-ui --mcp`,
  stdio, protocol 2025-11-25 down to 2024-11-05), beside the running interface (`--connect`)
  or with a workspace of its own. What agents keep lands in **From agents**, marked with the
  door it came through.
- Job lanes: a model answering or an archive being asked runs on a pool of its own, never behind
  a download.
- The model's key goes to the system's keychain (macOS Keychain, Windows Credential Manager, the
  Secret Service) when the `keyring` package is installed (`pip install "geminga-ui[keychain]"`);
  `GEMINGA_UI_KEYRING=0` keeps it in the file.
- Datasets kept from R (the `geminga` R package) are marked as named by R.
- `geminga-ui --check-model`: one real exchange with the model the Console is set to — the
  endpoint's model list, a streamed answer, a tool call, the tool's result going back — with a
  line on each, to find a provider whose wire format differs before a conversation does.
- `docs/ui.md`: the Console and the doors.

### Changed
- The settings route refuses the Console's model fields; they are set with
  `PUT /api/console/model`, which checks them.

## 0.6.0 — 2026-11-03

Every dataset shown by what it looks like, your folders as a sky, and genomic files looked
inside by region. Needs GEMINGA 0.19 (its genomic readers and kept-alive remote reads).

### Added
- **The sky (Home).** Every dataset under your folders as a star, laid out like a star atlas:
  a constellation per kind of data (maps, cells and tables, images, volumes, reads, genomic
  files), a cluster per folder joined by lines, a star's size its size on disk, its brightness
  how recently you looked at it (a hollow ring: never), a red ring on what is open now. Pointing
  names a star; a click or Enter picks it and a card shows its picture, when you last looked and
  what to do (Look inside, Open or Reopen, find it in Datasets). Arrow keys move between stars,
  Escape lets go; the whole chart is one tab stop with its stars announced as you move. Light: a
  printed atlas on the page's paper; dark: a night sky. It draws itself in once per visit —
  brightest stars first, then the lines, then the names — and not at all when reduced motion is
  asked for. Positions come from the paths, so tomorrow's sky is today's. Up to 600 stars (the
  most recent and largest when there are more, and the page says so).
- **Pictures of datasets** (`GET /api/thumb`). Drawn from the data the way Look inside draws it:
  the tissue of a GEF, GEM, Visium or Xenium run; an h5ad's embedding, or a corner of its counts;
  an image's smallest level; a scan's middle slice; a mask's lesions all at once, projected
  through the volume; the first reads base by base in four colours (A green, C blue, G yellow,
  T red); a table's first rows with every value a cell, darker where larger within its column;
  and for an indexed VCF, BED or GFF a karyogram of where the records lie, read from the index
  alone. PNG written without an
  imaging library, cached under the interface's home per version of the file, one set per
  theme. Drawn in the background, a picture yields: it leases room only while 40 % of the
  ceiling stays free, and otherwise answers a blank pixel (`X-Geminga-Thumb: busy`, not cached)
  so nothing is logged as failed; `strict=1` gives 404 and 409 instead. The page shows the
  kind's icon meanwhile (saying which: nothing to draw, or waiting for room) and asks again as
  the budget frees up, so a picture appears once there is room.
- **Plates.** "Where you were" on Home shows each dataset's picture, when you last looked, and
  Reopen; the picture leads inside it.
- **A gallery on Datasets** (Table | Gallery, remembered, and kept in the address with
  `view=gallery`). Tabs follow the sky's groups, with **Genomic** (VCF, BAM, BED, GFF) new and
  empty groups hidden.
- **Look inside, genomic files by region** through GEMINGA's own readers (no samtools, no
  htslib): a VCF, BED, GFF or fragments file's records and a BAM's alignments in any region
  typed as samtools prints one, or picked among the contigs; records per contig and mapped reads
  per reference from the index alone, as bars that pick their contig; a BAM's last alignments
  found from its last blocks — with or without an index; the same for files where they sit (the
  index read whole, then only the blocks a region needs). Bases are drawn in colour in reads,
  BAM sequences and VCF alleles.
- **A mask looked inside** shows every label projected through the volume, since the middle
  slices may miss every lesion.
- **The sky's card** opens on the side away from the picked star, so it never hides it.
- **Value profiles** under a table's column names: a small histogram for numbers, the count of
  distinct values for words — of the rows shown, and said so.
- **Moving between screens** fades the new one in (view transitions, where the browser has
  them; never under reduced motion, and never waiting for a screen's data).
- The file index knows **variants, alignments and intervals** (`.vcf.gz`, `.bam`, `.bed.gz`,
  `.gff.gz`, `fragments.tsv.gz`, …); `/api/index` gives each row its `group`, and `groups` counts.

### Changed
- BAM files are read by the core's `BamFile` (header, references, records, tail without an
  index) instead of a decoder of their own here.
- Requires `geminga>=0.19`.

### Fixed
- The Datasets screen rewrote its address without telling the router, so going to the very
  address it had just left (Back, or a link to `?view=…`) did nothing.
- Leaving a screen now cancels the slices, tiles, rows and overlays it was still downloading:
  the next screen's requests no longer queue behind them, and a dataset closed meanwhile is
  not asked for again.
- A request that reached a dataset as it was being closed got a server error (500); it is now
  told the dataset was closed (404), and closing takes the dataset out of reach before it
  closes it.
- Going to an address with no screen left the screen before it running behind "Not here".

## 0.5.0 — 2026-10-29

A look inside any dataset, the way `head` and `tail` look at a text file; a sheet of datasets of
interest given from the browser and looked through one by one; and fetching by the route you
choose — IBM Aspera among them — as a job you can watch, stop and check.

### Added — look inside (`#/peek`)
- **Head and tail of a dataset, shaped to what it is.** A path, a URL or an accession; the first
  or last 5 to 200 records (H and T, + and −). Only what is shown is read — a slice of rows, the
  first megabyte of a text file, the smallest level of an image pyramid — and the page says how
  much was read (on Linux checked against what the thread actually read from disk).
- **Single cell.** AnnData (.h5ad, .zarr): the cells (obs), the genes (var) and a corner of X —
  the cells shown against the genes with most counts in them, each cell's total and genes
  detected, zeros as dots — whether X is stored by cell (CSR), by gene (CSC: scanned gene by gene
  up to a budget, and said so) or dense; whole numbers or not (counts, or normalised values);
  layers, obsm, uns; a picture of `obsm['spatial']` and `X_umap`; a Visium image kept in
  `uns['spatial']` drawn with its spots. 10x HDF5 (Cell Ranger 2 and 3+): **each feature type in a
  matrix of its own — genes, CITE-seq antibodies, CRISPR guides, ATAC peaks** — with the feature
  reference (pattern, read, sequence). CITE-seq in one h5ad (`var['feature_types']`) or beside it
  (`obsm['protein_expression']`). MuData (.h5mu): every modality's corner for the same cells, one in
  full. Loom, Seurat's h5Seurat. Any other HDF5: its tree and its largest dataset's rows.
- **Spatial.** Stereo-seq GEF: the levels (bin, side in µm, records, size on disk), a level's
  first or last records with their genes (from the offsets), the genes in the most bins, and the
  tissue from a coarse level (or `wholeExp`); cell-bin GEFs: the cells, their counts, where they
  are. GEM: the header facts and, once indexed, the tissue. Visium: the spots, the counts, the
  tissue image with the spots on it; Visium HD by bin size (2, 8, 16 µm). Xenium: the run, the
  transcripts, the cells, where they are, the morphology image. CosMx and MERFISH flat files.
  SpatialData folders: the elements, the table, the first image, the points.
- **Tables and text.** CSV and TSV (typed columns), Parquet (first and last row groups only),
  Arrow, Excel (each sheet), JSON and JSON lines, BED, GTF/GFF, ATAC fragments, VCF (the samples,
  the meta lines), SAM, **BAM** (header, references and first alignments, decoded here without
  samtools), FASTQ and FASTA (each read's quality drawn), NumPy (.npy, .npz — never unpickled),
  zip listings; anything else as text or hex.
- **Pictures and volumes.** TIFF and OME-TIFF (channels by name, the pyramid's smallest level that
  still fills the picture, the pixel values in a corner at full resolution), OME-Zarr, PNG, JPEG;
  NIfTI and DICOM: three planes through the middle, oriented, and the first or last slices with
  their range.
- **Where it sits.** A URL (HTTPS or FTP) or an accession (resolved through ENA, SRA, GEO) is looked
  inside without downloading it: Range requests read the HDF5 metadata and slices, a Parquet
  footer and one row group, a text file's first megabyte and last half megabyte. The end of a
  block-gzipped file (VCF.gz, fragments) is read from its last blocks; the end of an ordinary gzip
  stream cannot be reached without all of it, and the page says so instead of reading it.
- **From everywhere**: an eye on every file of Open and Datasets, a button on each dataset's
  header, `head <path>`, `tail <path>` and `peek <path>` in Find anything, Look inside on Fetch and
  in the inventory. `GET /api/peek?path=&end=&n=&part=`.

### Added — an inventory from a sheet, looked through
- **A sheet from this computer**: drop an Excel workbook (or CSV, TSV) on the Inventory screen, or
  choose it; it is kept under the interface's home (`sheets/`), its tabs listed. A sheet in one of
  your folders still works as before; sheets sent before can be read again.
- **Paths the sheet names count as here**: a cell naming a file or folder under your folders
  (absolute, relative to the sheet, or a bare name beside it) attaches it to its row when the sheet
  is read — without writing to the catalog.
- **Look through** (J and K): one dataset at a time — what its row says (organism, assay, genes,
  notes, the row as written, how it was resolved), its accessions with their routes, and a look
  inside it: its head and tail when it is here, its first file read where it sits when it is not.

### Added — fetching by a chosen route, IBM Aspera included
- **Choose the route**: ENA over HTTPS (aria2c, curl or wget), over FTP, through IBM Aspera
  (`ascp`), the AWS Open Data bucket (`s5cmd` when installed, else the AWS CLI, unsigned), NCBI's
  `prefetch`. The files of a route and their commands are shown before anything moves; the
  destination is one of your folders, a sub-folder per accession.
- **A transfer is a job**: progress by bytes landed and the rate, a Stop that leaves what had
  landed (aria2c, curl, wget and ascp resume from it), and **each file's MD5 checked** against the
  one ENA gives — for Aspera too, matched by file name. Transfers run on a pool of their own, so
  hours of one never hold up opening or reading anything.
- **IBM Aspera**: the protocol is proprietary and GEMINGA does not speak it; it runs IBM's `ascp`
  when it is installed (found on PATH or where Aspera Connect and the CLI put it) with the public
  key `asperaweb_id_dsa.openssh` (`$ASPERA_KEY`, or the usual places), and says plainly what is
  missing otherwise — the same files come over HTTPS and FTP without it. The Fetch screen names the
  open alternatives.

### Changed
- `JobManager.submit(..., long=True)` runs a job on a separate pool.
- The Fetch screen's "peek at the first 512 KB" (raw JSON) became Look inside.

## 0.4.0 — 2026-10-26

A subject's timepoints aligned, its lesions measured and followed from one timepoint to the next,
and a study's subjects beside what is known of them.

### Added — timepoints aligned
- **Registration** between two scans: a rigid transform (three rotations, three shifts) found by
  normalised mutual information — any two sequences, FLAIR against T1w, a lesion that appeared —
  or by correlation for the same sequence; affine (scales and shears too) for different people or
  a template. Coarse to fine on block-mean copies at 8, 4 and 2 mm, each read once through the
  scan's own view inside its slice and leased while kept (about 4 MB for a 1 mm brain); from the
  affines as they are or from the heads' centres, and — at the coarsest level, where a search
  costs little — from starts turned ±30° and ±60° about each axis, so a head tilted 45° is still
  found. A pattern search from a seeded sample: the same two scans give the same transform. No
  new dependency.
- **Kept with the pair** (`registrations.json` under the interface's home, by both files' journal
  keys) as the matrix taking the fixed scan's millimetres to the moving one's — the way round ITK
  writes it, and exported as an ITK transform file (ANTs, ITK-SNAP, Slicer); found again either way
  round, or through a scan both were registered to.
- **Studies use it**: "Align the timepoints" registers each later timepoint to the first (its
  FLAIR to the first FLAIR, else another sequence both have, else across sequences); every scan
  then shows the same place in the head even when the head moved between sessions, the header
  says how far each timepoint had moved, and "Aligned / Scanner mm" switches between the two
  (the address keeps it). Within a timepoint, scans share their session's millimetres.
- **Flicker** (F): every scan shows the same sequence of the timepoint before — the first, the one
  after — resampled on its own slice through the alignment (trilinear), in a matching window;
  F again flicks back. The way new and grown lesions are read.
- On the volume screen, **another timepoint's mask** over a scan goes through the study's alignment
  too, and says so (or says the timepoints are not aligned).

### Added — lesions measured and followed
- **Every lesion measured**: voxels and mm³; the centroid and a voxel inside in mm; the three
  principal axes (the solid ellipsoid with the same second moments, voxel extent included), the
  longest over the shortest and the direction of the longest; the surface (voxel faces × 2/3) and
  the sphericity; the distance to the nearest other lesion; and, in every scan of its timepoint,
  the lesion's median, mean, 10th and 90th percentiles against a 2 mm ring of tissue around it
  (other lesions and the air left out) — the ratio of medians and the lesion's mean in the ring's
  standard deviations. A FLAIR lesion brighter than its surroundings has a ratio above 1, a lesion
  dark on T1w below 1. Lesions under 27 voxels are flagged: their shape is the grid's.
- **Followed across timepoints**: consecutive masks matched by overlap — through the alignment,
  and on different grids both ways (b's labels on a's grid and a's on b's), so a lesion a coarser
  grid would lose is still matched — into tracks: a track starts at the first timepoint or where a
  lesion is new, goes on through the largest lesion it touches next, ends when its lesion is gone
  or merges into another; a lesion split off starts a track of its own. A lasting lesion is
  enlarging or shrinking when it changed by 50% and 10 mm³ together (both settable), else stable.
- **Lesion load over time**: lesions and volume at each timepoint as two small charts (one value
  each — never two axes on one chart), and a table of what changed since the timepoint before:
  new, gone, enlarging, shrinking.
- In the study, a **Lesions** panel: Over time, each timepoint's table (sortable; a row goes to the
  lesion, every scan with it), Tracks; **CSV** for lesions (one row per lesion and timepoint, with
  its track and status), tracks (one per track and timepoint) and load. On the volume screen,
  "Measure the lesions" gives the mask's table, with the scan's intensities, and its CSV. The
  tracks table carries each step's long axis and contrasts, so a lesion that stays dark on T1w
  timepoint after timepoint can be picked out.

### Added — the cohort
- A study folder (`#/study?root=`) lists its subjects with **what is known of them**: BIDS
  `participants.tsv` joined on the subject (the column found by how many subjects it names; `sub-`
  prefixes and zero padding forgiven, a bare number only when it is unambiguous), or any CSV, TSV,
  Parquet or Excel table named, and BIDS `sessions.tsv` per timepoint.
- **Every subject's lesions counted**: lesions and mm³ at each timepoint, and new and enlarging
  lesions since the timepoint before (through the alignment when there is one) — a job reading each
  mask once on the workspace's own budget, nothing opened as a dataset; the answers are kept by
  file path, size and time (`lesion-cache.json`), so the table fills in at once next time and a
  rewritten mask is counted again.
- **Elsewhere**: the files under your folders, outside the study, whose path carries the subject's
  id — an RNA-seq table, a genotype file — one click away; from the folder index, whose age is
  shown, with a button to walk the folders again.
- **CSV, one row per subject and timepoint**, with the joined columns: the shape a mixed model of
  lesion load over time wants.

### Changed
- Masks on different grids are no longer refused by `study/changes`: they are compared through
  their affines, both ways. `counts` now also counts `enlarging`, `shrinking` and `stable`; each
  track carries `trend`, the lesions' rank ids (`ids_a`, `ids_b`) and its place in each mask's
  own millimetres (`world_a`, `world_b`, `frame`).
- A scan's slice is sized from its header in 32 MB steps (twice its decoded size and 16 MB, at
  least 32 MB), so a study's scans take half what they did.
- A study folder that is a BIDS dataset (`participants.tsv` or `dataset_description.json`) is
  listed at its own folder even with one subject in it.
- Anatomical segmentations — FreeSurfer's aseg, aparc and wmparc, SynthSeg, FastSurfer, BIDS
  `dseg` and `probseg` — are told apart from lesion masks: listed as SEG, neither a scan to show
  nor a mask to count. (The core's guess from a name calls anything with "seg" in it a mask, and
  an aseg sorting before the lesion mask would have taken its place.)
- Jobs that measure or align a study read the scans already open, and otherwise read each file
  on the workspace's budget and drop it after, rather than opening it as a dataset.

### Fixed
- The rows screen could ask for a price after it was left (a debounced call); a dataset closed
  in between answered 404.
- A dataset closed before its own "open" job got its turn no longer fails that job.

### API
`POST /api/register`, `GET /api/registrations[?dataset=]`, `GET /api/registrations/link?a=&b=`,
`GET|DELETE /api/registrations/{id}`, `GET /api/registrations/{id}/itk`;
`GET /api/datasets/{id}/volume/resample?from=&axis=&index=&stride=&transform=`,
`GET /api/datasets/{id}/volume/lesions?scans=&ring_mm=&format=csv`, `transform=` on
`volume/overlay` and `study/changes` (with `grow_pct=`, `grow_mm3=`);
`GET /api/study/alignment?root=&subject=`, `POST /api/study/align`, `POST /api/study/lesions`,
`GET /api/study/lesions/{id}[/csv?table=lesions|tracks|load]`;
`GET /api/cohort?root=&table=&column=`, `POST /api/cohort/measure`, `GET /api/cohort/csv`.

### Checked
125 tests (124 run by default; the last runs when `GEMINGA_UI_ICBM` names the ICBM 2009a template):
registration recovering known moves of a synthetic head (within a millimetre at 2 mm voxels,
across sequences too, a 45° turn included), scans and masks drawn through a transform, lesion
measures against the planted ellipsoids and contrasts, the planted changes of a three-timepoint
subject found exactly once aligned (and not before), an aseg beside a lesion mask kept apart, the
cohort joined with participants.tsv and sessions.tsv and its CSV, and browser tests of the cohort,
the alignment, the flicker, the lesions panel and the volume screen's table and other-timepoint
mask. On a 1 mm pseudo-subject built on the ICBM 2009a template (examples/pseudo_subject.py), moved
7.9° and 9.9 mm between its two timepoints: aligned in 1.7 s to within 0.05 mm, both timepoints
measured and followed in 2.9 s with the planted changes found exactly (in the scanner's
millimetres, 10 "new" and 9 "gone" instead of 2 and 1), under a 512 MB ceiling, the server at
350 MB resident.

## 0.3.0 — 2026-10-24

Scans in scanner space, Visium slides as maps, tables made navigable, datasets by folder, and the
genes with a spatial pattern.

### Added — volumes and studies
- **Planes drawn the way scans are read**, whatever order the file was written in: axial with
  anterior up, coronal and sagittal with superior up, the patient's right on the left (radiological
  convention), and a letter on every edge. A volume with no known orientation is drawn as stored.
- **Millimetres for every voxel**: each volume's affine is given in array order
  (`index_to_world`, `world_to_index`), with the space its header names (scanner, aligned, MNI…,
  or "voxel grid" when it names none). The voxel line and the pointer show both; the palette goes
  to a voxel or to a point in mm.
- **A mask over its scan**: any open volume drawn over another, its edge strong and its inside
  washed so the anatomy still reads, label by label. On the same grid it is read straight across;
  on another grid it is sampled through both affines (nearest voxel), reading only the box it
  needs. "Show this scan's mask" opens the mask of the same subject and timepoint. M hides it.
- **Lesions**: the connected pieces of a mask (26-connectivity) largest first, with their size in
  voxels and mm³, a voxel inside each (the centroid of a ring is in its hole) and where it is in mm;
  N steps through them. Read through the dataset's own view and slice; a mask whose analysis would
  not fit is analysed at a coarser stride and the answer says so. scipy when it is installed, an
  exact numpy fallback when it is not (the neuro extra does not bring scipy).
- **Studies** (`#/study`): one subject's scans side by side — a row per timepoint, a column per
  sequence — at the same point in scanner space. Click any scan and every scan moves there; wheel
  or arrows step the slices of one and the others follow millimetre for millimetre; A, C and S
  change the plane; right-drag sets a scan's contrast. Each timepoint's mask is drawn over its
  scans. Studies are grouped by the core's `Cohort` (BIDS, MSLesSeg-like and directory-named
  layouts): from a folder, from one of its scans ("Open the study here" on a volume, "Its study" in
  Datasets, "As a study" on a folder), or from the scans open now. The studies under your folders
  are listed from the file index.
- **What changed between timepoints**: lesions matched by overlap on the voxel grid — new, gone,
  persisting, merged or split — with their size before and after, new ones first; N steps through
  them in the study. Masks on different grids are refused: nothing here registers images.
- A scan opens with a slice sized from its header (twice its decoded size, at least 64 MB) rather
  than half the workspace, so the eight to twelve scans of a study open side by side.

### Added — Visium as a map
- A Space Ranger directory opens as a map: every spot a round point at its own diameter where the
  tissue image puts it, coloured by its UMIs — every gene, or the genes chosen — over the H&E (the
  bundle's hires image, PNG or TIFF, registered by its scale factor and shown from the start).
  The map screen works as it does for a chip: the point cap and margins, the price of the next
  frame, the gene search ("seen in N spots"), top genes in view, hotspots, the scale bar in µm (55 µm
  spots). Visium HD bundles open at their coarsest bin, drawn as squares. A bundle is one entry in
  the index, not a folder of files.

### Added — getting around
- **Convert to Parquet**: a CSV, TSV (gzipped too) or Arrow IPC file is written once as Parquet
  beside it — streamed block by block inside a lease, under a temporary name moved into place at
  the end — and opened. Types come from the first block; a later block that disagrees (integers
  that turn out to hold `1.5`, an empty column that fills in) starts it again with that column
  widened, and the result says which. Offered in Datasets, Open and the palette.
- **Datasets by folder**: the same list in a section per folder, the folders looked at most
  recently first; a folder of scans offers itself as a study.
- **Beside it**: every dataset's header lists the other datasets in its folder — the next sample,
  the matching image, the mask — one click away, or converted when they are tables.
- **Where you have looked**, on a map's overview: the parts never read at the level on show (or
  finer) greyed out, from the journal ("Mark where you have looked" in the map's menu).
- **Genes with a spatial pattern** (maps): the 50 most widespread genes ranked by Moran's I of their
  share of the reads on a coarse raster of the tissue, with z, p and Benjamini–Hochberg q; choose
  one to map it, or N to step through them over the whole tissue. One pass over the matrix for all
  the genes of a Visium slide.
- **Faster walks of the folders**: a folder whose modification time has not changed is not listed
  again — its datasets and subfolders come from the last walk — so walking an unchanged tree costs
  one `stat` per folder. A file the interface writes (a conversion) is added without a walk.

### Added — API
- `GET /api/datasets/{id}/volume/components`, `GET /api/datasets/{id}/volume/overlay`,
  `GET /api/study`, `GET /api/study/candidates`, `POST /api/study/open`, `GET /api/study/changes`,
  `GET|POST /api/files/convert`, `GET /api/index/siblings`,
  `POST /api/datasets/{id}/map/patterns`; a volume's description carries `index_to_world`,
  `world_to_index`, `frame`, `world_bounds` and `mask`; a map frame says its `unit` and `value`.

### Fixed
- Compare could link a side from an earlier drawing of the screen when a dataset was opened or
  closed while its sides were loading: the other side then no longer followed. A later drawing now
  always wins, and the screen is drawn again only when one of its sides closes.
- A map or image whose pane had no size yet when it opened (a side of Compare not laid out) fitted
  its first view to nothing; it is fitted again, to what it was meant to show, once it has a size.
- The volume and study screens could still ask for a slice just after being left.
- A map's overview (minimap) of a GEM summarised the window last read rather than the whole map.
- A tooltip line with nothing to say printed "null".

## 0.2.0 — 2026-10-24

Getting around: between datasets, between kinds of dataset, and inside each kind.

### Added — across datasets
- **Find anything** (Ctrl K, ⌘K or /, and the box at the top of the rail and on Home): one ranked
  search over the open datasets, every dataset file under your folders, bookmarks, the library's
  regions and records, the datasets the journal has seen, the catalog, and the gene names of the
  open maps. Typed intents too: a path, an `https://` GEF or Parquet or a Hub id opens it; an
  accession (GSE…, SRR…, PRJNA…, E-MTAB-…) prices its routes in Fetch; on a map `x, y` or
  `x0, x1, y0, y1` goes there and `bin 50` holds that level; on a table `row 12000` or `5000–6000`;
  on a volume `i, j, k`; in reads `record 1000` or a DNA sequence to search for. The screen on show
  registers its own commands, which the palette lists first.
- **Datasets** screen (`#/datasets`): everything under the folder roots in one list, by type —
  maps, cells and tables, images, volumes, reads, other — with what is open, when each was last
  looked at, what the catalog says, and how many bookmarks and regions each has. Enter goes to a
  dataset where you left it, or reopens it there. The folders are walked once in the background
  (bounded in entries and time, hidden and package folders skipped) and the index is kept in
  `~/.geminga/ui/index.json`; `geminga-ui --no-index` skips the first-run walk.
- **The address bar is the place.** Every screen keeps its window (and level, gene filter,
  channel, voxel) in the link; jumps — a search result, a bookmark, a region, the next stop of a
  tour, a click on a minimap — add a history entry, small moves replace it. The browser's Back and
  Forward step through where you have been, across datasets too, and a reload lands where it was.
- **Each dataset remembers where you were** in this browser, by its journal key: going back to it
  from the rail, the switcher or the Datasets screen lands there. "Reopen where you were" on Home,
  in the Journal and in Datasets opens a closed dataset at the last place the journal saw it read.
- A **switcher** in every dataset's header: previous, next, and a menu of the open datasets;
  `,` and `.` step through them from anywhere.
- **Compare** (`#/compare`): two maps or images side by side, moved together — by the same relative
  place (serial sections, two chips of one tissue) or by the same coordinates (a chip and its
  registered image) — or not linked. Each side reads into its own slice.
- **The same place elsewhere**: from a map, the view carried to every other open dataset by fraction
  of its extent or by coordinates, with each map's price; they open there when you go to them.
- **Bookmarks** on every kind of dataset (B, then 1–9 to go back), kept in
  `~/.geminga/ui/bookmarks.json` by the dataset's journal key, so they are there next session.
- **Keys** (?): every key the screen on show answers to, and the ones that work everywhere.

### Added — inside a dataset, by type
- **Maps:** a go-to box; hold a level from the ladder (L, [ and ]) instead of the explorer's choice,
  still priced first; **step through** (N and Shift N) the regions pinned on the map in reading
  order, where the genes on show (or all genes) are densest — true local maxima of a coarse raster,
  apart from each other — every tile of the tissue at the current zoom, back and forth, tissue not
  yet seen at the current level of detail (from the journal, counting only reads at that level or
  finer), or the bookmarks; the stops are drawn on the minimap; G steps through the top genes in
  view, as the core explorer's G does; copy a link to the view.
- **Tables and cells:** previous and next window (Page Up, Page Down, Home, End), a click on the
  position bar or the overview goes there; **find rows** whose column holds some text or lies in a
  range — Parquet streams that one column through a reader of its own on the dataset's slice, h5ad
  searches its cell names or any obs column — and step through the matches; **where values lie**
  (Parquet): each row group's smallest and largest value from the footers alone, which groups can
  hold a range, click one to read it; every preview row shows its row number.
- **Images:** a thumbnail of the whole image in the corner (click to go there), a go-to box, fit
  (0) and one-to-one (A), the thumbnail under the tile while the next one loads, a tour of every tile
  and of the parts not yet seen at this detail.
- **Volumes:** three linked slices through one voxel with a crosshair — click in one to move the
  other two, wheel or arrow keys step through each; the projections are of the whole volume and a
  click on one goes there.
- **Reads:** previous and next records, a record number, a click on a hit or on the chart of where
  the hits are reads the records around it, N through the hits.

### Added — API
- `GET /api/find`, `GET /api/index`, `POST /api/index/scan`, `GET|POST /api/bookmarks`,
  `PATCH|DELETE /api/bookmarks/{id}`, `POST /api/workspace/align`,
  `GET /api/datasets/{id}/coverage?finer_than=`, `GET /api/datasets/{id}/map/hotspots`,
  `GET /api/datasets/{id}/rows/fields`, `POST /api/datasets/{id}/rows/find` (a job),
  `GET /api/datasets/{id}/rows/seek`; `rung=` on `/map/frame` and `/map/estimate`; `full=1` on
  `/overview`; `POST /api/journal/replay` takes `dataset` (back to its last window) as well as
  `line`, and answers with the `place` to go to.

### Fixed
- A volume's projections, and an image's thumbnail, summarised the window last read (often a single
  slice) rather than the whole dataset; `/overview?full=1` asks for the whole.
- Chart axes read "1k" for 100,000 and "12k" for 120,000 (trailing zeros were trimmed from whole
  numbers).
- The journal's trails were folded from the start of the journal on every request; they are now
  folded as the journal grows (a 200,000-line journal: once, about two seconds, in the background
  at start; then milliseconds), held equal to the core's fold by a test.
- Trails named the view class (`ImageView`, `RowView`) where the file kind (`image`, `h5ad`) was meant.

## 0.1.0 — 2026-10-21

First release, as a separate package (`geminga-ui`, import `geminga_ui`) beside GEMINGA 0.18.

### Added
- Local web server on the standard library: token sign-in (HttpOnly SameSite=Strict cookie or Bearer),
  Host check, custom-header CSRF guard, CSP, folder roots with symlink resolution, Server-Sent Events.
- Session over a `geminga.Workspace`: one cell (budget slice) per dataset; open as a job; park, resume,
  resize all-or-nothing; change the ceiling with datasets parked and resumed under it.
- Binary GMF1 frames, raw or bit-packed with the core codec; `decode_frame` for Python clients.
- Map screen for GEF, GEM and remote GEF: the core explorer's navigation rules (headless subclass),
  WebGPU rendering with the core `POINTS_WGSL` and `WGSL_BITPACK_DECODE`, WebGL2 fallback, budget ghost,
  minimap, scale bar in µm, gene filter and top genes, morphology image under/over the bins, rectangle
  and freehand regions, describe and more-like-this.
- Screens for rows (Parquet, h5ad, 10x, Hub), images, volumes, reads; journal (search, grep, coverage,
  replay, Parquet export); library (review workflow, flags, leads, GeoJSON/BED/dispatch export);
  catalog (facets); inventory (sheets, resolution, gene coverage); fetch (priced routes, peek, fetch);
  GPU (adapters, kernel self-check in the browser and on the server, VRAM reservation); jobs; settings.
- Tests: API end to end, security, frames, the explorer pin, JS import/export names, CSP, and the page's
  WGSL compiled and run with wgpu-py against the CPU result.

### Fixed in GEMINGA core along the way (ship with the core as 0.18.1)
- h5ad files written by anndata ≥ 0.11 store the obs/var index as a nullable-string-array group;
  `formats.read_index` and `prep._h5ad_obs_names` now read it (names were missing, and `prep()` failed).

### Fixed before release (found by the benchmarks written for the paper)
- The budget ghost could promise a frame the slice then refused: the estimate now prices the rows kept,
  the planned read block and the per-location sum's scratch, exactly what a frame leases.
- Small responses were held back ~40 ms on loopback (Nagle's algorithm against a delayed ACK); the server
  now sets TCP_NODELAY.
- Screens other than the map failed on bit-packed arrays (the default off loopback); every frame array
  now unpacks on first use.

### Known limits
- One user per server; no multi-user accounts.
- Arrow IPC files are listed and profiled but not opened (the core has a streaming reader for them, not a
  navigable view); Visium and Xenium bundles likewise.
- WebGPU availability varies by browser and platform; WebGL2 draws the same map with CPU decoding.
