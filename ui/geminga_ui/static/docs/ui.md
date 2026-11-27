# The interface

`geminga-ui` is a local web interface over the library. It changes nothing about how GEMINGA reads:
every screen goes through the same budget, views, explorer, journal and books as a notebook does,
so a frame on screen costs what `cost()` said it would and appears in the same journal.

## Start it

```bash
pip install geminga-ui
geminga-ui --ram 8GB --root ~/data
```

It prints a link with a one-time token. Opening it signs the browser in (an HttpOnly cookie) and
removes the token from the address bar. Settings live in `~/.geminga/ui/settings.json`
(`GEMINGA_UI_HOME` moves them); the command line overrides them for a run.

## Finding your way: Home, Docs, Help, the tour

![Home: what do you want to do](_static/guide-home.png)

The interface is built so that you never need to remember where something is.

- **What do you want to do?** *Home* opens with seven things people come to do, each one click
  away: open a dataset, see what you have, go back to where you were, work on many at once,
  catalog your folders, ask a model, learn the interface.
- **Find anything** (`Ctrl K`, or `/`): type a dataset's name, a gene, a region, a path or web
  address to open, or the name of any command or screen. If you remember one thing, remember
  this.
- **Where is your data?** Until a folder is named, *Home* and *Open* ask for one in place: a
  field and a button, no trip to Settings. A path that is not a folder on the server is
  answered in words, with the reminder that the path is on the machine GEMINGA runs on.
- **Help** (`F1`, or the button at the bottom of the rail): the part of the
  guide about the screen you are on opens beside it, so you can read and do at once. *Open in
  Docs* takes you to the same place in the full guide.
- **Docs** (beside Help, at the bottom of the rail, always in view): every guide, inside the interface, for the version you are running,
  with no network needed. Search looks through all of them by section. Links between guides
  work; pictures open at full size; every code block has a *Copy* button.
- **The tour**: six stops pointing at the real controls (find, the ceiling, the project, open
  datasets, Docs, Help). *Home* offers it once; `Ctrl K` → "Take the tour" runs it again.
- **`?`** lists the keys that work on the screen you are on.

![Help for the screen on show, beside it](_static/guide-help.png)

The rail is in four groups: where you work (Home to Console), your open datasets, your
**records** (Journal, Library, Catalog, Inventory, Fetch), **this machine** (GPU, Jobs,
Settings) and **help** (Docs). Its top (find, project) and bottom (Help, connection) stay put;
the list between them scrolls.

### The guides in Docs

| guide | for |
|---|---|
| **Start here** | the interface in ten minutes, in eight steps |
| The interface, screen by screen | this page |
| Managing datasets | the catalog, what a file says, projects, trails |
| Working with language models | tools a model can call, MCP, the cheat sheet |
| Datasets from a conversation | picking up accessions from a chat and checking them |
| The journal; Workspaces and budgets | reference |
| The maintainer's map | how GEMINGA is built |
| **DIY: change it yourself** | fourteen exercises, from a facet spelling to a Rust function. Tick each as you do it; the page keeps count in your browser |

![The DIY guide, with two exercises ticked](_static/guide-docs-diy.png)

## Your datasets as a sky

Home opens on every dataset under your folders drawn as a star chart. Each kind of data is a
constellation — maps, cells and tables, images, volumes, reads, genomic files — and inside it each
folder is a cluster whose stars are joined by lines (a kind's folders are joined by dotted ones).
A star's **size** is the file's size on disk, its **brightness** how recently you looked at it
(today, this month, earlier; a hollow ring has never been looked at), and a **red ring** marks
what is open now. Positions come from the paths, so the sky does not move between visits.

Point at a star to name it; click it, or move to it with the arrow keys and press Enter, to pick
it: a card shows its picture, when you last looked, and Look inside, Open (or Reopen where you
were) and its row in Datasets. Escape lets go. The chart is one stop for the Tab key, and the
star under the keyboard is announced. It draws itself in once per visit — the brightest stars
first, then the lines, then the names — unless your system asks for reduced motion. Beyond 600
datasets it shows the 600 most recently looked at and largest, and says so.

## Pictures of datasets

Every dataset is shown by what it looks like, drawn from its own data: a map's tissue (counts per
bin at a coarse level), an h5ad's embedding (or, without one, a corner of its counts), an image's
smallest level, a scan's middle slice (a mask: every lesion at once, projected through the volume),
the first reads base by base — A green, C blue, G yellow, T red — a table's first rows with each
value a cell, darker where it is larger within its column, and, for an indexed VCF, BED or GFF, a
karyogram of where its records lie, read from the index alone. They appear on Home ("Where you
were"), in the sky's card, and in the **gallery** on Datasets (Table | Gallery, kept in the address
as `view=gallery`).

`GET /api/thumb?path=&theme=light|dark` gives the PNG. A picture is drawn once per version of the
file (path, size, modification time) and kept under the interface's home (`thumbs/`, the 4,000
most recent); the dark theme has its own ink. Drawing happens in the background and yields to what
you are doing: it leases room from the ceiling only while 40 % of it stays free (opening a dataset
never waits, so a picture must not be holding the room it needs), and otherwise answers a blank
pixel (`X-Geminga-Thumb: busy`, not cached). The page shows the kind's icon meanwhile, says why
when you point at it, and asks again as the budget frees up. `strict=1` answers 404 (nothing to
draw) and 409 (no room now) instead.

## The ceiling and the slices

The workspace has a RAM ceiling. Opening a dataset reserves a **slice** of it — a real reservation,
taken without waiting, all or nothing. Everything that dataset reads afterwards (a frame, a window of
rows, a gene ranking, a describe job) must fit its slice; a read that would not is refused with the
library's advice (zoom out, narrow the window, raise the slice). Datasets can be **parked** (reader
closed, slice given back, place kept) and **resumed**, and a slice can be resized all or nothing.

The **budget strip** at the top of every screen draws the ceiling, each slice, what each is using,
the process's resident size as the operating system sees it, and — while you move — a hatched
**ghost** of what the next read would take, inside the slice it would be read into, red where it
would not fit.

## Open datasets: twenty, fifty, a hundred

![Open datasets, grouped by project: 28 open, 23 holding memory, 5 parked](_static/many-workspace-parked.png)

**Open datasets** (the head of the dataset list in the rail, or `Ctrl K` → "Open datasets") is
one table for everything open. It is built for long lists.

Three words carry it:

- **open** — in the list, with its place kept;
- **resident** — holding its slice of the ceiling now (a filled dot);
- **parked** — its reader closed and its slice given back, its window, zoom and gene selection
  kept (a hollow dot, a dashed meter). A parked dataset costs no memory.

You can have far more open than fit, because they take turns:

1. **Slices shrink as the list grows.** The first dataset gets half the ceiling, the tenth a
   twelfth. Opening many in one step gives each an even share.
2. **Idle slices are trimmed first.** When a dataset needs room, ones that hold far more than
   they have ever used give the surplus back. They stay resident. If a trimmed dataset later
   needs more for a table read, its slice grows back by itself.
3. **Then the one used longest ago is parked.** A toast names it. Looking at a parked dataset
   (clicking it anywhere) brings it back where it was, which takes about a hundredth of a second
   for a local file, and may park another.

**Pin** a dataset (the pin on its row) and it is never parked or trimmed to make room. A dataset
in the middle of a read is never chosen either.

What the screen gives you:

- **Filter** by name, path, kind, project or state ("parked", "pinned").
- **Group** by project, type, state or folder; each group shows how many are resident and what
  they hold. **Sort** by order opened, last used, name, slice, or memory in use.
- **Select many**: tick rows, Shift-click for a range, or "Select" on a group. Then **Park**,
  **Resume**, **Slice** (one size for all), **Project**, **Pin**, **Close** in one step. Each
  dataset is tried on its own; the ones that could not be done are named with the reason.
- **Rebalance → Equal slices** shares 90 % of the ceiling evenly. **Fit slices to use** gives
  each one and a half times the most it has ever held: usually far less than it was given.
- **Park idle** parks everything not used in the last ten minutes.
- The **memory meter** per row: the bar is what is in use, the tick is the peak, the number is
  the slice.
- The **side panel** for the chosen row: its trail, its notes, and a box to write one.

**Open many at once.** On *Datasets*, filter the list (a folder, a kind, a word) and press
**Open the N shown**. Those there is room for open; the rest are listed parked and take their
slice when you look at them.

**After a restart** the screen offers the last session back: every dataset returns parked, at
its place, holding nothing until you look at it. A hundred come back in a third of a second.

**The rail** shows a plain list up to eight datasets. Past that it gets a filter (type, Enter
goes to the first match), its own scroll, and groups by project. `,` and `.` still step through
the open datasets.

Measured on a two-core machine with a 2 GB ceiling: 100 datasets opened in 0.45 s, 31 resident
and 69 parked, every one readable in turn, the reserved total never over the ceiling. How many
can be *open* is not bounded by RAM; RAM bounds how many are resident at once.

To switch all of this off (a shared machine where nothing should close behind your back):
*Settings → `auto_park` off*. A full workspace then refuses a new dataset and says what to close,
as before 0.8. `auto_trim`, `slice_policy` (`adaptive` or `half`), `min_slice` and
`restore_session` are the other switches.

![The same screen on a phone](_static/many-workspace-phone.png)

## Projects

![Choosing the project](_static/many-projects.png)

The button under the search box in the rail names the **project in use**. Every read, every
note and every dataset you open is filed under it, which is how the journal can later say
*which project a dataset was used for, and where in it*.

- Choose one, make one (a name and a line about what it is for), or choose **No project**.
- A project needs no setup: it is a name on records. Nothing is moved or copied.
- On *Open datasets*, group by project; select rows and use **Project** to file datasets under
  another one.
- The catalog lists each dataset's projects and can add or remove one.
- From a script, the same thing is `g.use_project("glioma-atlas")` or the environment variable
  `GEMINGA_PROJECT`.

## The trail: where you were, with notes

![A dataset's trail: visits, places and notes](_static/many-trail.png)

A dataset's **Trail** tab (and the side panel on *Open datasets*, and each catalog entry)
shows what the journal knows about it:

- **Visits** — each sitting: when, for which project, how many reads and distinct places, how
  much was read, and where it ended. **Go there** returns to that place.
- **Places read** — every distinct window (or volume plane, or other coordinates) with the
  resolution it was read at, how often, when last, and for which projects. Click one to go back
  to it. The **+** writes a note at that place.
- **Notes** — on the dataset as a whole at the top, and beside the place or the access each is
  about. Write one in the box; with **at the place on show now** ticked it is attached to the
  window the dataset is showing.
- **Back to the last place** — one click, for the dataset you have not opened in a month.
- **As a page** — the trail as Markdown, for a lab notebook.
- The project filter narrows all of it to one project.

- **File under a project** — on a visit made with no project set: file that visit, or every
  earlier read of the dataset that has none, under a project. Nothing is rewritten; a line is
  added to the journal.

Writing a note about a parked dataset does not wake it.

## The catalog, and setting one up

![A catalog entry: what the file says, your reading, its projects, where it was used](_static/many-catalog.png)

*Catalog* has one entry per dataset. Opening a dataset adds it, with what its **headers** say:
cells and genes, every column with its categories, voxel size, reference genome, instrument, and
any accession its path names. Headers only; nothing of the data is read, so it is instant on a
file of any size.

- **Scan a folder** catalogs everything under it in the background. Run it again any time: only
  files that changed are read again. Optionally put everything found into a project, and guess
  each assay (slower).
- **Set up → Fill a sheet in**: download the catalog as a CSV, type organism, tissue, donor and
  condition in a spreadsheet, and read it back. Rows are matched by their path; an empty cell
  changes nothing. A sample sheet with a path column works as it is.
- In an entry, a facet marked **from the file** was stated by the file itself. Type over it and
  it is yours; no later scan changes a value you set.
- **Refresh** reads the headers again. **Forget** drops the entry (the file is not touched).
- **Set up → Compact the catalog** rewrites the catalog's log as its current state after many
  rescans. It reads the same afterwards; the old log is kept beside it.

Entries are named after the file, not after the session's `d1`, `d2`. (Before 0.8 the interface
filed them under those ids, which meant something else after every restart. Entries named `d1`…
in an older catalog can be forgotten from their side panel.)

## The map

For GEF (local or over HTTP/FTP) and GEM. The page asks two questions of the server:

* `GET /api/datasets/{id}/map/estimate?vis=x0,x1,y0,y1` — the explorer's plan for the view (window
  with panning margin, bin level) and its price. Metadata only.
* `GET /api/datasets/{id}/map/frame?vis=…` — the frame, unless the last one still covers the view.

The bin is chosen by the core `Explorer`'s rules (`point_cap` observations at most, a panning
margin by policy, hysteresis between levels). Bins are summed per location (one value per spot,
total MID) and drawn as their square footprint.

Frames are binary (GMF1). On another machine the integer columns are bit-packed with
`geminga.codec.BitpackCodec`; the browser unpacks them on its GPU with `WGSL_BITPACK_DECODE` and
draws them with the Stage's `POINTS_WGSL`. The **GPU** screen checks, on your browser's GPU and on
the server's, that the kernel gives back every value exactly.

## Visium slides

A Space Ranger directory (`filtered_feature_bc_matrix.h5`, `spatial/tissue_positions*.csv`,
`spatial/scalefactors_json.json`, the tissue images) opens as a map. Each spot is a point at its
full-resolution pixel position, drawn round at its own diameter (`spot_diameter_fullres`), its
value the UMIs of the spot — every gene, or the genes chosen, summed in one pass over the matrix
and kept for the last few selections. The hires image registers by `tissue_hires_scalef` and is
shown under the spots from the start. Everything else is the map as it is for a chip, because the
view (`geminga_ui.spots.SpotView`) is navigated by the same explorer rules. Visium HD opens at its
coarsest bin. Xenium bundles are listed; their `transcripts.parquet` opens as a table.

## Volumes in scanner space

A volume's description carries its affine in array order — `index_to_world` takes
`(axis 0, axis 1, axis 2, 1)` to RAS+ millimetres, `world_to_index` back — and the space the header
names (`frame`: scanner, aligned, Talairach, MNI, template; "voxel grid" when a NIfTI names none
and the affine is only nibabel's guess from the voxel size). Planes are drawn as scans are read
(anterior or superior up, the patient's right on the left) with a letter on every edge.

* `GET /api/datasets/{id}/volume/components?above=0&label=&min_voxels=` — the 26-connected pieces
  of a mask, largest first: voxels, mm³, centroid, a voxel inside, box, place in mm.
* `GET /api/datasets/{id}/volume/overlay?from={mask}&axis=&index=&stride=` — the mask on one slice
  of the scan, at the scan slice's own stride: straight across on the same grid, through both
  affines (nearest voxel) on another.

**Studies** (`#/study?root=&subject=`, or `?ids=` for scans already open) show one subject's scans
side by side at the same point. `GET /api/study?path=` groups a folder (or the folder around a scan,
up to four levels up) with the core's `Cohort`; `POST /api/study/open` opens a subject's scans,
each with a slice sized from its header (twice its decoded size and 16 MB, in 32 MB steps).
Until the timepoints are aligned, scans are linked by their affines alone: right for scans of one
session or co-registered ones, wrong when the head moved between sessions — the study's header says
so, and offers to align them.

## Timepoints aligned

`POST /api/register {fixed, moving, kind, metric}` (a job) finds the transform taking one open
scan's millimetres to another's, `x_moving = T · x_fixed` in RAS+:

* **rigid** (default; three rotations, three shifts) for one person at two timepoints, **affine**
  (scales and shears too) for two people or a template;
* by **normalised mutual information** (default; any two sequences, robust to lesions that appear)
  or **correlation** (`ncc`, the same sequence);
* coarse to fine on block-mean copies at 8, 4 and 2 mm, each read once through the scan's own view
  inside its slice; from the affines as they are or the heads' centres, whichever agrees better,
  and at the coarsest level from starts turned ±30° and ±60° about each axis; a pattern search on a
  seeded sample, so the same two scans give the same transform.

The record says how well the scans agreed before and after (correlation, NMI, the share of the
fixed head inside the moving scan), how far they had been apart (rotation in degrees, mean and
largest displacement in mm) and warns when the result looks wrong. It is kept with the pair
(`registrations.json` under the interface's home, by both files' journal keys);
`GET /api/registrations/link?a=&b=` finds a transform either way round or through a scan both were
registered to; `GET /api/registrations/{id}/itk` gives an ITK transform file (LPS, fixed to
moving) for ANTs, ITK-SNAP or Slicer.

In a study, `POST /api/study/align {root, subject}` registers each later timepoint to the first —
its FLAIR to the first FLAIR, else another sequence both have, else across sequences — and
`GET /api/study/alignment` gives, per timepoint, the matrix from the first timepoint's millimetres
to its own. The page keeps its point in the first timepoint's millimetres and shows every scan at
the same place in the head; "Aligned / Scanner mm" switches (`aligned=0` in the address).

* `GET /api/datasets/{id}/volume/resample?from=&axis=&index=&stride=&transform=` — another scan
  on this one's slice, trilinear, through both affines and `transform` (this scan's mm to the
  other's): the **flicker** (F) shows each scan's sequence at the timepoint before this way.
* `transform=` on `volume/overlay` draws a mask of another timepoint over a scan.

## Lesions measured and followed

`GET /api/datasets/{mask}/volume/lesions?scans=&ring_mm=2` measures every lesion of a mask, largest
first (`format=csv` for the table):

| | |
|---|---|
| size | voxels, mm³ |
| place | centroid in mm, a voxel inside (`at`, `at_world`), its box |
| shape | the three principal axes in mm (the solid ellipsoid with the same second moments, voxel extent included), long ÷ short, the direction of the longest, surface (voxel faces × 2/3), sphericity; `small` under 27 voxels, where the shape is the grid's |
| neighbourhood | centroid distance to the nearest other lesion |
| intensity | for each scan named: the lesion's median, mean, 10th and 90th percentiles; the same of the tissue in a ring `ring_mm` thick around it (other lesions and the air left out); their ratio, and the lesion's mean in the ring's standard deviations |

The ring is a local reference and has the local reference's faults: next to a ventricle it holds
fluid, next to the cortex grey matter.

`POST /api/study/lesions {root, subject}` (a job; or `masks`, `scans` and `transforms` of open
volumes) measures every timepoint with its own scans and follows the lesions across timepoints:
`GET /api/study/changes?a=&b=&transform=&grow_pct=50&grow_mm3=10` matches two masks by overlap —
on one grid voxel by voxel, otherwise both ways (b's labels on a's grid and a's on b's) — into new,
gone, lasting, merged and split, a lasting one enlarging or shrinking when it changed by both
thresholds. Tracks chain the matches: a track starts at the first timepoint or a new lesion, goes on
through the largest lesion it touches next, and ends when its lesion is gone or merges into a
larger track's. The result carries the lesion load per timepoint; its `id` gives three CSV tables
(`GET /api/study/lesions/{id}/csv?table=lesions|tracks|load`).

## A cohort

`#/study?root=` lists a study's subjects: timepoints and sequences, lesions and mm³ at the first and
last timepoints, new and enlarging lesions in all, the columns of a table about the subjects, and
the files elsewhere under your folders whose path carries the subject's id.

* `GET /api/cohort?root=&table=&column=` — BIDS `participants.tsv` when there is one, or `table`
  (CSV, TSV, Parquet, Excel) joined on `column` (default: the column that names most subjects;
  `sub-` prefixes and zero padding forgiven, a bare number only when unambiguous); BIDS
  `sessions.tsv` per timepoint.
* `POST /api/cohort/measure {root}` — a job counting every timepoint's lesions and what changed
  since the one before (through the alignment kept), each mask read once on the workspace's own
  budget; kept in `lesion-cache.json` by path, size and time.
* `GET /api/cohort/csv` — one row per subject and timepoint, with the joined columns.

## Getting around

**Find anything** (Ctrl K, ⌘K or /) searches, in one ranked list, the open datasets, the files under
the folder roots, bookmarks, the library's regions and records, the datasets in the journal, the
catalog, and the gene names of the open maps (`GET /api/find?q=`). It also reads what you type: a
path, an `https://` GEF or Parquet or a Hub id opens it; an accession prices it in Fetch; the screen
on show adds its own — coordinates on a map, a row number on a table, a voxel on a volume, a DNA
sequence on reads.

**Datasets** lists every dataset under the roots by type, or by folder. The roots are walked in
the background (`POST /api/index/scan`; bounded in entries and time; hidden and package folders
skipped) and the result kept in `~/.geminga/ui/index.json`, with each folder's modification time:
the next walk does not list a folder whose time has not changed, so walking an unchanged tree
costs one `stat` per folder (a file rewritten in place keeps its old size in the index until its
folder changes). `geminga-ui --no-index` skips the walk on the first run.
`GET /api/index/siblings?dataset=` lists the other datasets in a dataset's folder.

**Tables made navigable.** A CSV, TSV or Arrow IPC file converts to Parquet beside it
(`POST /api/files/convert {path, open}`, a job; `GET` the same path for the plan): streamed in
blocks inside a lease of the workspace's free memory, types from the first block, a column widened
and the conversion started again when a later block disagrees, written under a temporary name and
moved into place at the end.

**Places.** Every screen writes its place into the link: `#/d/d1/map?window=1200,1800,900,1400&rung=50`,
`#/d/d2/rows?window=5000,6000`, `#/d/d3/volume?axis=0&index=24,34,33`. A jump adds a history entry and
a small move replaces it, so Back and Forward retrace the session. The last place of each dataset
is also remembered in the browser, by the dataset's journal key, and the journal itself can take
you back: `POST /api/journal/replay {"dataset": key}` opens the dataset at its last window read and
answers with the place to go to.

**Bookmarks** (`/api/bookmarks`) are named places, kept in `~/.geminga/ui/bookmarks.json` by
journal key. **Tours** step through a list of places with N: on a map, the pinned regions, the
hotspots of the genes on show (`/map/hotspots`: local maxima of a coarse raster, a few bins apart),
every tile of the tissue at the current zoom, or the tissue not yet read at the current level of
detail (`/coverage?finer_than=`: only reads at that level or finer count, so a whole-chip
overview does not mark everything as seen); on a table, the rows a search found and the row groups
that can hold a value; in reads, the hits of a search.

**Spatial patterns.** `POST /api/datasets/{id}/map/patterns {top, shape}` (a job) ranks a map's
most widespread genes by Moran's I of their share of the reads (log1p counts per ten thousand of a
pixel's reads) on a coarse square raster of the tissue, eight neighbours, pixels with reads only;
z and p from the normal approximation, q by Benjamini–Hochberg. Pixels of a raster are not
independent samples: read the ranking, and the q-values as a guide. On a map's overview, the parts
never read at the level on show or finer can be greyed out (`/coverage`).

**Holding a level.** The explorer chooses a map's bin; `rung=` on `/map/frame` and `/map/estimate`
holds one instead (the ladder in the side panel, or L, [ and ]). It is still priced first, and a
read that would not fit the slice still steps to a coarser bin and says so.

**Finding rows.** `POST /api/datasets/{id}/rows/find` (a job) streams one Parquet column through a
reader of its own on the dataset's slice, or searches an h5ad's cell names or an obs column, for
some text or a range of values. `GET /api/datasets/{id}/rows/seek?column=` reads only the Parquet
footers: each row group's minimum and maximum, and with `lo`/`hi`, which groups can hold a value.

**Compare and align.** `#/compare?a=&b=` shows two maps or images side by side, moved together by
the same fraction of each extent or by the same coordinates. `POST /api/workspace/align` carries
a window from one dataset to every other open one, the same two ways, with each map's price.

## Look inside

`#/peek?path=&end=&n=&part=` shows the first (`end=head`) or last (`end=tail`) `n` records of a
dataset — 5 to 200 — the way `head` and `tail` show a text file, but shaped to what the dataset
is. `GET /api/peek` gives the same as JSON: a title, a sentence on what the data is, facts, and
blocks — tables, matrix corners, lines of text, reads, trees, keys and small pictures — with how
many bytes were read and how long it took. A local look answers at once; a look at a URL or an
accession runs as a job.

What each kind shows:

| Kind | Head and tail |
|---|---|
| AnnData (.h5ad, .zarr) | the cells (obs) and genes (var); a corner of X: the cells shown against the 12 genes with most counts in them, each cell's total and genes detected, zeros as dots; layers as parts; a picture of `obsm['spatial']` and `X_umap`; a Visium image in `uns['spatial']` with its spots |
| 10x HDF5 | a matrix per feature type (genes, CITE-seq antibodies, CRISPR guides, peaks), the feature lists with their reference (pattern, read, sequence), each cell's total |
| CITE-seq elsewhere | `var['feature_types']` in an h5ad (a matrix per type); `obsm['protein_expression']` (scvi-tools); MuData's `mod/prot` |
| MuData, Loom, h5Seurat | every modality's corner (MuData), the col and row attributes (Loom), meta.data and each assay's counts (h5Seurat) |
| Stereo-seq GEF | its levels; a level's records with their genes; the genes in the most bins; the tissue from a coarse level (`part=bin50` picks the level); cell-bin GEFs: the cells, their counts, where they are |
| GEM | the header; the records; the tissue once GEMINGA has indexed it |
| Visium, Visium HD | the spots; the tissue image with the spots under it; the counts; HD by bin size (`part=8 µm`) |
| Xenium, CosMx, MERFISH | the run; transcripts and cells (Parquet row groups, or the flat CSVs) |
| Tables | CSV, TSV (typed), Parquet (first and last row groups), Arrow, Excel (`part=` a sheet), JSON lines |
| Genomics | VCF (samples, meta lines, records per contig), BAM (header, references, mapped reads per reference, first or last alignments), SAM, BED, GTF/GFF, fragments, FASTQ/FASTA with each read's quality; block-gzipped and indexed files **by region** (`part=chr7:55,019,017-55,211,628` or a contig) |
| Images, volumes | TIFF/OME-TIFF and OME-Zarr (`part=` a channel; pixel values in a corner); NIfTI/DICOM: three planes through the middle and the first or last slices |
| Anything else | text lines, or bytes in hex; NumPy arrays without unpickling |

**What it reads.** A slice of rows (`indptr[a:b+1]` and the entries between for a matrix stored
by cell), a level's first or last records, the first 1 MB of text and, for a tail, the last
0.5 MB; the smallest level of an image pyramid that still fills the picture. A matrix stored by
gene (CSC) has no run of cells: it is scanned gene by gene up to 64 MB and the page says how many
genes that covered. A look leases 192 MB of the workspace ceiling while it runs. The end of a
gzipped text file is the one thing a tail cannot reach cheaply: a block-gzipped file (VCF.gz,
fragments.tsv.gz) is read from its last blocks; an ordinary gzip stream is read through up to
512 MB, and refused beyond (on a server, beyond its first megabyte), with the reason.

**Genomic files by region.** A block-gzipped VCF, BED, GFF or fragments file with its tabix index,
and a BAM with its BAI or CSI, are read through GEMINGA's own genomic readers (no samtools or
htslib). The page offers a region box — a region as samtools prints one, or one of the contigs —
and shows what the index already knows before a record is read: records per contig, or mapped and
unmapped reads per reference, as bars that pick their contig. A BAM's last alignments are found from
its last blocks with or without an index. Bases are drawn in colour (reads, BAM sequences, a VCF's
REF and ALT). Over a URL the index is read whole and then only the blocks a region needs.

Under a table's column names, a small histogram (numbers) or the count of distinct values (words)
says what the rows shown hold.

**In a terminal.** `geminga-peek PATH|URL|ACCESSION [-t] [-n N] [--part P] [--json]` prints the
same look as text, columns sized to the terminal (a matrix keeps its totals when genes have to
be dropped), pictures named but not drawn.

**Where it sits.** A URL (HTTPS, FTP) is read with Range requests (FTP's REST): HDF5 files by
their metadata and the slices shown, Parquet by its footer and one row group, text by its first
and last bytes, BAM, VCF, BED and GFF through their indexes. An accession (SRR…, GSE…, PRJNA…, E-MTAB-…) is resolved
through ENA, SRA and GEO to its files; the first is looked at, the others are parts.

## An inventory from a sheet

The Inventory screen reads a sheet of datasets — from a folder of yours (`POST
/api/inventory/describe`), or **sent from the browser** (`POST /api/inventory/upload?name=` with
the file as the body; kept in `sheets/` under the interface's home, at most 32 MB). Column names
are matched to title, assay, organism, accession, genes and the rest by a synonym table; an
accession is found in any cell. Every cell that names a file or folder existing under your folders
— an absolute path, one relative to the sheet, a bare file name beside it — attaches it to its row
(`attach_paths`, on by default); this does not write to the catalog.

**Look through** steps through the datasets (J, K; `GET /api/inventory/piece?id=` gives one in
full, with the ones before and after): what the row says, how it was resolved, its accessions with
their routes, and a look inside — its head and tail when it is here, its first file where it sits
otherwise.

## Fetching, and IBM Aspera

`POST /api/acquire/transfer` with an accession and a route `kind` builds the transfer: every file
of that route (one representation per run), its size, the MD5 the archive gives (for Aspera
routes, ENA's MD5 of the same file over HTTPS), the command for each, and what stands in the way.
With `confirm: true` it runs, as a job on a pool of its own: progress by the bytes landed, the
rate, `DELETE /api/jobs/{id}` to stop (what landed is kept; the same command resumes), and each
file's MD5 checked when it lands. Files go into `<folder>/<accession>/`.

| Route | Tool |
|---|---|
| `ena-http` | aria2c (several connections), else curl, else wget |
| `ena-ftp` | wget |
| `ena-aspera` | `ascp -QT -l 300m -P 33001 -k 1 -i <key>` — IBM Aspera's client |
| `aws-odp` | `s5cmd --no-sign-request` when installed, else `aws s3 cp --no-sign-request` |
| `sra-prefetch` | NCBI `prefetch` |

**IBM Aspera.** FASP is proprietary; GEMINGA does not implement it and never will pretend to. It
runs `ascp` from PATH or from where IBM Aspera Connect and the IBM Aspera CLI install it, with the
public key `asperaweb_id_dsa.openssh` named by `ASPERA_KEY` or found in the usual places
(`~/.aspera/cli/etc/`, `~/.aspera/connect/etc/`, the Connect application folder on macOS, `/opt/aspera/etc/`).
When either is missing the transfer is refused with the reason, before anything starts. The open
routes to the same files: HTTPS and FTP from ENA (aria2c narrows much of Aspera's lead on a long
link), the AWS Open Data bucket (s5cmd), NCBI's prefetch; and, outside GEMINGA, UDT/UDR and FDT
(open source) or Globus (a hosted service).

## The Console

![The Console: an answer whose accessions are chips, and the basket checked against the archives](_static/console.png)

Ask a model of your choice for datasets — or paste what Claude, Gemini or ChatGPT already told
you — and every dataset the conversation names lands in the **basket**, with what was said about
it and who named it. Nothing needs a model: **Read a chat in** reads a pasted chat, or a dropped
export (Claude or ChatGPT `conversations.json` or its zip, Gemini Takeout, a saved chat page),
here. An export of many conversations lists them first, the ones that name datasets ticked.
Exports over 32 MB stay where they are: give their path.

**The model.** *Connect a model* (top right) takes a provider — Anthropic, OpenAI, Google Gemini,
OpenRouter, Ollama or LM Studio on this machine — or any OpenAI-compatible address (vLLM,
llama.cpp, an app hosting an agent), the model's name (*List models* asks the endpoint; `geminga-ui --check-model` goes further and
has one real exchange — a streamed answer, a tool call, its result going back), and a
key. The key is read from an environment variable when you name one (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, `GEMINI_API_KEY` …), or kept in `~/.geminga/ui/console/keys.json`, readable by
you alone; it goes to the model's address and nowhere else, never to the page. What the model
sees is the conversation and what its tools return — file names under your folders, the first
rows of what it looks inside — so choose a provider you would show those to, or one on this
machine.

**Its tools.** The model can find what is already here, look inside a file or URL, pick up
datasets from a text, price a fetch, **check accessions against the archives**, keep what it
recommends in the basket, and group the basket into topics. Each call shows under the answer it
belongs to; open it for the arguments and the result. A model that does not take tools is
answered without them.

**The basket.** Each dataset is a card: its accession and archive, the title it was given, the
facets (organism, tissue, assay, disease, platform), counts, and who named it — you, the model,
a pasted chat, a file or an agent. Accessions in the answer are chips: point at one and its card
lights up; click and the basket scrolls to it. **Check against the archives** asks GEO, ENA,
BioStudies, DataCite, CELLxGENE and the Human Cell Atlas whether each exists and what it is, and
stamps the card: *Found*, *Differs* (another organism, or a title with nothing in common),
*Missing* (the model may have made it up), *Private*, or *Unchecked*. **Topics** groups the
basket by LDA over what was said about each dataset, with each topic's words and features.
**To the Inventory** reads the basket into the Inventory; **CSV** downloads it with topics and
what the archives said.

**Agents from outside.** The same tools are open to agent apps and programs, with the token from
the link the server printed (*Agents*, top right, shows how). What they keep lands in the
conversation **From agents**.

Since 0.9 two more come straight from the library (`geminga.llm`, which works without the
interface too): `describe_file` (everything a file's headers say) and `list_datasets` (what is
in a folder, with what each holds). They read only under your folders.

Since 0.8 three of the tools are about your own datasets: `catalog` (what each file holds, its
facets and projects), `dataset_trail` (where and when a dataset was read, for which project,
with the notes) and `write_note` (a note against a dataset, at a window or other coordinates).
An agent in a pipeline can so ask "where did we look in this chip?" and leave a note where it
found something.

| door | for | how |
|---|---|---|
| MCP | Claude Desktop, Claude Code, Cursor, VS Code | `geminga-ui --mcp --connect http://127.0.0.1:8765`, with `GEMINGA_UI_TOKEN` set; or `geminga-ui --mcp` alone, with a workspace of its own |
| HTTP + OpenAPI | any program; GPT actions, LangChain, LlamaIndex, Dify, n8n | `GET /api/tools`, `POST /api/tools/<name>`, `GET /api/openapi.json` |
| Arrow Flight | programs that want tables (Python, R, Rust, Go, Java, C++) | `geminga-ui --flight-port 8815`: every tool as an action; `conversations`, `leads/<id>`, `topics/<id>`, `datasets`, `tools` as tables; `DoPut` a table of datasets to `leads/<id>` |

```python
from geminga_ui.flight import connect
agent = connect("grpc://127.0.0.1:8815", token)
agent.call("pick_up_datasets", text=open("chat.md").read())
basket = agent.table("leads/agents")          # a pyarrow.Table: one row per dataset
```

## API

`GET /api/routes` lists every endpoint. The ones for many datasets, projects, trails and the
catalog:

| call | does |
|---|---|
| `GET /api/workspace` | open, resident and parked counts; the slice a new dataset gets; the policy; the last session |
| `POST /api/workspace/open` `{targets, project?, parked?}` | open many at once (the rest parked) |
| `POST /api/workspace/bulk` `{action, ids, ram?, project?}` | park, resume, close, resize, project, pin, unpin; `ids: "all"` |
| `POST /api/workspace/rebalance` `{mode: "equal"\|"fit", ids?}` | new slices in one step |
| `POST /api/workspace/park-idle` `{minutes}` | park what has not been used |
| `GET /api/workspace/saved`, `POST /api/workspace/restore` | the last session, and bringing it back parked |
| `POST /api/datasets/{id}/meta` `{name?, project?, pinned?, note?}` | rename, file, pin |
| `GET /api/projects`, `POST /api/projects`, `POST /api/projects/active` | list, define, choose |
| `GET /api/journal/trail?dataset=&project=&format=md` | a dataset's visits, places and notes |
| `POST /api/journal/note` `{dataset, text, here?, window?, level?, where?, ref?, project?}` | a note, at a place or about one access |
| `GET /api/journal?project=` | search by project (`-` for none) |
| `POST /api/journal/assign` `{dataset, project, since?, until?}` | file earlier reads under a project |
| `POST /api/catalog/compact` | rewrite the catalog's log as its current state |
| `POST /api/catalog/scan` `{root, project?, profile?, refresh?}` | catalog a folder (a job) |
| `GET /api/catalog/sheet`, `POST /api/catalog/sheet` `{text\|path}` | the catalog as a sheet, and back |
| `POST /api/catalog/{key}/refresh\|link\|forget` | reread headers; add to or remove from a project; drop |

 Scripts use `Authorization: Bearer <token>`
(`geminga-ui --token …` fixes the token). `geminga_ui.frames.decode_frame()` turns a binary frame
into NumPy arrays.
