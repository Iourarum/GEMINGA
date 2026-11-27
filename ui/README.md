# GEMINGA UI

A local web interface for [GEMINGA](../README.md). See every dataset under your folders at once —
as a sky on Home, or as pictures of what each one holds — and look inside any of them before
opening it: the first or last records of a single-cell, CITE-seq, spatial or sequencing file, or a
genomic region through its index, on disk or on a server. Open datasets far larger than your RAM,
each in its own slice of a memory ceiling; explore Stereo-seq chips on the GPU; see what the next
read would cost before it happens; and find again, in the journal, every piece you ever looked at.

```bash
pip install geminga-ui            # beside geminga >= 0.19
geminga-ui                        # prints a sign-in link and opens it
geminga-ui --ram 8GB --root /data/stereo --no-browser
geminga-peek sample.h5ad          # head for datasets, in the terminal (-t for the tail)
```

<p align="center">
  <img src="docs/img/home-sky-dark.png" alt="Home in the dark theme: every dataset under the folders drawn as a star, grouped by kind into constellations, the open ones ringed in red" width="900">
</p>

| | |
|---|---|
| <img src="docs/img/datasets-gallery.png" alt="The Datasets screen as a gallery: a picture of each dataset drawn from its own data" width="440"> | <img src="docs/img/peek-bam.png" alt="Look inside a BAM file: its header and index facts, the region box with its contigs, and the first alignments with their bases coloured" width="440"> |
| **Datasets as a gallery** — each picture is drawn from the data: a chip's tissue, a scan's middle slice, a mask's lesions, a corner of the counts | **Look inside a BAM** — what its header and index say, a region by name or by contig, the first alignments with their bases |
| <img src="docs/img/peek-vcf-region.png" alt="Look inside a VCF by region: the region box, contig chips and the records in the region" width="440"> | <img src="docs/img/home-sky-phone.png" alt="Home on a phone: the constellations stacked down the screen" width="200"> |
| **A VCF by region** — `chr2:1,000,000-4,000,000` or a contig's chip; only the blocks the index points to are read | **On a phone** — the sky stacks its constellations; every screen works at 390 px |

<sub>The screenshots show synthetic data: the repository's test fixtures, and genomic files shaped like real ones (GRCh38's chromosome lengths, paired 2 × 101 bp reads) with random content.</sub>

<p align="center">
  <img src="docs/img/console.png" alt="The Console: a model's answer whose accessions are chips, and the basket of datasets it named, each stamped by what its archive said" width="900">
</p>

## What it does

| Screen | What you do there |
|---|---|
| **Find anything** (Ctrl K, ⌘K or /) | One box over the open datasets, every dataset under your folders, bookmarks, regions, the journal's trails, the catalog and the genes of open maps; paths, URLs, Hub ids and accessions do what you would expect; each screen adds its own commands |
| **Home** | Every dataset under your folders as a star, in a constellation per kind — larger for larger files, brighter for the ones looked at lately, ringed when open; pick one (or move with the arrow keys) for its picture, size and a way in; the workspace ceiling as one bar, every open dataset's slice in it; what you looked at last, as pictures, to reopen where you were |
| **Datasets** | Everything under your folders by type or by folder — maps, cells and tables, images, volumes, reads, genomic files — as a table or as a gallery of pictures, with what is open, when each was last looked at, the catalog's notes, bookmarks and regions; Enter goes to it where you left it; a CSV, TSV or Arrow table converts to Parquet in one step |
| **Open** | Browse the allowed folders; the profiler says what a file is before you open it; choose its slice |
| **Look inside** (H, T) | The first or last records of any dataset, like `head` and `tail`, shaped to what it is: cells, genes and a corner of the counts for h5ad, 10x HDF5 (genes, CITE-seq antibodies and CRISPR guides apart), h5mu, Loom, h5Seurat; records, levels and the tissue for Stereo-seq GEF and GEM; spots and the slide for Visium and Visium HD; transcripts and cells for Xenium; tables (CSV, Parquet, Excel), VCF, BAM, SAM, BED, GTF, FASTQ; images and scans. VCF, BAM, BED and GFF with an index (tabix, CSI, BAI) also by region — `chr2:100,000-400,000`, or a contig's chip — with records per contig counted from the index. A path, a URL or an accession: a file on a server is read where it sits, a slice at a time |
| **Compare** | Two maps or images side by side, moved together by relative place or by coordinates |
| **Studies** | A study's subjects beside what is known of them (participants.tsv, sessions.tsv, any table with a subject column), each one's lesion counts over time, the files elsewhere that name them, and a CSV for statistics; one subject's scans side by side, a row per timepoint and a column per sequence, at the same place in the head once the timepoints are aligned (rigid registration, kept with the scans); masks over them; F flickers to the timepoint before; every lesion measured (size, shape, place, brightness against the tissue around it) and followed across timepoints — new, enlarging, shrinking, gone — with the lesion load over time; tables as CSV |
| **Map** (GEF, GEM, a GEF over HTTP/FTP, a Visium slide) | Pan and zoom a chip or a slide drawn with WebGPU; the explorer picks the bin, or hold one; gene filter; top genes in view (G steps through them); genes with a spatial pattern (Moran's I); the registered ssDNA/H&E image under or over the bins or spots; pin rectangles and freehand regions; describe them, find more like them; step through regions, gene hotspots, every tile, or tissue not yet seen at this detail; the overview greyed where you have not looked; bookmarks; go to coordinates; the same place in the other datasets |
| **Rows** (Parquet, h5ad, 10x, a Hub dataset) | Price a window, read it, see per-column summaries; page through it; find rows by a column's text or range (cells by name or obs column); where a column's values lie, from the Parquet footers; QC, filters, HVG and PCA out of core |
| **Image** (TIFF, OME-TIFF, Zarr) | Pan and zoom with a thumbnail map; each resting view is read at the step that fills the screen; go to pixels, 1:1, tours of every tile and of the parts not yet seen |
| **Volume** (NIfTI, DICOM) | Three linked slices through one voxel, drawn the way scans are read with the patient's sides on the edges; positions in mm; window and level; a mask over the scan (same grid, through the affines, or through the alignment of another timepoint); its lesions, largest first, to step through, and measured as a table; the subject's study one click away; projections of the whole volume to jump from |
| **Records** (FASTQ, FASTA) | A window of reads, length and GC; page through them; pattern search on both strands, then step through the hits |
| **Journal** | Search every piece read — by text, dataset, operation, gene, time; raw `rg`-style lines; coverage maps; reopen any piece where it was |
| **Library** | Regions and flagged loci, variants, sequences, genes and cells; review (in-review, confirmed, refuted, resolved); leads; GeoJSON / BED export |
| **Home** | *What do you want to do?*: seven tasks, one click each (open, see what you have, go back, work on many, catalog, ask a model, learn). Your datasets as a sky, the ceiling, where you were |
| **Docs** | Every guide inside the interface, for the version you run, offline: *Start here* (ten minutes), the interface screen by screen, managing datasets, language models, the maintainer's map, and the **DIY** guide (fourteen exercises with a tick for each). Search across all of them by section; links between guides work; every code block has Copy |
| **Help** (`F1`, or the button at the bottom of the rail) | The part of the guide about the screen you are on, in a drawer beside it |
| **The tour** | Six stops pointing at the real controls; Home offers it once, `Ctrl K` → "Take the tour" runs it again |
| **Open datasets** | Everything open in one table, for twenty, fifty or a hundred: filter, group by project, type, state or folder, sort by last use or memory; select many (Shift for a range) and park, resume, resize, close, pin or file them under a project in one step; rebalance every slice (equal, or fitted to what each has used); park what is idle. More can be open than fit: slices shrink as the list grows, idle slices are trimmed, and the dataset used longest ago is parked (place kept, no memory held) and comes back when looked at. After a restart the whole list is offered back, parked |
| **Project** (the button under the search box) | The project every read, note and opened dataset is filed under; make one, switch, or none |
| **Trail** (a tab of every dataset) | Its visits (when, for which project, how much), every distinct place read with its resolution, the notes beside the place or access they are about, a box to write one at the place on show, one click back to any place or to the last one, and the whole trail as a Markdown page |
| **Catalog** | One entry per dataset, named after the file: what its headers say (cells, genes, columns and their categories, voxel size, genome, instrument, accessions in its path), the profiler's reading, yours, its projects, and where it was used. Scan a folder to catalog everything in it; download the catalog as a sheet, fill it in, read it back; the facet table a methods section needs |
| **Inventory** | Drop an Excel sheet of datasets you want (or read one from your folders); where each one is — paths it names count as here; look through them one by one (J, K), each with a look inside; gene coverage across them |
| **Console** | Ask a model of your choice for datasets — Anthropic, OpenAI, Gemini, OpenRouter, Ollama, LM Studio or any OpenAI-compatible address — or paste a chat, or drop a Claude, ChatGPT or Gemini export; every dataset either side names lands in the basket with what was said and who said it. The model can look here first, check accessions against the archives and keep what it recommends. The basket is stamped by what GEO, ENA, BioStudies, DataCite, CELLxGENE and HCA say (Found, Differs, Missing, Private), grouped into LDA topics, downloaded as CSV or read into the Inventory. Agents use the same tools over MCP, HTTP (OpenAPI) or Arrow Flight |
| **Fetch** | Every route to an accession, priced; look inside it where it sits; fetch by the route you choose — HTTPS, FTP, IBM Aspera, the AWS Open Data bucket, prefetch — with progress, Stop and an MD5 check of every file |
| **GPU** | This browser's and the server's adapters; a check that the decode kernel is exact on each; a slice of a shared GPU through a reservation server |
| **Jobs**, **Settings** | Progress and cancel; the ceiling, folders, map rules, theme, renderer, journal, books |

## Getting around

* **The link is the place.** Each screen keeps where it is — window, level, genes, voxel — in the
  address bar. Jumps (a search result, a bookmark, a region, the next stop of a tour) add a history
  entry, so the browser's Back and Forward step through where you have been, across datasets too.
* **Each dataset remembers where you were**, and "Reopen where you were" opens a closed one at the
  last place the journal saw it read.
* **N and Shift N step through a tour** on any screen: regions, gene hotspots, genes with a spatial
  pattern, every tile, what you have not yet seen closely, the rows a search found, the hits of a
  sequence search, the lesions of a mask, what changed between two timepoints, bookmarks.
* **B keeps the view as a bookmark** (1–9 go back to the first nine); bookmarks follow the file, by
  its journal key, from one session to the next.
* **Beside it**: every dataset's header lists the others in its folder, one click away.
* `,` and `.` step through the open datasets; `?` lists every key the screen answers to.

## Looking inside, and getting the data

* **Look inside** reads only what it shows: a slice of rows, a corner of the counts, the first
  megabyte of text, the smallest level of an image. For a file on a server (HTTPS, FTP, or the
  first file of an accession) it uses Range requests, so a large h5ad on a mirror is looked at in
  megabytes, not gigabytes. The one thing it will not do is read a whole gzip stream to reach its end:
  a block-gzipped file's end is read from its last blocks, an ordinary one's is refused, and the
  page says why.
* **A genomic region** is read through the file's index, the way `tabix` and `samtools view` read
  it: the index, then only the blocks it points to, so a small region of a large BAM on a server
  costs the index and a few blocks, not the file. A file without an index says how to make one
  (`geminga.genomics.index_tabix` and `index_bam`, or htslib's own tools: the indexes written here
  hold the same bins, chunks and linear index as htslib's, which the tests check field by field).
* **In a terminal**, `geminga-peek` prints the same looks as text: `geminga-peek -t -n 5 chip.gef`,
  `geminga-peek --part prot pbmc.h5mu`, `geminga-peek https://host/path/file.h5ad`,
  `geminga-peek SRR1234567` (`--json` for what the page gets).
* **An inventory from Excel**: a sheet with a row per dataset — title, assay, organism, accession,
  path, genes, notes; any column names close to those are recognised, and accessions are found in
  any cell. Paths it names that exist under your folders count as here.
* **IBM Aspera** is proprietary: GEMINGA runs IBM's `ascp` when you have it (with
  `asperaweb_id_dsa.openssh`, found or named by `ASPERA_KEY`) and never speaks the protocol
  itself. Everything ENA offers through Aspera it also offers over HTTPS and FTP; `aria2c` (several
  connections), `s5cmd` on the AWS Open Data bucket and NCBI's `prefetch` are the open routes the
  Fetch screen runs.

## A lesion study, from a script

`examples/lesions.py` makes the calls the Studies screen makes: group a folder into subjects,
timepoints and sequences, align a subject's timepoints, measure and follow its lesions, write the
lesions, tracks and load tables as CSV, and print a link that opens the study at the largest new
lesion. `examples/pseudo_subject.py` builds a subject to try it on: a 1 mm brain from the ICBM 2009a
template, moved between two timepoints, with lesions planted and changed where the truth is known.

```bash
python examples/pseudo_subject.py /tmp/icbm /data/pseudo     # the template's T1, GM and WM files
python examples/lesions.py http://127.0.0.1:8765 <token> /data/pseudo 01
```

Everything measured is a measurement, not a judgement: sizes, shapes, places and contrasts, for
your own statistics.

## How it is built

* **Every dataset is a `geminga.Cell`** — a real reservation from the workspace budget. Nothing the
  interface reads can take memory from another dataset, and a window that would not fit is refused
  (HTTP 409 with the library's advice) rather than tried.
* **The map is the core `Explorer` without its window** (`mapnav.MapNavigator`): the same margin,
  rung choice and hysteresis decide when a pan needs I/O. A test pins that these methods are inherited,
  not copied.
* **Price before you pay.** While you drag, `/map/estimate` asks the explorer what the new view would
  take (metadata only); the budget strip draws it as a hatched ghost inside the dataset's slice, red
  where it would not fit.
* **Frames are binary** (`GMF1`: a JSON header and 8-byte-aligned arrays). Across a network the
  integer columns are bit-packed with `geminga.codec.BitpackCodec`; the page unpacks them on its GPU
  with the library's own `WGSL_BITPACK_DECODE` and draws with the Stage's own `POINTS_WGSL`, both
  fetched from the server so the page compiles exactly what the installed library ships. WebGL2 is
  the fallback, with a line-for-line GLSL port and a CPU decoder.
* **Pictures are drawn from the data** by the code that looks inside — the tissue of a chip, the
  embedding of an h5ad, the smallest level of a slide, a scan's middle slice, a mask's lesions
  projected through the volume, the first reads of a BAM, a karyogram of where a VCF's records
  fall — and kept under `~/.geminga/ui/thumbs/` by the file's size, modification time and the
  theme. They are drawn only while 40 % of the ceiling
  stays free, so they never compete with what you are reading; until then the page shows the
  kind's icon.
* **The sky is laid out, not scattered**: each kind's stars sit on a golden-angle spiral in the
  order a hash of their paths gives, so a star stays where it was from one visit to the next;
  each constellation's lines are its minimum spanning tree; labels are placed so none overlaps.
  The stars come in once, and not at all when the system asks for reduced motion.
* **No framework, no build step**: the server is the standard library's `ThreadingHTTPServer`; the page
  is plain ES modules and CSS. Zero dependencies beyond `geminga` itself.
* **Live**: budget samples, journal lines written by any process, job progress and a model's
  answer as it is written arrive over Server-Sent Events.
* **One set of tools, four doors** (`tools.py`): the Console's model calls them by function
  calling; programs over `POST /api/tools/<name>` (described by `/api/openapi.json`); Arrow Flight
  (`flight.py`, `--flight-port`) as actions, with baskets as Arrow tables; agent apps over MCP
  (`mcp.py`, `geminga-ui --mcp`). The model's API key is kept apart from the settings (mode 600,
  or an environment variable) and never sent to the page.

## Security

The server is a door into your files and your memory, so it opens only for the page it started:

* the Console's model address must be http or https and not link-local (where cloud machines
  keep credentials); its key is never sent to the page; Arrow Flight wants the same Bearer token
  and listens where the HTTP server does — on this machine unless you bind it wider;
* a random token in the printed link becomes an HttpOnly, SameSite=Strict cookie; scripts use
  `Authorization: Bearer <token>`;
* bound to loopback (the default), it answers only to loopback `Host` names (DNS rebinding);
* state-changing requests need `X-Geminga-UI: 1` and a same-origin `Origin`;
* a strict Content-Security-Policy (no inline script or style);
* files are listed and opened only under the configured folders, after resolving symlinks;
* a look inside a URL, and a fetch, go out from the server's place on the network: only HTTP,
  HTTPS and FTP, never link-local addresses (where cloud machines keep their credentials);
  addresses on your own network are allowed, for local mirrors — on a shared server, anyone with
  the link can make it read them;
* a fetch writes only under the configured folders; transfer tools run as the user who started
  the server; sheets sent from the browser are kept under the interface's home, at most 32 MB, and
  read with `defusedxml` when it is installed.

To serve a lab machine, bind `--host 0.0.0.0` and treat the link as a password — or better, use an
SSH tunnel (`ssh -L 8765:localhost:8765 server`).

## The API

Everything the page does is an HTTP call a script can make too (`GET /api/routes` lists them):

```python
import json, urllib.request
req = urllib.request.Request("http://127.0.0.1:8765/api/budget",
                             headers={"Authorization": "Bearer <token>"})
print(json.load(urllib.request.urlopen(req)))
```

`geminga_ui.frames.decode_frame(body)` reads a binary frame back into NumPy arrays (for PRISM or a
notebook).

## Tests

```bash
pip install -e ".[test]"
pytest -q            # API end to end on datasets made by conftest and tests/peekdata.py; WGSL on wgpu
GEMINGA_UI_ICBM=/tmp/icbm pytest -q tests/test_real_size.py   # a 1 mm brain, aligned and followed
```

## License

Apache-2.0, as GEMINGA. Fonts: Atkinson Hyperlegible Next and Mono, SIL Open Font License 1.1
(`geminga_ui/static/fonts/OFL-*.txt`).
