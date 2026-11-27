# geminga for R

GEMINGA's tools and files, from R. A thin client: nothing is re-implemented, so it stays small and
follows the server.

- **Tools of a running `geminga-ui`** — find datasets on that machine, look inside a file or URL
  where it sits, pick up the datasets a chat with Claude, Gemini or ChatGPT names, check
  accessions against the archives, keep them in a basket, group the basket into topics, price a
  fetch. What R keeps shows in the interface's basket as named by R.
- **A basket as a data.frame**, with topics and what the archives said.
- **GEMINGA's files, without Python**: the journal of every piece streamed (`read_journal`),
  harvest folders of regions cut for other tools (`read_harvest`, `harvest_region`: Parquet and
  Arrow through the `arrow` package, NDJSON, CSV and NumPy `.npy` without it), sheets of datasets
  (`read_leads`).

```r
# install.packages(c("curl", "jsonlite"))           # its only dependencies
# install.packages("clients/r/geminga", repos = NULL, type = "source")
library(geminga)

g <- geminga_connect("http://127.0.0.1:8765", token = "the token in the link geminga-ui printed")
leads <- pick_up_datasets(g, readLines("chat-with-claude.md"))     # one row per dataset
checks <- check_accessions(g, leads$id)                           # found / missing / private / unknown
keep_datasets(g, data.frame(accession = "GSE131928", organism = "human", assay = "Smart-seq2"))
b <- basket(g)                                                    # the basket, as the Inventory reads it
topics <- dataset_topics(g)$topics

j <- read_journal(gene = "GFAP")                                  # every window that read GFAP
h <- read_harvest("~/project/harvest"); cells <- harvest_region("~/project/harvest", "tumour_core")
```

`GEMINGA_UI_URL` and `GEMINGA_UI_TOKEN` are read when `url` and `token` are not given; start the
server with `geminga-ui --token <yours>` so the token stays the same between runs.

**Why R gets a client and not a port.** Seurat and Bioconductor users are most of the people
who would take GEMINGA's output next; they need its tools and its files, not a second
implementation of its readers. Everything heavy stays in the Rust core and the Python package.
(Arrow Flight is not used here: R's Flight support goes through Python's pyarrow anyway, so HTTP
is the direct route from R.)

**Tests.** `R CMD check` runs them; those that need a server start `geminga-ui` themselves
(`python3` with `geminga` and `geminga_ui` importable — the repository's `ui/` is found on its
own; `GEMINGA_TEST_PYTHON` names another interpreter) and skip when it is not there.
