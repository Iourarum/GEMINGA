# GEMINGA from R

`clients/r/geminga` is an R package: a thin client for the tools a running `geminga-ui` offers,
and readers for what GEMINGA writes to disk — the journal, harvest folders, sheets of datasets —
that need neither Python nor a server.

```r
install.packages("clients/r/geminga", repos = NULL, type = "source")   # needs curl and jsonlite
library(geminga)
g <- geminga_connect()                       # GEMINGA_UI_URL, GEMINGA_UI_TOKEN
```

| function | what it does | server |
|---|---|---|
| `geminga_tools(g)`, `geminga_call(g, tool, ...)` | every tool, by name | yes |
| `find_datasets(g, query)` | what is already on the server's machine | yes |
| `look_inside(g, target, end, n, region)` | the first or last records of a path, URL or accession, read in place | yes |
| `pick_up_datasets(g, text)` | the datasets a chat or a paragraph names, kept in a basket | yes |
| `check_accessions(g, accessions)` | found / missing / private / unknown, with the archive's own title | yes |
| `keep_datasets(g, df)`, `kept_datasets(g)`, `basket(g)` | a basket, from and into data.frames | yes |
| `dataset_topics(g)` | keywords and LDA topics over a basket | yes |
| `plan_fetch(g, accession)` | every route to an accession's files, priced | yes |
| `conversations(g)` | the Console's conversations | yes |
| `read_journal(path, dataset, op, gene, since)` | every piece streamed, with its exact window | no |
| `read_harvest(folder)`, `harvest_region(folder, name)` | regions cut for other tools: Parquet/Arrow (with `arrow`), NDJSON, CSV, `.npy` | no |
| `read_leads(path)` | a sheet written by `write_sheet` or a basket's CSV | no |

What R keeps is marked in the basket as named by R. See `clients/r/README.md` for why this is a
client and not a port.
