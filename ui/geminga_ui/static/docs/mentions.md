# Datasets from a conversation: pick up, check, group

Ask Claude, Gemini or ChatGPT for "Visium datasets of human glioblastoma" and the answer names a
dozen studies — a GEO series in a table, a Zenodo DOI in a sentence, the organism in a bullet,
the cell count in brackets. Three functions turn that answer into a list you can act on:

```python
import geminga as g

leads = g.datasets_in("conversations.json")   # a Claude or ChatGPT export, Gemini Takeout, or pasted text
checks = g.check_leads(leads)                 # ask each archive: does it exist, and is it what was said?
topics = g.describe_leads(leads)              # keywords and LDA topics over what was said about each
g.write_sheet(leads, "wanted.csv")            # a sheet the Inventory and the orchestrator read as is
```

## Picking up: `datasets_in`

`datasets_in(source, roles=None)` returns one `Lead` per dataset, in the order first named.
`source` is a path, the text itself, parsed JSON, or a `Chat`. It reads:

- Claude and ChatGPT `conversations.json` exports, or their zip (ChatGPT's branching history is
  followed along the branch the conversation ended on);
- Google Takeout's Gemini activity;
- lists of `{"role", "content"}` messages (OpenAI or Anthropic shapes);
- a saved chat page (HTML: tables and lists are kept);
- text or Markdown pasted from any chat window. Turns are told apart by the markers chat
  windows copy ("You said:", "Claude:", "## Assistant" …); a text without any is one turn.

Each lead has its accessions (the main one first — a GEO series before its samples and runs),
the facets the text gave (organism, tissue, assay, disease, platform, harmonised to the
catalog's vocabulary: "human" becomes *Homo sapiens*, "Smart-seq2" is scRNA-seq on the
Smart-seq2 platform), counts (cells, samples), year and authors, the paper's DOI or PMID, what
was said where it was first named, and who named it (`said_by`: `user`, `assistant`).
`roles=("assistant",)` keeps only what the model named.

Accessions recognised: GEO, SRA/ENA (runs, experiments, studies, samples, submissions),
BioProject, BioSample, ArrayExpress, EGA, dbGaP, DUOS, CNGB, STOmics, GSA/GSA-Human/OMIX,
Single Cell Portal, OpenNeuro, PRIDE, Synapse, MetaboLights, data DOIs (Zenodo, figshare,
Mendeley Data, Dryad, Dataverse, GigaDB …), CELLxGENE collections and datasets, Human Cell Atlas
projects, TCGA project codes, and links to some forty data hosts. A paper's DOI or PMID is kept
as the lead's reference, not as a dataset.

Nothing here touches a network.

## Checking: `look_up` and `check_leads`

A model can name an accession that does not exist, or one that exists and is something else.
`look_up(accession)` asks the archive itself — one small request — and returns what it says:

| archive | asked |
|---|---|
| GEO (`GSE`, `GSM`, `GPL`) | GEO's own record in text form: title, organism (or taxon), samples, status |
| SRA/ENA, BioProject, BioSample | the ENA browser's XML record (ENA mirrors NCBI's accessions) |
| ArrayExpress (`E-MTAB-…`) | the BioStudies study record |
| data DOIs | DataCite; any other DOI through the doi.org handle service |
| CELLxGENE collections | the CELLxGENE curation API (datasets, cells, assays, tissues) |
| Human Cell Atlas projects | the HCA Azul index |

Anything else is `unknown`, with the record's page to open. `check_leads(leads)` asks about
every lead, four at a time, and compares the record with what was said:

| state | meaning |
|---|---|
| `found` | the archive has it, and it matches |
| `differs` | it exists, but the archive names another organism, or its title shares no word with the title given |
| `missing` | the archive has no such accession — the model may have made it up |
| `private` | real, but not public yet (GEO gives the release date) |
| `unknown` | the archive could not be reached, or cannot be asked from here |

An archive that cannot be reached is always `unknown`, never `missing`.

`python -m geminga.lookup` tries all of this for real: it asks each archive about one accession
that exists and one that cannot, and marks any answer that is not the one expected (`LOOK`).
`python -m geminga.lookup GSE131928` prints one record.

## Grouping: keywords and topics

`describe_leads(leads, n_topics=None)` works over what the conversation said about each lead
(its title, section, context, assay, tissue and disease — not the column names of a table):

- **keywords** — TF-IDF over the leads, with domain words (assays, tissues, diseases) weighted up
  and authors' names left out;
- **topics** — Latent Dirichlet Allocation fitted by batch variational Bayes (the same algorithm
  and perplexity as scikit-learn's `learning_method="batch"`, which the tests check when it is
  installed; GEMINGA does not need it). Two-word terms ("white matter", "spatial
  transcriptomics") are kept when they recur. With no `n_topics`, the largest number of topics
  where every topic leads at least two datasets and no two topics share most of their words;
  one topic for a handful of datasets;
- **features** — for each topic, the organisms, assays, tissues, diseases and platforms of the
  datasets that lean to it, with the share of them that has each.

`topic_model(texts)` and `keywords(texts)` work on any list of texts; `TopicModel.rank(query)`
orders documents by how well they match a niche ("FLAIR lesion segmentation").

## In the interface

The Console (`geminga-ui`, Console in the rail) does all of this as you talk: what you say and
what the model answers are read into a basket, the model can check accessions itself, and the
basket is checked, grouped into topics, written as a CSV or sent to the Inventory. See the
interface guide's Console section.
