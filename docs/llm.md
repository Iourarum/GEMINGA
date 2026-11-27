# Working with language models

A model cannot read a 40 GB matrix, and should not try. What it does well is *ask*: what is in
this folder, what does this file hold, show me ten rows, where did we look in it last week,
does this accession exist. GEMINGA gives a model those questions as **tools**, in whatever way
your model is reached.

| you have | use | needs |
|---|---|---|
| a script and a model API | `geminga.llm` (this page) | `pip install geminga` |
| Claude Desktop, Claude Code, Cursor, Zed, VS Code | `python -m geminga.llm mcp` | the same |
| the interface running | its Console, `/api/tools`, Arrow Flight or `geminga-ui --mcp` ([interface guide](ui.md)) | `pip install geminga-ui` |
| only a chat window, no tools | paste the cheat sheet: `python -m geminga.llm prompt`, or point the model at `llms.txt` | nothing |

## Ten lines to a model that knows your data

```python
import geminga as g
from openai import OpenAI                      # or any OpenAI-compatible client

box = g.llm.ToolBox(roots=["~/data"])          # the only folders the model may look in
client = OpenAI()
msgs = [{"role": "system", "content": box.system_prompt()},
        {"role": "user", "content": "Which of my datasets are human brain, and how big are they?"}]

msgs = box.run(lambda messages, tools: client.chat.completions.create(
                   model="gpt-4.1", messages=messages, tools=tools),
               msgs)
print(msgs[-1].content)
```

`box.run` is the whole tool loop: it calls your model, runs every tool the model asks for,
hands the answers back, and stops when the model answers in words (or after `max_turns`). The
same with Anthropic's API:

```python
import anthropic
client = anthropic.Anthropic()
msgs = box.run(lambda messages, tools: client.messages.create(
                   model="claude-sonnet-4-5", max_tokens=2000, system=box.system_prompt(),
                   messages=messages, tools=tools),
               [{"role": "user", "content": "Where did we last look in MGH101, and what did we note?"}],
               api="anthropic")
```

A local model works the same way: Ollama, LM Studio, llama.cpp's server and vLLM all speak the
OpenAI shape (`OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")`). Small local
models call tools less reliably; the tools are forgiving about it (see "Built for a model").

If you would rather write the loop yourself, the three pieces are:

```python
box.tools("openai")            # or "anthropic", "mcp", "json": the definitions
box.answer_openai(tool_call)   # runs one call, returns the {"role": "tool", ...} message
box.answer_anthropic(block)    # runs one tool_use block, returns the tool_result block
box.call("peek", {"path": "tx.parquet", "n": 5})    # or just run a tool: a dict comes back
```

## The tools

| tool | answers | reads |
|---|---|---|
| `list_datasets` | what data is in this folder, and what does each hold | headers |
| `describe_file` | everything one file states about itself: counts, columns and their categories, voxel size, genome, instrument, accessions in its path, and what the catalog says of it | headers |
| `peek` | the first records: rows of a Parquet or CSV, the first cells of an h5ad with their annotations, the first lines of a VCF, BED, GFF, FASTQ or a README | at most 50 rows, 600 cells |
| `catalog_search` | do we already have …, by name, organism, tissue, assay, project, accession | the catalog |
| `dataset_trail` | where and when was this dataset read, for which project, and what was noted there | the journal |
| `journal_search` | every piece read, by dataset, project, operation, text or recency | the journal |
| `datasets_in_text` | which datasets does this abstract or chat name, with their facets | the text you pass |
| `look_up_accessions` | does this accession exist, and what is it (asks GEO, ENA, BioStudies, DataCite, CELLxGENE, HCA) | the network — `allow_network=True` |
| `write_note` | keep this finding with the data, optionally at a window or about one access | writes — `allow_write=True` |
| `catalog_annotate` | record organism, tissue, donor, tags, a project for a dataset | writes |
| `catalog_scan` | add every dataset under a folder to the catalog | writes |

```console
$ python -m geminga.llm list
$ python -m geminga.llm --root ~/data call describe_file '{"path": "glioma/MGH101.h5ad"}'
$ python -m geminga.llm --root ~/data tools --format anthropic > tools.json
$ python -m geminga.llm --root ~/data prompt
```

## Built for a model, not for a person

Four rules shape every tool. They are the difference between a tool that works in a demo and
one that works on the hundredth call.

**1. A tool never raises.** A failure is an answer with advice:

```json
{"error": "glioma/MGH1.h5ad does not exist",
 "hint": "in that folder: MGH101.h5ad, MGH102.h5ad, MGH104.h5ad"}
```

A model reads the hint and tries again. Wrong argument names get the same treatment
(`unknown argument 'colums' (did you mean 'columns'?)`), and numbers sent as text (`"n": "10"`,
which small models do) are accepted.

**2. Every answer is small.** Lists are capped and say how many were left out
(`"not_shown": 24, "hint": "narrow it: ..."`), long strings are cut, and the whole answer is cut
to `max_chars` (12,000 by default) with a note. No tool can return a file's data: only its
description, or a few records. A context window is never flooded by one careless call.

**3. A model sees only what you allow.** Every path is resolved, symlinks followed, and must lie
under `roots`; a link that leads out of the allowed folders does not lead the model out.
Tools that write are left out unless `allow_write=True`, and the one that uses the network
unless `allow_network=True`. What is left out is **not listed at all**, and the system prompt
changes to match, so a model is never tempted by a tool it may not call.

**4. Looking costs nothing.** `describe_file` and `list_datasets` read headers only, in
milliseconds, on a file of any size. Nothing here loads data, so nothing here can run the
machine out of memory.

## Model Context Protocol

For an app that speaks MCP, GEMINGA is one line of configuration:

```json
{"mcpServers": {"geminga": {
  "command": "python",
  "args": ["-m", "geminga.llm", "--root", "/home/me/data", "--write", "mcp"]}}}
```

`--write` and `--network` add the tools that write and that ask the archives. The server speaks
protocol versions 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05 over stdio, marks each tool
read-only or not for the client, and gives the system prompt as its instructions.

This is the small server, for data on disk. `geminga-ui --mcp` is the larger one: it adds the
tools that need the interface (a basket of datasets a conversation recommends, pricing a fetch,
looking inside URLs).

## When the model has no tools

Paste this into the conversation, or put it in your project's instructions:

```console
$ python -m geminga.llm prompt
```

and for a model that should *write* GEMINGA code, give it `llms.txt` from the repository's
root: a one-page map of the API with the calls that matter and the mistakes to avoid. It is
written to be read by a model: short, literal, with complete runnable snippets.

To go the other way — pull the datasets a model recommended out of a chat, check each accession
against its archive, and group them — see [Datasets from a conversation](mentions.md).

## Adding a tool of your own

```python
from geminga.llm import Tool, ToolBox

def n_cells(box, a):
    import geminga as g
    path = box.resolve(a["path"])                 # confines the path; refuses with advice
    return {"cells": g.extract_metadata(path)["shape"].get("n_obs")}

box = ToolBox(roots=["~/data"], extra=[Tool(
    "n_cells", "How many cells an h5ad holds, read from its header.",
    {"type": "object", "properties": {"path": {"type": "string"}},
     "required": ["path"], "additionalProperties": False}, n_cells)])
```

Three habits keep a tool good: use `box.resolve` for every path; return a small dict; and when
something is wrong, `raise geminga.llm.Refusal("what is wrong", "what to do instead")`.

## What has and has not been tried

The schemas, the confinement, the caps, the loop and the MCP server are tested against
played-back responses in both API shapes (`tests/test_llm.py`). **No real model provider has
been called from this code**: this sandbox has no key and no route to one. The shapes follow
the providers' documentation; the first real run is yours. Start with
`python -m geminga.llm call list_datasets '{}'` to see the tools work, then one question
through `box.run`.
