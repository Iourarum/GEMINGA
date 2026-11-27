# DIY docs: change GEMINGA yourself

The [maintainer's map](architecture.md) says how GEMINGA is built. This page is the other half:
**a workbook of changes to make with your own hands**, ordered from ten minutes in Python to an
afternoon in Rust. Each exercise names the file, shows the edit, says how to check it, and says
what it teaches. Every edit shown here was compiled and run against 0.22.0 before it was written
down.

Do them in a scratch branch. None of them needs to be kept.

```bash
git switch -c diy
```

| # | exercise | layer | time | teaches |
|---|---|---|---|---|
| 1 | [A new spelling for a facet column](#1-a-new-spelling-for-a-facet-column) | Python | 10 min | where facet suggestions come from |
| 2 | [A header reader for a new format](#2-a-header-reader-for-a-new-format) | Python | 30 min | the extractor contract |
| 3 | [A new kind of coordinate](#3-a-new-kind-of-coordinate) | Python | 20 min | journal records, places |
| 4 | [A new catalog event](#4-a-new-catalog-event) | Python | 30 min | event logs and their one fold |
| 5 | [Break a rule and watch the test](#5-break-a-rule-and-watch-the-test) | Rust | 15 min | tests as the specification |
| 6 | [A new size unit](#6-a-new-size-unit) | Rust | 20 min | `&str`, `Option`, `Result`, `?` |
| 7 | [A Rust function Python can call](#7-a-rust-function-python-can-call) | Rust + PyO3 | 40 min | the bridge, borrowing |
| 8 | [A new number in the budget's statistics](#8-a-new-number-in-the-budgets-statistics) | Rust + PyO3 | 45 min | `Mutex`, shared state |
| 9 | [A tool for agents, and its HTTP route](#9-a-tool-for-agents-and-its-http-route) | interface server | 30 min | one registry, four doors |
| 10 | [A column in the Open datasets table](#10-a-column-in-the-open-datasets-table) | the page | 30 min | the page's conventions |
| 11 | [Change who is parked first](#11-change-who-is-parked-first) | interface server | 30 min | policy and its tests |
| 12 | [Cut a release](#12-cut-a-release) | all | 1 h | the whole pipeline |
| 13 | [A tool a language model can call](#13-a-tool-a-language-model-can-call) | Python | 20 min | tools for models: small, confined, never raising |
| 14 | [A page in the interface's Docs, and help for a screen](#14-a-page-in-the-interfaces-docs-and-help-for-a-screen) | docs + the page | 20 min | how the guides reach the interface |

## The bench

One-time setup, from the repository's root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install maturin pytest ruff
maturin develop                      # builds the Rust core into this venv (debug: fast to build)
pip install -e ".[all]"
pip install -e "ui[test]"
python examples/make_omics_fixtures.py fixtures
```

The loop for each layer:

| you changed | rebuild | check |
|---|---|---|
| `python/geminga/*.py` | nothing (the install is editable) | `pytest tests/test_<area>.py -q` |
| `src/*.rs` | `cargo test --lib` for the Rust alone; `maturin develop` before Python can see it | `cargo test --lib <name>`, then `pytest` |
| `ui/geminga_ui/*.py` | restart `geminga-ui` | `pytest ui/tests/test_<area>.py -q` |
| `ui/geminga_ui/static/**` | reload the browser tab | look at it; `pytest ui/tests/test_e2e.py -k <name>` |
| `docs/*.md` | `make -C docs html` | open `docs/_build/html/index.html` |

Before you call anything done: `cargo fmt && cargo clippy -- -D warnings && ruff check python
tests ui`. CI runs the same.

Two habits that pay for themselves:

- **Run one test, not the suite.** `pytest tests/test_catalog_trail.py -k sheet -q` takes a
  second. `cargo test --lib budget` takes a second after the first build.
- **Read the test before the code.** The tests in this repository are named as sentences
  (`a_release_on_another_thread_lets_a_waiter_through`). The list of names in a test file is the
  specification of that module.

---

## 1. A new spelling for a facet column

**Goal.** Your lab's h5ad files call the organism column `taxon`. Make the catalog recognise it.

**File.** `python/geminga/metadata.py`, the table `_FACET_COLUMNS`.

```python
_FACET_COLUMNS = {
    "organism": ("organism", "species", "organism_name", "species_name", "organism_scientific",
                 "taxon"),                                   # <- add
```

Column names are compared after `_norm_column`, which lower-cases and turns `Donor ID`,
`donor-id` and `donorId` into `donor_id`. So one spelling in the table covers its variants.

**Check.**

```python
from geminga.metadata import suggest_facets
suggest_facets({"Taxon": {"type": "categorical", "n_categories": 1, "categories": ["Danio rerio"]}})
# {'organism': 'Danio rerio'}
```

Then add that line to `test_facet_columns_are_found_under_their_usual_spellings` in
`tests/test_catalog_trail.py` and run it.

**What it teaches.** A facet is suggested only when the column has exactly one category. Try
the same call with `n_categories: 2`: nothing comes back, on purpose. Two tissues are a set the
analyst must name.

## 2. A header reader for a new format

**Goal.** Teach `extract_metadata` about SAM files (the text form of BAM).

**File.** `python/geminga/metadata.py`. Three places.

```python
# (a) the extension, in _EXT
    (".sam", "sam"),

# (b) the reader: fill out["shape"], out["fields"], and out["facets"] only where unambiguous
def _sam(path: str, out: dict) -> None:
    refs, samples, order = 0, [], ""
    with open(path, "rb") as fh:
        for raw in fh:
            if not raw.startswith(b"@"):          # the header ended: stop. Never read the data.
                break
            line = raw.decode("utf-8", "replace").rstrip("\n")
            tags = dict(t.split(":", 1) for t in line.split("\t")[1:] if ":" in t)
            if line.startswith("@SQ"):
                refs += 1
            elif line.startswith("@HD"):
                order = tags.get("SO", "")
            elif line.startswith("@RG") and tags.get("SM") and tags["SM"] not in samples:
                samples.append(tags["SM"])
    out["shape"] = {"references": refs}
    out["fields"]["sort_order"] = order
    out["fields"]["read_group_samples"] = samples[:50]
    if len(samples) == 1:                          # one sample is a fact about the file
        out["facets"]["sample"] = samples[0]

# (c) the registration, in _EXTRACTORS
    "sam": _sam,
```

`summary_line` already has a branch for `"references" in s`, so the one-line summary works
without a fourth edit.

**Check.**

```bash
printf '@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:1000\n@RG\tID:a\tSM:donor7\nr1\t0\tchr1\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\n' > /tmp/x.sam
python -m geminga.metadata /tmp/x.sam
#   sam, 98 bytes: 1 references, sorted by coordinate
#   sample: donor7
```

**The contract you just followed** (it is the whole contract):

1. Read headers only. If you need a loop over the data, it does not belong here.
2. Never raise for a file that exists. You do not need `try`: `extract_metadata` wraps every
   reader and turns an exception into a line in `notes`. Feed it a binary file renamed to
   `.sam`: you get "0 references", not a traceback. Then put `1 / 0` in your reader and run it
   again to see the note.
3. Put a value in `facets` only when the file leaves no doubt.
4. Nothing about a person. Read a fixed list of fields, as `_DICOM_FIELDS` does.

`Catalog.scan` now catalogs `.sam` files with no further change, because `scan` asks
`container_of` and skips only `unknown` and `text`.

## 3. A new kind of coordinate

**Goal.** Your pipeline reads imaging mass cytometry by *region of interest* number. Record it,
and have the trail say "ROI 12".

**Recording needs no change at all.** `where` accepts any key:

```python
import geminga as g
j = g.journal("/tmp/j.jsonl")
j.record("load", "/tmp/x.sam", where={"roi": 12}, nbytes=1000)
j.trail("/tmp/x.sam").print()
#   last place: roi 12
```

**Making it read well.** `python/geminga/trail.py`, function `place_text`. Before the generic
loop over the remaining keys:

```python
    if "roi" in wh:
        parts.append(f"ROI {wh.pop('roi')}")
```

and add `"roi"` to `WHERE_KEYS` in `journal.py`, which is the published list of keys with a
fixed meaning.

**Check.** Run the three lines again: `last place: ROI 12`. Then
`pytest tests/test_catalog_trail.py -k trail -q`.

**What it teaches.** A *place* is `(window, level, where)`. `_place_key` in `trail.py` decides
when two reads are the same place; `place_text` only decides how one is written. Two reads with
`{"roi": 12}` are one place read twice. Look at `AccessTrail.places()` to see notes being
attached: by `ref` first, by equal coordinates second.

## 4. A new catalog event

**Goal.** Let a dataset be starred, and keep the star in the catalog.

The catalog is a log of events; its meaning lives in exactly one function, `Catalog._apply`.
Adding a feature is: a field, a writer, and a branch in the fold.

**File.** `python/geminga/catalog.py`.

```python
# (a) the field, on CatalogEntry (and one line in SCHEMA so validate() knows it)
    starred: bool = False
        "starred":          ("boolean", "marked by the analyst as one to come back to"),

# (b) the writer: a method on Catalog
    def star(self, key: str, on: bool = True) -> None:
        """Mark a dataset as one to come back to (or, with on=False, unmark it)."""
        if self.get(key) is None:
            raise KeyError(f"no catalog entry {key!r}")
        self._append({"event": "star", "key": key, "on": bool(on)})

# (c) the fold: one branch in _apply, beside "seen" and "link"
        elif kind == "star" and k in out:
            out[k].starred = bool(ev.get("on", True))
```

There is a fourth place, and finding it is the exercise: `Catalog.record` builds a fresh entry
from the previous one field by field (`projects=list(prev.projects) if prev else []`, …). A
field you do not carry over there is lost the next time the file is rescanned. Add
`starred=prev.starred if prev else False`.

**Check.**

```python
c = g.Catalog("/tmp/c.jsonl"); e = c.ensure("/tmp/x.sam"); c.star(e.key)
c.ensure("/tmp/x.sam", refresh=True)             # a rescan
assert g.Catalog("/tmp/c.jsonl").get(e.key).starred      # a fresh reader folds to the same state
assert c.validate() == []
c.compact(); assert c.get(e.key).starred                  # and compaction keeps it
```

**What it teaches.** Why an event log: the file can be tailed, grepped, merged by
concatenation, and replayed. The price is that every reader must fold it, so there must be
only one fold. `compact()` works for your new event without a change because it writes
`record` events from the fold's result, and checks the result reads the same before replacing
anything.

---

## 5. Break a rule and watch the test

Your first Rust edit should fail on purpose.

**File.** `src/budget.rs`, `default_chunk`: the "chunk floor rule" (a quarter of what is free,
at least 1 MB, never more than what is free).

```rust
    pub fn default_chunk(&self) -> u64 {
        let avail = self.ram.available();
        (avail / 2).max((1u64 << 20).min(avail)).max(1)      // was: avail / 4
    }
```

```console
$ cargo test --lib budget
test budget::tests::the_default_chunk_is_a_quarter_of_what_is_free_floored_at_a_megabyte ... FAILED
  left: 33554432
 right: 16777216
```

Put it back. **What it teaches:** the rule is written twice, once as code and once as a test
whose name states it. When you want to change a rule in this repository, change the test first,
watch it fail, then change the code. `resolve_chunk_bytes` in `python/geminga/formats.py`
restates the same rule for the Python readers; a real change must touch both.

Reading that one line of Rust:

- `self.ram.available()` locks the tier's mutex, reads `capacity - used`, unlocks.
- `(1u64 << 20)` is 1 MB as an unsigned 64-bit integer. `1u64` is a typed literal.
- `.max(a).max(1)` are method calls on integers; there is no implicit conversion between
  integer types in Rust, which is why `u64` appears everywhere a size does.

## 6. A new size unit

**Goal.** `parse_size("1PB")` should work.

**File.** `src/budget.rs`, `parse_size`.

```rust
    let (num, mult) = if let Some(p) = unit(&["pib", "pb", "pi", "p"]) {       // <- add
        (p, 1u64 << 50)                                                        // <- add
    } else if let Some(p) = unit(&["tib", "tb", "ti", "t"]) {                  // was: let (num, mult) = if …
        (p, 1u64 << 40)
```

And a test, inside `mod tests` at the bottom of the same file:

```rust
    #[test]
    fn a_petabyte_is_understood() {
        assert_eq!(parse_size("1PB").unwrap(), 1u64 << 50);
        assert_eq!(parse_size("0.5p").unwrap(), 1u64 << 49);
    }
```

```console
$ cargo test --lib a_petabyte
test budget::tests::a_petabyte_is_understood ... ok
$ maturin develop && python -c "import geminga as g; print(g.parse_size('2pb'))"
2251799813685248
```

**Reading the function, construct by construct.**

| Rust | meaning here |
|---|---|
| `fn parse_size(s: &str) -> Result<u64>` | takes a *borrowed* string (it does not own or free it), returns a number or an error |
| `let t = s.trim().to_ascii_lowercase()` | `t` is a new, owned `String`; `s` is untouched |
| `unit = \|p: &[&str]\| p.iter().find_map(\|u\| t.strip_suffix(u))` | a closure. `strip_suffix` returns `Option<&str>`: `Some(rest)` or `None`. `find_map` returns the first `Some` |
| `if let Some(p) = unit(&[...])` | "if this is `Some`, call its contents `p`" |
| `num.parse().map_err(\|_\| GemingaError::Invalid(...))?` | parse to `f64`; turn the parse error into ours; `?` returns early with it |
| `Ok((v * mult as f64) as u64)` | the last expression without `;` is the return value. `as` is an explicit numeric cast |

Order matters in that `if` chain: `"pb"` must be tried before `"b"`, or `"1pb"` would be read
as the number `1p` followed by `b`. That is why the longest suffixes come first in each list.

## 7. A Rust function Python can call

**Goal.** `geminga._core.gc_fraction("ACGT")` → `0.5`, computed in Rust.

**File.** `src/lib.rs`. Put it next to `revcomp_py`, which is the smallest existing example.

```rust
/// The fraction of G and C among the bases of a sequence (0.0 for an empty one).
#[pyfunction]
fn gc_fraction(s: &str) -> f64 {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return 0.0;
    }
    let gc = bytes
        .iter()
        .filter(|b| matches!(b.to_ascii_uppercase(), b'G' | b'C'))
        .count();
    gc as f64 / bytes.len() as f64
}
```

Register it in the module function at the bottom of the file (`fn _core`):

```rust
    m.add_function(wrap_pyfunction!(gc_fraction, m)?)?;
```

```console
$ cargo check                     # type-checks in seconds, without linking
$ maturin develop
$ python -c "from geminga import _core; print(_core.gc_fraction('ACGTGG'))"
0.6666666666666666
```

To make it public, re-export it in `python/geminga/__init__.py` (add it to the
`from ._core import (...)` list and to `__all__`), and give it a test in `tests/`.

**What the bridge did for you.**

- `#[pyfunction]` generates the wrapper that converts a Python `str` to a Rust `&str` and a Rust
  `f64` to a Python `float`. No copy of the string is made: `&str` borrows Python's buffer for
  the duration of the call.
- The doc comment (`///`) becomes the Python docstring.
- A function that can fail returns `PyResult<T>`; a Rust error converted with `?` arrives in
  Python as an exception. See `parse_size_py` three hundred lines up: its whole body is
  `Ok(parse_size(s)?)`, and the conversion from `GemingaError` to a Python exception is in
  `src/error.rs` (38 lines; read it now).
- This function holds the GIL while it runs, which is fine for microseconds. Work that takes
  milliseconds or more should release it: look for `py.detach(|| ...)` in `lib.rs` (PyO3's name
  for "run this without the GIL"), used wherever a reader fetches metadata or the next batch.

**When to write Rust at all.** Only when a profile says a Python loop over bytes or records is
the cost. `docs/architecture.md` ("Performance") lists where the time goes today. Most changes
you will want are in Python.

## 8. A new number in the budget's statistics

**Goal.** `budget.stats()["ram"]["largest"]`: the largest single grant a tier has made.

This touches the governor, the most carefully tested 560 lines in the repository. Five small
edits, in the order the data flows.

**`src/budget.rs`**

```rust
// (a) the state behind the mutex
struct TierState {
    used: u64,
    peak: u64,
    grants: u64,
    largest: u64,                 // <- add

// (b) where a grant happens: the only function that adds to `used`
    fn grant(st: &mut TierState, n: u64) {
        st.used += n;
        st.peak = st.peak.max(st.used);
        st.grants += 1;
        st.largest = st.largest.max(n);          // <- add
    }

// (c) the public snapshot
pub struct TierStats {
    ...
    pub denials: u64,
    pub largest: u64,             // <- add
}
// ... and in Tier::stats():
            denials: self.denials.load(Ordering::Relaxed),
            largest: st.largest,                 // <- add
```

**`src/lib.rs`**, `tier_dict`:

```rust
    d.set_item("largest", s.largest)?;           // (d)
```

**A test** in `budget.rs`:

```rust
    #[test]
    fn the_largest_grant_is_remembered() {       // (e)
        let b = budget(100, 10);
        let _a = b.ram.acquire(10, b.timeout).unwrap();
        let _c = b.ram.acquire(40, b.timeout).unwrap();
        assert_eq!(b.ram.stats().largest, 40);
    }
```

```console
$ cargo test --lib budget
test result: ok. 14 passed
$ maturin develop && python -c "
import geminga as g; b = g.Budget(ram='64MB'); l = b.acquire('ram', '1000'); print(b.stats()['ram']['largest'])"
1000
```

**What it teaches.**

- `TierState` derives `Default`, so the new `u64` starts at 0 with no constructor change. Had
  you added a field to `Tier` itself (which has a hand-written constructor), the compiler would
  have stopped you at `with_fairness` until you initialised it. **The compiler is the checklist:**
  add the field, build, and fix each place it points at.
- `fn grant(st: &mut TierState, n: u64)` takes a *mutable borrow* of the state. The caller got
  that borrow from `self.state.lock().unwrap()`, a guard that unlocks when it goes out of scope.
  You cannot touch `used` without holding the lock: there is no way to write that code.
- `denials` is an `AtomicU64` outside the mutex because a request larger than the whole tier is
  refused before the lock is taken. Compare how it is read (`load(Ordering::Relaxed)`).
- `impl Drop for Lease` (search for it) is why a forgotten lease cannot leak: Rust runs it when
  the lease goes out of scope, on every path, including a panic.

If this number is worth keeping, also document the key in `docs/workspace.md` and the stats
table in `architecture.md`. If it was only an exercise, `git checkout src/`.

---

## 9. A tool for agents, and its HTTP route

**Goal.** A tool `starred_datasets` (using exercise 4) that a model in the Console, an HTTP
client, Arrow Flight and an MCP app can all call.

**File.** `ui/geminga_ui/tools.py`. One function and one entry in `TOOLS`:

```python
def _starred(ctx: Context, a: dict):
    rows = [e for e in ctx.session.catalog.entries().values() if getattr(e, "starred", False)]
    return {"n": len(rows), "datasets": [{"key": e.key, "path": e.target, "holds": e.summary}
                                         for e in rows[:100]]}

    Tool("starred_datasets", "List the starred datasets",
         "The datasets the analyst has starred in the catalog, with what each holds.",
         {"type": "object", "properties": {}, "additionalProperties": False}, _starred),
```

That is all. Restart `geminga-ui` and:

```bash
curl -s -H "Authorization: Bearer $TOKEN" -X POST localhost:8765/api/tools/starred_datasets -d '{}'
curl -s -H "Authorization: Bearer $TOKEN" localhost:8765/api/openapi.json | grep starred
```

It is in the OpenAPI document, offered to the Console's model, listed by `geminga-ui --mcp`,
and an Arrow Flight action, because all four read `TOOLS`.

**The one test that will fail** is `ui/tests/test_mcp.py`, which pins the exact set of tool
names. That is deliberate: a tool is a public interface. Add the name there.

**Rules for a tool** (see the docstring at the top of `tools.py`): results are small and plain
JSON; a tool that changes anything passes `read_only=False`; errors are raised as the listed
exception types so each door can report them its own way; a tool never returns a key or a
token.

**A plain route instead** (no model involved): `ui/geminga_ui/api/workspace.py` is the model to
copy. A module has `register(r)` with lines like `r.get("/api/thing")(handler)`; a handler
takes `req` and returns a dict. A new module is added to `MODULES` in `api/__init__.py`. Put
fixed paths before `{param}` paths: the first match wins (`api/catalog.py` has a comment where
this once bit).

## 10. A column in the Open datasets table

**Goal.** Show each dataset's note in the manager.

**File.** `ui/geminga_ui/static/js/screens/workspace.js`. The row and the header are two
functions, `row(d)` and `tableOf(list)`.

```js
// in row(d), after the "Used" cell
      dense ? null : h("td.small.muted.ellipsis", { title: d.note || "" }, d.note || ""),

// in tableOf(list), after h("th", "Used")
      dense ? null : h("th", "Note"),
```

Reload the tab, switch the table to *Roomy*. No build step: the page is plain ES modules.

**The page's conventions**, which every screen follows:

- `h("td.small.muted", {attrs}, ...children)` builds an element; classes are in the tag string.
  `null` children are skipped, which is how conditional cells are written.
- A screen exports `render(root, r)` and returns `{update, cleanup}`. It subscribes to state
  (`datasets.sub(...)`, `budget.sub(...)`) and **must** unsubscribe in `cleanup`.
- Data comes from `api.get/post`; live numbers come from the event stream (`budget` carries
  every dataset's state twice a second). This screen never polls: see `follow(b)`.
- Text a person reads is sentence case, says what happens, and names the thing ("Park",
  "Parked"). Errors go through `showError(e)`.
- A CSS custom property cannot be set through a style *object*; use a style string.

A new screen is three lines in `main.js`: an entry in `SCREENS`, a `route("/path", …)`, and (if
it belongs in the rail) an entry in `NAV`. Add its route to the every-screen browser test in
`ui/tests/test_e2e.py`, which opens each one and fails on any console error.

## 11. Change who is parked first

**Goal.** When room is needed, park the dataset holding the *most* memory instead of the one
used longest ago.

**File.** `ui/geminga_ui/manage.py`, `make_room`:

```python
        cands = sorted((d for d in self.residents() if d.id not in keep and not d.pinned),
                       key=lambda d: -d.cell.reserved("ram"))        # was: key=lambda d: d.touched
```

```console
$ pytest ui/tests/test_manage.py -q
FAILED test_room_is_made_by_the_one_used_longest_ago_not_the_first_or_the_largest
1 failed, 10 passed
```

That test opens three datasets of equal size, makes the *second* one stale, opens a fourth, and
asserts the stale one was parked. With equal sizes your rule has no preference and parks the
first.

**What it teaches.** A policy has consequences only a workload shows. "Largest first" frees
room in fewer steps and is wrong for the common case: the largest dataset is often the one
being worked on. Before changing the default, write the test that describes the workload you
care about (the measured table in `architecture.md` → "Many datasets open" came from
`hundred.py`-style scripts: open N, touch each twice, count resumes).

The three things `make_room` must never do are also tests: park a pinned dataset, park the one
asking, park one whose lock is held. The last is why it uses `lock.acquire(blocking=False)`;
remove the `blocking=False` and two requests can wait on each other forever.

## 12. Cut a release

1. **Versions**, all in one commit: `Cargo.toml`, `Cargo.lock` (the `geminga` package entry),
   `pyproject.toml`, `CITATION.cff`, `ui/pyproject.toml`, `ui/geminga_ui/__init__.py`. If the
   interface needs the new core, raise `geminga>=` in `ui/pyproject.toml`.
2. **Changelogs**: `CHANGELOG.md` and `ui/CHANGELOG.md`. Added / Changed / Fixed. Say what a
   user will notice, in their words.
3. **Everything green**:
   ```bash
   cargo fmt --check && cargo clippy -- -D warnings && cargo test --lib
   ruff check python tests ui
   pytest -q && pytest ui/tests -q
   make -C docs html
   ```
4. **Wheels**: `maturin build --release -i python3.12 --out dist` per Python; for the interface
   `pip wheel ui --no-deps -w dist`.
5. **Verify from a clean unpack.** Unpack the source archive somewhere else, make a fresh venv,
   install the *wheels* (not the source), and run the tests from the unpacked tree. This is the
   step that catches a file missing from the package; it has caught one more than once.
6. **Tag**: `git tag v0.22.0 && git push origin v0.22.0`. CI builds wheels for every platform.
7. **Write the honest status**: what was built, how it was checked, what was never tried for
   real, what you know is wrong. Future you is the reader.

---

## 13. A tool a language model can call

**Goal.** A tool `count_cells` that any model can call through `geminga.llm` (no interface
needed): how many cells and features an h5ad holds.

**File.** `python/geminga/llm.py`. One function and one entry in `TOOLS`:

```python
def _count_cells(box: "ToolBox", a: dict) -> dict:
    from .metadata import extract_metadata
    path = box.resolve(a["path"])                  # confines the path, or refuses with advice
    m = extract_metadata(path)
    if m["container"] != "h5ad":
        raise Refusal(f"{a['path']} is {m['container']}, not an h5ad",
                      "use describe_file: it reports the counts of every format")
    return {"cells": m["shape"].get("n_obs"), "features": m["shape"].get("n_vars")}

    Tool("count_cells",
         "How many cells and features an h5ad file holds, read from its header (instant, "
         "whatever its size). For any other format use describe_file.",
         {"type": "object", "properties": {"path": _PATH},
          "required": ["path"], "additionalProperties": False}, _count_cells),
```

**Check.**

```bash
python -m geminga.llm --root ~/data list                       # it is in the list
python -m geminga.llm --root ~/data call count_cells '{"path": "some.h5ad"}'
python -m geminga.llm --root ~/data call count_cells '{"path": "/etc/passwd"}'    # refused, with a hint
python -m geminga.llm --root ~/data call count_cells '{"file": "x"}'             # "missing argument 'path'"
pytest tests/test_llm.py -q
```

You wrote neither the path check nor the argument check: `box.resolve` and the schema did them.

**What it teaches.** The four rules of a tool for a model, each of which you can see in the
function. It **never raises** (a `Refusal` becomes `{"error", "hint"}`; anything else is caught
by `ToolBox.call`). Its **answer is small**. It **cannot leave the allowed folders** (try the
second `call`). And the **description is the interface**: a model chooses a tool by reading
that one sentence, so say what it returns, when to use it, and what to use instead. Tools that
write take `writes=True` and are then hidden from a read-only box; tools that use the network
take `network=True`.

To try without editing the library, pass the tool at run time:
`ToolBox(roots=[...], extra=[Tool(...)])`. `docs/llm.md` shows it.

## 14. A page in the interface's Docs, and help for a screen

**Goal.** Your lab's own guide inside the interface's *Docs*, and `F1` on the Catalog screen
opening one of its sections.

**Files.** Three small edits.

1. Write `docs/lab.md` (any Markdown: headings, lists, tables, code, pictures under
   `docs/_static/`).
2. `ui/tools/sync_docs.py`, one line in `PAGES`:

   ```python
   ("lab", "lab.md", "Our lab's conventions", "Using GEMINGA", "Naming, projects, where data lives"),
   ```

   then `python ui/tools/sync_docs.py`. The page is now in the Docs list, searchable, with its
   pictures.
3. `ui/geminga_ui/static/js/components/docs.js`, the `HELP` table: change the Catalog's line to
   point at a heading of yours (the id is the heading in lower case with hyphens):

   ```js
   [/^\/catalog/, "lab", "how-we-name-datasets", "How we name datasets"],
   ```

**Check.** Reload the interface, press `F1` on the Catalog. Then:

```bash
pytest ui/tests/test_docs_bundle.py -q
```

It fails if the bundle is older than `docs/`, if a link or picture in any guide leads nowhere,
or if `HELP` names a heading that does not exist. Rename your heading and run it again to see
the third.

**What it teaches.** `docs/` is the only place a guide is edited; the interface ships a copy
(`static/docs/`) made by one script, and a test holds the two together. The Docs page is
plain `fetch` of Markdown rendered by `components/markdown.js`, which builds DOM nodes and
never HTML, so nothing in a guide (or in a model's answer, which uses the same code) can run a
script.

## A phrasebook: Rust as it appears in this codebase

| you see | it means | a real example |
|---|---|---|
| `Arc<BudgetInner>` | shared ownership across threads; cloned handles point at one value | every `Lease` holds an `Arc` to its budget, so the budget outlives its leases |
| `Mutex<TierState>` + `Condvar` | state only reachable while locked; waiters sleep until notified | `Tier::acquire` waits on `cv`; `release` calls `notify_all` |
| `impl Drop for Lease` | code that runs when a value goes out of scope | giving bytes back, on every path |
| `Result<T>` and `?` | a value or an error; `?` returns the error early | every reader function |
| `Option<T>`, `if let Some(x) = …` | a value or nothing, checked by the compiler | `strip_suffix` in `parse_size` |
| `&self` / `&mut self` | read-only / exclusive borrow of the object | `stats(&self)` vs a stream's `next(&mut self)` |
| `#[pyclass]`, `#[pymethods]`, `#[pyfunction]` | generate the Python wrapper | `Budget`, `PyLease`, `revcomp_py` |
| `Bound<'py, PyDict>` | a Python object the GIL is held for | `tier_dict` builds one |
| `py.detach(\|\| …)` | release the GIL around pure-Rust work | `py.detach(\|\| rt.block_on(it.next_batch()))` in `lib.rs` |
| `#[cfg(test)] mod tests` | compiled only for `cargo test` | bottom of `budget.rs`, `readahead.rs`, `trigram.rs` |

The reading order for the Rust, shortest path to understanding: `error.rs` (38 lines) →
`budget.rs` (563, half of it tests) → the `Budget` and `PyLease` wrappers in `lib.rs` →
`reader.rs` (how a Parquet batch is leased before it is fetched) → `readahead.rs`.

## When something goes wrong

| symptom | where to look |
|---|---|
| `ImportError: geminga._core` after a Rust edit | you ran `cargo build`, not `maturin develop` |
| Python does not see a Rust change | same; or two venvs (`python -c "import geminga; print(geminga.__file__)"`) |
| `MemoryError` saying a request can never fit | the request is larger than the tier: a slice too small, or a chunk size forced too large. `reader.plan()` shows what it wanted |
| a read waits ten seconds then fails | another reader holds the bytes: `budget.stats()` → `used`, `waiting`. A chunk iterator not closed is the usual cause |
| a 409 with a cost in the interface | the dataset's slice is smaller than the read; *Open datasets → Slice* or *Rebalance* |
| a control you did not touch is suddenly huge, fixed in place, or covers the screen | a CSS class you added already existed. The interface's styles are plain and global: before naming a class, `grep -rn "\.yourname\b\|div\.yourname" ui/geminga_ui/static`. (The tour's `.tour` once landed on the *Step through* control this way; five browser tests caught it) |
| the interface's Docs do not show your edit to a guide | the pages inside the interface are a copy: `python ui/tools/sync_docs.py` |
| a dataset is parked "by itself" | `make_room` did it; the toast names it. Pin it, or raise the ceiling |
| a facet you typed changed back | it should never: that is a bug. `metadata["facets_from_file"]` says who owns each facet |
| the catalog shows a file twice | two *copies* of it. Two paths to one file (a symlink) are one entry since 0.22: `Catalog._norm` follows links |
| a browser test fails only in the full run | tests share one server; something earlier changed its state. Run with `-k` and compare |
| `cargo clippy` fails on code you did not touch | a newer toolchain. `rust-toolchain` is not pinned; CI's version is in `.github/workflows` |

Useful switches: `RUST_BACKTRACE=1` (a Rust panic's stack), `GEMINGA_JOURNAL=off` (no
recording), `GEMINGA_PROJECT=name`, `GEMINGA_INFLATE_THREADS=n`, `GEMINGA_UI_HOME=dir` (a
throwaway interface state), `pytest -x -q --lf` (rerun only what failed).

## The rules that keep you safe

Break one of these and it is a bug, whatever else the change achieves. Each has a test that
will tell you.

1. Peak leased bytes never exceed a tier's capacity (`budget.rs` tests; `examples/all_formats.py`).
2. `cost()` prices exactly what `load()` and `chunks()` hand out.
3. A lease is released exactly once.
4. An archive that cannot be reached is "unknown", never "missing".
5. Nothing the page receives contains an API key.
6. Reserved slices never exceed the workspace ceiling, however many datasets are open.
7. Parking, trimming, resizing and restarting never lose a dataset's place.
8. The journal and the catalog are only ever appended to (`compact` is the one, explicit,
   verified exception).
9. A value the analyst set is never overwritten by a machine.
10. Header readers read headers, never raise for a file that exists, and read nothing about a
    person.
