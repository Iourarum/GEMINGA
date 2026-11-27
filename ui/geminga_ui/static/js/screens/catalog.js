// The catalog: every dataset you have met — what its own headers say, what the profiler thinks
// it is, what you say it is, which projects use it — and the ways to set one up: scan a folder,
// or fill a sheet in and read it back.

import { h, icon, mount, debounce } from "../dom.js";
import { api, waitJob } from "../api.js";
import { bytes, int, ago, when, pct, basename, plural } from "../format.js";
import { table, kv, errorNote, showError, toast, runJob, tabs, kindChip, dialog, confirm, progress } from "../components/ui.js";
import { openTarget } from "./open.js";
import { trailView } from "../components/trailview.js";
import { settings } from "../state.js";

export async function render(root, r) {
  let tab = r.query.tab || "entries";
  const body = h("div");
  mount(root, h("section.screen.wide",
    h("div.screen-head", h("h1", "Catalog"),
      h("div.row", h("button.btn.primary", { onclick: () => scanDialog() }, icon("search", 14), "Scan a folder"),
        h("button.btn", { onclick: () => addDialog() }, icon("plus", 14), "Add a file")),
      h("p.sub", "One entry per dataset: what its headers say, the profiler's reading, your own, and the projects it is used in. Opening a dataset adds it. Scanning a folder adds everything in it.")),
    tabs([{ id: "entries", label: "Entries" }, { id: "facets", label: "Facet table" }, { id: "setup", label: "Set up" }], (t) => { tab = t; draw(); }, tab),
    body));
  function draw() { if (tab === "entries") entries(body, r.query); else if (tab === "facets") facetTable(body); else setup(body, { scanDialog, draw }); }
  draw();

  function scanDialog(preset = "") {
    const s = settings.get() || {};
    const path = h("input.input.mono", { value: preset || (s.roots && s.roots[0]) || "", placeholder: "a folder under your folders" });
    const project = h("input.input", { value: s.project || "", placeholder: "optional: put everything found into this project" });
    const profile = h("input", { type: "checkbox" });
    const refresh = h("input", { type: "checkbox" });
    const out = h("div");
    dialog({ title: "Scan a folder into the catalog", wide: true, body: h("div.stack",
      h("p.small", "Every dataset under the folder gets an entry with what its headers say: cells and genes, columns, voxel size, reference genome, instrument, and any accession its path names. Headers only; no data is read, so a terabyte takes seconds."),
      h("label.field", h("span", "Folder"), path), h("label.field", h("span", "Project"), project),
      h("label.check", profile, "Also guess each assay (looks at a little content; slower)"),
      h("label.check", refresh, "Read headers again even where the file has not changed"), out),
    actions: [{ label: "Close" }, { label: "Scan", primary: true, run: async () => {
      mount(out, progress(null));
      try {
        const res = await api.post("/api/catalog/scan", { root: path.value.trim(), project: project.value.trim(), profile: profile.checked, refresh: refresh.checked });
        const j = await waitJob(res.job, (job) => mount(out, progress(null), h("p.small.muted", job.message || "")));
        const rep = j.result;
        mount(out, h("div.note.good", h("p", h("b", `${int(rep.found)} datasets found. `), `${int(rep.added.length)} added, ${int(rep.updated.length)} brought up to date, ${int(rep.unchanged.length)} unchanged, in ${rep.seconds} s.`,
          rep.skipped ? ` ${int(rep.skipped)} files are of kinds GEMINGA does not read.` : "")),
          rep.errors.length ? h("details", h("summary.small", plural(rep.errors.length, "problem", "problems")), h("pre.code", rep.errors.slice(0, 40).map((e) => `${e.path}: ${e.error}`).join("\n"))) : null);
        draw();
      } catch (e) { mount(out, errorNote(e)); }
      return false;
    } }] });
  }

  async function addDialog() {
    const path = h("input.input.mono", { placeholder: "a path under your folders, or a URL" });
    const key = h("input.input", { placeholder: "a short name (default: the file name)" });
    const note = h("input.input", { placeholder: "a note (optional)" });
    const err = h("div");
    dialog({ title: "Add to the catalog", body: h("div.stack", h("label.field", h("span", "File"), path), h("label.field", h("span", "Name"), key), h("label.field", h("span", "Note"), note),
      h("p.small.muted", "The file is profiled (its header and a little content) and recorded; nothing else is read."), err),
    actions: [{ label: "Cancel" }, { label: "Add", primary: true, run: async () => {
      try {
        const res = await api.post("/api/catalog", { target: path.value.trim(), key: key.value.trim() || undefined, note: note.value.trim() });
        const j = await waitJob(res.job);
        toast(`Added ${j.result.entry.key}`, "good");
        draw();
        return true;
      } catch (e) { mount(err, errorNote(e)); return false; }
    } }] });
  }
}

// ---- what the file's own headers say, as a person reads it -------------------------------------
function said(e) {
  const x = (e.metadata || {}).extracted;
  if (!x) return (e.metadata || {}).extract_error ? h("p.small.muted", `Its headers could not be read: ${e.metadata.extract_error}`) : null;
  const f = x.fields || {}, pairs = [];
  const add = (k, v) => { if (v !== undefined && v !== null && v !== "" && !(Array.isArray(v) && !v.length)) pairs.push([k, Array.isArray(v) ? v.join(", ") : typeof v === "object" ? JSON.stringify(v) : String(v)]); };
  add("Container", x.container);
  add("Size", `${bytes(x.bytes)}${x.n_files > 1 ? ` in ${int(x.n_files)} files` : ""}`);
  add("Changed", when(x.modified));
  for (const [k, v] of Object.entries(x.shape || {})) add(k.replace(/_/g, " "), typeof v === "number" ? int(v) : v);
  for (const k of ["voxel_size", "voxel_unit", "dtype", "space", "description", "levels", "axes", "channels", "pixel_size", "magnification", "compression",
    "created_by", "read_length", "instrument", "paired", "mate", "fileformat", "reference", "assembly", "samples", "sort_order", "programs", "read_group_samples",
    "feature_types", "genomes", "chip", "resolution_nm", "spatial_columns", "Modality", "SeriesDescription", "MagneticFieldStrength", "RepetitionTime", "EchoTime",
    "Manufacturer", "ManufacturersModelName", "index", "raw", "spatial"]) {
    const v = f[k];
    if (k === "read_length" && v) add("read length", v.min === v.max ? v.max : `${v.min}–${v.max} (mean ${v.mean})`);
    else add(k.replace(/_/g, " "), v);
  }
  for (const k of ["layers", "obsm"]) if (f[k]) add(k, Object.keys(f[k]));
  const cols = f.obs_columns || f.columns;
  const colRows = cols && !Array.isArray(cols) ? Object.entries(cols).filter(([k]) => k !== "…") : Array.isArray(cols) ? cols.map((c) => [c, {}]) : [];
  return h("div.stack",
    h("dl.cat-said", pairs.flatMap(([k, v]) => [h("dt", k), h("dd", v)])),
    colRows.length ? h("details", h("summary.small", `${plural(colRows.length, "column", "columns")}${f.obs_columns ? " describing the cells" : ""}`),
      h("div.cat-cols", h("table", colRows.map(([name, c]) => h("tr", h("td.mono", name), h("td.muted", c.type || ""),
        h("td", c.n_categories ? `${int(c.n_categories)}: ${(c.categories || []).join(", ")}${c.n_categories > (c.categories || []).length ? "…" : ""}` : "")))))) : null,
    Object.keys(x.sidecars || {}).length ? h("details", h("summary.small", `Beside it: ${Object.keys(x.sidecars).join(", ")}`), h("pre.code", JSON.stringify(x.sidecars, null, 1).slice(0, 3000))) : null,
    (x.notes || []).length ? h("p.small.muted", x.notes.join(" ")) : null);
}

async function entries(body, query = {}) {
  const q = h("input.input", { type: "search", value: query.q || "", placeholder: "Find by name, path, assay, facet, project, accession", "aria-label": "Find" });
  const unsettled = h("input", { type: "checkbox" });
  const projSel = h("select.select", { "aria-label": "Project" }, h("option", { value: "" }, "Every project"));
  const count = h("span.small.muted");
  const list = h("div"), side = h("aside.panel.pad.stack.cat-side", h("p.muted", "Choose an entry to see what its headers say, where it was used, and to add your reading."));
  mount(body, h("div.row", { style: "margin-bottom:12px;flex-wrap:wrap" }, h("div.grow", q), projSel, h("label.check", unsettled, "Only unsettled"), count,
    h("a.btn.small.quiet", { href: "/api/catalog/sheet", download: "", title: "The catalog as a CSV to fill in; read it back under Set up" }, icon("download", 14), "As a sheet")),
  h("div.split", list, side));
  let facets = [], current = query.key || null, projectsKnown = [];
  async function load() {
    try {
      const res = await api.get("/api/catalog", { q: q.value.trim() || undefined, unsettled: unsettled.checked ? 1 : undefined, project: projSel.value || undefined });
      facets = res.facets;
      if (String(res.projects) !== String(projectsKnown)) {
        projectsKnown = res.projects;
        const keep = projSel.value;
        mount(projSel, h("option", { value: "" }, "Every project"), res.projects.map((p) => h("option", { value: p, selected: p === keep }, p)));
      }
      mount(count, plural(res.n, "entry", "entries"));
      if (!res.entries.length) { mount(list, h("div.empty", h("h3", "No entries"), h("p", "Scan a folder to catalog everything in it, or open a dataset: each is recorded with what it says about itself."))); return; }
      mount(list, table([
        { key: "key", label: "Name", render: (e) => [h("b", e.key), e.open_as ? h("span.chip", "open") : null] },
        { key: "kind", label: "Format", render: (e) => (e.kind ? kindChip(e.kind) : "—") },
        { key: "summary", label: "Holds", render: (e) => h("span.small", e.summary || "") },
        { key: "assay", label: "Assay", render: (e) => (e.assay ? `${e.assay}${e.assay_confidence ? ` (${pct(e.assay_confidence)})` : ""}` : (e.facets || {}).assay || h("span.muted", "unknown")) },
        { key: "organism", label: "Organism", render: (e) => (e.facets || {}).organism || "", sort: (e) => (e.facets || {}).organism || "" },
        { key: "projects", label: "Projects", render: (e) => (e.projects || []).map((p) => h("span.chip.project", p)), sort: (e) => (e.projects || []).join() },
        { key: "size_bytes", label: "Size", num: true, render: (e) => (e.size_bytes ? bytes(e.size_bytes) : "") },
        { key: "last_seen", label: "Seen", render: (e) => ago(e.last_seen), sort: (e) => e.last_seen },
      ], res.entries, { onRow: (e) => show(e), selected: (e) => e.key === current, rowKey: (e) => e.key, maxRows: 2000 }));
      const again = res.entries.find((e) => e.key === current);
      if (again) show(again);
    } catch (e) { mount(list, errorNote(e)); }
  }
  function show(e) {
    current = e.key;
    list.querySelectorAll("tbody tr").forEach((tr) => tr.classList.toggle("selected", tr.dataset.key === e.key));
    const fromFile = new Set((e.metadata || {}).facets_from_file || []);
    const inputs = Object.fromEntries(facets.map((f) => [f, h("input.input", { value: (e.facets || {})[f] || "", "aria-label": f })]));
    const assay = h("input.input", { value: e.assay || "" });
    const note = h("textarea.input", e.note || "");
    const tags = h("input.input", { value: (e.tags || []).join(", ") });
    const proj = h("input.input", { placeholder: "add to a project", "aria-label": "Project", value: "" });
    const key = encodeURIComponent(e.key);
    const act = async (fn, msg) => { try { await fn(); if (msg) toast(msg, "good", 2500); load(); } catch (err) { showError(err); } };
    const trailHost = h("div");
    const others = Object.fromEntries(Object.entries(e.metadata || {}).filter(([k]) => k !== "extracted"));
    mount(side, h("h2", { style: "overflow-wrap:anywhere" }, e.key),
      e.summary ? h("p", e.summary) : null,
      h("div.row", { style: "flex-wrap:wrap;gap:6px" },
        e.open_as ? h("a.btn.small.primary", { href: `#/d/${e.open_as}` }, "Go to it") : e.exists && !e.target.includes("://") ? h("button.btn.small.primary", { onclick: () => openTarget(e.target) }, "Open it") : null,
        h("button.btn.small", { title: "Read its headers again", onclick: () => act(() => api.post(`/api/catalog/${key}/refresh`, {}), "Headers read again") }, icon("refresh", 14), "Refresh"),
        h("button.btn.small.quiet", { title: "Drop this entry. The file is not touched.", onclick: async () => {
          if (await confirm(`Forget ${e.key}?`, "The entry leaves the catalog. The file and the journal are not touched; opening the dataset again makes a fresh entry.", "Forget", true)) { current = null; mount(side, h("p.muted", "Choose an entry.")); act(() => api.post(`/api/catalog/${key}/forget`, {})); }
        } }, icon("trash", 14), "Forget")),
      kv([["Target", h("span.mono.small", { style: "overflow-wrap:anywhere" }, e.target)], e.exists ? null : ["", h("span.small", "not on this machine now")],
        (e.accessions || []).length ? ["Accessions", e.accessions.join(", ")] : null, e.url ? ["From", h("span.mono.small", e.url)] : null,
        ["First seen", when(e.first_seen)], ["Last seen", when(e.last_seen)], e.bytes_streamed ? ["Streamed", bytes(e.bytes_streamed)] : null,
        e.dataset_key ? ["Journal key", h("span.mono.small", e.dataset_key)] : null,
        e.local_paths && e.local_paths.length ? ["Copies", h("span.mono.small", e.local_paths.join("\n"))] : null].filter(Boolean), true),
      h("h3", "Projects"),
      h("div.row", { style: "flex-wrap:wrap;gap:6px" }, (e.projects || []).map((p) => h("span.chip.project", p,
        h("button.linklike", { title: `Take it out of ${p}`, "aria-label": `Take it out of ${p}`, style: "margin-left:4px", onclick: () => act(() => api.post(`/api/catalog/${key}/link`, { project: p, remove: true })) }, "×"))),
      h("div", { style: "display:flex;gap:6px;flex:1;min-width:180px" }, proj, h("button.btn.small", { onclick: () => proj.value.trim() && act(() => api.post(`/api/catalog/${key}/link`, { project: proj.value.trim() })) }, "Add"))),
      h("h3", "What the file says"), said(e) || h("p.small.muted", "Its headers have not been read. Refresh reads them."),
      h("h3", "Your reading"),
      h("label.field", h("span", "Assay"), assay),
      h("div.form-grid", facets.map((f) => h("label.field", h("span", f, fromFile.has(f) ? h("span.from-file", { title: "Stated by the file itself. Type over it to make it yours." }, "from the file") : null), inputs[f]))),
      h("label.field", h("span", "Tags"), tags), h("label.field", h("span", "Note"), note),
      h("button.btn.primary.small", { onclick: () => act(() => {
        const changed = Object.fromEntries(Object.entries(inputs).map(([k, el]) => [k, el.value.trim()]).filter(([k, v]) => v && v !== ((e.facets || {})[k] || "")));
        return api.post(`/api/catalog/${key}/annotate`, { assay: assay.value.trim() || undefined, note: note.value,
          tags: tags.value.split(",").map((t) => t.trim()).filter(Boolean), facets: changed });
      }, "Saved") }, "Save"),
      e.dataset_key || e.exists ? h("div", h("h3", "Where it was used"), trailHost) : null,
      e.protocol_summary ? h("div", h("h3", "Protocol"), h("p.small", e.protocol_summary)) : null,
      Object.keys(others).length ? h("details", h("summary.small", "What the profiler recorded"), h("pre.code", JSON.stringify(others, null, 2).slice(0, 4000))) : null);
    if (e.dataset_key || e.exists) trailView(trailHost, e.open_as || e.dataset_key || e.target, { compact: true });
  }
  q.addEventListener("input", debounce(load, 250));
  unsettled.addEventListener("change", load);
  projSel.addEventListener("change", load);
  load();
}

async function facetTable(body) {
  try {
    const res = await api.get("/api/catalog/facets");
    mount(body, res.problems && res.problems.length ? h("div.note.warn", { style: "margin-bottom:12px" }, h("p", h("b", "To settle: "), res.problems.slice(0, 8).map((p) => (typeof p === "string" ? p : JSON.stringify(p))).join("; "))) : null,
      table([{ key: "key", label: "Dataset", render: (x) => h("b", x.key) }, ...res.facets.map((f) => ({ key: f, label: f, render: (x) => x[f] || h("span.muted", "—") }))], res.rows),
      h("p.small.muted", { style: "margin-top:8px" }, "The controlled facets, one row per dataset: the table a methods section or a data-availability statement needs."));
  } catch (e) { mount(body, errorNote(e)); }
}

// ---- setting a catalog up -----------------------------------------------------------------------
function setup(body, { scanDialog, draw }) {
  const text = h("textarea.input.mono", { rows: 7, placeholder: "key,target,organism,tissue,assay,projects,note\nchipA,/data/run1/chipA.gef,Mus musculus,brain,Stereo-seq,atlas,left hemisphere", "aria-label": "Sheet" });
  const path = h("input.input.mono", { placeholder: "or the path of a CSV or TSV under your folders" });
  const out = h("div");
  const roots = ((settings.get() || {}).roots || []);
  mount(body, h("div.cat-setup",
    h("div.panel.pad.stack", h("h3", "Scan your folders"),
      h("p.small", "The quickest start: every dataset under a folder is cataloged with what its headers say. Run it again any time; only files that changed are read again."),
      h("div.row", { style: "flex-wrap:wrap;gap:6px" }, roots.slice(0, 4).map((p) => h("button.btn.small", { title: p, onclick: () => scanDialog(p) }, icon("folder", 14), basename(p) || p)),
        h("button.btn.small.primary", { onclick: () => scanDialog() }, "Another folder"))),
    h("div.panel.pad.stack", h("h3", "Fill a sheet in"),
      h("p.small", "Download the catalog as a sheet, type organism, tissue, donor and the rest into its columns in a spreadsheet, and read it back. Rows are matched by their target; an empty cell changes nothing."),
      h("div.row", { style: "gap:6px" }, h("a.btn.small", { href: "/api/catalog/sheet", download: "" }, icon("download", 14), "CSV"), h("a.btn.small", { href: "/api/catalog/sheet?format=tsv", download: "" }, "TSV"))),
    h("div.panel.pad.stack", h("h3", "Keep the log small"),
      h("p.small", "The catalog is a log of every change. After many rescans it holds far more history than content. Compacting rewrites it as its current state; it reads the same afterwards, and the old log is kept beside it."),
      h("div.row", h("button.btn.small", { onclick: async (ev) => {
        const b = ev.currentTarget;
        b.disabled = true;
        try { const r = await api.post("/api/catalog/compact", {}); toast(`${int(r.events_before)} events (${bytes(r.before)}) are now ${int(r.events_after)} (${bytes(r.after)})`, "good", 6000); }
        catch (e) { showError(e); } finally { b.disabled = false; }
      } }, "Compact the catalog"))),
    h("div.panel.pad.stack", h("h3", "From a terminal"),
      h("pre.code", "python -m geminga.catalog scan ~/data --project atlas\npython -m geminga.catalog export sheet.csv\npython -m geminga.catalog import sheet.csv\npython -m geminga.catalog compact\npython -m geminga.metadata some.h5ad"))),
  h("div.section", h("h2", "Read a sheet"),
    h("p.small.muted", "Paste a sheet, or give its path. Columns: target (or path), key, organism, tissue, assay, disease, sample, donor, condition, platform, projects, accessions, url, tags, note. Lists use a semicolon. A sample sheet from a sequencing run works as it is if it has a path column."),
    h("div.stack", text, path,
      h("div.row", h("button.btn.primary", { onclick: async (ev) => {
        const b = ev.currentTarget;
        b.disabled = true;
        try {
          const rep = await api.post("/api/catalog/sheet", text.value.trim() ? { text: text.value } : { path: path.value.trim() });
          mount(out, h("div.note.good", h("p", `${int(rep.found)} rows: ${int(rep.added.length)} added, ${int(rep.updated.length)} updated.`)),
            rep.errors.length ? h("pre.code", rep.errors.slice(0, 40).map((e) => `${e.path}: ${e.error}`).join("\n")) : null);
        } catch (e) { mount(out, errorNote(e)); } finally { b.disabled = false; }
      } }, "Read it into the catalog")), out)));
  return draw;
}

export { int, basename, runJob };
