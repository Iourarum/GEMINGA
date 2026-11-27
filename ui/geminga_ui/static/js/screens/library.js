// The library: every region you pinned and everything else you flagged, its review status,
// what describing it found, where more data on it might be.

import { h, icon, mount, clear, debounce } from "../dom.js";
import { api } from "../api.js";
import { datasets } from "../state.js";
import { bytes, int, num, win, ago, when, basename, level } from "../format.js";
import { table, kv, errorNote, showError, toast, dialog, confirm, runJob, hbars, ostrip, statusMark, intentTag, STATUS_COLOR, menu } from "../components/ui.js";
import { go } from "../router.js";
import { openTarget } from "./open.js";

const STATUSES = ["open", "described", "searched", "in-review", "confirmed", "refuted", "resolved"];
const INTENTS = ["interesting", "double-check", "need-data", "compare", "candidate", "exclude"];
const KINDS = ["rect", "polygon", "interval", "column-range", "locus", "variant", "sequence", "genes", "cells"];

export async function render(root, r) {
  const state = { book: "library", status: new Set(), intent: "", kind: "", text: "", dataset: r.query.dataset || "" };
  let selected = r.params.sid || null;
  const listHost = h("div"), detailHost = h("aside.panel.pad.stack"), counts = h("div");
  const text = h("input.input", { placeholder: "Search names, notes, tags, genes", "aria-label": "Search" });
  const intent = h("select.select", { "aria-label": "Intent" }, h("option", { value: "" }, "any intent"), INTENTS.map((i) => h("option", { value: i }, i)));
  const kind = h("select.select", { "aria-label": "Kind" }, h("option", { value: "" }, "any kind"), KINDS.map((i) => h("option", { value: i }, i)));
  const book = h("select.select", { "aria-label": "Which book" }, h("option", { value: "library" }, "the library"), h("option", { value: "selections" }, "the explorer's selection book"));
  const statusChips = h("div.opchips", STATUSES.map((st) => {
    const b = h("button", { type: "button", "aria-pressed": "false" }, st);
    b.addEventListener("click", () => { if (state.status.has(st)) state.status.delete(st); else state.status.add(st); b.setAttribute("aria-pressed", String(state.status.has(st))); load(); });
    return b;
  }));
  mount(root, h("section.screen.wide",
    h("div.screen-head", h("h1", "Library"),
      h("button.btn", { onclick: () => flagDialog(load) }, icon("plus", 14), "Flag something"),
      h("button.btn", { onclick: (e) => menu(e.currentTarget, [
        { label: "Regions as GeoJSON", run: () => api.download("/api/library/export", { format: "geojson", book: state.book, dataset: state.dataset || undefined }) },
        { label: "Loci and variants as BED", run: () => api.download("/api/library/export", { format: "bed" }) },
        { label: "Dispatch file (for other tools)", run: () => api.download("/api/library/export", { format: "dispatch", book: state.book }) }]) }, icon("download", 14), "Export"),
      h("p.sub", "Regions are pinned on a map; loci, variants, sequences, genes and cells are flagged here. Each moves from open to described and searched, then through your review.")),
    counts,
    h("div.jfilters", { style: { gridTemplateColumns: "minmax(0,2fr) repeat(3, minmax(0,1fr))" } }, h("label.field", h("span", "Search"), text), h("label.field", h("span", "Intent"), intent), h("label.field", h("span", "Kind"), kind), h("label.field", h("span", "Book"), book)),
    statusChips,
    state.dataset ? h("p.small", "Only records on one dataset. ", h("a", { href: "#/library" }, "Show all")) : null,
    h("div.lib-grid", listHost, detailHost)));

  let rows = [];
  async function load() {
    state.text = text.value.trim();
    try {
      const q = await api.get("/api/library", { book: book.value, status: state.status.size ? [...state.status] : undefined, intent: intent.value || undefined,
        kind: kind.value || undefined, text: state.text || undefined, dataset: state.dataset || undefined });
      state.book = q.book;
      rows = q.records;
      mount(counts, h("div.section", ostrip(STATUSES.map((st) => ({ label: st, n: q.by_status[st] || 0, color: STATUS_COLOR[st] })))));
      drawList();
      if (selected) show(selected);
      else mount(detailHost, h("p.muted", "Choose a record."), h("p.small.muted", `${int(q.n)} records in ${basename(q.path)}.`));
    } catch (e) { mount(listHost, errorNote(e)); }
  }
  function drawList() {
    mount(listHost, table([
      { key: "name", label: "Name", render: (s) => h("b", s.name) },
      { key: "kind", label: "Kind" },
      { key: "intent", label: "Why", render: (s) => intentTag(s.intent) },
      { key: "status", label: "Status", render: (s) => statusMark(s.status) },
      { key: "dataset", label: "On", render: (s) => (s.dataset && s.dataset.path ? h("span", { title: s.dataset.path }, basename(s.dataset.path)) : "—"), sort: (s) => (s.dataset && s.dataset.path) || "" },
      { key: "updated", label: "Changed", render: (s) => ago(s.updated || s.created), sort: (s) => s.updated || s.created },
    ], rows, { onRow: (s) => { selected = s.id; history.replaceState(null, "", `#/library/${s.id}`); show(s.id); drawList(); }, selected: (s) => s.id === selected,
      empty: "No records match. Pin a region on a map, or flag a locus, a gene list or a sequence." }));
  }

  async function show(id) {
    try {
      const s = await api.get(`/api/library/${id}`, { book: state.book });
      mount(detailHost, recordView(s, { reload: load, reselect: show }));
    } catch (e) { mount(detailHost, errorNote(e)); }
  }

  text.addEventListener("input", debounce(load, 250));
  for (const el of [intent, kind, book]) el.addEventListener("change", load);
  await load();
  return { update: (nr) => { if (nr.params.sid && nr.params.sid !== selected) { selected = nr.params.sid; show(selected); drawList(); } } };
}

function recordView(s, { reload, reselect }) {
  const g = s.geometry || {};
  const summ = s.summary || {};
  const enriched = summ.enriched || [];
  const lib = s.source === "library";
  const open = (datasets.get() || []).find((d) => d.key && s.dataset && d.key === s.dataset.key);
  const act = (label, fn, opts = {}) => {
    const b = h(`button.btn.small${opts.primary ? ".primary" : ""}${opts.danger ? ".danger" : ""}`, label);
    b.addEventListener("click", () => fn(b));
    return b;
  };
  const describeBtn = act("Describe", async (b) => {
    try { await runJob(b, () => api.post(`/api/library/${s.id}/describe`)); toast("Described", "good"); reselect(s.id); reload(); }
    catch (e) { if (e.body && e.body.kind === "needs-dataset" && s.dataset.path) offerOpen(s); }
  });
  const similarBtn = ["rect", "polygon", "interval", "column-range"].includes(s.kind) ? act("More like this", async (b) => {
    try { const r = await runJob(b, () => api.post(`/api/library/${s.id}/similar`, { k: 6 })); toast(`${r.candidates.length} candidates added`, "good"); reload(); }
    catch (e) { if (e.body && e.body.kind === "needs-dataset") offerOpen(s); }
  }) : null;
  const leadsBtn = act("Find leads", async (b) => {
    const online = await confirm("Search online too?", "Leads always check your open datasets. Searching online also queries public repositories (GEO, ENA, and similar) with the record's genes and sends those gene names to them.", "Search online");
    try { await runJob(b, () => api.post(`/api/library/${s.id}/leads`, { online })); reselect(s.id); }
    catch { /* shown */ }
  });
  const setStatus = async (st) => {
    try { await api.post(`/api/library/${s.id}/status`, { status: st }); reselect(s.id); reload(); }
    catch (e) { showError(e); }
  };
  const nameIn = h("input.input", { value: s.name, "aria-label": "Name" });
  const noteIn = h("textarea.input", { "aria-label": "Note" }, s.note || "");
  const intentIn = h("select.select", { "aria-label": "Intent" }, INTENTS.map((i) => h("option", { value: i, selected: i === s.intent }, i)));
  const save = async () => {
    try { await api.patch(`/api/library/${s.id}`, { name: nameIn.value.trim(), note: noteIn.value, intent: intentIn.value }); toast("Saved", "good"); reload(); }
    catch (e) { showError(e); }
  };
  return h("div.stack",
    h("div.record-head", h("h2", s.name), statusMark(s.status), intentTag(s.intent)),
    kv([["Kind", s.kind], ["Where", ["rect", "polygon", "interval", "column-range"].includes(s.kind) ? h("span.mono.small", win(s.bounds)) : geomText(s)],
      s.dataset && s.dataset.path ? ["Dataset", h("span.mono.small", s.dataset.path)] : null,
      s.level && Object.keys(s.level).length ? ["Level", level(s.level)] : null,
      s.genes && s.genes.length ? ["Genes", h("span.mono.small", s.genes.slice(0, 30).join(" "))] : null,
      s.tags && s.tags.length ? ["Tags", s.tags.join(", ")] : null,
      s.parent ? ["Found from", h("a", { href: `#/library/${s.parent}` }, s.parent)] : null,
      s.score !== null && s.score !== undefined ? ["Similarity", num(s.score)] : null,
      ["Created", when(s.created)], ["Record", h("span.mono.small", s.id)]], true),
    h("div.row.tight",
      open && ["rect", "polygon"].includes(s.kind) ? h("a.btn.small", { href: `#/d/${open.id}/map?window=${pad(s.bounds).join(",")}` }, icon("map", 14), "Show on the map") : null,
      !open && s.dataset && s.dataset.path ? h("button.btn.small", { onclick: () => openTarget(s.dataset.path) }, "Open its dataset") : null,
      describeBtn, similarBtn, leadsBtn),
    lib ? h("div", h("p.small.ink2", "Review"), h("div.row.tight",
      ["in-review", "confirmed", "refuted", "resolved", "open"].filter((x) => x !== s.status).map((st) => h("button.btn.small", { onclick: () => setStatus(st) }, st === "open" ? "Reopen" : st)))) : h("p.small.muted", "Review statuses live in the library."),
    enriched.length ? h("div", h("h3", "Enriched here"), h("p.small.muted", "Genes over-represented inside the region against the whole section."),
      hbars(enriched.slice(0, 12).map((x) => ({ label: x.gene, value: x.fold || x.log2fc || x.score || 0 })), { fmt: num })) : null,
    Object.keys(summ).filter((k) => !["enriched", "leads_checked"].includes(k)).length ? h("details", h("summary.small", "Everything describing found"), h("pre.code", JSON.stringify(summ, null, 2).slice(0, 6000))) : null,
    s.leads && s.leads.length ? h("div", h("h3", "Leads"), h("ul.small", s.leads.slice(0, 30).map((l) => h("li",
      l.url ? h("a", { href: l.url, target: "_blank", rel: "noopener noreferrer" }, l.title || l.url) : (l.path || l.title || JSON.stringify(l)),
      l.source ? h("span.muted", ` ${l.source}`) : null, l.result_count !== undefined ? h("span.muted", ` (${l.result_count} found)`) : null)))) : null,
    h("details", h("summary.small", "Edit"), h("div.stack", { style: { marginTop: "8px" } },
      h("label.field", h("span", "Name"), nameIn), h("label.field", h("span", "Why"), intentIn), h("label.field", h("span", "Note"), noteIn),
      h("div.row", h("button.btn.small.primary", { onclick: save }, "Save"),
        h("button.btn.small.danger", { onclick: async () => { if (await confirm(`Remove ${s.name}?`, "The record leaves every list. The log keeps its history.", "Remove", true)) { await api.del(`/api/library/${s.id}`, { book: s.source }); go("/library"); reload(); } } }, "Remove")))),
    s.history && s.history.length ? h("div", h("h3", "History"), h("ul.history", s.history.map((x) => h("li", h("span.muted", when(x.ts)), h("span", `${x.from} → ${x.status}${x.by ? ` by ${x.by}` : ""}${x.note ? `: ${x.note}` : ""}`))))) : null,
    s.related && s.related.length ? h("div", h("h3", "Related"), h("ul.small", s.related.map((x) => h("li", h("a", { href: `#/library/${x.id}` }, x.name), h("span.muted", ` ${x.kind}, ${x.why.join(", ")}`))))) : null);
}

function pad(b) {
  const w = b[1] - b[0], hh = b[3] - b[2];
  return [b[0] - w * 0.25, b[1] + w * 0.25, b[2] - hh * 0.25, b[3] + hh * 0.25].map((v) => Math.round(v));
}

function geomText(s) {
  const g = s.geometry || {};
  if (s.kind === "locus" || s.kind === "variant") return h("span.mono.small", `${g.chrom || "?"}:${g.start ?? "?"}-${g.end ?? "?"} (${g.build || "?"})${g.ref ? ` ${g.ref}>${g.alt}` : ""}${g.rsid ? ` ${g.rsid}` : ""}`);
  if (s.kind === "sequence") return `${int(g.length || 0)} bases`;
  if (s.kind === "genes") return `${int((g.genes || []).length)} genes`;
  if (s.kind === "cells") return `${int(g.n || 0)} cells`;
  return "—";
}

async function offerOpen(s) {
  if (await confirm("Open its dataset?", `Describing this record reads ${basename(s.dataset.path)}, which is not open.`, "Open it")) openTarget(s.dataset.path);
}

function flagDialog(done) {
  const kind = h("select.select", ["locus", "variant", "genes", "sequence", "cells"].map((k) => h("option", { value: k }, k)));
  const fields = h("div.stack");
  const name = h("input.input", { placeholder: "a name (optional)" });
  const intent = h("select.select", INTENTS.filter((i) => i !== "candidate").map((i) => h("option", { value: i, selected: i === "double-check" }, i)));
  const note = h("textarea.input", { placeholder: "why (optional)" });
  const err = h("div");
  const inputs = {};
  const F = (key, label, attrs = {}) => { inputs[key] = h(attrs.area ? "textarea.input.mono" : "input.input.mono", attrs); return h("label.field", h("span", label), inputs[key]); };
  function drawFields() {
    for (const k of Object.keys(inputs)) delete inputs[k];
    const k = kind.value;
    mount(fields,
      k === "locus" ? [F("locus", "Locus", { placeholder: "chr17:7,668,402-7,687,550 or TP53" }), F("build", "Build", { value: "GRCh38" }), F("genes", "Genes (optional)")] :
        k === "variant" ? [F("rsid", "rsID (or position below)", { placeholder: "rs28934578" }), h("div.form-grid", F("chrom", "Chromosome"), F("pos", "Position"), F("ref", "Ref"), F("alt", "Alt")), F("build", "Build", { value: "GRCh38" })] :
          k === "genes" ? [F("genes", "Genes", { placeholder: "GFAP, OLIG2, SOX2", area: true }), F("organism", "Organism", { value: "Homo sapiens" })] :
            k === "sequence" ? [F("sequence", "Sequence", { placeholder: "ACGT…", area: true }), F("genes", "Genes (optional)")] :
              [F("barcodes", "Barcodes", { placeholder: "one per line or comma-separated", area: true }), F("genes", "Genes (optional)")]);
  }
  kind.addEventListener("change", drawFields);
  drawFields();
  dialog({ title: "Flag something", body: h("div.stack", h("label.field", h("span", "What"), kind), fields, h("label.field", h("span", "Name"), name),
    h("label.field", h("span", "Why"), intent), h("label.field", h("span", "Note"), note), err),
  actions: [{ label: "Cancel" }, { label: "Flag", primary: true, run: async () => {
    const body = { kind: kind.value, name: name.value.trim() || undefined, intent: intent.value, note: note.value.trim() };
    for (const [k, el] of Object.entries(inputs)) {
      const v = el.value.trim();
      if (!v) continue;
      body[k] = ["genes", "barcodes"].includes(k) ? v.split(/[\s,;]+/).filter(Boolean) : v;
    }
    try { const rec = await api.post("/api/library/flag", body); toast(`Flagged ${rec.name}`, "good"); go(`/library/${rec.id}`); done(); return true; }
    catch (e) { mount(err, errorNote(e)); return false; }
  } }] });
}

export { bytes, clear };
