// The journal: every piece GEMINGA streamed or investigated, by any process, searchable by
// text, dataset, operation, window, gene and time — and any piece can be reopened where it was.

import { h, icon, mount, clear, debounce } from "../dom.js";
import { api, on } from "../api.js";
import { datasets } from "../state.js";
import { bytes, int, win, level, ago, when, secs, basename } from "../format.js";
import { table, tabs, kv, errorNote, showError, toast, kindChip, runJob, copyButton } from "../components/ui.js";
import { heatmap } from "../charts/heat.js";
import { go } from "../router.js";
import { openTarget } from "./open.js";
import { goPlace, reopen } from "../nav.js";

const OPS = ["open", "load", "chunks", "overview", "read_window", "rasterize", "select", "similar", "note"];
const SINCE = [["any time", null], ["the last hour", 3600], ["today", 86400], ["this week", 7 * 86400], ["this month", 30 * 86400]];

export async function render(root, r) {
  let tab = r.query.tab || "search";
  const body = h("div");
  mount(root, h("section.screen.wide",
    h("div.screen-head", h("h1", "Journal"),
      h("p.sub", "One line per piece read: the file, its exact window and level, the genes in force, what asked for it. Written by this interface, your notebooks and scripts alike.")),
    tabs([{ id: "search", label: "Search" }, { id: "datasets", label: "Datasets" }, { id: "grep", label: "Raw lines" }, { id: "format", label: "Format" }],
      (t) => { tab = t; draw(); }, tab),
    body));
  let cleanup = null;
  function draw() {
    if (cleanup) cleanup();
    cleanup = null;
    clear(body);
    if (tab === "search") cleanup = search(body, r.query);
    else if (tab === "datasets") trails(body);
    else if (tab === "grep") grep(body);
    else format(body);
  }
  draw();
  return { cleanup: () => cleanup && cleanup() };
}

function search(body, query) {
  const text = h("input.input", { placeholder: "a gene, a path, a selection id, a tag, a note…", value: query.q || "", "aria-label": "Search text" });
  const regex = h("input", { type: "checkbox" });
  const dsSel = h("select.select", { "aria-label": "Dataset" }, h("option", { value: "" }, "every dataset"));
  const since = h("select.select", { "aria-label": "Since" }, SINCE.map(([l, v], i) => h("option", { value: i }, l)));
  const genes = h("input.input.mono", { placeholder: "genes, comma-separated", "aria-label": "Genes" });
  const opsOn = new Set();
  const chips = h("div.opchips", OPS.map((op) => {
    const b = h("button", { type: "button", "aria-pressed": "false" }, op);
    b.addEventListener("click", () => { if (opsOn.has(op)) opsOn.delete(op); else opsOn.add(op); b.setAttribute("aria-pressed", String(opsOn.has(op))); run(); });
    return b;
  }));
  const info = h("div.engine");
  const results = h("div");
  mount(body,
    h("div.jfilters",
      h("label.field", h("span", "Text"), text),
      h("label.field", h("span", "Dataset"), dsSel),
      h("label.field", h("span", "When"), since),
      h("label.field", h("span", "Genes (all of them)"), genes),
      h("label.check", { style: { paddingBottom: "6px" } }, regex, "Regex")),
    chips, info, results);

  (async () => {
    try {
      const t = await api.get("/api/journal/datasets");
      for (const d of t.datasets) dsSel.append(h("option", { value: d.key }, `${d.name} (${int(d.n)})`));
      if (query.dataset) {
        const ds = (datasets.get() || []).find((x) => x.id === query.dataset);
        const key = ds ? ds.key : query.dataset;
        if (key) dsSel.value = key;
      }
      run();
    } catch (e) { mount(results, errorNote(e)); }
  })();

  let last = [];
  async function run() {
    const params = { text: text.value.trim() || undefined, regex: regex.checked ? 1 : undefined, dataset: dsSel.value || undefined,
      op: opsOn.size ? [...opsOn] : undefined, genes: genes.value.trim() || undefined, limit: 500 };
    const s = SINCE[Number(since.value)][1];
    if (s) params.since = Date.now() / 1000 - s;
    try {
      const r = await api.get("/api/journal", params);
      last = r.entries;
      info.textContent = `${int(r.n)} record${r.n === 1 ? "" : "s"} in ${secs(r.seconds)}, searched with ${r.engine}${r.truncated ? "; the newest 500 are shown" : ""}.`;
      drawTable();
    } catch (e) { mount(results, errorNote(e)); }
  }
  function drawTable(fresh = new Set()) {
    if (!last.length) { mount(results, h("div.empty", h("h3", "Nothing matches"), h("p", "Loosen a filter, or read something: every window you load is written here."))); return; }
    const t = table([
      { key: "t", label: "When", render: (e) => h("span", { title: when(e.t) }, ago(e.t)), sort: (e) => e.t },
      { key: "op", label: "Op" },
      { key: "name", label: "Dataset", render: (e) => h("span", { title: e.dataset.path }, e.name) },
      { key: "window", label: "Window", render: (e) => h("span.mono.small", win(e.window)) },
      { key: "level", label: "Level", render: (e) => level(e.level) },
      { key: "units", label: "Units", num: true, render: (e) => `${int(e.units)}${e.unit ? " " + e.unit : ""}` },
      { key: "bytes", label: "Bytes", num: true, render: (e) => bytes(e.bytes) },
      { key: "via", label: "Via", render: (e) => e.via || "—" },
      { key: "act", label: "", sort: false, render: (e) => (e.op !== "open" && e.window ? h("button.btn.small", { onclick: (ev) => { ev.stopPropagation(); replay(e); } }, "Reopen here") : null) },
    ], last, { rowKey: (e) => String(e.line), onRow: (e) => detail(e) });
    for (const tr of t.querySelectorAll("tbody tr")) if (fresh.has(tr.dataset.key)) tr.classList.add("fresh");
    mount(results, t);
  }
  const rerun = debounce(run, 250);
  for (const el of [text, genes]) el.addEventListener("input", rerun);
  for (const el of [regex, dsSel, since]) el.addEventListener("change", run);

  // new records from any process arrive on the event stream
  const off = on("journal", (msg) => {
    const filtered = text.value.trim() || dsSel.value || opsOn.size || genes.value.trim() || Number(since.value);
    if (filtered) { rerun(); return; }
    const fresh = new Set(msg.entries.map((e) => String(e.line)));
    last = [...msg.entries.map((e) => ({ ...e, name: basename(e.dataset.path) })).reverse(), ...last].slice(0, 500);
    info.textContent = `${int(last.length)} most recent records; new ones appear as they are written.`;
    drawTable(fresh);
  });
  return () => off();
}

function detail(e) {
  import("../components/ui.js").then(({ dialog }) => dialog({ title: `${e.op} ${e.name}`, wide: true, body: h("div.stack",
    kv([["When", when(e.t)], ["Dataset", h("span.mono.small", e.dataset.path)], ["Key", h("span.mono.small", e.dataset.key)], ["Window", h("span.mono.small", win(e.window))],
      ["Level", level(e.level)], ["Units", `${int(e.units)} ${e.unit}`], ["Bytes", bytes(e.bytes)], ["Time", secs(e.seconds)], ["Via", e.via || "—"],
      e.selection ? ["Selection", h("a", { href: `#/library/${e.selection}` }, e.selection)] : null,
      e.genes ? ["Genes", h("span.mono.small", e.genes.slice(0, 60).join(" ") + (e.genes.length > 60 ? ` … (${e.genes.length})` : ""))] : null,
      e.tags && e.tags.length ? ["Tags", e.tags.join(", ")] : null, e.note ? ["Note", e.note] : null,
      ["Process", `${e.host} pid ${e.pid}, session ${e.session}`], ["Line", int(e.line)]]),
    h("details", h("summary.small", "The record as written"), h("pre.code", JSON.stringify({ ...e, name: undefined, line: undefined }, null, 2)))),
  actions: e.op !== "open" && e.window ? [{ label: "Close" }, { label: "Reopen here", primary: true, run: () => replay(e) }] : [{ label: "Close" }] }));
}

async function replay(e, force = false) {
  try {
    const r = await api.post("/api/journal/replay", { line: e.line, force });
    toast(`Reopened ${r.dataset.name} at ${win(r.window)}`, "good");
    goPlace(r.dataset.id, r.dataset.family, r.place || {});
  } catch (err) {
    if (err.kind === "fingerprint") {
      const { confirm } = await import("../components/ui.js");
      if (await confirm("Not the same file", err.message + " Open it anyway?", "Open anyway")) replay(e, true);
    } else showError(err, "Reopen");
  }
}

async function trails(body) {
  const list = h("div"), side = h("div");
  mount(body, h("div.split", list, h("aside.panel.pad.stack", side)));
  mount(side, h("p.muted", "Choose a dataset to see where you have looked."));
  try {
    const r = await api.get("/api/journal/datasets");
    if (!r.datasets.length) { mount(list, h("div.empty", h("p", "The journal is empty."))); return; }
    mount(list, table([
      { key: "name", label: "Dataset", render: (d) => h("span", { title: d.path }, d.name) },
      { key: "kind", label: "Kind", render: (d) => kindChip(d.file_kind || d.kind) },
      { key: "n", label: "Pieces", num: true, render: (d) => int(d.n) },
      { key: "bytes", label: "Streamed", num: true, render: (d) => bytes(d.bytes) },
      { key: "sessions", label: "Sittings", num: true, render: (d) => int(d.sessions) },
      { key: "last", label: "Last", render: (d) => ago(d.last), sort: (d) => d.last },
    ], r.datasets, { onRow: (d) => show(d) }));
  } catch (e) { mount(list, errorNote(e)); }

  async function show(d) {
    mount(side, h("h2", d.name),
      kv([["Path", h("span.mono.small", d.path)], ["First", when(d.first)], ["Last", when(d.last)], ["Pieces", int(d.n)], ["Streamed", bytes(d.bytes)],
        ["Levels", d.levels.map((lv) => lv.map(([k, v]) => `${k} ${v}`).join(", ")).join("; ") || "—"],
        ["Operations", Object.entries(d.ops).map(([k, v]) => `${k} ${v}`).join(", ")],
        d.genes.length ? ["Gene filters", h("span.mono.small", d.genes.slice(0, 30).join(" "))] : null, ["Union of windows", h("span.mono.small", win(d.bbox))]], true),
      h("div.row", d.open_as ? h("button.btn.small", { onclick: () => reopen({ key: d.key, path: d.path, open_as: d.open_as }).catch(showError) }, "Go to it")
        : h("button.btn.small.primary", { disabled: !d.exists, title: d.exists ? "Open it at the last place it was looked at" : "not on this machine", onclick: () => reopen({ key: d.key, path: d.path }).catch(showError) }, "Reopen where you were"),
        !d.open_as && d.exists ? h("button.btn.small", { onclick: () => openTarget(d.path) }, "Open…") : null,
        h("a.btn.small.quiet", { href: `#/journal?dataset=${d.key}` }, "Its records")));
    if (d.bbox && d.bbox.length === 4) {
      try {
        const f = await api.frame("/api/journal/coverage", { dataset: d.key, shape: 200 });
        side.append(h("h3", "Where you have looked"), heatmap(f.arrays.coverage.data, 200, 200, { label: "times streamed", log: false, height: 260, extent: f.meta.extent }),
          h("p.small.muted", `${(f.meta.seen_fraction * 100).toFixed(1)}% of the union of windows has been streamed at least once.`));
      } catch { /* not 2-D */ }
    }
  }
}

function grep(body) {
  const pat = h("input.input.mono", { placeholder: "a pattern, as you would give rg", "aria-label": "Pattern" });
  const regex = h("input", { type: "checkbox" });
  const out = h("div");
  const idxBtn = h("button.btn.small", "Build the index");
  idxBtn.addEventListener("click", async () => { try { const r = await runJob(idxBtn, () => api.post("/api/journal/index")); toast(`Indexed in ${secs(r.seconds)}; searches now use ${r.engine}`, "good"); } catch { /* shown */ } });
  const run = debounce(async () => {
    const p = pat.value.trim();
    if (!p) { clear(out); return; }
    try {
      const r = await api.get("/api/journal/grep", { pattern: p, regex: regex.checked ? 1 : undefined, limit: 400 });
      const rx = regex.checked ? safeRx(p) : new RegExp(p.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");
      mount(out, h("p.engine", `${int(r.n)} line${r.n === 1 ? "" : "s"} in ${secs(r.seconds)} with ${r.engine}${r.truncated ? "; the first 400 are shown" : ""}.`),
        h("div.panel.pad", { style: { maxHeight: "60vh", overflow: "auto" } }, r.lines.map((l) => h("div.grepline", h("span.muted", `${l.line}: `), ...mark(l.text, rx)))));
    } catch (e) { mount(out, errorNote(e)); }
  }, 250);
  pat.addEventListener("input", run);
  regex.addEventListener("change", run);
  mount(body, h("div.row", h("div.grow", pat), h("label.check", regex, "Regex"), idxBtn),
    h("p.small.muted", "The same lines `rg -n` would print, through the fastest engine here: the trigram index when built, else ripgrep, grep, or Python."), out);
}

function safeRx(p) { try { return new RegExp(p, "gi"); } catch { return null; } }
function mark(text, rx) {
  if (!rx) return [text];
  const out = [];
  let last = 0;
  for (const m of text.matchAll(rx)) {
    if (!m[0]) break;
    out.push(text.slice(last, m.index), h("mark", m[0]));
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

async function format(body) {
  try {
    const s = await api.get("/api/journal/schema");
    mount(body, h("div.stack",
      kv([["File", h("span.mono.small", s.path)], ["Schema", s.schema], ["Recording", s.recording ? "on" : "off (Settings)"], ["Search engine", s.engine], ["Index", h("span.mono.small", s.index)]]),
      h("div.row", h("button.btn", { onclick: () => api.download("/api/journal/export") }, icon("download", 14), "Export as Parquet"), copyButton(s.path, "Copy the path")),
      h("p.small.muted", "One JSON object per line. Other tools read these fields; unknown fields are ignored, missing ones default."),
      table([{ key: "k", label: "Field", mono: true }, { key: "type", label: "Type" }, { key: "meaning", label: "Meaning", sort: false }],
        Object.entries(s.fields).map(([k, v]) => ({ k, ...v })), { sortable: false }),
      h("p.small", "Operations: ", h("span.mono", s.ops.join(", ")))));
  } catch (e) { mount(body, errorNote(e)); }
}
