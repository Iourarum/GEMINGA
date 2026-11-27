// Inventory: a sheet of the datasets a project wants — given from this computer or from a folder
// of yours — where each one is (here, one fetch away, behind approval, nowhere), what getting the
// rest would cost, which genes they cover, and a look through them one by one, with a look
// inside each that is here.

import { h, icon, mount, clear } from "../dom.js";
import { api, waitJob } from "../api.js";
import { hello } from "../state.js";
import { bytes, int, basename, ago } from "../format.js";
import { table, kv, errorNote, showError, toast, runJob, tabs, ostrip, RESOLUTION, confirm, dialog } from "../components/ui.js";
import { peekView, peekHref } from "../components/peekview.js";
import { setScreenCommands, typing } from "../actions.js";

const SHEET_RX = /\.(xlsx|xlsm|csv|tsv|txt)$/i;
// an uploaded sheet is kept as 20261029-180331-name.xlsx: show the name it came with
const sheetName = (x) => basename(String(x || "")).replace(/^\d{8}-\d{6}-/, "");

export async function render(root, r) {
  let sheetPath = r.query.path || "";
  let tab = r.query.piece ? "look" : "pieces";
  let current = r.query.piece || null;
  let st = null;

  // ---- giving the sheet -------------------------------------------------------------------
  const fileInput = h("input", { type: "file", accept: ".xlsx,.xlsm,.csv,.tsv,.txt", hidden: true });
  const drop = h("div.inv-drop", { tabIndex: 0, role: "button", "aria-label": "Choose a sheet from this computer" },
    icon("download", 22), h("div", h("b", "Drop an Excel or CSV sheet here"), h("span.small.muted", " or choose one from this computer")));
  const pathInput = h("input.input.mono", { value: sheetPath, placeholder: "or a sheet in one of your folders: /path/to/datasets.xlsx", "aria-label": "Sheet on the server" });
  const sheetSel = h("select.select", { "aria-label": "Sheet" }, h("option", { value: "" }, "the tab with the most accessions"));
  const attachPaths = h("input", { type: "checkbox", checked: true });
  const readBtn = h("button.btn.primary", "Read the sheet");
  const chosen = h("div.small.inv-chosen");
  const recentHost = h("div");
  const stateHost = h("div");

  mount(root, h("section.screen.wide",
    h("div.screen-head", h("h1", "Inventory"),
      h("p.sub", "A sheet of the datasets you want — titles, assays, accessions, paths, genes. See where each one is without moving a byte, then look through them one by one.")),
    h("div.section.panel.pad.stack.inv-give",
      h("div.inv-give-grid", drop, h("div.stack", pathInput, h("div.row", h("div.grow", sheetSel), readBtn))),
      chosen,
      h("label.check", attachPaths, "Files and folders the sheet names that are in your folders count as here"),
      h("p.small.muted", "Accessions (GSE, SRR, PRJNA, E-MTAB, CNP, DOIs and more) are found in any cell. Several sheets can be read into one inventory."),
      recentHost, fileInput),
    stateHost));

  drop.addEventListener("click", () => fileInput.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files && e.dataTransfer.files[0]; if (f) send(f); });
  fileInput.addEventListener("change", () => { const f = fileInput.files && fileInput.files[0]; if (f) send(f); fileInput.value = ""; });

  async function send(file) {
    if (!SHEET_RX.test(file.name)) { toast(`${file.name} is not a sheet: give an .xlsx, .csv or .tsv`, "warn"); return; }
    if (file.size > 32 * 1024 * 1024) { toast("Sheets over 32 MB are too large to send; put it in one of your folders instead.", "warn"); return; }
    mount(chosen, h("span.muted", `Sending ${file.name}…`));
    try {
      const res = await fetch(`/api/inventory/upload?name=${encodeURIComponent(file.name)}`, {
        method: "POST", credentials: "same-origin", body: await file.arrayBuffer(),
        headers: { "X-Geminga-UI": "1", "Content-Type": "application/octet-stream" } });
      const out = await res.json();
      if (!res.ok) throw Object.assign(new Error(out.error || `HTTP ${res.status}`), { status: res.status, body: out });
      choose(out.path, out.name, out.sheets);
      drawRecent();
    } catch (e) { mount(chosen, errorNote(e)); }
  }

  function choose(path, name, sheets) {
    sheetPath = path;
    pathInput.value = "";
    mount(chosen, icon("check", 14), h("span", ` ${name || basename(path)}`, h("span.muted", sheets && sheets.length ? `, ${sheets.length} tab${sheets.length === 1 ? "" : "s"}` : "")),
      " ", h("a.small", { href: peekHref(path), title: "Its first rows, as they are" }, "look at it as it is"));
    fillSheets(sheets || []);
  }

  function fillSheets(list) {
    clear(sheetSel);
    sheetSel.append(h("option", { value: "" }, "the tab with the most accessions"));
    for (const s of list) sheetSel.append(h("option", { value: s.name }, `${s.name} (${int(s.rows)} rows)`));
  }

  async function loadSheets() {
    const p = pathInput.value.trim();
    if (!p) return;
    sheetPath = p;
    mount(chosen, h("span.mono", p));
    fillSheets([]);
    if (!/\.xlsm?$/i.test(p)) return;
    try { const res = await api.get("/api/inventory/sheets", { path: p }); fillSheets(res.sheets); } catch (e) { showError(e); }
  }
  pathInput.addEventListener("change", loadSheets);

  async function drawRecent() {
    try {
      const u = await api.get("/api/inventory/uploads");
      if (!u.uploads.length) { clear(recentHost); return; }
      mount(recentHost, h("details.inv-recent", h("summary.small", `Sheets sent before (${u.uploads.length})`),
        h("ul", u.uploads.slice(0, 12).map((x) => h("li", h("button.linklike", { type: "button", onclick: async () => {
          let sheets = [];
          if (/\.xlsm?$/i.test(x.name)) { try { sheets = (await api.get("/api/inventory/sheets", { path: x.path })).sheets; } catch (e) { showError(e); } }
          choose(x.path, x.name, sheets);
        } }, x.name), h("span.small.muted", ` ${bytes(x.size)}, ${ago(x.mtime)}`))))));
    } catch { clear(recentHost); }
  }

  readBtn.addEventListener("click", async () => {
    if (pathInput.value.trim() && pathInput.value.trim() !== sheetPath) await loadSheets();
    if (!sheetPath) { toast("Choose a sheet first: drop one here, or give its path.", "info"); return; }
    try {
      const res = await runJob(readBtn, () => api.post("/api/inventory/describe", { path: sheetPath, sheet: sheetSel.value || undefined, attach_paths: attachPaths.checked }));
      const att = (res.attached || []).length;
      toast(`${res.added} datasets read${att ? `; ${att} found in your folders` : ""}`, "good", 5000);
      st = res;
      if (res.ids && res.ids.length) { current = res.ids[0]; }
      drawState();
    } catch { /* shown */ }
  });

  async function refresh() { try { st = await api.get("/api/inventory"); drawState(); } catch (e) { mount(stateHost, errorNote(e)); } }

  // ---- the inventory --------------------------------------------------------------------
  function drawState() {
    if (!st || !st.n) { mount(stateHost, h("div.empty", h("h3", "No datasets yet"), h("p", "Give a sheet above."))); return; }
    const rep = st.report || {};
    const by = rep.by_status || {};
    const body = h("div");
    mount(stateHost,
      h("div.section", h("div.section-head", h("h2", `${int(st.n)} datasets`),
        h("button.btn.small", { onclick: () => resolveDialog(refresh) }, "Resolve"),
        h("button.btn.small", { onclick: async () => { try { const x = await api.post("/api/inventory/annotate", {}); toast(`${x.annotated} written to the catalog; holes flagged in the library`, "good"); } catch (err) { showError(err); } } }, "Write to catalog and library"),
        h("button.btn.small", { onclick: () => api.download("/api/inventory/export") }, icon("download", 14), "CSV"),
        h("button.btn.small.quiet.danger", { onclick: async () => { if (await confirm("Start over?", "The datasets read so far are forgotten (the catalog and library keep anything written to them).", "Start over", true)) { await api.del("/api/inventory"); current = null; refresh(); } } }, "Start over")),
        ostrip(RESOLUTION.map((s) => ({ label: s.label, n: by[s.id] || 0, color: s.color, hollow: s.hollow }))),
        kv([["Here", bytes(rep.local_bytes || 0)], ["To fetch (sizes known)", `${bytes(rep.fetch_bytes_known || 0)} for ${int(rep.fetch_sizes_known || 0)} datasets`],
          ["Egress cost", rep.fetch_cost_usd ? `about $${rep.fetch_cost_usd.toFixed(2)}${rep.fetch_cost_unknown ? `, ${rep.fetch_cost_unknown} not priced yet` : ""}` : rep.fetch_cost_unknown ? `${rep.fetch_cost_unknown} metered routes not priced yet` : "none"],
          rep.needs_tools && rep.needs_tools.length ? ["Tools needed", rep.needs_tools.join(", ")] : null,
          rep.controlled_via && rep.controlled_via.length ? ["Approval through", rep.controlled_via.join(", ")] : null,
          ["Read from", st.sources.map(sheetName).join(", ")]], true)),
      tabs([{ id: "pieces", label: "Datasets" }, { id: "look", label: "Look through" }, { id: "coverage", label: "Gene coverage" }], (t) => { tab = t; drawTab(body); }, tab),
      body);
    drawTab(body);
  }

  function drawTab(body) {
    if (tab === "coverage") return coverage(body);
    if (tab === "look") return lookThrough(body);
    const status = Object.fromEntries(RESOLUTION.map((s) => [s.id, s]));
    mount(body, table([
      { key: "piece", label: "Dataset", render: (p) => h("b.mono.small", p.piece) },
      { key: "title", label: "Title", render: (p) => h("span", { title: p.title }, (p.title || "").slice(0, 80)) },
      { key: "assay", label: "Assay" },
      { key: "status", label: "Where", render: (p) => statusMark(status, p.status), sort: (p) => RESOLUTION.findIndex((s) => s.id === p.status) },
      { key: "accessions", label: "Accessions", render: (p) => h("span.mono.small", (p.accessions || "").split(";").slice(0, 3).join(" ")) },
      { key: "bytes", label: "Size", num: true, render: (p) => (p.bytes ? bytes(p.bytes) : "—") },
      { key: "route", label: "Route", render: (p) => p.route || "—" },
      { key: "act", label: "", sort: false, render: (p) => h("button.btn.small.quiet", { onclick: (e) => { e.stopPropagation(); current = p.piece; tab = "look"; drawState(); } }, icon("eye", 14), "Look") },
    ], st.pieces, { onRow: (p) => { current = p.piece; tab = "look"; drawState(); } }));
  }

  // ---- looking through, one dataset at a time --------------------------------------------
  let lookSeq = 0;
  async function lookThrough(body) {
    if (!current || !st.pieces.some((p) => p.piece === current)) current = st.pieces[0].piece;
    const mine = ++lookSeq;
    history.replaceState(null, "", `#/inventory?piece=${encodeURIComponent(current)}`);
    mount(body, h("p.muted", "Reading…"));
    let pc;
    try { pc = await api.get("/api/inventory/piece", { id: current }); } catch (e) { mount(body, errorNote(e)); return; }
    if (mine !== lookSeq) return;
    const status = Object.fromEntries(RESOLUTION.map((s) => [s.id, s]));
    const lookHost = h("div.inv-look");
    const accs = pc.accessions || [];
    const where = pc.local.length ? pc.local : (pc.resolution && pc.resolution.local_paths) || [];
    const step = (id) => { if (id) { current = id; lookThrough(body); } };
    const genes = Object.entries(pc.genes || {}).filter(([, v]) => v && v.length);
    const facets = Object.entries(pc.facets || {}).filter(([, v]) => v);
    mount(body, h("div.inv-through",
      h("div.inv-through-bar",
        h("button.btn.small", { onclick: () => step(pc.prev), disabled: !pc.prev, title: "The dataset before (K)" }, icon("prev", 14), "Before"),
        h("span.small.muted", `${int(pc.index + 1)} of ${int(pc.n)}`),
        h("button.btn.small", { onclick: () => step(pc.next), disabled: !pc.next, title: "The next dataset (J)" }, "Next", icon("next", 14)),
        h("span.grow"),
        h("span.small.muted", "J and K step through")),
      h("div.inv-through-grid",
        h("aside.panel.pad.stack.inv-card",
          h("div", h("h2", pc.title || pc.id), h("p.mono.small.muted", pc.id)),
          h("div.row", statusMark(status, pc.status), pc.assay ? h("span.chip", pc.assay) : null, pc.access ? h("span.chip", pc.access) : null),
          kv([...facets.map(([k, v]) => [k, String(v)]),
            pc.reference ? ["Reference", pc.reference] : null,
            pc.context ? ["Context", pc.context] : null,
            pc.expected && pc.expected.n_cells ? ["Cells, as stated", int(pc.expected.n_cells)] : null,
            pc.expected && pc.expected.n_samples ? ["Samples, as stated", int(pc.expected.n_samples)] : null,
            ...genes.map(([k, v]) => [`Genes, ${k}`, v.slice(0, 20).join(", ") + (v.length > 20 ? " …" : "")]),
            pc.notes ? ["Notes", pc.notes] : null,
            ["From", sheetName(pc.source)]].filter(Boolean), true),
          accs.length ? h("div", h("h3", "Accessions"), h("ul.inv-accs", accs.map((a) => h("li",
            h("span.mono", a.id), h("span.small.muted", ` ${a.kind}`),
            h("a.btn.small.quiet", { href: `#/fetch?q=${encodeURIComponent(a.id)}`, title: "Every route to it, priced" }, icon("fetch", 13), "Routes"),
            h("button.btn.small.quiet", { onclick: () => lookRemote(a.id, lookHost) }, icon("eye", 13), "Look inside"))))) : null,
          where.length ? h("div", h("h3", "Here"), h("ul.inv-paths", where.map((p) => h("li", h("a.mono.small", { href: peekHref(p) }, p))))) : null,
          h("div.row",
            h("button.btn.small", { onclick: () => attachDialog(pc.id, async () => { await refresh(); tab = "look"; drawState(); }) }, "I have it here"),
            accs.length ? h("a.btn.small", { href: `#/fetch?q=${encodeURIComponent(accs.map((a) => a.id).join(" "))}` }, icon("fetch", 14), "Fetch") : null),
          pc.resolution ? h("details", h("summary.small", "How it was resolved"), h("pre.code", pc.resolution.explain)) : null,
          h("details", h("summary.small", "The row, as the sheet has it"), kv(Object.entries(pc.row || {}).map(([k, v]) => [k, v === null || v === "" ? "—" : String(v)]), true))),
        lookHost)));
    if (where.length) lookLocal(where[0], lookHost);
    else mount(lookHost, h("div.empty.inv-nolook",
      h("h3", "Not here yet"),
      h("p", accs.length ? "Look inside its first file where it sits (only a slice is read), price the routes to it, or say where you keep it." : "The sheet names no accession and no path for it. Say where you keep it, or add an accession to the sheet."),
      accs.length ? h("button.btn", { onclick: () => lookRemote(accs[0].id, lookHost) }, icon("eye", 14), `Look inside ${accs[0].id} where it sits`) : null));
  }

  async function lookLocal(path, host, end = "head", part) {
    mount(host, h("p.muted", "Looking inside…"));
    try {
      const d = await api.get("/api/peek", { path, end, n: 8, part });
      host.dataset.path = path;
      mount(host, peekView(d, {
        onPart: (p) => lookLocal(path, host, end, p),
        onPath: (p) => lookLocal(p, host),
        actions: h("div.row",
          h("div.seg", ["head", "tail"].map((x) => h("button", { type: "button", "aria-pressed": String(x === end), onclick: () => lookLocal(path, host, x, part) }, x === "head" ? "Head" : "Tail"))),
          h("a.btn.small", { href: peekHref(path, { end, part }) }, "Full look")),
      }));
    } catch (e) { mount(host, errorNote(e)); }
  }

  async function lookRemote(target, host) {
    const btn = h("button.btn.small", { disabled: true }, "Reading where it sits…");
    mount(host, h("p.muted", `Resolving ${target} and reading a slice of its first file…`), btn);
    try {
      const d = await runJob(btn, () => api.get("/api/peek", { path: target, n: 8 }));
      mount(host, peekView(d, { onPart: async (p) => {
        const again = await runJob(null, () => api.get("/api/peek", { path: target, n: 8, part: p }));
        mount(host, peekView(again, {}));
      } }));
    } catch (e) { mount(host, errorNote(e)); }
  }

  function onKey(e) {
    if (tab !== "look" || typing(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (document.querySelector(".dialog-backdrop, .palette-backdrop")) return;
    if (e.key === "j" || e.key === "k") {
      const ids = (st && st.pieces || []).map((p) => p.piece);
      const i = ids.indexOf(current);
      const nxt = ids[i + (e.key === "j" ? 1 : -1)];
      if (nxt) { e.preventDefault(); current = nxt; const body = stateHost.querySelector(".inv-through") ? stateHost.querySelector(".inv-through").parentElement : null; if (body) lookThrough(body); }
    }
  }
  document.addEventListener("keydown", onKey);
  const clearCmds = setScreenCommands("Inventory", [
    { id: "inv-next", title: "Next dataset", keys: "J", icon: "next", run: () => onKey({ key: "j", preventDefault() {}, target: document.body }) },
    { id: "inv-prev", title: "The dataset before", keys: "K", icon: "prev", run: () => onKey({ key: "k", preventDefault() {}, target: document.body }) },
  ]);

  // ---- gene coverage --------------------------------------------------------------------
  async function coverage(body) {
    const genes = h("input.input.mono", { placeholder: "genes to check (default: every gene the sheet names)" });
    const out = h("div");
    const run = async () => {
      try {
        const c = await api.get("/api/inventory/coverage", { genes: genes.value.trim() || undefined, limit: 300 });
        mount(out, h("p.small", Object.entries(c.legend).map(([k, v]) => h("span", { style: { marginRight: "14px" } }, h("b.mono", k), ` ${v}`))),
          h("div.table-wrap", { style: { maxHeight: "64vh" } }, h("table.cov",
            h("thead", h("tr", h("th", "gene"), c.pieces.map((p) => h("th.rot", h("span", p))), h("th", "P"), h("th", "X"), h("th", "F"), h("th", "R"))),
            h("tbody", c.rows.map((row) => h("tr", h("td.g", row.gene), c.pieces.map((p) => { const v = row[p] || ""; const ds = {}; if (v.includes("P")) ds.p = "1"; if (v.includes("X")) ds.x = "1"; if (v.includes("R")) ds.r = "1"; return h("td.c", { dataset: ds, title: `${row.gene} in ${p}: ${v || "nothing"}` }, v || "·"); }),
              h("td.num", row.n_protein), h("td.num", row.n_perturbed), h("td.num", row.n_focus), h("td.num", row.n_measured)))))),
          c.truncated ? h("p.small.muted", `The first 300 of ${int(c.n_genes)} genes.`) : null,
          c.uncovered.length ? h("div.note.warn", { style: { marginTop: "12px" } }, h("p", h("b", `${c.uncovered.length} genes nothing measures, perturbs or holds: `), c.uncovered.slice(0, 40).join(", "), c.uncovered.length > 40 ? " …" : "")) : null);
      } catch (e) { mount(out, errorNote(e)); }
    };
    mount(body, h("div.row", { style: { marginBottom: "10px" } }, h("div.grow", genes), h("button.btn", { onclick: run }, "Check")), out);
    run();
  }

  if (r.query.path) { pathInput.value = r.query.path; await loadSheets(); }
  drawRecent();
  refresh();
  return {
    update: (nr) => { const q = nr.query || {}; if (q.piece && q.piece !== current) { current = q.piece; tab = "look"; drawState(); } },
    cleanup: () => { clearCmds(); document.removeEventListener("keydown", onKey); lookSeq++; },
  };
}

function statusMark(status, id) {
  const s = status[id] || { label: id, color: "transparent", hollow: true };
  return h("span.status", h(`i.swatch${s.hollow ? ".hollow" : ""}`, { style: { background: s.color } }), s.label);
}

function resolveDialog(done) {
  const roots = (hello.get() || {}).roots || [];
  const dirs = h("textarea.input.mono", { "aria-label": "Folders to look in" }, roots.join("\n"));
  const online = h("input", { type: "checkbox" });
  const err = h("div");
  dialog({ title: "Resolve the inventory", body: h("div.stack",
    h("label.field", h("span", "Look for local copies in (one folder per line)"), dirs),
    h("label.check", online, "Ask the archives (ENA, GEO, NCBI) for sizes and routes"),
    h("p.small.muted", "Offline, a dataset is here if a file under these folders carries one of its accessions in its name. Online, every accession is priced; nothing is downloaded."), err),
  actions: [{ label: "Cancel" }, { label: "Resolve", primary: true, run: async () => {
    try {
      const r = await api.post("/api/inventory/resolve", { search_dirs: dirs.value.split("\n").map((s) => s.trim()).filter(Boolean), offline: !online.checked });
      waitJob(r.job).then(() => { toast("Resolved", "good"); done(); }).catch(showError);
      return true;
    } catch (e) { mount(err, errorNote(e)); return false; }
  } }] });
}

function attachDialog(piece, done) {
  const p = h("input.input.mono", { placeholder: "the file or folder that is this dataset" });
  const err = h("div");
  dialog({ title: `${piece}: I have it here`, body: h("div.stack", h("label.field", h("span", "File or folder"), p), err),
    actions: [{ label: "Cancel" }, { label: "Attach", primary: true, run: async () => {
      try { await api.post("/api/inventory/attach", { piece, path: p.value.trim() }); done(); return true; }
      catch (e) { mount(err, errorNote(e)); return false; }
    } }] });
}
