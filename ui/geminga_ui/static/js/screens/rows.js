// Rows: a window of a table (Parquet, Arrow, a Hub dataset) or of a cells × genes matrix
// (h5ad, 10x), priced before it is read; and for matrices, the out-of-core prep pipeline.
//
// Moving through it: the previous and next window (Page Up, Page Down, Home, End), a click on
// the position bar or the overview, a row number typed in the palette, rows found by value (a
// column holding some text or lying in a range, streamed one column at a time), and for
// Parquet, where a column's values lie row group by row group, read from the footers alone.

import { h, icon, mount, clear, debounce } from "../dom.js";
import { api } from "../api.js";
import { ghost } from "../state.js";
import { bytes, int, num, secs, pct } from "../format.js";
import { table, hbars, kv, errorNote, runJob, showError, toast } from "../components/ui.js";
import { lines } from "../charts/line.js";
import { histogram } from "../charts/bars.js";
import { scatter } from "../charts/scatter.js";
import { ranges } from "../charts/ranges.js";
import { decodeAll } from "../frame.js";
import { setPlace, parsePlace, recall, isEmpty } from "../nav.js";
import { setScreenCommands, typing } from "../actions.js";
import { bookmarksPanel, tour } from "../components/places.js";

export async function render(root, d, query = {}) {
  const info = await api.get(`/api/datasets/${d.id}`);
  const n = info.extent.size[0];
  const isMatrix = info.table === "h5ad" || info.table === "10x" || d.kind === "tenx";
  const schema = (info.schema || []).map((s) => String(s).split(":")[0].trim());
  let start = parsePlace(query);
  const fromLink = !isEmpty(start);
  if (!fromLink) start = recall(d) || {};
  const [w0, w1] = start.window && start.window.length === 2 ? start.window : (info.window || [0, Math.min(n, 1000)]);
  const startHi = start.window ? Math.min(n, w1) : Math.min(w1, w0 + Math.max(1000, Math.min(n, 5000)));

  const lo = h("input.input.num", { type: "number", min: 0, max: n, value: w0, "aria-label": "From row" });
  const hi = h("input.input.num", { type: "number", min: 1, max: n, value: startHi, "aria-label": "To row" });
  const zoom = h("select.select", { "aria-label": "Every nth row" }, [0, 1, 2, 3, 4, 5, 6, 8, 10].map((z) => h("option", { value: z, selected: z === (start.zoom || 0) }, z === 0 ? "every row" : `every ${2 ** z}th`)));
  const limit = h("select.select", { "aria-label": "Rows to show" }, [50, 200, 500, 1000].map((v) => h("option", { value: v, selected: v === 200 }, `show ${v}`)));
  const cols = schema.length ? h("select.select", { multiple: true, size: Math.min(6, schema.length), "aria-label": "Columns" }, schema.map((c) => h("option", { value: c }, c))) : null;
  const price = h("div.price-line", "Pricing…");
  const loadBtn = h("button.btn.primary", "Read this window");
  const pager = h("div.row.tight.pager",
    h("button.btn.small", { title: "The first window (Home)", onclick: () => page("first") }, "First"),
    h("button.btn.small", { title: "The window before this one (Page Up)", onclick: () => page(-1) }, icon("prev", 14), "Previous"),
    h("button.btn.small", { title: "The window after this one (Page Down)", onclick: () => page(1) }, "Next", icon("next", 14)),
    h("button.btn.small", { title: "The last window (End)", onclick: () => page("last") }, "Last"));
  const out = h("div");
  const pos = h("div.rowpos");
  const ovHost = h("div");
  const prepHost = h("div");
  const findHost = h("div");
  const seekHost = h("div");
  const tripHost = h("div"), bmHost = h("div");

  mount(root, h("div.screen.wide.rows-screen", { tabIndex: -1 },
    h("div.rows-grid",
      h("div.rows-main",
        h("div.section", h("div.section-head", h("h2", `${int(n)} ${info.extent.kind}`), h("span.muted.small", isMatrix ? `${int(info.n_vars || 0)} genes` : `${schema.length || "?"} columns`)),
          h("div.window-ctl",
            h("label.field", h("span", "From row"), lo), h("label.field", h("span", "To row"), hi),
            h("label.field", h("span", "Keep"), zoom), h("label.field", h("span", "Preview"), limit),
            cols ? h("label.field", { style: { gridColumn: "span 2" } }, h("span", "Columns (none chosen: all)"), cols) : null),
          h("div", { style: { margin: "10px 0" } }, pos),
          h("div.row", h("div.grow", price), pager, loadBtn)),
        out,
        h("div.section", h("div.section-head", h("h2", "Overview"), h("span.small.muted", "click to go there")), ovHost),
        isMatrix ? h("div.section", h("div.section-head", h("h2", "Prepare for analysis")), prepHost) : null),
      h("aside.rows-side.panel.pad",
        h("section", findHost),
        info.table === "parquet" ? h("section", seekHost) : null,
        h("section", tripHost),
        h("section", bmHost)))));

  const params = () => ({ lo: Math.max(0, Number(lo.value) || 0), hi: Math.min(n, Number(hi.value) || n), zoom: Number(zoom.value) || 0 });
  let lastFits = true, highlightRow = null, jumping = false;

  function drawPos() {
    const p = params();
    const a = (p.lo / Math.max(n, 1)) * 100, b = (p.hi / Math.max(n, 1)) * 100;
    const bar = h("div.posbar.clickable", { title: `rows ${int(p.lo)} to ${int(p.hi)} of ${int(n)}; click to go elsewhere` }, h("i", { style: { left: `${a}%`, width: `${Math.max(0.3, b - a)}%` } }));
    bar.addEventListener("click", (e) => {
      const r = bar.getBoundingClientRect();
      goRow(Math.round(((e.clientX - r.left) / r.width) * n), { centre: true });
    });
    mount(pos, bar, h("div.ramp-labels", h("span", "0"), h("span", `rows ${int(p.lo)}–${int(p.hi)}`), h("span", int(n))));
  }

  let destroyed = false;
  const reprice = debounce(async (andRead = false) => {
    if (destroyed) return;                          // a late call after leaving the screen
    drawPos();
    const p = params();
    if (p.hi <= p.lo) { mount(price, h("span.verdict.over", "The window is empty.")); return; }
    try {
      const c = await api.get(`/api/datasets/${d.id}/cost`, { window: `${p.lo},${p.hi}`, zoom: p.zoom });
      const fits = c.fits_whole;
      lastFits = fits !== false;
      mount(price,
        h("span", h("b", int(c.units)), ` ${c.unit}`),
        h("span", "holds ", h("b", c.total_human)),
        h("span", "peak ", h("b", bytes(c.peak_bytes))),
        c.read_human ? h("span", "reads ", h("b", c.read_human)) : null,
        h("span", `${pct(c.fraction_of_dataset, 1)} of the dataset`),
        h(`span.verdict.${fits === false ? "over" : "ok"}`, fits === false ? "does not fit the slice" : "fits the slice"),
        fits === false && c.advice ? h("span.small.muted", { style: { flexBasis: "100%" } }, c.advice) : null);
      ghost.set({ dataset: d.id, bytes: c.peak_bytes, fits: fits !== false, free: c.budget_available, label: "Reading this window" });
      loadBtn.disabled = fits === false;
      if (andRead && fits !== false) read();
    } catch (e) { mount(price, errorNote(e)); }
  }, 180);
  for (const el of [lo, hi, zoom]) el.addEventListener("input", () => reprice(false));

  // ---- moving -------------------------------------------------------------------------
  function setWindow(a, b, { read: andRead = true, jump = true } = {}) {
    const span = Math.max(1, b - a);
    a = Math.max(0, Math.min(n - 1, Math.round(a)));
    b = Math.min(n, Math.max(a + 1, Math.round(a + span)));
    lo.value = a; hi.value = b;
    jumping = jumping || jump;
    reprice(andRead);
  }
  function page(k) {
    const p = params();
    const span = Math.max(1, p.hi - p.lo);
    if (k === "first") return setWindow(0, span);
    if (k === "last") return setWindow(Math.max(0, n - span), n);
    if ((k > 0 && p.hi >= n) || (k < 0 && p.lo <= 0)) { toast(k > 0 ? "This is the last window." : "This is the first window.", "info", 1800); return; }
    setWindow(Math.max(0, Math.min(n - span, p.lo + k * span)), Math.max(0, Math.min(n - span, p.lo + k * span)) + span);
  }
  // the window that holds a row (it stays the size it was; the row near its top or centred)
  function goRow(row, { centre = false, mark = true } = {}) {
    const p = params();
    const span = Math.max(1, Math.min(p.hi - p.lo, 1000));
    const a = centre ? row - Math.floor(span / 2) : row - Math.min(10, Math.floor(span / 10));
    highlightRow = mark ? row : null;
    setWindow(Math.max(0, Math.min(n - span, a)), Math.max(0, Math.min(n - span, a)) + span);
  }

  function currentPlace() { const p = params(); return { tab: "rows", window: [p.lo, p.hi], zoom: p.zoom || undefined }; }

  async function read() {
    const p = params();
    loadBtn.disabled = true;
    mount(out, h("p.muted", "Reading…"));
    try {
      const columns = cols ? [...cols.selectedOptions].map((o) => o.value) : [];
      const r = await api.get(`/api/datasets/${d.id}/rows`, { ...p, limit: limit.value, columns: columns.length ? columns : undefined });
      ghost.set(null);
      mount(out, result(r));
      setPlace(d, "rows", currentPlace(), { jump: jumping });
      jumping = false;
      if (highlightRow !== null) {
        const tr = out.querySelector(`tr[data-key="${highlightRow}"]`);
        if (tr) { tr.classList.add("selected", "fresh"); tr.scrollIntoView({ block: "center" }); }
        highlightRow = null;
      }
    } catch (e) { mount(out, errorNote(e)); }
    finally { loadBtn.disabled = !lastFits; }
  }
  loadBtn.addEventListener("click", () => read());

  function result(r) {
    const parts = [h("p.small.muted", `Read ${int(r.n_rows)} rows in ${secs(r.seconds)}; showing the first ${int(r.rows.length)}. The read was given back to the slice once summarised.`)];
    if (r.table === "matrix") {
      parts.push(h("div.cols-2",
        histogram(r.hist.total, { title: "Counts per cell", xLabel: "total counts" }),
        histogram(r.hist.genes, { title: "Genes detected per cell", xLabel: "genes" })));
      if (r.top_genes && r.top_genes.length) parts.push(h("div.section", h("h3", "Most counts in this window"), hbars(r.top_genes.map((g) => ({ label: g.gene, value: g.total })), { fmt: num })));
    } else if (r.columns && r.columns.length) {
      parts.push(h("div.colcards", r.columns.map((c) => h("div.colcard", h("h4", c.name), h("div.t", c.type + (c.nulls ? `, ${int(c.nulls)} empty` : "")),
        c.numeric ? kv([["min", num(c.min)], ["mean", num(c.mean)], ["max", num(c.max)]], true)
          : c.top ? h("div.small", c.top.map((t) => h("div.row.spread", h("span.ellipsis", String(t.value)), h("span.num.muted", int(t.count)))))
            : c.min !== undefined ? kv([["from", String(c.min)], ["to", String(c.max)]], true) : null))));
    }
    const stride = r.stride || 1, first = r.window ? r.window[0] : 0;
    const rows = r.rows.map((row, i) => ({ __row: first + i * stride, ...row }));
    const colsShown = (r.rows[0] ? Object.keys(r.rows[0]) : []).slice(0, 30);
    parts.push(h("div.section", { style: { marginTop: "16px" } }, table([
      { key: "__row", label: "Row", num: true, render: (row) => h("span.muted", int(row.__row)) },
      ...colsShown.map((k) => ({ key: k, label: k, num: typeof r.rows[0][k] === "number", render: (row) => cell(row[k]) }))], rows, { maxRows: 1000, rowKey: (row) => row.__row })));
    return h("div.section", h("h2", "This window"), parts);
  }

  async function overview() {
    try {
      const f = await api.frame(`/api/datasets/${d.id}/overview`, { n: 200, full: 1 });
      const a = decodeAll(f);
      const series = {};
      for (const k of Object.keys(a)) if (k.startsWith("series.") && a[k].length === a.x.length) series[k.slice(7)] = Array.from(a[k]);
      const names = Object.keys(series).slice(0, 3);
      if (!names.length) { mount(ovHost, h("p.muted", "No overview for this kind of table.")); return; }
      mount(ovHost, h("p.small.muted", f.meta.cheap ? "From metadata only; nothing was read." : `Sampled: ${bytes(f.meta.source_bytes)} consulted.`),
        names.map((nm) => lines({ x: Array.from(a.x), series: { [nm]: series[nm] } }, { title: nm, xLabel: "row", onPick: (x) => goRow(Math.round(x), { centre: true, mark: false }) })));
    } catch (e) { mount(ovHost, errorNote(e)); }
  }

  // ---- finding rows by value ------------------------------------------------------------
  let lastMatches = [];
  async function drawFind() {
    let f;
    try { f = await api.get(`/api/datasets/${d.id}/rows/fields`); }
    catch (e) { mount(findHost, h("h3", "Find rows"), errorNote(e)); return; }
    if (!f.fields.length) { mount(findHost, h("h3", "Find rows"), h("p.small.muted", "This kind of table has no columns to search.")); return; }
    const field = h("select.select", { "aria-label": "Look in" }, f.fields.map((x) => h("option", { value: x.name }, x.label || x.name)));
    const text = h("input.input", { placeholder: isMatrix ? "part of a cell name" : "text in the value", "aria-label": "Text to find" });
    const rlo = h("input.input.num", { type: "number", step: "any", placeholder: "from", "aria-label": "Find values from" });
    const rhi = h("input.input.num", { type: "number", step: "any", placeholder: "to", "aria-label": "Find values up to" });
    const rangeRow = h("div.row.tight", h("div.grow", rlo), h("span.muted", "to"), h("div.grow", rhi));
    const go = h("button.btn.primary.small", { type: "submit" }, "Find");
    const res = h("div");
    const numeric = () => !!(f.fields.find((x) => x.name === field.value) || {}).numeric;
    const sync = () => { const nn = numeric(); rangeRow.hidden = !nn; text.placeholder = nn ? "or a value, as text" : (isMatrix && !field.value ? "part of a cell name" : "text in the value"); };
    field.addEventListener("change", sync);
    sync();
    const form = h("form.stack", { onsubmit: async (e) => {
      e.preventDefault();
      const body = { column: field.value, text: text.value.trim(), lo: rlo.value === "" ? undefined : Number(rlo.value), hi: rhi.value === "" ? undefined : Number(rhi.value) };
      if (!body.text && body.lo === undefined && body.hi === undefined) { toast("Type something to find, or a range.", "warn", 2500); return; }
      mount(res, h("p.small.muted", "Looking…"));
      try {
        const r = await runJob(go, () => api.post(`/api/datasets/${d.id}/rows/find`, body));
        lastMatches = r.matches || [];
        mount(res, h("p.small", `${int(r.n_matches)} ${r.n_matches === 1 ? "row matches" : "rows match"} in ${int(r.scanned)}, ${secs(r.seconds)}${r.truncated ? `; the first ${int(lastMatches.length)} are listed` : ""}.`),
          lastMatches.length ? h("ul.reglist.matches", lastMatches.slice(0, 200).map((m, i) => h("li",
            h("button", { onclick: async () => { if (trip.current() !== "matches") await trip.use("matches"); trip.goto(i); } }, h("span.ellipsis", String(m.value)), h("span.muted.small", `row ${int(m.row)}`))))) : null,
          lastMatches.length > 1 ? h("p.small.muted", "N and Shift N step through them.") : null);
        if (lastMatches.length) { await trip.use("matches"); trip.goto(0); }
      } catch (err) { mount(res, errorNote(err)); }
    } }, h("h3", "Find rows"),
      h("label.field", h("span", "Look in"), field), h("label.field", h("span", "Holding"), text), rangeRow, h("div", go));
    mount(findHost, form, res);
  }

  // ---- where a column's values lie (Parquet footers) -------------------------------------
  let seekGroups = [];
  function drawSeek() {
    const numCols = (info.schema || []).map((s) => String(s).split(":")).filter(([, t]) => /int|float|double|decimal/i.test(t || "")).map(([c]) => c.trim());
    const pick = h("select.select", { "aria-label": "Column" }, (numCols.length ? numCols : schema).map((c) => h("option", { value: c }, c)));
    const vlo = h("input.input.num", { type: "number", step: "any", placeholder: "from", "aria-label": "From value" });
    const vhi = h("input.input.num", { type: "number", step: "any", placeholder: "to", "aria-label": "To value" });
    const chart = h("div");
    async function look() {
      try {
        const r = await api.get(`/api/datasets/${d.id}/rows/seek`, { column: pick.value, lo: vlo.value, hi: vhi.value });
        seekGroups = r.groups;
        const hasRange = vlo.value !== "" || vhi.value !== "";
        mount(chart,
          r.numeric && r.with_stats ? ranges(r.groups, { n, title: `${pick.value}, row group by row group`, highlight: hasRange ? (g) => g.may_hold : null,
            onPick: (g) => { setWindow(g.lo, Math.min(g.hi, g.lo + Math.max(1000, Math.min(5000, g.hi - g.lo)))); } })
            : h("p.small.muted", r.with_stats ? "The footer keeps text bounds for this column; give a range to see which groups can hold it." : "The footers keep no minimum and maximum for this column."),
          h("p.small.muted", hasRange ? `${int(r.may_hold)} of ${int(r.groups.length)} row groups can hold a value in that range${r.may_hold ? "; click one, or step through them with N." : "."}`
            : `${int(r.groups.length)} row groups; click one to read its first rows. Read from the footers, nothing decoded.`));
        if (hasRange && r.may_hold) trip.use("groups");
      } catch (e) { mount(chart, errorNote(e)); }
    }
    for (const el of [vlo, vhi]) el.addEventListener("input", debounce(look, 250));
    pick.addEventListener("change", look);
    mount(seekHost, h("h3", "Where values lie"), h("p.small.muted", "From the Parquet footers: each row group's smallest and largest value."),
      h("label.field", h("span", "Column"), pick), h("div.row.tight", h("div.grow", vlo), h("span.muted", "to"), h("div.grow", vhi)), chart);
    look();
  }

  // ---- tours and bookmarks ----------------------------------------------------------------
  const trip = tour([
    { id: "matches", label: "The rows the last search found", empty: "Find some rows first.", load: async () => lastMatches.map((m) => ({ label: String(m.value), sub: `row ${int(m.row)}`, row: m.row })) },
    { id: "groups", label: "The row groups that can hold the range", empty: "Give a range under “Where values lie” first.",
      load: async () => seekGroups.filter((g) => g.may_hold).map((g) => ({ label: `Rows ${int(g.lo)}–${int(g.hi)}`, sub: g.min !== null ? `${num(g.min)} to ${num(g.max)}` : "no statistics", group: g })) },
    { id: "pages", label: "Every window of this size", load: async () => {
      const p = params(), span = Math.max(1, p.hi - p.lo), out2 = [];
      for (let a = 0; a < n && out2.length < 2000; a += span) out2.push({ label: `Rows ${int(a)}–${int(Math.min(n, a + span))}`, window: [a, Math.min(n, a + span)] });
      return out2;
    } },
    { id: "bookmarks", label: "The bookmarks", empty: "No bookmarks yet: B keeps the window on show.",
      load: async () => (await api.get("/api/bookmarks", { dataset: d.id })).bookmarks.map((x) => ({ label: x.name, sub: x.text, place: x.place })) },
  ], (s) => {
    if (s.row !== undefined) goRow(s.row);
    else if (s.group) setWindow(s.group.lo, Math.min(s.group.hi, s.group.lo + Math.max(1000, Math.min(5000, s.group.hi - s.group.lo))));
    else if (s.window) setWindow(s.window[0], s.window[1]);
    else if (s.place) goPlaceHere(s.place);
  }, { title: "Step through" });
  const bookmarks = bookmarksPanel(d, { getPlace: () => currentPlace(), goTo: (p) => goPlaceHere(p), emptyText: "Press B to keep the window on show under a name." });
  mount(tripHost, trip);
  mount(bmHost, bookmarks);
  function goPlaceHere(p) {
    if (Number.isFinite(p.zoom)) zoom.value = String(p.zoom);
    if (p.window && p.window.length >= 2) setWindow(p.window[0], p.window[1]);
  }

  // ---- keys -------------------------------------------------------------------------------
  const onKey = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || typing(e) || e.defaultPrevented) return;
    if (document.querySelector(".dialog-backdrop, .popover, .palette-backdrop")) return;
    const k = e.key;
    if (k === "PageDown") page(1);
    else if (k === "PageUp") page(-1);
    else if (k === "Home") page("first");
    else if (k === "End") page("last");
    else if (k === "b" || k === "B") bookmarks.add();
    else if (k === "n") trip.next();
    else if (k === "N") trip.prev();
    else if (/^[1-9]$/.test(k)) { if (!bookmarks.goIndex(Number(k) - 1)) return; }
    else return;
    e.preventDefault();
  };
  document.addEventListener("keydown", onKey);

  const clearCommands = setScreenCommands(`Rows of ${d.name}`, [
    { id: "rows-next", title: "Next window", keys: "PageDown", icon: "next", run: () => page(1) },
    { id: "rows-prev", title: "Previous window", keys: "PageUp", icon: "prev", run: () => page(-1) },
    { id: "rows-first", title: "First window", keys: "Home", icon: "prev", run: () => page("first") },
    { id: "rows-last", title: "Last window", keys: "End", icon: "next", run: () => page("last") },
    { id: "rows-read", title: "Read this window", icon: "rows", run: () => read() },
    { id: "rows-bookmark", title: "Bookmark this window", keys: "B", icon: "bookmark", run: () => bookmarks.add() },
    { id: "rows-bm-go", title: "Go to bookmark 1 to 9", keys: "1 … 9", icon: "bookmark", run: () => bookmarks.goIndex(0) },
    { id: "rows-tour-next", title: "Next stop: a match, a row group, a bookmark", keys: "N", icon: "next", run: () => trip.next() },
    { id: "rows-tour-prev", title: "Previous stop", keys: "Shift N", icon: "prev", run: () => trip.prev() },
    { id: "rows-find", title: isMatrix ? "Find cells by name or by an obs column" : "Find rows by a column's value", icon: "search", run: () => { const el = findHost.querySelector("input"); if (el) el.focus(); } },
  ], (q) => {
    const t = q.trim();
    const out2 = [];
    const m = /^(?:row|cell|record)?\s*#?\s*([\d,_]+)$/i.exec(t);
    if (m) {
      const row = Number(m[1].replace(/[,_]/g, ""));
      if (Number.isFinite(row) && row >= 0 && row < n) out2.push({ title: `Go to row ${int(row)}`, sub: `of ${int(n)} in ${d.name}`, icon: "rows", run: () => goRow(row) });
    }
    const r2 = /^(?:rows?\s*)?([\d,_]+)\s*(?:-|–|to|\.\.)\s*([\d,_]+)$/i.exec(t);
    if (r2) {
      const a = Number(r2[1].replace(/[,_]/g, "")), b = Number(r2[2].replace(/[,_]/g, ""));
      if (b > a && a < n) out2.push({ title: `Show rows ${int(a)}–${int(Math.min(b, n))}`, sub: d.name, icon: "rows", run: () => setWindow(a, Math.min(b, n)) });
    }
    return out2;
  });

  if (isMatrix) mount(prepHost, prepForm(d));
  drawFind();
  if (info.table === "parquet") drawSeek();
  reprice(fromLink || !!start.window);
  overview();
  return {
    update(nr) {
      const p = parsePlace(nr.query || {});
      if (isEmpty(p)) return;
      if (Number.isFinite(p.zoom)) zoom.value = String(p.zoom);
      if (p.window && p.window.length >= 2) { lo.value = p.window[0]; hi.value = p.window[1]; reprice(true); }
    },
    cleanup: () => { destroyed = true; reprice.cancel(); ghost.set(null); clearCommands(); document.removeEventListener("keydown", onKey); },
  };
}

function cell(v) {
  if (v === null || v === undefined) return h("span.muted", "—");
  if (typeof v === "number") return num(v);
  if (typeof v === "object") return h("span.mono.small", JSON.stringify(v).slice(0, 120));
  return String(v);
}

function prepForm(d) {
  const f = {
    min_genes: h("input.input", { type: "number", value: 200, min: 0 }),
    max_pct_mito: h("input.input", { type: "number", value: 20, min: 0, max: 100, step: "any" }),
    min_cells: h("input.input", { type: "number", value: 3, min: 0 }),
    n_top: h("input.input", { type: "number", value: 2000, min: 10 }),
    n_comps: h("input.input", { type: "number", value: 50, min: 2, max: 200 }),
    out: h("input.input.mono", { placeholder: "optional: write obs, var and PCA to this .parquet / .h5ad" }),
  };
  const res = h("div");
  const btn = h("button.btn.primary", "Run QC, filters, HVG and PCA");
  btn.addEventListener("click", async () => {
    const body = Object.fromEntries(Object.entries(f).map(([k, el]) => [k, el.value === "" ? undefined : (k === "out" ? el.value.trim() : Number(el.value))]));
    try {
      const r = await runJob(btn, () => api.post(`/api/datasets/${d.id}/prep`, body));
      mount(res, prepResult(r));
      toast(`Prep done: ${int(r.kept)} of ${int(r.n_obs)} cells kept`, "good");
    } catch { /* shown */ }
  });
  return h("div.stack",
    h("p.small.muted", "Runs the standard pipeline out of core — a pass per step, block by block — inside this dataset's slice. Nothing is loaded whole."),
    h("div.form-grid",
      h("label.field", h("span", "Min genes per cell"), f.min_genes), h("label.field", h("span", "Max % mitochondrial"), f.max_pct_mito),
      h("label.field", h("span", "Min cells per gene"), f.min_cells), h("label.field", h("span", "Highly variable genes"), f.n_top),
      h("label.field", h("span", "PCA components"), f.n_comps)),
    h("label.field", h("span", "Output"), f.out), h("div", btn), res);
}

function prepResult(r) {
  const qc = r.qc || {};
  return h("div.stack",
    kv([["Cells", `${int(r.kept)} kept of ${int(r.n_obs)}`], ["Highly variable genes", int(r.hvg.length)], r.out ? ["Written to", h("span.mono.small", r.out)] : null]),
    h("div.cols-3", Object.entries(qc).map(([k, v]) => histogram(v, { title: k.replace(/_/g, " "), xLabel: k === "pct_mito" ? "%" : "" }))),
    r.pca ? h("div.cols-2", scatter(r.pca, { title: "Cells on the first two components", xLabel: "PC1", yLabel: "PC2" }),
      r.explained_variance_ratio ? h("div", h("h3", "Variance explained"), hbars(r.explained_variance_ratio.slice(0, 15).map((v, i) => ({ label: `PC${i + 1}`, value: v })), { fmt: (v) => pct(v, 1) })) : null) : null,
    r.hvg.length ? h("details", h("summary", `The ${int(r.hvg.length)} genes`), h("p.mono.small", r.hvg.join(" "))) : null);
}

export { icon, clear, showError };
