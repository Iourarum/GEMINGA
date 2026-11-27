// Reads (FASTQ, FASTA): a window of records through the checkpoint index, and pattern search
// (both strands, SIMD) over the window or the whole file. Moving through it: the previous and
// next window (Page Up, Page Down, Home, End), a record number typed in the palette, a click on
// a hit or on the chart of where the hits are, and N through the hits of the last search.

import { h, icon, mount, debounce } from "../dom.js";
import { api } from "../api.js";
import { ghost } from "../state.js";
import { bytes, int, num, secs, pct } from "../format.js";
import { table, kv, errorNote, toast } from "../components/ui.js";
import { histogram } from "../charts/bars.js";
import { lines } from "../charts/line.js";
import { setPlace, parsePlace, recall, isEmpty } from "../nav.js";
import { setScreenCommands, typing } from "../actions.js";
import { bookmarksPanel, tour } from "../components/places.js";

export async function render(root, d, query = {}) {
  const info = await api.get(`/api/datasets/${d.id}`);
  const n = info.extent.size[0];
  let start = parsePlace(query);
  const fromLink = !isEmpty(start);
  if (!fromLink) start = recall(d) || {};
  const sw = start.window && start.window.length === 2 ? start.window : [0, Math.min(n, 2000)];
  const lo = h("input.input.num", { type: "number", min: 0, max: n, value: sw[0], "aria-label": "From record" });
  const hi = h("input.input.num", { type: "number", min: 1, max: n, value: Math.min(n, sw[1]), "aria-label": "To record" });
  const price = h("div.price-line", "Pricing…");
  const readBtn = h("button.btn.primary", "Read these records");
  const pager = h("div.row.tight.pager",
    h("button.btn.small", { title: "The records before these (Page Up)", onclick: () => page(-1) }, icon("prev", 14), "Previous"),
    h("button.btn.small", { title: "The records after these (Page Down)", onclick: () => page(1) }, "Next", icon("next", 14)));
  const out = h("div");
  const pats = h("input.input.mono", { placeholder: "patterns, e.g. AGATCGGAAGAGC CTGTCTCTTATA", "aria-label": "Patterns" });
  const both = h("input", { type: "checkbox", checked: true });
  const within = h("input", { type: "checkbox", checked: false });
  const searchBtn = h("button.btn", "Search");
  const found = h("div");
  const tripHost = h("div"), bmHost = h("div");

  mount(root, h("div.screen.wide",
    h("div.rows-grid",
      h("div.rows-main",
        h("div.section", h("div.section-head", h("h2", `About ${int(n)} records`), h("span.muted.small", info.file_bytes ? `${bytes(info.file_bytes)} on disk${info.has_quality ? ", with qualities" : ""}` : "")),
          h("div.window-ctl", h("label.field", h("span", "From record"), lo), h("label.field", h("span", "To record"), hi)),
          h("div.row", { style: { marginTop: "10px" } }, h("div.grow", price), pager, readBtn)),
        out,
        h("div.section", h("div.section-head", h("h2", "Find sequences")),
          h("div.row", h("div.grow", pats), h("label.check", both, "Both strands"), h("label.check", within, "Only the records above"), searchBtn),
          found)),
      h("aside.rows-side.panel.pad", h("section", tripHost), h("section", bmHost)))));

  const params = () => ({ a: Math.max(0, Number(lo.value) || 0), b: Math.min(n, Number(hi.value) || n) });
  let fits = true, jumping = false, mark = null, hits = [];

  const reprice = debounce(async (andRead = false) => {
    const { a, b } = params();
    try {
      const c = await api.get(`/api/datasets/${d.id}/cost`, { window: `${a},${b}` });
      fits = c.fits_whole !== false;
      mount(price, h("span", h("b", int(c.units)), " records"), h("span", "holds ", h("b", c.total_human)),
        h(`span.verdict.${!fits ? "over" : "ok"}`, !fits ? "does not fit the slice" : "fits the slice"));
      ghost.set({ dataset: d.id, bytes: c.peak_bytes, fits, free: c.budget_available, label: "Reading these records" });
      if (andRead && fits) read();
    } catch (e) { mount(price, errorNote(e)); }
  }, 180);
  lo.addEventListener("input", () => reprice(false));
  hi.addEventListener("input", () => reprice(false));

  function setWindow(a, b, andRead = true) {
    const span = Math.max(1, b - a);
    a = Math.max(0, Math.min(n - 1, Math.round(a)));
    lo.value = a; hi.value = Math.min(n, a + span);
    jumping = true;
    reprice(andRead);
  }
  function page(k) {
    const { a, b } = params();
    const span = Math.max(1, b - a);
    if (k === "first") return setWindow(0, span);
    if (k === "last") return setWindow(Math.max(0, n - span), n);
    if ((k > 0 && b >= n) || (k < 0 && a <= 0)) { toast(k > 0 ? "These are the last records." : "These are the first records.", "info", 1800); return; }
    const na = Math.max(0, Math.min(n - span, a + k * span));
    setWindow(na, na + span);
  }
  function goRecord(rec) {
    const { a, b } = params();
    const span = Math.max(1, Math.min(b - a, 2000));
    mark = rec;
    const na = Math.max(0, Math.min(n - span, rec - Math.min(10, Math.floor(span / 10))));
    setWindow(na, na + span);
  }
  const currentPlace = () => { const { a, b } = params(); return { tab: "records", window: [a, b] }; };

  async function read() {
    readBtn.disabled = true;
    mount(out, h("p.muted", "Reading…"));
    try {
      const { a } = params();
      const r = await api.get(`/api/datasets/${d.id}/rows`, { lo: lo.value, hi: hi.value, limit: 400 });
      ghost.set(null);
      const stride = r.stride || 1, first = r.window ? r.window[0] : a;
      const rows = r.rows.map((x, i) => ({ ...x, __rec: first + i * stride, gc: gc(x.seq), q: meanQ(x.qual) }));
      const lens = rows.map((x) => x.length || (x.seq || "").length);
      mount(out, h("div.section", h("h2", "These records"),
        h("p.small.muted", `${int(r.n_rows)} records read in ${secs(r.seconds)}; the first ${rows.length} are shown and summarised.`),
        h("div.cols-2", histogram(hist(lens, 30), { title: "Read length", xLabel: "bases" }), histogram(hist(rows.map((x) => x.gc * 100), 25), { title: "GC content", xLabel: "%" })),
        table([
          { key: "__rec", label: "Record", num: true, render: (x) => h("span.muted", int(x.__rec)) },
          { key: "id", label: "Read", mono: true, render: (x) => h("span.mono.small", x.id) },
          { key: "length", label: "Length", num: true, render: (x) => int(x.length) },
          { key: "gc", label: "GC", num: true, render: (x) => pct(x.gc) },
          info.has_quality ? { key: "q", label: "Mean quality", num: true, render: (x) => (x.q === null ? "—" : num(x.q)) } : null,
          { key: "seq", label: "Sequence", sort: false, render: (x) => h("span.seq", (x.seq || "").slice(0, 90) + ((x.seq || "").length > 90 ? "…" : "")) },
        ].filter(Boolean), rows, { rowKey: (x) => x.__rec })));
      setPlace(d, "sequence", currentPlace(), { jump: jumping });
      jumping = false;
      if (mark !== null) {
        const tr = out.querySelector(`tr[data-key="${mark}"]`);
        if (tr) { tr.classList.add("selected", "fresh"); tr.scrollIntoView({ block: "center" }); }
        mark = null;
      }
    } catch (e) { mount(out, errorNote(e)); }
    finally { readBtn.disabled = !fits; }
  }
  readBtn.addEventListener("click", () => read());

  searchBtn.addEventListener("click", async () => {
    const p = pats.value.trim();
    if (!p) return;
    searchBtn.disabled = true;
    mount(found, h("p.muted", "Searching…"));
    try {
      const { a, b } = params();
      const r = await api.post(`/api/datasets/${d.id}/search`, { patterns: p, both_strands: both.checked, within_window: within.checked,
        window: within.checked ? [a, b] : undefined });
      const s = r.hits;
      hits = (s.hits && s.hits.head) || [];
      mount(found, h("div.stack",
        kv([["Hits", int(s.n_hits && s.n_hits.n !== undefined ? s.n_hits.n : s.n_hits)], ["Records scanned", int(s.records_scanned)], ["Records with a hit", int(s.records_matched)],
          ["Bases scanned", int(s.bases_scanned)], ["Time", secs(r.seconds)], s.truncated ? ["Note", "stopped at the hit limit"] : null]),
        r.profile && r.profile.x.length && hits.length ? lines({ x: r.profile.x, series: r.profile.series }, { title: "Where the hits are (click to go there)", xLabel: "record", onPick: (x) => goRecord(Math.round(x)) }) : null,
        hits.length ? h("p.small.muted", "Choose a hit to read the records around it; N and Shift N step through them.") : null,
        hits.length ? table(Object.keys(hits[0]).map((k) => ({ key: k, label: k, num: typeof hits[0][k] === "number", mono: typeof hits[0][k] === "string", render: (x) => (typeof x[k] === "number" ? int(x[k]) : String(x[k])) })), hits,
          { onRow: (x) => { const i = hits.indexOf(x); trip.use("hits").then(() => trip.goto(i)); } }) : h("p.muted", "No hits.")));
      if (hits.length) trip.use("hits");
    } catch (e) { mount(found, errorNote(e)); }
    finally { searchBtn.disabled = false; }
  });

  const trip = tour([
    { id: "hits", label: "The hits of the last search", empty: "Search for a sequence first.", load: async () => hits.filter((x) => Number.isFinite(x.record)).map((x) => ({ label: `Record ${int(x.record)}`, sub: Object.entries(x).filter(([k]) => k !== "record").slice(0, 3).map(([k, v]) => `${k} ${v}`).join(", "), record: x.record })) },
    { id: "bookmarks", label: "The bookmarks", empty: "No bookmarks yet: B keeps the records on show.",
      load: async () => (await api.get("/api/bookmarks", { dataset: d.id })).bookmarks.map((x) => ({ label: x.name, sub: x.text, place: x.place })) },
  ], (s) => { if (s.record !== undefined) goRecord(s.record); else if (s.place && s.place.window) setWindow(s.place.window[0], s.place.window[1]); }, { title: "Step through" });
  const bookmarks = bookmarksPanel(d, { getPlace: () => currentPlace(), goTo: (p) => { if (p.window) setWindow(p.window[0], p.window[1]); }, emptyText: "Press B to keep the records on show under a name." });
  mount(tripHost, trip);
  mount(bmHost, bookmarks);

  const onKey = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || typing(e) || e.defaultPrevented) return;
    if (document.querySelector(".dialog-backdrop, .popover, .palette-backdrop")) return;
    const k = e.key;
    if (k === "PageDown") page(1); else if (k === "PageUp") page(-1);
    else if (k === "Home") page("first"); else if (k === "End") page("last");
    else if (k === "b" || k === "B") bookmarks.add();
    else if (k === "n") trip.next(); else if (k === "N") trip.prev();
    else if (/^[1-9]$/.test(k)) { if (!bookmarks.goIndex(Number(k) - 1)) return; }
    else return;
    e.preventDefault();
  };
  document.addEventListener("keydown", onKey);

  const clearCommands = setScreenCommands(`Reads of ${d.name}`, [
    { id: "seq-next", title: "The next records", keys: "PageDown", icon: "next", run: () => page(1) },
    { id: "seq-prev", title: "The records before", keys: "PageUp", icon: "prev", run: () => page(-1) },
    { id: "seq-first", title: "The first records", keys: "Home", icon: "prev", run: () => page("first") },
    { id: "seq-last", title: "The last records", keys: "End", icon: "next", run: () => page("last") },
    { id: "seq-hit-next", title: "Next hit of the last search", keys: "N", icon: "next", run: () => trip.next() },
    { id: "seq-hit-prev", title: "Previous hit", keys: "Shift N", icon: "prev", run: () => trip.prev() },
    { id: "seq-bookmark", title: "Bookmark these records", keys: "B", icon: "bookmark", run: () => bookmarks.add() },
    { id: "seq-bm-go", title: "Go to bookmark 1 to 9", keys: "1 … 9", icon: "bookmark", run: () => bookmarks.goIndex(0) },
    { id: "seq-find", title: "Find a sequence in the reads", icon: "search", run: () => pats.focus() },
  ], (q) => {
    const t = q.trim();
    const m = /^(?:record|read|row)?\s*#?\s*([\d,_]+)$/i.exec(t);
    if (m) {
      const rec = Number(m[1].replace(/[,_]/g, ""));
      if (Number.isFinite(rec) && rec < n) return [{ title: `Go to record ${int(rec)}`, sub: `of about ${int(n)} in ${d.name}`, icon: "sequence", run: () => goRecord(rec) }];
    }
    if (/^[ACGTNacgtn]{6,}$/.test(t)) return [{ title: `Find ${t.toUpperCase()} in the reads`, sub: "both strands, the whole file", icon: "search", run: () => { pats.value = t.toUpperCase(); searchBtn.click(); } }];
    return [];
  });

  reprice(fromLink || !!start.window);
  return {
    update(nr) { const p = parsePlace(nr.query || {}); if (p.window && p.window.length === 2) { lo.value = p.window[0]; hi.value = p.window[1]; reprice(true); } },
    cleanup: () => { ghost.set(null); clearCommands(); document.removeEventListener("keydown", onKey); },
  };
}

function gc(seq) {
  if (!seq) return 0;
  let g = 0, n = 0;
  for (const ch of seq) { if (ch === "…") break; n++; if (ch === "G" || ch === "C" || ch === "g" || ch === "c") g++; }
  return n ? g / n : 0;
}
function meanQ(q) {
  if (!q) return null;
  let s = 0, n = 0;
  for (const ch of q) { if (ch === "…") break; s += ch.charCodeAt(0) - 33; n++; }
  return n ? s / n : null;
}
function hist(vals, bins) {
  if (!vals.length) return { counts: [], edges: [0, 1] };
  let a = Math.min(...vals), b = Math.max(...vals);
  if (b <= a) b = a + 1;
  const counts = new Array(bins).fill(0);
  for (const v of vals) counts[Math.min(bins - 1, Math.floor(((v - a) / (b - a)) * bins))]++;
  return { counts, edges: [...Array(bins + 1).keys()].map((i) => a + ((b - a) * i) / bins) };
}
