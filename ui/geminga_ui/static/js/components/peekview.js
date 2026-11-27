// What a look inside a dataset found, drawn: a title, what the data is, its facts, and its
// blocks — tables, a corner of a counts matrix (zeros as dots), lines of text, reads with their
// quality, a tree, a picture. Used by the Look inside screen and by the inventory's look-through.

import { h, icon, s } from "../dom.js";
import { bytes, int, secs, basename } from "../format.js";
import { kindChip, hbars } from "./ui.js";

const fmtNum = (v) => {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (Number.isInteger(v)) return Math.abs(v) >= 1e4 ? v.toLocaleString() : String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2);
  return String(Number(v.toPrecision(4)));
};

// ---- the parts of a result ------------------------------------------------------------------

function facts(list) {
  if (!list || !list.length) return null;
  return h("dl.peek-facts", list.flatMap(([k, v]) => [h("div", h("dt", k), h("dd", fmtNum(v)))]));
}

function partsControl(parts, onPart) {
  if (!parts || !onPart) return null;
  const { label, options, value } = parts;
  if (options.length <= 8) {
    const el = h("div.seg", { role: "group", "aria-label": label });
    for (const o of options) {
      const b = h("button", { type: "button", "aria-pressed": String(o === value) }, o);
      b.addEventListener("click", () => onPart(o));
      el.append(b);
    }
    return h("div.peek-parts", h("span.small.muted", label), el);
  }
  const sel = h("select.select", { "aria-label": label }, options.map((o) => h("option", { value: o, selected: o === value }, o)));
  sel.addEventListener("change", () => onPart(sel.value));
  return h("div.peek-parts", h("span.small.muted", label), sel);
}

// Bases in their colours, run by run: A green, C blue, G amber, T red, the rest grey.
export function bases(seq) {
  const str = String(seq || "");
  if (!str || str === "*") return h("span.muted", "*");
  const out = h("span.bases");
  let i = 0;
  while (i < str.length) {
    const c = str[i].toUpperCase();
    let j = i + 1;
    while (j < str.length && str[j].toUpperCase() === c) j++;
    const cls = "ACGT".includes(c) ? c : "N";
    out.append(h(`span.b-${cls}`, str.slice(i, j)));
    i = j;
  }
  return out;
}

// What the values of a column look like, in the rows shown: a small histogram for numbers, the
// count of distinct values for words.
function profile(rows, j) {
  const vals = rows.map((r) => r[j]).filter((v) => v !== null && v !== undefined && v !== "");
  if (vals.length < 6) return null;
  const nums = vals.filter((v) => typeof v === "number" && Number.isFinite(v));
  if (nums.length >= 0.8 * vals.length) {
    let lo = Infinity, hi = -Infinity;
    for (const v of nums) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const bins = new Array(12).fill(0);
    for (const v of nums) bins[hi > lo ? Math.min(11, Math.floor(((v - lo) / (hi - lo)) * 12)) : 0]++;
    const top = Math.max(...bins);
    return h("span.prof", { title: `${fmtNum(lo)} to ${fmtNum(hi)} in the rows shown` },
      s("svg", { width: 48, height: 12, viewBox: "0 0 48 12", "aria-hidden": "true" },
        bins.map((c, k) => (c ? s("rect", { x: k * 4, y: 12 - Math.max(1.5, (c / top) * 12), width: 3, height: Math.max(1.5, (c / top) * 12) }) : null))));
  }
  const distinct = new Set(vals.map(String)).size;
  return h("span.prof.words", { title: "distinct values in the rows shown" }, distinct === vals.length ? "all differ" : `${int(distinct)} distinct`);
}

function blockHead(b) {
  return h("div.peek-block-head", h("h3", b.title), b.note ? h("span.small.muted", b.note) : null);
}

// Row positions: 0-based like a data frame's, counted back from the end when only the end is known.
function rowNumber(b, i, n) {
  if (b.start !== null && b.start !== undefined) return int(b.start + i);
  return `−${n - i}`;
}

function tableBlock(b) {
  const cols = b.columns || [];
  const hasIndex = Array.isArray(b.index) && b.index.length;
  const numbered = b.window !== false;
  const types = b.types || [];
  const profiles = (b.rows || []).length >= 6 ? cols.map((_, j) => (types[j] === "bases" || types[j] === "quality" ? null : profile(b.rows, j))) : [];
  const head = h("tr",
    numbered ? h("th.rn", { scope: "col", title: b.start === null || b.start === undefined ? "Counted back from the end" : "Position, counted from 0" }, b.start === null || b.start === undefined ? "from end" : "row") : null,
    hasIndex ? h("th.ix", { scope: "col" }, b.index_name || "name") : null,
    cols.map((c, j) => h("th", { scope: "col" }, h("span", c),
      types[j] && types[j] !== "bases" && types[j] !== "quality" ? h("small", types[j]) : null, profiles[j] || null)));
  const cell = (v, j) => {
    if (types[j] === "bases" && typeof v === "string") return h("td.seqcell", bases(v));
    if (types[j] === "quality" && typeof v === "string") return h("td.qualcell.mono", { title: v.length > 40 ? v : null }, v);
    return h(`td${typeof v === "number" ? ".num" : ""}`, { title: typeof v === "string" && v.length > 40 ? v : null }, v === null || v === undefined ? h("span.muted", "—") : fmtNum(v));
  };
  const rows = (b.rows || []).map((r, i) => h("tr",
    numbered ? h("td.rn", rowNumber(b, i, b.rows.length)) : null,
    hasIndex ? h("th.ix", { scope: "row", title: String(b.index[i] ?? "") }, String(b.index[i] ?? "—")) : null,
    r.map((v, j) => cell(v, j))));
  const empty = !rows.length ? h("tr", h("td.muted", { colSpan: cols.length + 2 }, "No rows.")) : null;
  return h("section.peek-block",
    blockHead(b),
    h("div.table-wrap.peek-table", h("table.t", h("thead", head), h("tbody", rows, empty))),
    b.total ? h("p.small.muted", `${int(b.rows.length)} of ${int(b.total)}`) : null);
}

// A corner of a counts matrix: zeros as dots, other values washed in blue by their size.
function matrixBlock(b, legend = true) {
  const vals = b.values || [];
  let max = 0;
  for (const r of vals) for (const v of r) if (v > max) max = v;
  const extras = Object.entries(b.extra || {});
  const head = h("tr",
    h("th.corner", { scope: "col" }, h("span", b.row_label || "row"), h("span.muted", " × ", b.col_label || "column")),
    (b.cols || []).map((c) => h("th.col", { scope: "col", title: String(c) }, h("span", String(c)))),
    extras.map(([k], i) => h(`th.extra${i === 0 ? ".first" : ""}`, { scope: "col" }, k)));
  const body = (b.rows || []).map((label, i) => h("tr",
    h("th.rowlab", { scope: "row", title: String(label) }, h("span.rn", rowNumber(b, i, b.rows.length)), h("span", String(label))),
    (vals[i] || []).map((v) => {
      if (!v) return h("td.z", { "aria-label": "0" }, h("i"));
      const t = h("td", fmtNum(v));
      const a = max > 0 ? 0.1 + 0.55 * (v / max) : 0;
      t.style.backgroundColor = `color-mix(in srgb, var(--blue) ${Math.round(a * 100)}%, transparent)`;
      return t;
    }),
    extras.map(([, xs], j) => h(`td.extra${j === 0 ? ".first" : ""}`, fmtNum(xs[i])))));
  const none = !(b.cols || []).length;
  return h("section.peek-block",
    blockHead(b),
    h("div.peek-matrix-wrap", h("table.peek-matrix", h("caption.sr-only", b.title), h("thead", head), h("tbody", body))),
    none || !legend ? null : h("p.small.muted.peek-legend", h("span.peek-dot"), " is a zero. The darker a cell, the larger its count among those shown."));
}

function textBlock(b) {
  const first = b.first;
  const n = (b.lines || []).length;
  return h("section.peek-block", blockHead(b),
    h("pre.peek-lines", (b.lines || []).map((l, i) => h("span.line",
      h("span.ln", first ? String(first + i) : `−${n - i}`), l || " "))));
}

// A read's quality, one bar per base: tall is confident (Phred 40), short is not.
function qualityBars(q) {
  if (!q || q === "*") return null;
  const w = Math.min(q.length, 400);
  const bars = [];
  for (let i = 0; i < w; i++) {
    const p = Math.max(0, Math.min(41, q.charCodeAt(i) - 33));
    bars.push(s("rect", { x: i, y: 41 - p, width: 1, height: p }));
  }
  const mean = [...q.slice(0, w)].reduce((a, c) => a + c.charCodeAt(0) - 33, 0) / Math.max(w, 1);
  return h("div.peek-qual", s("svg", { viewBox: `0 0 ${w} 41`, preserveAspectRatio: "none", role: "img", "aria-label": `Base qualities, mean ${mean.toFixed(1)}` }, bars),
    h("span.small.muted", `quality, mean ${mean.toFixed(0)}`));
}

function recordsBlock(b) {
  return h("section.peek-block", blockHead(b),
    h("ol.peek-records", { start: b.start !== null && b.start !== undefined ? b.start + 1 : null },
      (b.records || []).map((r) => h("li",
        h("div.peek-rec-head", h("b.mono", r.name), h("span.small.muted", `${int(r.length)} bases, GC ${Math.round((r.gc || 0) * 100)}%`)),
        h("div.peek-seq.mono", bases(r.seq)),
        qualityBars(r.qual)))));
}

function treeBlock(b) {
  return h("section.peek-block", blockHead(b),
    h("ul.peek-tree", (b.items || []).map((it) => h("li", { style: { paddingLeft: `${(it.depth || 0) * 16}px` } },
      h("span.mono", it.name), h("span.small.muted", it.type), it.size ? h("span.small.muted", bytes(it.size)) : null))));
}

function keysBlock(b) {
  return h("section.peek-block", blockHead(b),
    h("dl.kv.compact.peek-keys", (b.items || []).flatMap((it) => [h("dt.mono", it.name),
      h("dd", it.value !== undefined && it.value !== null ? fmtNum(it.value) : it.type || "")])));
}

function cssColor(name) {
  const probe = document.createElement("span");
  probe.style.color = `var(${name})`;
  document.body.append(probe);
  const c = getComputedStyle(probe).color;
  probe.remove();
  const m = /(\d+(?:\.\d+)?)[ ,]+(\d+(?:\.\d+)?)[ ,]+(\d+(?:\.\d+)?)/.exec(c);
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : [46, 119, 196];
}

function imageBlock(b) {
  const [hgt, wid, ch] = b.shape;
  const canvas = h("canvas.peek-image", { width: wid, height: hgt, role: "img", "aria-label": b.title });
  const raw = Uint8Array.from(atob(b.data), (c) => c.charCodeAt(0));
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(wid, hgt);
  const px = img.data;
  const n = wid * hgt;
  if (b.mode === "density") {
    const [r, g, bl] = cssColor("--blue");
    for (let i = 0; i < n; i++) { px[4 * i] = r; px[4 * i + 1] = g; px[4 * i + 2] = bl; px[4 * i + 3] = raw[i] ? 40 + raw[i] * 215 / 255 : 0; }
  } else if (ch === 3) {
    for (let i = 0; i < n; i++) { px[4 * i] = raw[3 * i]; px[4 * i + 1] = raw[3 * i + 1]; px[4 * i + 2] = raw[3 * i + 2]; px[4 * i + 3] = 255; }
  } else {
    for (let i = 0; i < n; i++) { px[4 * i] = px[4 * i + 1] = px[4 * i + 2] = raw[i]; px[4 * i + 3] = 255; }
  }
  ctx.putImageData(img, 0, 0);
  const long = Math.max(wid, hgt);
  if (long < 320) {                                   // small pictures drawn larger; very small ones with sharp pixels
    canvas.style.width = `${Math.round((wid * 320) / long)}px`;
    if (long <= 160) canvas.classList.add("pixelated");
  }
  return h("section.peek-block", blockHead(b),
    h("figure.peek-figure", { class: b.mode === "density" ? "density" : null }, canvas,
      b.caption ? h("figcaption.small.muted", b.caption) : null));
}

function filesBlock(b, onPath) {
  return h("section.peek-block", blockHead(b),
    h("div.table-wrap", h("table.t", h("thead", h("tr", h("th", "Name"), h("th", "What"), h("th.num", "Size"), h("th", "Modified"))),
      h("tbody", (b.entries || []).map((e) => h("tr",
        h("td", onPath && e.path ? h("button.linklike", { type: "button", onclick: () => onPath(e.path) }, icon(e.dir ? "folder" : "file", 14), e.name) : e.name),
        h("td", e.kind === "folder" ? h("span.muted", "folder") : kindChip(e.kind)),
        h("td.num", e.size === null || e.size === undefined ? "" : bytes(e.size)),
        h("td.small.muted", e.modified || "")))))));
}

// Counts by name (records per contig, reads per reference), as bars; a bar picks its name.
function barsBlock(b, onPick) {
  const rows = (b.labels || []).map((label, i) => ({ label, value: (b.values || [])[i] || 0 }));
  return h("section.peek-block", blockHead(b),
    hbars(rows, { fmt: (v) => int(v), onPick: onPick ? (r) => onPick(r.label) : null }),
    onPick ? h("p.small.muted", "Choose one to look at its first records.") : null);
}

// A region to look at: typed as samtools prints one, or picked among the contigs.
function regionControl(spec, onPart) {
  if (!spec || !onPart) return null;
  const input = h("input.input.mono", { value: spec.value || "", placeholder: spec.example || "chr1:1-1,000,000",
    "aria-label": "Region: a contig, or contig:start-end", spellcheck: false });
  const counts = Object.fromEntries((spec.contigs || []).map((c, i) => [c, (spec.counts || [])[i]]));
  const chips = [...(spec.contigs || [])].filter((c) => counts[c]).sort((a, b) => (counts[b] || 0) - (counts[a] || 0)).slice(0, 10);
  const form = h("form.peek-region", { onsubmit: (e) => { e.preventDefault(); onPart(input.value.trim()); } },
    h("label.small.muted", { for: "peek-region-input" }, "Region"),
    h("div.row.tight.grow", Object.assign(input, { id: "peek-region-input" }),
      h("button.btn", { type: "submit" }, icon("search", 14), "Look"),
      spec.value ? h("button.btn.quiet", { type: "button", onclick: () => onPart("") }, "The whole file") : null),
    chips.length > 1 ? h("div.row.tight.peek-contigs", chips.map((c) => h(`button.chip${spec.value === c ? ".on" : ""}`, { type: "button", title: counts[c] ? `${int(counts[c])} records` : null, onclick: () => onPart(c) }, c)),
      (spec.total || 0) > chips.length ? h("span.small.muted", `of ${int(spec.total)} contigs`) : null) : null);
  return form;
}

const RENDER = { table: tableBlock, matrix: matrixBlock, text: textBlock, records: recordsBlock, tree: treeBlock, keys: keysBlock, image: imageBlock };

// d: a /api/peek result. onPart(part) re-looks at one part; onPath(path) looks at another path.
export function peekView(d, { onPart, onPath, actions } = {}) {
  const read = d.read_bytes !== undefined ? `${bytes(d.read_bytes)} read in ${secs(d.seconds || 0)}` : null;
  const pictures = (d.blocks || []).filter((b) => b.type === "image");
  const rest = (d.blocks || []).filter((b) => b.type !== "image");
  return h("article.peek",
    h("header.peek-head",
      h("div.row.spread",
        h("div.grow", h("h2", d.title || d.name), d.what ? h("p.peek-what", d.what) : null),
        actions || null),
      h("div.row.peek-meta",
        d.format ? h("span.chip", d.format) : null,
        d.remote ? h("span.chip", icon("external", 12), "read where it sits") : null,
        h("span.small.muted.mono", { title: d.url || d.path }, d.url || d.path),
        read ? h("span.small.muted", read) : null)),
    partsControl(d.parts, onPart),
    regionControl(d.region, onPart),
    facts(d.facts),
    (d.notes || []).length ? h("div.note", d.notes.map((n) => h("p", n))) : null,
    pictures.length ? h("div.peek-pictures", pictures.map(imageBlock)) : null,
    rest.map((b, i) => (b.type === "files" ? filesBlock(b, onPath)
      : b.type === "bars" ? barsBlock(b, d.region && onPart ? onPart : null)
        : b.type === "matrix" ? matrixBlock(b, rest.findIndex((x) => x.type === "matrix") === i)
          : (RENDER[b.type] || keysBlock)(b))));
}

export function peekHref(path, { end = "head", n, part } = {}) {
  const q = new URLSearchParams({ path });
  if (end && end !== "head") q.set("end", end);
  if (n) q.set("n", String(n));
  if (part) q.set("part", part);
  return `#/peek?${q.toString()}`;
}

export function peekButton(path, { label = "Look inside", small = true, quiet = false } = {}) {
  return h(`a.btn${small ? ".small" : ""}${quiet ? ".quiet" : ""}`, { href: peekHref(path), title: `The first records of ${basename(path)}, shaped to what it is` },
    icon("eye", 14), label);
}
