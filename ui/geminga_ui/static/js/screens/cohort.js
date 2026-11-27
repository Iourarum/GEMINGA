// A study's subjects side by side: who was seen when and with which sequences, the lesions of
// every timepoint's mask with what changed since the timepoint before, and — beside them — what
// is known of each subject: BIDS participants.tsv and sessions.tsv, or any table with a subject
// column, joined on the subject; and the files elsewhere under the folders that name them (an
// RNA-seq table, a genotype file). The CSV is one row per subject and timepoint, the shape a
// mixed model wants.

import { h, icon, mount } from "../dom.js";
import { api } from "../api.js";
import { int, num, basename, ago } from "../format.js";
import { errorNote, table, runJob, toast } from "../components/ui.js";
import { go } from "../router.js";

const dirname = (p) => String(p).replace(/[\\/][^\\/]*$/, "");

export async function cohort(root, q) {
  const host = h("div");
  mount(root, h("section.screen.wide", host));
  mount(host, h("p.muted", "Grouping the scans…"));
  let tablePath = q.table || "", column = q.column || "";

  async function draw() {
    let c;
    try {
      c = await api.get("/api/cohort", { root: q.root, table: tablePath || undefined, column: column || undefined });
    } catch (e) { mount(host, errorNote(e)); return; }
    const rep = c.report || {};
    const joined = c.table || {};
    const extra = (joined.columns || []).slice(0, 6);
    const measureBtn = h(`button.btn${c.masks && c.counted < c.masks ? ".primary" : ""}`, { title: "Count the lesions of every timepoint's mask, and what changed between timepoints; what is counted is kept for next time" },
      icon("rows", 14), c.counted ? (c.counted < c.masks ? `Count the other ${int(c.masks - c.counted)} masks` : "Count again") : "Count every subject's lesions");
    measureBtn.addEventListener("click", async () => {
      try {
        const r = await runJob(measureBtn, () => api.post("/api/cohort/measure", { root: q.root }));
        if (r && r.errors) toast(`${r.errors} mask${r.errors === 1 ? "" : "s"} could not be read: ${(r.failed[0] || {}).error || ""}`, "warn", 8000);
        draw();
      } catch { /* runJob said so */ }
    });
    const pathIn = h("input.input.mono", { id: "cohort-table", value: tablePath, placeholder: joined.path && !tablePath ? basename(joined.path) : "a CSV, TSV, Parquet or Excel table with a subject column", "aria-label": "Table about the subjects" });
    const colIn = h("input.input", { value: column, placeholder: joined.column || "subject column", "aria-label": "Its subject column", size: 14 });
    const joinBtn = h("button.btn.small", { onclick: () => { tablePath = pathIn.value.trim(); column = colIn.value.trim(); address(); draw(); } }, "Join");
    const rows = c.subjects.map((s) => summarise(s));
    mount(host,
      h("div.screen-head", h("h1", c.root.split(/[\\/]/).pop() || c.root),
        h("p.sub", `${int(rep.subjects)} subject${rep.subjects === 1 ? "" : "s"}, ${int(rep.sessions)} timepoints in all, ${int(rep.longitudinal)} seen more than once, ${int(rep.with_mask)} with masks.`),
        h("div.mono.small.muted", c.root)),
      h("div.cohort-bar",
        h("div.cohort-count", measureBtn,
          h("p.small.muted", c.masks ? `${int(c.counted)} of ${int(c.masks)} masks counted.` : "No masks in this study.")),
        h("div.cohort-join",
          h("label.small", { for: "cohort-table" }, "Beside them: a table about the subjects"),
          h("div.row", pathIn, colIn, joinBtn),
          h("p.small.muted", joined.path ? `${basename(joined.path)}: ${int(joined.matched)} of ${int(c.subjects.length)} subjects matched by its ${joined.column || "?"} column${joined.rows !== undefined ? ` (${int(joined.rows)} rows)` : ""}.` : "No participants.tsv here: name a table about the subjects to join it.")),
        h("button.btn", { title: "One row per subject and timepoint, with the joined columns", onclick: () => api.download("/api/cohort/csv", { root: q.root, table: tablePath || undefined, column: column || undefined }) }, icon("download", 14), "CSV")),
      c.subjects.length ? table([
        { key: "id", label: "Subject", render: (x) => h("b", x.id) },
        { key: "n_tp", label: "Timepoints", num: true, render: (x) => h("span", { title: x.timepoints.map((t) => t.session).join(", ") }, int(x.n_tp)) },
        { key: "seqs", label: "Sequences", sort: false, render: (x) => x.seqs.join(", ") },
        { key: "first", label: "Lesions", num: true, sort: (x) => (x.last === null ? -1 : x.last), render: (x) => trend(x.first, x.last, int) },
        { key: "vol", label: "mm³", num: true, sort: (x) => (x.lastV === null ? -1 : x.lastV), render: (x) => trend(x.firstV, x.lastV, num) },
        { key: "new", label: "New", num: true, sort: (x) => (x.new === null ? -1 : x.new), render: (x) => (x.new === null ? "—" : int(x.new)) },
        { key: "enlarging", label: "Enlarging", num: true, sort: (x) => (x.enlarging === null ? -1 : x.enlarging), render: (x) => (x.enlarging === null ? "—" : int(x.enlarging)) },
        ...extra.map((k) => ({ key: `info_${k}`, label: k, sort: (x) => (x.info ? x.info[k] : null), render: (x) => (x.info && x.info[k] !== null && x.info[k] !== undefined ? String(x.info[k]) : "—") })),
        { key: "elsewhere", label: "Elsewhere", num: true, sort: (x) => x.elsewhere.length,
          render: (x) => (x.elsewhere.length ? h("a.small", { href: `#/open?path=${encodeURIComponent(dirname(x.elsewhere[0].path))}`, title: x.elsewhere.map((f) => f.path).join("\n"), onclick: (e) => e.stopPropagation() }, `${x.elsewhere.length} file${x.elsewhere.length === 1 ? "" : "s"}`) : "—") },
        { key: "go", label: "", sort: false, render: (x) => h("a.btn.small", { href: `#/study?${new URLSearchParams({ root: c.root, subject: x.id })}`, onclick: (e) => e.stopPropagation() }, "Open") },
      ], rows, { onRow: (x) => go(`/study?${new URLSearchParams({ root: c.root, subject: x.id })}`), caption: "The subjects of this study" })
        : h("div.empty", h("p", "No subject layout was recognised in this folder.")),
      (c.unassigned || []).length ? h("details", h("summary.small", `${c.unassigned.length} scan${c.unassigned.length === 1 ? "" : "s"} matched no layout`),
        h("ul.small.mono", c.unassigned.map((u) => h("li", u)))) : null,
      h("p.small.muted.cohort-note", "Lesions are each mask's 26-connected pieces; New and Enlarging add up the changes between consecutive timepoints, through the alignment when a subject's timepoints were aligned. Measurements, not diagnoses."),
      indexLine(c.index));
  }

  // the files elsewhere come from the index of the folders: say how old it is, and walk again
  function indexLine(ix) {
    if (!ix) return null;
    const btn = h("button.btn.small.quiet", { title: "Walk the folders again for files that name the subjects" }, icon("refresh", 13), "Walk the folders again");
    btn.addEventListener("click", async () => {
      try { await runJob(btn, () => api.post("/api/index/scan", {})); draw(); } catch { /* runJob said so */ }
    });
    return h("p.small.muted.cohort-note.row",
      ix.state === "scanning" ? "The folders are being walked; Elsewhere fills in as they are."
        : ix.scanned_at ? `Elsewhere lists files under your folders whose paths carry the subject's id (folders last walked ${ago(ix.scanned_at)}).`
          : "Elsewhere needs a walk of your folders.", btn);
  }

  function address() {
    const qs = new URLSearchParams({ root: q.root });
    if (tablePath) qs.set("table", tablePath);
    if (column) qs.set("column", column);
    try { history.replaceState(null, "", `#/study?${qs}`); } catch { /* sandboxed */ }
  }

  await draw();
  return {};
}

function summarise(s) {
  const tps = s.timepoints;
  const counted = tps.filter((t) => t.lesions !== undefined && t.lesions !== null);
  const sum = (k) => {
    const xs = tps.filter((t) => t.changes).map((t) => t.changes[k] || 0);
    return xs.length ? xs.reduce((a, b) => a + b, 0) : null;
  };
  return {
    ...s,
    n_tp: tps.length,
    seqs: [...new Set(tps.flatMap((t) => t.sequences))],
    first: counted.length ? counted[0].lesions : null,
    last: counted.length ? counted[counted.length - 1].lesions : null,
    firstV: counted.length ? counted[0].mm3 : null,
    lastV: counted.length ? counted[counted.length - 1].mm3 : null,
    new: sum("new"),
    enlarging: sum("enlarging"),
  };
}

function trend(a, b, fmt) {
  if (a === null && b === null) return "—";
  if (a === b || b === null) return fmt(a);
  return h("span.nowrap", { title: "first timepoint → last" }, `${fmt(a)} → ${fmt(b)}`);
}
