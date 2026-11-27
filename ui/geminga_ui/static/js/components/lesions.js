// Lesion measurements as a table a reader compares: size, the long axis, how elongated and how
// round, the nearest other lesion, and for each scan of the timepoint how bright the lesion is
// against the ring of tissue around it. Sortable by any column; a row goes to the lesion.

import { h } from "../dom.js";
import { table } from "./ui.js";
import { num, int } from "../format.js";

export const STATUS = { first: "First seen", new: "New", persisting: "Lasting", merged: "Merged", split: "Split",
  regrouped: "Regrouped", gone: "Gone", "split off": "Split off", "merged into": "Merged into another" };
export const TREND = { enlarging: "enlarging", shrinking: "shrinking", stable: "stable" };

const head = (text, title) => h("span", { title }, text);

export function statusText(st) {
  if (!st) return "—";
  const s = STATUS[st.status] || st.status;
  return st.trend ? `${s}, ${TREND[st.trend] || st.trend}` : s;
}

// rows: the lesions of one `measure` result; trackOf(lesionId) -> { track, status, trend } or null
export function lesionTable(result, { onRow, trackOf, selected } = {}) {
  const seqs = result.sequences || [];
  const ratio = (r, s) => { const v = r.intensity && r.intensity[s]; return v && Number.isFinite(v.ratio) ? v.ratio : null; };
  const cols = [
    { key: "id", label: head("#", "By size: 1 is the largest"), num: true },
    { key: "mm3", label: "mm³", num: true, render: (r) => num(r.mm3) },
    { key: "long", label: head("Long axis", "The longest of the three principal axes, in mm"), num: true, sort: (r) => r.axes_mm[0], render: (r) => num(r.axes_mm[0]) },
    { key: "elongation", label: head("Long ÷ short", "The longest principal axis over the shortest"), num: true,
      sort: (r) => (r.small ? -1 : r.elongation), render: (r) => (r.small ? h("span.muted", { title: "A few voxels: the shape is the grid's" }, "—") : r.elongation.toFixed(2)) },
    { key: "sphericity", label: head("Round", "Sphericity: 1 for a ball, lower for flat, long or ragged shapes"), num: true,
      sort: (r) => (r.small || r.sphericity === null ? -1 : r.sphericity), render: (r) => (r.small || r.sphericity === null ? h("span.muted", "—") : r.sphericity.toFixed(2)) },
    { key: "nearest_mm", label: head("Nearest", "Centroid to centroid, to the nearest other lesion, in mm"), num: true,
      render: (r) => (r.nearest_mm === null || r.nearest_mm === undefined ? "—" : num(r.nearest_mm)) },
    ...seqs.map((s) => ({ key: `ratio_${s}`, label: head(`${s} ÷ ring`, `The lesion's median in ${s} over the median of the ${result.ring_mm} mm of tissue around it`),
      num: true, sort: (r) => ratio(r, s), render: (r) => { const v = ratio(r, s); return v === null ? "—" : `${v.toFixed(2)}×`; } })),
  ];
  if (trackOf) {
    cols.push({ key: "track", label: "Track", sort: (r) => { const t = trackOf(r.id); return t ? Number(String(t.track).slice(1)) : 1e9; }, render: (r) => { const t = trackOf(r.id); return t ? t.track : "—"; } });
    cols.push({ key: "status", label: "Since before", sort: (r) => statusText(trackOf(r.id)), render: (r) => statusText(trackOf(r.id)) });
  }
  return table(cols, result.lesions || [], { onRow, selected, empty: "No lesions in this mask.", caption: "Lesion measurements", rowKey: (r) => String(r.id) });
}

// One sentence on a timepoint's lesions.
export function lesionSummary(m) {
  const parts = [`${int(m.n)} lesion${m.n === 1 ? "" : "s"}, ${num(m.mm3)} mm³ in all`];
  if (m.n) parts.push(`${int(m.n_3mm)} with a long axis of 3 mm or more`);
  if (m.measured < m.n) parts.push(`the largest ${int(m.measured)} measured`);
  if (m.approximate) parts.push(`read at every ${m.stride}th voxel`);
  return parts.join("; ") + ".";
}
