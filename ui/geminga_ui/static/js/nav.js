// Places: where you are in a dataset, written as a link, remembered per dataset, carried to
// other datasets.
//
// A place is { tab, window, rung, genes, axis, index, channel, zoom } — whichever of those the
// dataset's screen understands. Every screen keeps the address bar on the place it shows: small
// moves replace the current history entry, jumps (a bookmark, a region, a search result, the
// next stop of a tour) add one — so the browser's Back and Forward buttons go back to where you
// were, across datasets too, and reloading the page lands where it was.

import { api, waitJob } from "./api.js";
import { refreshDatasets } from "./state.js";
import { dispatch, noteHash } from "./router.js";

export const TAB = { map: "map", rows: "rows", image: "image", volume: "volume", sequence: "records" };
const KEYS = ["window", "rung", "genes", "axis", "index", "channel", "zoom"];

const fmt = (v) => (Number.isInteger(v) ? String(v) : String(+Number(v).toPrecision(7)));

// Commas stay commas, so a link reads as it is: #/d/d1/map?window=1200,1800,900,1400&rung=50
export function placeQuery(place = {}) {
  const parts = [];
  for (const k of KEYS) {
    const v = place[k];
    if (v === undefined || v === null || (Array.isArray(v) && !v.length)) continue;
    const text = Array.isArray(v) ? v.map((x) => (typeof x === "number" ? fmt(x) : String(x))).map(encodeURIComponent).join(",") : encodeURIComponent(String(v));
    parts.push(`${k}=${text}`);
  }
  return parts.join("&");
}

export function placeHref(id, family, place = {}) {
  const tab = place.tab || TAB[family] || "";
  const q = placeQuery(place);
  return `#/d/${id}${tab ? "/" + tab : ""}${q ? "?" + q : ""}`;
}

// The query of a link, read back into a place; only what parses survives.
export function parsePlace(query = {}) {
  const out = {};
  const nums = (s) => String(s).split(",").map(Number);
  if (query.window) {
    const w = nums(query.window);
    if ([2, 4, 6].includes(w.length) && w.every(Number.isFinite)) out.window = w;
  }
  for (const k of ["rung", "axis", "channel", "zoom"]) {
    if (query[k] !== undefined && query[k] !== "" && Number.isFinite(Number(query[k]))) out[k] = Math.round(Number(query[k]));
  }
  if (query.index !== undefined && query.index !== "") {
    const i = nums(query.index);
    if (i.every(Number.isFinite)) out.index = i.length === 1 ? i[0] : i.map(Math.round);
  }
  if (query.genes) out.genes = String(query.genes).split(",").map((s) => s.trim()).filter(Boolean);
  return out;
}

export const isEmpty = (place) => !place || !KEYS.some((k) => place[k] !== undefined);

// ---- memory: the last place per dataset, in this browser ---------------------------------
const STORE = "geminga.places.v1";

function load() {
  try { return JSON.parse(localStorage.getItem(STORE) || "{}") || {}; } catch { return {}; }
}
function save(m) {
  try { localStorage.setItem(STORE, JSON.stringify(m)); } catch { /* private mode: memory is a convenience */ }
}

const memKey = (d) => (d && (d.key || d.target || d.id)) || null;

export function remember(d, family, place) {
  const k = memKey(d);
  if (!k || isEmpty(place)) return;
  const m = load();
  m[k] = { id: d.id, name: d.name, target: d.target, family, place, t: Date.now() / 1000 };
  const keys = Object.keys(m);
  if (keys.length > 200) {                            // keep the 200 most recent
    keys.sort((a, b) => (m[a].t || 0) - (m[b].t || 0)).slice(0, keys.length - 200).forEach((x) => delete m[x]);
  }
  save(m);
}

export function recall(d) {
  const k = memKey(d);
  const hit = k ? load()[k] : null;
  return hit ? hit.place : null;
}

export function recallByKey(key) {
  const hit = key ? load()[key] : null;
  return hit || null;
}

export function recentPlaces(n = 8) {
  const m = load();
  return Object.entries(m).map(([key, v]) => ({ key, ...v })).sort((a, b) => (b.t || 0) - (a.t || 0)).slice(0, n);
}

// ---- the address bar follows the screen ----------------------------------------------------
// A jump adds a history entry, a drift replaces the current one; neither re-renders the screen.
export function setPlace(d, family, place, { jump = false } = {}) {
  const href = placeHref(d.id, family, place);
  remember(d, family, place);
  if (location.hash === href) return;
  try {
    if (jump) history.pushState(null, "", href);
    else history.replaceState(null, "", href);
    noteHash();
  } catch { /* a sandboxed frame may refuse; the screen still works */ }
}

// Go to a place on a dataset that is open (a link), or open it first with the default slice.
export function goPlace(id, family, place) {
  const href = placeHref(id, family, place);
  if (location.hash === href) { dispatch(); return; }
  location.hash = href;
}

export async function openAndGo(target, family, place, { kind } = {}) {
  const res = await api.post("/api/datasets", { target, kind, reuse: true });
  await refreshDatasets();
  if (res.job) waitJob(res.job).then(refreshDatasets).catch(() => refreshDatasets());
  const fam = family || res.dataset.family;
  goPlace(res.dataset.id, fam, place || {});
  return res.dataset;
}

// Back to the last place a dataset was looked at: this browser's memory if it has one, else
// the journal's last window of it (which also opens it when it is not open).
export async function reopen({ key, path, family, open_as }) {
  const mem = recallByKey(key) || (path ? recallByKey(path) : null);
  if (open_as) return goPlace(open_as, family, (mem && mem.place) || {});
  if (mem && path) return openAndGo(path, family || mem.family, mem.place);
  const r = await api.post("/api/journal/replay", { dataset: key || path });
  await refreshDatasets();
  if (r.job) waitJob(r.job).then(refreshDatasets).catch(() => refreshDatasets());
  goPlace(r.dataset.id, r.dataset.family, r.place || {});
  return r;
}

// A region of the library (a rectangle or polygon on a map, an interval of rows), with room
// around it.
export function regionPlace(rec, family, pad = 0.25) {
  const b = rec.bounds;
  if (!b) return {};
  if (b.length >= 4) {
    const w = b[1] - b[0], h = b[3] - b[2];
    return { window: [b[0] - w * pad, b[1] + w * pad, b[2] - h * pad, b[3] + h * pad] };
  }
  const n = b[1] - b[0];
  return { window: [Math.max(0, Math.floor(b[0] - n * pad)), Math.ceil(b[1] + n * pad)], tab: TAB[family] };
}

export function round(w, span) {
  // whole units when the window is wide, a few decimals when it is narrow
  const d = span > 200 ? 0 : span > 20 ? 1 : 2;
  return w.map((v) => +Number(v).toFixed(d));
}
