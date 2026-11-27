// A study: one subject's scans side by side — a row per timepoint, a column per sequence — all
// at the same point. Click in any of them and every scan moves there; step through the slices of
// one and the others follow, millimetre for millimetre. Each timepoint's mask is drawn over its
// scans, its lesions can be stepped through with N, and what changed between two timepoints is
// listed: the lesions that are new, those gone, those that grew.
//
// The timepoints are placed by the scanner's millimetres until they are aligned: a rigid
// registration of each later timepoint to the first, kept with the scans, after which every
// scan shows the same place in the head even when the head moved between sessions. Within a
// timepoint, scans share their session's millimetres. F flickers each scan with the same
// sequence of the timepoint before, through the alignment. The lesions of every timepoint can
// be measured — size, shape, place, brightness against the tissue around them — and followed
// from one timepoint to the next, with the lesion load over time; every table goes out as CSV.

import { h, icon, mount, debounce } from "../dom.js";
import { api, waitJob } from "../api.js";
import { refreshDatasets, dataset as findDs, datasets } from "../state.js";
import { int, num, bytes } from "../format.js";
import { errorNote, showError, tip, hideTip, toast, seg, progress, table, runJob, tabs } from "../components/ui.js";
import { setScreenCommands } from "../actions.js";
import { noteHash, go } from "../router.js";
import { tour } from "../components/places.js";
import { lesionTable, lesionSummary, statusText } from "../components/lesions.js";
import { timeline } from "../charts/timeline.js";
import { cohort } from "./cohort.js";
import * as G from "../volgeo.js";

const STATUS_TEXT = { new: "New", gone: "Gone", persisting: "Lasting", merged: "Merged", split: "Split", regrouped: "Regrouped" };
const TREND_TEXT = { enlarging: "enlarging", shrinking: "shrinking", stable: "stable" };

// One screen, four states — the chooser, a folder's subjects, a scan to place, the viewer — so
// a new study (another subject, other scans) starts afresh, and a new point or plane in the
// address of the same study (Back, Forward) only moves the one on show.
const identity = (q = {}) => [q.root || "", q.subject || "", q.ids || "", q.path || ""].join("|");

export async function render(root, r) {
  let inner = null, token = 0, shown = r;
  async function show(rr) {
    const my = ++token;
    if (inner && inner.cleanup) { try { inner.cleanup(); } catch (e) { console.error(e); } }
    inner = null;
    root.classList.remove("full");
    const out = (await mode(root, rr)) || {};
    if (my !== token) { if (out.cleanup) out.cleanup(); return; }
    inner = out;
  }
  await show(r);
  return {
    update(nr) {
      const same = identity(shown.query) === identity(nr.query);
      shown = nr;
      if (same && inner && inner.update) inner.update(nr);
      else show(nr);
    },
    cleanup() { token++; if (inner && inner.cleanup) inner.cleanup(); },
  };
}

async function mode(root, r) {
  const q = r.query || {};
  if (!q.root && !q.ids && !q.path) return chooser(root);
  if (q.path && !q.root) {
    mount(root, h("section.screen", h("p.muted", "Finding the study this scan belongs to…")));
    try {
      const s = await api.get("/api/study", { path: q.path });
      const subject = s.subject || (s.subjects && s.subjects.length === 1 ? s.subjects[0].id : null);
      if (!s.root || !(s.subjects || []).length) {
        mount(root, h("section.screen", h("h1", "No study here"), h("p", s.note || "No subject and timepoint layout was recognised around this scan."), h("a.btn", { href: "#/study" }, "Choose a study")));
        return {};
      }
      // a scan, or a folder of one subject: straight to the scans; a folder of several: who is in it
      go(`/study?${new URLSearchParams(subject ? { root: s.root, subject } : { root: s.root })}`, true);
      return {};
    } catch (e) { mount(root, h("section.screen", errorNote(e))); return {}; }
  }
  if (q.root && !q.subject) return cohort(root, q);
  return viewer(root, q);
}

// ---- no study named: the ones under the folders, and the scans open now ------------------------
async function chooser(root) {
  const host = h("div.stack");
  mount(root, h("section.screen",
    h("div.screen-head", h("h1", "Studies"),
      h("p.sub", "One subject's scans side by side, by timepoint and sequence, at the same point in the head; masks over them, lesions measured and followed from one timepoint to the next; a study's subjects beside what is known of them.")),
    host));
  mount(host, h("p.muted", "Looking under your folders…"));
  try {
    const r = await api.get("/api/study/candidates");
    const open = (datasets.get() || []).filter((d) => d.family === "volume" && d.state === "open");
    const parts = [];
    parts.push(h("div.section", h("h2", "Under your folders"),
      r.studies.length ? table([
        { key: "name", label: "Folder", render: (s) => h("div", h("b", s.name), h("div.mono.small.muted.ellipsis", s.root)) },
        { key: "subjects", label: "Subjects", num: true, render: (s) => int(s.subjects) },
        { key: "sessions", label: "Timepoints", num: true, render: (s) => int(s.sessions) },
        { key: "with_mask", label: "With masks", num: true, render: (s) => int(s.with_mask) },
        { key: "sequences", label: "Sequences", render: (s) => Object.keys(s.sequences || {}).join(", ") },
      ], r.studies, { onRow: (s) => go(`/study?${new URLSearchParams({ root: s.root })}`) })
        : h("div.empty", h("p", r.index && r.index.scanning ? "The folders are still being indexed; this fills in as they are." : "No folder of NIfTI scans with several subjects or timepoints was found under your folders."),
          h("a.btn", { href: "#/datasets?type=volume" }, "See every volume"))));
    if (open.length >= 2) {
      const picked = new Set(open.map((d) => d.id));
      parts.push(h("div.section", h("h2", "The scans open now"),
        h("p.small.muted", "Shown side by side and moved together; a mask among them is drawn over the others."),
        h("ul.study-pick", open.map((d) => {
          const cb = h("input", { type: "checkbox", checked: true });
          cb.addEventListener("change", () => { if (cb.checked) picked.add(d.id); else picked.delete(d.id); });
          return h("li", h("label.check", cb, d.name));
        })),
        h("button.btn.primary", { onclick: () => { if (picked.size) go(`/study?ids=${[...picked].join(",")}`); } }, "Show them side by side")));
    }
    mount(host, parts);
  } catch (e) { mount(host, errorNote(e)); }
  return {};
}

// ---- the viewer ---------------------------------------------------------------------------------
async function viewer(root, q) {
  let destroyed = false;
  let plane = G.PLANES.includes(q.plane) ? q.plane : "axial";
  const head = h("div.study-head");
  const grid = h("div.study-grid");
  const side = h("aside.panel.pad.stack.study-side");
  const lesHost = h("section.study-lesions");
  const body = h("div.study-body", h("div.study-main", grid, lesHost), side);
  mount(root, h("section.screen.wide.study-screen", head, body));
  mount(grid, h("div.panel.pad.stack", h("p", "Opening the scans…"), progress(null)));

  // 1. which scans: a subject of a folder, or the open volumes named
  let cells = [], skipped = [], title = "";
  try {
    if (q.root) {
      const o = await api.post("/api/study/open", { root: q.root, subject: q.subject });
      skipped = o.skipped || [];
      await Promise.all(o.datasets.filter((x) => x.job).map((x) => waitJob(x.job).catch(() => null)));
      await refreshDatasets();
      cells = o.datasets.map((x) => ({ id: x.id, session: x.session, sequence: x.sequence }));
      title = `Subject ${o.subject}`;
    } else {
      cells = String(q.ids).split(",").filter(Boolean).map((id) => ({ id, session: "", sequence: null }));
      title = "Scans side by side";
    }
    const infos = await Promise.all(cells.map((c) => api.get(`/api/datasets/${c.id}`).catch((e) => ({ error: e }))));
    cells = cells.map((c, i) => ({ ...c, info: infos[i], d: findDs(c.id) })).filter((c) => !c.info.error && c.info.family === "volume");
    for (const c of cells) {
      c.sequence = c.sequence || c.info.sequence || "unknown";
      c.isSeg = /^SEG/.test(c.sequence) || !!c.info.segmentation;     // an aseg, a SynthSeg: not a lesion mask
      c.isMask = !c.isSeg && (/^MASK/.test(c.sequence) || !!c.info.mask);
      c.name = (c.d && c.d.name) || c.info.name;
    }
  } catch (e) {
    if (!destroyed) mount(grid, errorNote(e));
    return { cleanup: () => { destroyed = true; } };
  }
  if (destroyed) return {};
  if (!cells.filter((c) => !c.isMask && !c.isSeg).length) {
    mount(grid, h("div.empty", h("h3", "No scans to show"), h("p", "None of these could be opened as a volume."), skipped.length ? h("p.small", skipped.map((s) => `${s.path}: ${s.reason}`).join("; ")) : null));
    return {};
  }

  // 2. the layout: rows are timepoints, columns sequences; a timepoint's mask goes over its scans
  const sessions = [...new Set(cells.map((c) => c.session))];
  const scans = cells.filter((c) => !c.isMask && !c.isSeg);
  const columns = q.ids ? scans.map((c) => c.id) : [...new Set(scans.map((c) => c.sequence))];
  const masks = {};
  for (const c of cells.filter((x) => x.isMask)) if (!masks[c.session]) masks[c.session] = c;
  if (q.ids && cells.some((c) => c.isMask)) { const m = cells.find((c) => c.isMask); for (const s of sessions) masks[s] = m; }
  const world = cells.every((c) => G.hasWorld(c.info));
  const frames = [...new Set(cells.map((c) => c.info.frame))];
  let masksOn = true;

  // how the timepoints line up: for each, the first timepoint's millimetres to its own
  let align = null, useAlign = q.aligned !== "0";
  const TS = {};
  function applyAlign() {
    for (const s of sessions) {
      const row = align && align.sessions.find((x) => x.session === s);
      const M = useAlign && row && row.matrix && !G.isIdentity(row.matrix) ? row.matrix : null;
      TS[s] = M ? { T: M, Tinv: G.matInv(M) } : null;
    }
  }
  applyAlign();
  const tOf = (s) => TS[s] || null;
  // a place in a timepoint's own millimetres, as the shared point (the first timepoint's)
  const shared = (s, w) => G.matApply(tOf(s) && tOf(s).Tinv, w);
  const own = (s, w) => G.matApply(tOf(s) && tOf(s).T, w);

  // the shared point: millimetres when every scan has an affine, else a fraction of each volume
  const ref = scans[0];
  let P = null, F = null;
  const atQ = String(q.at || "").split(",").map(Number);
  if (world) {
    if (atQ.length === 3 && atQ.every(Number.isFinite)) P = atQ;
    else P = shared(ref.session, G.toWorld(ref.info, ref.info.shape.slice(0, 3).map((n) => (n - 1) / 2)));
  } else {
    const fq = String(q.f || "").split(",").map(Number);
    F = fq.length === 3 && fq.every((v) => Number.isFinite(v) && v >= 0 && v <= 1) ? fq : [0.5, 0.5, 0.5];
  }
  const indexIn = (c) => {
    const shape = c.info.shape;
    if (world) return G.toIndex(c.info, own(c.session, P));
    return F.map((f, a) => f * shape[a] - 0.5);
  };
  const setFrom = (c, idx) => {
    if (world) P = shared(c.session, G.toWorld(c.info, idx));
    else F = idx.map((v, a) => (v + 0.5) / c.info.shape[a]);
  };
  // go to a place given in timepoint s's millimetres (or as voxel `at` of volume `info`)
  function goTo(s, w, at, info, show = false) {
    if (world && w) P = shared(s, w);
    else if (!world && at && info) F = at.map((v, a) => (v + 0.5) / info.shape[a]);
    else return false;
    moved(true);
    if (show) grid.scrollIntoView({ block: "start" });     // picked from a table below the scans
    return true;
  }

  // the flicker: each scan shows the same sequence of the timepoint before (the first, the one
  // after), through the alignment, on its own slice
  let flick = false;
  function otherFor(c) {
    const i = sessions.indexOf(c.session);
    for (const j of [i - 1, i + 1]) {
      const s = sessions[j];
      if (s === undefined) continue;
      const o = scans.find((x) => x.session === s && x.sequence === c.sequence);
      if (o) return o;
    }
    return null;
  }

  // 3. the panes
  const panes = [];
  function makePane(c) {
    const axis = G.axisOf(c.info, plane);
    const lay = G.layout(c.info, axis);
    const cv = h("canvas");
    const label = h("div.viewer-info");
    const el = h("div.viewer.study-pane", { tabIndex: 0, "aria-label": `${c.sequence}${c.session ? `, timepoint ${c.session}` : ""}. Click to move every scan here; arrow keys step through the slices.` }, cv, label);
    const p = { c, axis, lay, cv, label, el, slice: null, meta: null, cache: null, ov: null, ovCache: null, seq: 0, ovSeq: 0, flSeq: 0, fl: null, flCache: null, geo: null, lo: null, hi: null };
    const at = (e) => {
      if (!p.geo) return null;
      const r = el.getBoundingClientRect();
      const fx = (e.clientX - r.left - p.geo.x) / p.geo.w, fy = (e.clientY - r.top - p.geo.y) / p.geo.h;
      const v = G.fromFrac(p.lay, c.info.shape, fx, fy);
      return v ? { ...v, fx, fy } : null;
    };
    let mode = null, wl0 = null;
    const moveTo = (e) => {
      const v = at(e);
      if (!v) return;
      const idx = G.clampIndex(c.info.shape, indexIn(c) || c.info.shape.map((n) => (n - 1) / 2));
      idx[p.lay.rowAx] = v.row; idx[p.lay.colAx] = v.col;
      setFrom(c, idx);
      moved(false);
    };
    el.addEventListener("contextmenu", (e) => e.preventDefault());
    el.addEventListener("pointerdown", (e) => {
      el.focus({ preventScroll: true });
      el.setPointerCapture(e.pointerId);
      if (e.button === 2 && p.meta) { mode = "wl"; wl0 = { x: e.clientX, y: e.clientY, lo: p.lo, hi: p.hi }; return; }
      mode = "move"; moveTo(e);
    });
    el.addEventListener("pointermove", (e) => {
      if (mode === "move") return moveTo(e);
      if (mode === "wl" && wl0) {
        const span = wl0.hi - wl0.lo, centre = (wl0.hi + wl0.lo) / 2;
        const width = Math.max(span * Math.exp((e.clientX - wl0.x) / 200), 1e-6);
        const level = centre - (e.clientY - wl0.y) / 200 * span;
        p.lo = level - width / 2; p.hi = level + width / 2;
        draw(p);
        return;
      }
      const v = at(e);
      if (!v || !p.slice) return hideTip();
      const [sh, sw] = p.meta.shape;
      const k = G.sampleAt(p.lay, sh, sw, v.fx, v.fy);
      const idx = G.clampIndex(c.info.shape, indexIn(c) || [0, 0, 0]);
      idx[p.lay.rowAx] = v.row; idx[p.lay.colAx] = v.col;
      const w = G.toWorld(c.info, idx);
      const lab = masksOn && p.ov ? p.ov.labels[k] : 0;
      const showing = flickOn(p);
      tip(e.clientX, e.clientY, [h("b", num(showing ? p.fl.data[k] : p.slice[k])), ` ${c.sequence}${showing ? `, timepoint ${p.fl.other.session}` : ""}`, h("div.small", `voxel ${idx.join(", ")}`), w ? h("div.small", `${G.mm(w)} mm${tOf(c.session) ? " in this timepoint's space" : ""}`) : null, lab ? h("div.small", `mask label ${lab}`) : null]);
    });
    el.addEventListener("pointerup", () => { mode = null; wl0 = null; });
    el.addEventListener("pointerleave", hideTip);
    el.addEventListener("dblclick", () => { if (p.meta) { p.lo = p.meta.range[0]; p.hi = p.meta.range[1]; draw(p); } });
    el.addEventListener("wheel", (e) => { e.preventDefault(); stepIn(p, e.deltaY > 0 ? 1 : -1); }, { passive: false });
    el.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key;
      if (k === "ArrowUp" || k === "ArrowRight") stepIn(p, 1);
      else if (k === "ArrowDown" || k === "ArrowLeft") stepIn(p, -1);
      else if (k === "PageUp") stepIn(p, 10);
      else if (k === "PageDown") stepIn(p, -10);
      else if (k === "a" || k === "A") setPlane("axial");
      else if (k === "c" || k === "C") setPlane("coronal");
      else if (k === "s" || k === "S") setPlane("sagittal");
      else if (k === "m" || k === "M") toggleMasks();
      else if (k === "f" || k === "F") toggleFlick();
      else if (k === "n") trip.next();
      else if (k === "N") trip.prev();
      else return;
      e.preventDefault();
    });
    return p;
  }

  function stepIn(p, k) {
    const c = p.c;
    const i = indexIn(c);
    if (!i) return;
    const idx = G.clampIndex(c.info.shape, i);
    idx[p.axis] = Math.max(0, Math.min(c.info.shape[p.axis] - 1, idx[p.axis] + k));
    // keep the in-plane position exact: only the slice moves
    const keep = i.slice();
    keep[p.axis] = idx[p.axis];
    setFrom(c, keep);
    moved(false);
  }

  const flickOn = (p) => flick && p.fl && p.meta && p.fl.index === p.meta.index && p.fl.axis === p.axis && p.fl.shape[0] === p.meta.shape[0] && p.fl.shape[1] === p.meta.shape[1];

  function draw(p) {
    const w = p.el.clientWidth, hh = p.el.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    p.cv.width = Math.round(w * dpr); p.cv.height = Math.round(hh * dpr);
    const ctx = p.cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, w, hh);
    const c = p.c, shape = c.info.shape;
    const fi = indexIn(c);
    const out = !fi || !G.inside(shape, fi);
    const idx = fi ? G.clampIndex(shape, fi) : shape.map((n) => Math.floor(n / 2));
    const showing = flickOn(p);
    p.label.textContent = `slice ${idx[p.axis]} of ${shape[p.axis] - 1}${out ? ", outside" : ""}${showing ? `, showing timepoint ${p.fl.other.session}` : ""}`;
    p.label.title = out ? "The point is outside this scan: the nearest slice is shown, dimmed" : "";
    p.el.classList.toggle("outside", out);
    p.el.classList.toggle("flicked", !!showing);
    if (!p.slice) return;
    const [sh, sw] = p.meta.shape;
    let image;
    if (showing) {
      // the other timepoint's window, where this one's sits in its own range
      const [r0, r1] = p.meta.range, [s0, s1] = p.fl.range;
      const f = (v) => s0 + ((v - r0) / Math.max(r1 - r0, 1e-12)) * (s1 - s0);
      const lo = f(p.lo), hi = f(p.hi);
      if (!p.flCache || p.flCache.fl !== p.fl || p.flCache.lo !== lo || p.flCache.hi !== hi) {
        p.flCache = { fl: p.fl, lo, hi, canvas: G.greyCanvas(p.fl.data, sh, sw, p.lay, lo, hi) };
      }
      image = p.flCache.canvas;
    } else {
      if (!p.cache || p.cache.slice !== p.slice || p.cache.lo !== p.lo || p.cache.hi !== p.hi) {
        p.cache = { slice: p.slice, lo: p.lo, hi: p.hi, canvas: G.greyCanvas(p.slice, sh, sw, p.lay, p.lo, p.hi) };
      }
      image = p.cache.canvas;
    }
    const box = G.fit(c.info, p.lay, w, hh);
    ctx.imageSmoothingEnabled = true;
    ctx.globalAlpha = out ? 0.45 : 1;
    ctx.drawImage(image, box.x, box.y, box.w, box.h);
    ctx.globalAlpha = 1;
    if (masksOn && p.ov && p.ov.index === p.meta.index && p.ov.shape[0] === sh && p.ov.shape[1] === sw) {
      if (!p.ovCache || p.ovCache.ov !== p.ov) p.ovCache = { ov: p.ov, canvas: G.overlayCanvas(p.ov.labels, sh, sw, p.lay) };
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(p.ovCache.canvas, box.x, box.y, box.w, box.h);
    }
    p.geo = box;
    G.drawEdges(ctx, box, p.lay);
    if (!out) G.drawCross(ctx, box, p.lay, shape, idx, G.accent(), 7);
  }

  async function load(p) {
    if (destroyed) return;                                 // a debounced call after leaving
    const c = p.c, shape = c.info.shape;
    if (!findDs(c.id)) { mount(p.label, `${c.sequence}: closed`); return; }     // closed elsewhere
    const fi = indexIn(c);
    const index = fi ? G.clampIndex(shape, fi)[p.axis] : Math.floor(shape[p.axis] / 2);
    if (p.meta && p.meta.index === index && p.meta.axis === p.axis && p.slice) { draw(p); if (flick && !flickOn(p)) loadFlick(p); return; }
    const seq = ++p.seq;
    const max = Math.round(Math.max(p.el.clientWidth, p.el.clientHeight, 128) * Math.min(window.devicePixelRatio || 1, 2));
    try {
      const f = await api.frame(`/api/datasets/${c.id}/volume`, { axis: p.axis, index, max: Math.min(768, max) });
      if (seq !== p.seq || destroyed) return;
      p.meta = f.meta;
      p.slice = f.arrays.slice.data;
      if (p.lo === null) { p.lo = f.meta.range[0]; p.hi = f.meta.range[1]; }
      draw(p);
      loadOverlay(p);
      if (flick) loadFlick(p);
    } catch (e) { if (!destroyed && seq === p.seq) mount(p.label, `${c.sequence}: ${e.message || e}`); }
  }

  async function loadOverlay(p) {
    if (destroyed) return;
    const seq = ++p.ovSeq;
    const m = masks[p.c.session];
    if (!m || !masksOn || !p.meta || !findDs(m.id) || !findDs(p.c.id)) { if (p.ov) { p.ov = null; draw(p); } return; }
    const index = p.meta.index, stride = p.meta.stride;
    try {
      const f = await api.frame(`/api/datasets/${p.c.id}/volume/overlay`, { from: m.id, axis: p.axis, index, stride });
      if (seq !== p.ovSeq || destroyed) return;
      p.ov = { labels: f.arrays.overlay.data, shape: f.meta.shape, index };
      draw(p);
    } catch (e) {
      if (seq !== p.ovSeq || destroyed) return;
      p.ov = null;
      draw(p);
    }
  }

  async function loadFlick(p) {
    if (destroyed || !flick || !p.meta) return;
    const other = otherFor(p.c);
    if (!other || !findDs(other.id)) return;
    const seq = ++p.flSeq;
    const index = p.meta.index, stride = p.meta.stride, axis = p.axis;
    // this scan's millimetres -> the other's: back to the first timepoint's, then on to the other's
    const toFirst = tOf(p.c.session) ? tOf(p.c.session).Tinv : null;
    const toOther = tOf(other.session) ? tOf(other.session).T : null;
    const M = G.matMul(toOther, toFirst);
    const params = { from: other.id, axis, index, stride };
    if (M && !G.isIdentity(M)) params.transform = G.matText(M);
    try {
      const f = await api.frame(`/api/datasets/${p.c.id}/volume/resample`, params);
      if (seq !== p.flSeq || destroyed) return;
      p.fl = { data: f.arrays.slice.data, shape: f.meta.shape, range: f.meta.range, index, axis, other };
      draw(p);
    } catch (e) { if (seq === p.flSeq && !destroyed) { p.fl = null; draw(p); } }
  }

  const loadAll = debounce(() => panes.forEach(load), 40);
  function moved(jump) {
    panes.forEach(draw);
    loadAll();
    drawPoint();
    if (jump) { addressSoon.cancel(); address(true); } else addressSoon();
  }

  function setPlane(pl) {
    if (pl === plane || !G.PLANES.includes(pl)) return;
    plane = pl;
    for (const p of panes) {
      p.axis = G.axisOf(p.c.info, plane);
      p.lay = G.layout(p.c.info, p.axis);
      p.slice = null; p.meta = null; p.cache = null; p.ov = null; p.ovCache = null; p.fl = null; p.flCache = null;
    }
    drawHead();
    moved(true);
  }

  function toggleMasks() {
    if (!Object.keys(masks).length) return;
    masksOn = !masksOn;
    panes.forEach((p) => { if (masksOn) loadOverlay(p); else draw(p); });
    drawHead();
  }

  function toggleFlick() {
    if (sessions.length < 2) { toast("A flicker needs two timepoints of the same sequence.", "info", 3000); return; }
    flick = !flick;
    panes.forEach((p) => { if (flick) loadFlick(p); else draw(p); });
    drawHead();
  }

  function setAlign(on) {
    useAlign = !!on;
    applyAlign();
    panes.forEach((p) => { p.fl = null; p.flCache = null; });
    drawHead();
    moved(true);
    trip.reload();
  }

  async function loadAlignment() {
    if (!q.root || sessions.length < 2) return;
    try {
      align = await api.get("/api/study/alignment", { root: q.root, subject: q.subject });
    } catch { align = null; }
    if (destroyed) return;
    applyAlign();
    drawHead();
    if (Object.values(TS).some(Boolean)) { panes.forEach((p) => { p.fl = null; }); moved(false); trip.reload(); }
  }

  async function alignNow(btn, redo = false) {
    try {
      await runJob(btn, () => api.post("/api/study/align", { root: q.root, subject: q.subject, redo }));
      useAlign = true;
      await loadAlignment();
      const reg = align ? align.sessions.filter((x) => x.how === "registered") : [];
      toast(reg.length ? `Aligned ${reg.length} timepoint${reg.length === 1 ? "" : "s"} to timepoint ${align.reference.session}.` : "Nothing was aligned.", reg.length ? "good" : "info", 3500);
      moved(true);
      trip.reload();
      if (lesRes) { lesRes = null; drawLesions(); }    // measured before the alignment
    } catch { /* runJob said so */ }
  }

  // ---- the address: the point and the plane --------------------------------------------------
  function address(jump) {
    const qs = new URLSearchParams();
    if (q.root) { qs.set("root", q.root); qs.set("subject", q.subject); } else qs.set("ids", q.ids);
    qs.set("plane", plane);
    if (world && P) qs.set("at", P.map((v) => v.toFixed(1)).join(","));
    if (!world && F) qs.set("f", F.map((v) => v.toFixed(4)).join(","));
    if (!useAlign) qs.set("aligned", "0");
    const href = `#/study?${qs.toString().replace(/%2C/g, ",")}`;
    if (location.hash === href) return;
    try {
      if (jump) history.pushState(null, "", href); else history.replaceState(null, "", href);
      noteHash();
    } catch { /* a sandboxed frame may refuse */ }
  }
  const addressSoon = debounce(() => address(false), 300);

  // ---- the frame ----------------------------------------------------------------------------
  const pointLine = h("div.vox-line"), pointNote = h("div.small.muted");
  function drawPoint() {
    if (world) pointLine.textContent = `${G.mm(P)} mm`;
    else pointLine.textContent = `at ${F.map((v) => (v * 100).toFixed(1) + "%").join(", ")} of each volume`;
    pointNote.textContent = world && Object.values(TS).some(Boolean) ? `In timepoint ${sessions[0]}'s millimetres; each aligned scan shows the same place in the head.` : "";
  }

  function alignPart() {
    if (!q.root || sessions.length < 2 || !world) return null;
    if (!align) return h("p.small.muted", "Checking how the timepoints line up…");
    const rows = align.sessions.slice(1);
    const reg = rows.filter((x) => x.matrix);
    const btn = h("button.btn.small", { title: "Register each later timepoint to the first: rigid, by mutual information" }, icon("target", 14), reg.length ? "Align again" : "Align the timepoints");
    btn.addEventListener("click", () => alignNow(btn, reg.length > 0));
    if (!reg.length) {
      return h("div.study-align", h("p.small", "The timepoints are placed by the scanner's millimetres: if the head moved between sessions, they do not show the same place."), btn);
    }
    const parts = reg.map((x) => {
      const r = x.registration || {};
      const d = r.displacement_mm ? `${num(r.displacement_mm.mean)} mm` : "";
      return `timepoint ${x.session}${r.rotation_deg !== undefined ? ` had moved ${num(r.rotation_deg, 2)}° and ${d}` : ""}`;
    });
    const warn = reg.flatMap((x) => (x.registration && x.registration.warnings) || []);
    return h("div.study-align",
      h("p.small", `Aligned to timepoint ${align.reference.session} by rigid registration of ${[...new Set(reg.map((x) => x.sequence))].join(", ")}${reg.length < rows.length ? ` (${reg.length} of ${rows.length} timepoints)` : ""}: ${parts.join("; ")}.`),
      seg([{ id: "on", label: "Aligned", title: "Every scan at the same place in the head" }, { id: "off", label: "Scanner mm", title: "Every scan at the same scanner millimetre" }], useAlign ? "on" : "off", (v) => setAlign(v === "on"), "Linking"),
      btn,
      warn.length ? h("p.small.warn-text", warn[0]) : null);
  }

  function drawHead() {
    const seqs = [...new Set(scans.map((c) => c.sequence))];
    const nSes = sessions.length;
    const aligned = Object.values(TS).some(Boolean);
    const link = !world ? "Linked by the same fraction of each volume: some scans have no affine."
      : aligned ? ""
        : frames.length > 1 ? `Linked in millimetres, but the scans name different spaces (${frames.join(", ")}): they may not line up.`
          : frames[0] === "voxel grid" ? "Linked in millimetres from the voxel size only: the headers name no space, so scans line up only if they share a grid."
            : `Linked in ${frames[0]} space: every scan shows the same millimetre.`;
    mount(head,
      h("div.row.study-bar",
        h("div.grow", h("h1", title), h("p.small.muted", q.root ? `${nSes} timepoint${nSes === 1 ? "" : "s"}, ${seqs.join(", ")}${Object.keys(masks).length ? ", with masks" : ""}. ${link}` : link)),
        seg(G.PLANES.map((pl) => ({ id: pl, label: G.PLANE_LABEL[pl], title: `${G.PLANE_LABEL[pl]} (${pl[0].toUpperCase()})` })), plane, (v) => setPlane(v), "Plane"),
        Object.keys(masks).length ? h("button.btn.small", { "aria-pressed": String(masksOn), title: "Show or hide the masks (M)", onclick: toggleMasks }, icon("layers", 14), masksOn ? "Hide masks" : "Show masks") : null,
        nSes > 1 ? h("button.btn.small", { "aria-pressed": String(flick), title: "Show each scan's sequence at the timepoint before, and back (F)", onclick: toggleFlick }, icon("compare", 14), flick ? "Flicker back" : "Flicker") : null,
        q.root ? h("a.btn.small.quiet", { href: `#/study?${new URLSearchParams({ root: q.root })}` }, "All subjects") : null),
      alignPart(),
      skipped.length ? h("div.note.warn", h("p", `${skipped.length} scan${skipped.length === 1 ? "" : "s"} could not be opened: `, skipped.map((s) => `${s.sequence} at timepoint ${s.session} (${s.reason})`).join("; "))) : null);
  }

  function drawGrid() {
    panes.length = 0;
    grid.style.setProperty("--study-cols", String(columns.length));
    grid.style.setProperty("--study-rows", String(sessions.filter((ses) => scans.some((c) => c.session === ses)).length));
    const parts = [h("div.study-corner")];
    for (const col of columns) {
      const c = q.ids ? scans.find((x) => x.id === col) : null;
      parts.push(h("div.study-colhead", q.ids ? c.name : col));
    }
    for (const ses of sessions) {
      const rowScans = scans.filter((c) => c.session === ses);
      if (!rowScans.length) continue;
      parts.push(h("div.study-rowhead", q.ids ? "" : `Timepoint ${ses}`, masks[ses] && !q.ids ? h("span.small.muted", "with mask") : null));
      for (const col of columns) {
        const c = q.ids ? rowScans.find((x) => x.id === col) : rowScans.find((x) => x.sequence === col);
        if (!c) { parts.push(h("div.study-missing", "not acquired")); continue; }
        const p = makePane(c);
        panes.push(p);
        parts.push(h("div.study-cell", p.el, h("a.study-alone", { href: `#/d/${c.id}/volume`, title: `Open ${c.name} on its own` }, icon("open", 13))));
      }
    }
    mount(grid, parts);
    if (q.ids) grid.classList.add("one-row");
  }

  // ---- lesions and changes, to step through ------------------------------------------------------
  const maskSessions = sessions.filter((s) => masks[s]);
  const pairs = [];
  for (let i = 1; i < maskSessions.length; i++) pairs.push([maskSessions[i - 1], maskSessions[i]]);
  let changeSummary = "";
  const between = (a, b) => {               // a's millimetres -> b's, through the alignment
    const M = G.matMul(tOf(b) && tOf(b).T, tOf(a) && tOf(a).Tinv);
    return M && !G.isIdentity(M) ? G.matText(M) : undefined;
  };
  const sources = [
    ...pairs.map(([a, b]) => ({ id: `chg-${a}-${b}`, label: `What changed from timepoint ${a} to ${b}`,
      hint: "Lesions matched by overlap — through the alignment when the timepoints are aligned: new ones first, then those that split or merged, those that last (enlarging first), those gone.",
      summary: () => changeSummary,
      load: async () => {
        const r = await api.get("/api/study/changes", { a: masks[a].id, b: masks[b].id, transform: between(a, b) });
        const c = r.counts || {};
        const mixed = (c.merged || 0) + (c.split || 0) + (c.regrouped || 0);
        changeSummary = [c.new ? `${c.new} new` : null, c.gone ? `${c.gone} gone` : null,
          c.enlarging ? `${c.enlarging} enlarging` : null, c.shrinking ? `${c.shrinking} shrinking` : null, c.stable ? `${c.stable} stable` : null,
          mixed ? `${mixed} merged or split` : null].filter(Boolean).join(", ")
          + `; ${num(r.a.mm3)} mm³ then ${num(r.b.mm3)} mm³ in all.`;
        return r.tracks.filter((t) => t.at).map((t) => ({
          label: `${STATUS_TEXT[t.status] || t.status}${t.trend ? `, ${TREND_TEXT[t.trend]}` : ""}, ${t.status === "new" ? num(t.mm3_b) : t.status === "gone" ? num(t.mm3_a) : `${num(t.mm3_a)} → ${num(t.mm3_b)}`} mm³`,
          sub: t.change_pct !== null && t.status !== "gone" ? `${t.change_pct > 0 ? "+" : ""}${t.change_pct}%` : t.world ? `${G.mm(t.world)} mm` : "",
          point: t.frame === "a" ? { s: a, world: t.world_a, at: t.at_a, info: masks[a].info } : { s: b, world: t.world_b, at: t.at_b, info: masks[b].info },
        }));
      } })),
    ...maskSessions.map((s) => ({ id: `les-${s}`, label: q.ids ? `The lesions of ${masks[s].name}` : `The lesions at timepoint ${s}`, empty: "This mask is empty.",
      hint: "Each piece of the mask that touches no other (26-connected), largest first.",
      load: async () => {
        const r = await api.get(`/api/datasets/${masks[s].id}/volume/components`, { limit: 500 });
        return r.components.map((c) => ({ label: `${num(c.mm3)} mm³`, sub: `${int(c.voxels)} voxels${c.world ? `, at ${G.mm(c.world)} mm` : ""}`, point: { s, world: c.world, at: c.at, info: masks[s].info } }));
      } })),
  ];
  const trip = tour(sources, (stop) => {
    const pt = stop.point || {};
    goTo(pt.s, pt.world, pt.at, pt.info);
  }, { title: "Step through" });

  // ---- lesions measured and followed ---------------------------------------------------------------
  let lesRes = null, lesTab = "time";
  function trackIndex(res) {
    const out = {};
    for (const tr of res.tracks) for (const [ses, st] of Object.entries(tr.steps)) for (const lid of st.ids || []) out[`${ses}|${lid}`] = { track: tr.track, status: st.status, trend: st.trend };
    return out;
  }
  async function measure(btn) {
    const body = q.root ? { root: q.root, subject: q.subject, aligned: useAlign }
      : { masks: maskSessions.map((s) => ({ session: s, id: masks[s].id })),
        scans: scans.map((c) => ({ session: c.session, id: c.id, sequence: c.sequence })), transforms: {} };
    try {
      lesRes = await runJob(btn, () => api.post("/api/study/lesions", body));
      lesTab = lesRes.sessions.length > 1 ? "time" : `ses-${lesRes.sessions[0].session}`;
      drawLesions();
    } catch { /* runJob said so */ }
  }
  function drawLesions() {
    if (!maskSessions.length) { mount(lesHost); return; }
    if (!lesRes) {
      const btn = h("button.btn.primary", icon("rows", 14), "Measure the lesions");
      btn.addEventListener("click", () => measure(btn));
      mount(lesHost, h("div.panel.pad.study-measure",
        h("div.grow", h("h2", "Lesions"),
          h("p.small.muted", `The size, shape and place of every lesion${maskSessions.length > 1 ? " at every timepoint" : ""}, how bright each is in ${[...new Set(scans.map((c) => c.sequence))].join(" and ")} against the tissue around it${maskSessions.length > 1 ? ", and each lesion followed from one timepoint to the next" : ""}. Measurements, not diagnoses.`)),
        btn));
      return;
    }
    const res = lesRes;
    const ti = trackIndex(res);
    const items = [];
    if (res.sessions.length > 1) items.push({ id: "time", label: "Over time" });
    for (const s of res.sessions) items.push({ id: `ses-${s.session}`, label: q.ids ? s.name : `Timepoint ${s.session}` });
    if (res.sessions.length > 1) items.push({ id: "tracks", label: "Tracks" });
    const again = h("button.btn.small.quiet", { title: "Measure again: after aligning, or with other rules" }, "Measure again");
    again.addEventListener("click", () => measure(again));
    const csv = (table, label) => h("button.btn.small", { title: `${label} as CSV`, onclick: () => api.download(`/api/study/lesions/${res.id}/csv`, { table }) }, icon("download", 13), label);
    const bodyHost = h("div.study-lesions-body");
    const tabsEl = tabs(items, (id) => { lesTab = id; drawTab(); }, lesTab);
    mount(lesHost, h("div.panel.pad.stack",
      h("div.row.spread.wrap", h("h2", "Lesions"),
        h("div.row.wrap", csv("lesions", "Lesions"), res.sessions.length > 1 ? csv("tracks", "Tracks") : null, res.sessions.length > 1 ? csv("load", "Load") : null, again)),
      h("p.small.muted", `${res.sessions.length > 1 ? (Object.values(res.how || {}).some((x) => x === "registered") ? "Followed through the alignment. " : "Followed in the scanner's millimetres: align the timepoints if the head moved. ") : ""}Enlarging or shrinking means a change of at least ${num(res.grow_pct)}% and ${num(res.grow_mm3)} mm³; the ring is the ${num(res.ring_mm)} mm of tissue around each lesion.`),
      tabsEl, bodyHost));
    function drawTab() {
      if (lesTab === "time") return mount(bodyHost, overTime(res));
      if (lesTab === "tracks") return mount(bodyHost, tracksTable(res));
      const s = res.sessions.find((x) => `ses-${x.session}` === lesTab) || res.sessions[0];
      const m = s.measure;
      mount(bodyHost, h("p.small", lesionSummary(m)),
        lesionTable(m, { trackOf: res.sessions.length > 1 ? (lid) => ti[`${s.session}|${lid}`] || null : null,
          onRow: (r) => goTo(s.session, r.at_world, r.at, masks[s.session] && masks[s.session].info, true) }));
    }
    drawTab();
  }
  function overTime(res) {
    const load = res.load;
    const pts = (key, sub) => load.map((x) => ({ x: x.session, y: x[key], sub: sub ? sub(x) : null }));
    const change = (x) => (x.new === undefined ? "the first" : [x.new ? `${x.new} new` : null, x.gone ? `${x.gone} gone` : null, x.enlarging ? `${x.enlarging} enlarging` : null, x.shrinking ? `${x.shrinking} shrinking` : null].filter(Boolean).join(", ") || "no change");
    return [
      h("div.study-charts",
        timeline(pts("lesions", change), { title: "Lesions", label: "Lesions", fmt: int, onPick: (p) => { lesTab = `ses-${p.x}`; drawLesions(); } }),
        timeline(pts("mm3", change), { title: "Lesion volume, mm³", label: "Volume, mm³", onPick: (p) => { lesTab = `ses-${p.x}`; drawLesions(); } })),
      table([
        { key: "session", label: "Timepoint" },
        { key: "lesions", label: "Lesions", num: true, render: (x) => int(x.lesions) },
        { key: "mm3", label: "mm³", num: true, render: (x) => num(x.mm3) },
        { key: "change_mm3", label: "Change, mm³", num: true, render: (x) => (x.change_mm3 === undefined ? "—" : `${x.change_mm3 > 0 ? "+" : ""}${num(x.change_mm3)}`) },
        { key: "new", label: "New", num: true, render: (x) => (x.new === undefined ? "—" : int(x.new)) },
        { key: "enlarging", label: "Enlarging", num: true, render: (x) => (x.enlarging === undefined ? "—" : int(x.enlarging)) },
        { key: "shrinking", label: "Shrinking", num: true, render: (x) => (x.shrinking === undefined ? "—" : int(x.shrinking)) },
        { key: "gone", label: "Gone", num: true, render: (x) => (x.gone === undefined ? "—" : int(x.gone)) },
      ], load, { sortable: false, caption: "Lesion load at each timepoint" }),
    ];
  }
  function tracksTable(res) {
    const order = res.sessions.map((s) => s.session);
    return [h("p.small.muted", "A track follows one lesion through the timepoints, by overlap: it starts at the first timepoint or where a lesion is new, goes on through the largest lesion it touches next, and ends when its lesion is gone or merges into a larger one."),
      table([
        { key: "track", label: "Track", sort: (t) => Number(t.track.slice(1)) },
        { key: "first", label: "First seen", render: (t) => `timepoint ${t.first}` },
        ...order.map((s) => ({ key: `mm3_${s}`, label: `${s}, mm³`, num: true, sort: (t) => (t.steps[s] ? t.steps[s].mm3 : -1),
          render: (t) => { const st = t.steps[s]; return st ? h("span", { title: statusText(st) }, st.status === "gone" || st.status === "merged into" ? h("span.muted", st.status === "gone" ? "gone" : "merged") : num(st.mm3)) : ""; } })),
        { key: "last", label: "Last", sort: (t) => { const st = t.steps[t.last] || t.steps[order[order.length - 1]]; return statusText(st); }, render: (t) => { const keys = Object.keys(t.steps); const st = t.steps[keys[keys.length - 1]]; return statusText(st); } },
      ], res.tracks, { onRow: (t) => {
        const keys = order.filter((s) => t.steps[s] && t.steps[s].world);
        const s = keys[keys.length - 1];
        if (s) goTo(s, t.steps[s].world, null, null, true);
      } })];
  }

  function drawSide() {
    mount(side,
      h("h2", "Where"), pointLine, pointNote,
      h("p.small.muted", "Click a scan to move every scan there; wheel or arrow keys step through the slices of the one under the pointer, and the others follow. Right-drag sets a scan's contrast, a double click resets it. A, C and S change the plane; M shows or hides the masks; F flickers to the timepoint before."),
      sources.length ? trip : h("p.small.muted", "No mask in this study: lesions and their changes show up when a timepoint has one."),
      h("h3", "Scans"),
      h("ul.study-list", cells.map((c) => h("li", h("a", { href: `#/d/${c.id}/volume` }, c.name), h("span.small.muted", `${c.isMask ? "mask" : c.isSeg ? "segmentation" : c.sequence}${c.session ? `, timepoint ${c.session}` : ""}, ${c.info.shape.slice(0, 3).join("×")}${c.d ? `, slice ${bytes(c.d.ram_cap)}` : ""}`)))));
  }

  const clearCmds = setScreenCommands(`Study ${title}`, [
    { id: "st-axial", title: "Axial plane", keys: "A", icon: "volume", run: () => setPlane("axial") },
    { id: "st-coronal", title: "Coronal plane", keys: "C", icon: "volume", run: () => setPlane("coronal") },
    { id: "st-sagittal", title: "Sagittal plane", keys: "S", icon: "volume", run: () => setPlane("sagittal") },
    { id: "st-masks", title: "Show or hide the masks", keys: "M", icon: "layers", run: toggleMasks },
    { id: "st-flicker", title: "Flicker to the timepoint before", keys: "F", icon: "compare", run: toggleFlick },
    { id: "st-next", title: "Next stop: a lesion, a change", keys: "N", icon: "next", run: () => trip.next() },
    { id: "st-measure", title: "Measure the lesions", sub: "size, shape, place, brightness; followed over time", icon: "rows", run: () => { lesHost.scrollIntoView({ block: "start" }); const b = lesHost.querySelector("button.primary"); if (b) b.click(); } },
    ...(q.root && sessions.length > 1 ? [{ id: "st-align", title: "Align the timepoints", sub: "rigid registration to the first timepoint", icon: "target", run: () => alignNow(null, !!(align && align.sessions.some((x) => x.matrix && x.how !== "reference"))) }] : []),
    { id: "st-centre", title: "Back to the centre of the first scan", icon: "target", run: () => { if (world) P = shared(ref.session, G.toWorld(ref.info, ref.info.shape.slice(0, 3).map((n) => (n - 1) / 2))); else F = [0.5, 0.5, 0.5]; moved(true); } },
  ], (text) => {
    const n = text.trim().split(/[\s,;]+/).filter(Boolean).map(Number);
    if (world && n.length === 3 && n.every(Number.isFinite)) return [{ title: `Go to ${G.mm(n)} mm`, sub: "in the first timepoint's space, every scan", icon: "target", run: () => { P = n; moved(true); } }];
    return [];
  });

  drawHead();
  drawGrid();
  drawSide();
  drawPoint();
  drawLesions();
  const ro = new ResizeObserver(() => panes.forEach(draw));
  panes.forEach((p) => ro.observe(p.el));
  panes.forEach(load);
  address(false);
  if (sources.length) trip.use(sources[0].id);
  loadAlignment();
  return {
    update(nr) {
      const nq = nr.query || {};
      if (nq.plane && nq.plane !== plane && G.PLANES.includes(nq.plane)) setPlane(nq.plane);
      if ((nq.aligned !== "0") !== useAlign) setAlign(nq.aligned !== "0");
      const a = String(nq.at || nq.f || "").split(",").map(Number);
      if (a.length === 3 && a.every(Number.isFinite)) {
        if (world && nq.at) P = a; else if (!world && nq.f) F = a; else return;
        panes.forEach(draw); loadAll(); drawPoint();
      }
    },
    cleanup: () => { destroyed = true; ro.disconnect(); clearCmds(); hideTip(); addressSoon.cancel(); loadAll.cancel(); },
  };
}

export { toast, showError };
