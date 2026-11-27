// A volume (NIfTI, DICOM): three linked slices through one voxel — click in any of them to move
// the other two there, wheel or arrow keys to step through its own slices — drawn the way scans
// are read whatever order the file was written in, with the letters of each edge; window and
// level; a mask drawn over the scan, and its lesions to step through with N; the subject's other
// scans one click away as a study; and the three projections as a map of where to look. The
// voxel on show is the place the address bar, the bookmarks and Back keep.

import { h, icon, mount, debounce } from "../dom.js";
import { api, waitJob } from "../api.js";
import { bytes, int, num, secs } from "../format.js";
import { kv, errorNote, showError, tip, hideTip, toast } from "../components/ui.js";
import { decodeAll } from "../frame.js";
import { setPlace, parsePlace, recall, isEmpty } from "../nav.js";
import { setScreenCommands } from "../actions.js";
import { bookmarksPanel, tour } from "../components/places.js";
import { lesionTable, lesionSummary as summarise } from "../components/lesions.js";
import { datasets, refreshDatasets } from "../state.js";
import * as G from "../volgeo.js";

export async function render(root, d, query = {}) {
  const info = await api.get(`/api/datasets/${d.id}`);
  const shape = info.shape.slice(0, 3);
  const planeName = (a) => G.planeOf(info, a);
  const axisName = (a) => (info.axcodes && planeName(a) ? G.PLANE_LABEL[planeName(a)] : `Axis ${a}`);
  let start = parsePlace(query);
  const fromLink = !isEmpty(start);
  if (!fromLink) start = recall(d) || {};
  const idx = shape.map((n, a) => {
    const v = Array.isArray(start.index) ? start.index[a] : undefined;
    return Number.isFinite(v) ? Math.max(0, Math.min(n - 1, v)) : Math.floor(n / 2);
  });
  let focus = Number.isFinite(start.axis) && start.axis >= 0 && start.axis < 3 ? start.axis : 0;
  let lo = 0, hi = 1, userRange = false, range0 = null, jumping = false, destroyed = false;
  // the mask drawn over the scan: an open volume's id, whether it shows, what it is
  let ovId = null, ovInfo = null, ovOn = true, study = null, lesionSummary = "", maskValues = null;
  let ovSes = null, align = null;            // the mask's timepoint; how the study's timepoints line up
  const panes = [0, 1, 2].map((a) => makePane(a));
  const loIn = h("input", { type: "range", min: 0, max: 1000, value: 0, "aria-label": "Window low" });
  const hiIn = h("input", { type: "range", min: 0, max: 1000, value: 1000, "aria-label": "Window high" });
  const voxel = h("div.vox-line");
  const side = h("aside.panel.pad.stack.vol-side");
  const sideInfo = h("div"), maskHost = h("div.stack"), tripHost = h("div"), studyHost = h("div"), bmHost = h("div");
  mount(side, sideInfo, maskHost, tripHost, studyHost, bmHost);
  const mips = h("div.cols-3");
  const lesHost = h("div.section.vol-lesions");

  mount(root, h("div.screen.wide",
    h("div.viewer-wrap",
      h("div.stack",
        h("div.vol-panes", panes.map((p) => p.el)),
        h("div.row", voxel, h("span.grow"), h("span.small.muted", "Window"), h("div.vol-range", loIn), h("div.vol-range", hiIn),
          h("button.btn.small", { onclick: () => { userRange = false; if (range0) { lo = range0[0]; hi = range0[1]; syncRange(); drawAll(); } } }, "Reset"))),
      side),
    lesHost,
    h("div.section.vol-mips", h("h2", "Projections"), h("p.small.muted", "Maximum intensity along each axis, of the whole volume at low resolution; click one to go there."), mips)));

  function makePane(a) {
    const lay = G.layout(info, a);
    const c = h("canvas");
    const label = h("div.viewer-info");
    const el = h("div.viewer.vol-pane", { tabIndex: 0, "aria-label": `${axisName(a)} slice. Up and down step through the slices; click to move the other two here.` }, c, label);
    const pane = { a, lay, c, label, el, slice: null, meta: null, geo: null, seq: 0, cache: null, ov: null, ovCache: null, ovSeq: 0 };
    el.addEventListener("focus", () => { focus = a; panes.forEach((p) => p.el.classList.toggle("focus", p.a === a)); });
    el.addEventListener("wheel", (e) => { e.preventDefault(); step(a, e.deltaY > 0 ? 1 : -1); }, { passive: false });
    const at = (e) => {
      const g = pane.geo;
      if (!g) return null;
      const r = el.getBoundingClientRect();
      const fx = (e.clientX - r.left - g.x) / g.w, fy = (e.clientY - r.top - g.y) / g.h;
      const v = G.fromFrac(lay, shape, fx, fy);
      return v ? { ...v, fx, fy } : null;
    };
    let dragging = false;
    const moveTo = (e) => {
      const v = at(e);
      if (!v) return;
      const changedAxes = [];
      if (idx[lay.rowAx] !== v.row) { idx[lay.rowAx] = v.row; changedAxes.push(lay.rowAx); }
      if (idx[lay.colAx] !== v.col) { idx[lay.colAx] = v.col; changedAxes.push(lay.colAx); }
      if (!changedAxes.length) return;
      jumping = true;
      drawAll();
      for (const ax of changedAxes) loadSoon[ax]();
      placeSoon();
    };
    el.addEventListener("pointerdown", (e) => { el.focus({ preventScroll: true }); el.setPointerCapture(e.pointerId); dragging = true; moveTo(e); });
    el.addEventListener("pointermove", (e) => {
      if (dragging) { moveTo(e); return; }
      const v = at(e);
      if (!v || !pane.slice || !pane.meta) return hideTip();
      const [sh, sw] = pane.meta.shape;
      const k = G.sampleAt(lay, sh, sw, v.fx, v.fy);
      const vox = [...idx]; vox[lay.rowAx] = v.row; vox[lay.colAx] = v.col;
      const w = G.toWorld(info, vox);
      const lab = ovOn && pane.ov && pane.ov.index === idx[a] ? pane.ov.labels[k] : 0;
      tip(e.clientX, e.clientY, [h("b", num(pane.slice[k])), ` at voxel ${vox.join(", ")}`,
        w ? h("div.small", `${G.mm(w)} mm`) : null, lab ? h("div.small", `mask label ${lab}`) : null]);
    });
    el.addEventListener("pointerup", () => { dragging = false; });
    el.addEventListener("pointerleave", hideTip);
    el.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key;
      if (k === "ArrowUp" || k === "ArrowRight") step(a, 1);
      else if (k === "ArrowDown" || k === "ArrowLeft") step(a, -1);
      else if (k === "PageUp") step(a, 10);
      else if (k === "PageDown") step(a, -10);
      else if (k === "Home") setIndex(a, 0);
      else if (k === "End") setIndex(a, shape[a] - 1);
      else if (k === "b" || k === "B") bookmarks.add();
      else if (k === "n") trip.next();
      else if (k === "N") trip.prev();
      else if (k === "m" || k === "M") toggleMask();
      else if (/^[1-9]$/.test(k)) { if (!bookmarks.goIndex(Number(k) - 1)) return; }
      else return;
      e.preventDefault();
    });
    return pane;
  }

  function step(a, k) { setIndex(a, idx[a] + k); }
  function setIndex(a, v) {
    const nv = Math.max(0, Math.min(shape[a] - 1, Math.round(v)));
    if (nv === idx[a]) return;
    idx[a] = nv;
    drawAll();
    loadSoon[a]();
    placeSoon();
  }

  function draw(p) {
    const w = p.el.clientWidth, hh = p.el.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    p.c.width = Math.round(w * dpr); p.c.height = Math.round(hh * dpr);
    const ctx = p.c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, w, hh);
    p.label.textContent = `${axisName(p.a)}: ${idx[p.a]} of ${shape[p.a] - 1}${p.meta && p.meta.stride > 1 ? `, every ${p.meta.stride}th voxel` : ""}`;
    if (!p.slice) return;
    const [sh, sw] = p.meta.shape;
    // grey levels are worked out once per slice and window; moving the crosshair only redraws
    if (!p.cache || p.cache.slice !== p.slice || p.cache.lo !== lo || p.cache.hi !== hi) {
      p.cache = { slice: p.slice, lo, hi, canvas: G.greyCanvas(p.slice, sh, sw, p.lay, lo, hi) };
    }
    const box = G.fit(info, p.lay, w, hh);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(p.cache.canvas, box.x, box.y, box.w, box.h);
    if (ovOn && p.ov && p.ov.stride === p.meta.stride && p.ov.shape[0] === sh && p.ov.shape[1] === sw) {
      if (!p.ovCache || p.ovCache.ov !== p.ov) p.ovCache = { ov: p.ov, canvas: G.overlayCanvas(p.ov.labels, sh, sw, p.lay) };
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(p.ovCache.canvas, box.x, box.y, box.w, box.h);
    }
    p.geo = box;
    G.drawEdges(ctx, box, p.lay);
    G.drawCross(ctx, box, p.lay, shape, idx, G.accent());
  }
  function drawAll() {
    panes.forEach(draw);
    const w = G.toWorld(info, idx);
    voxel.textContent = `voxel ${idx.join(", ")}${w ? `   ${G.mm(w)} mm` : ""}`;
  }

  async function load(a) {
    if (destroyed) return;                                 // a debounced call after leaving
    const p = panes[a];
    const seq = ++p.seq;
    const max = Math.round(Math.max(p.el.clientWidth, p.el.clientHeight, 128) * Math.min(window.devicePixelRatio || 1, 2));
    try {
      const f = await api.frame(`/api/datasets/${d.id}/volume`, { axis: a, index: idx[a], max: Math.min(768, max) });
      if (seq !== p.seq || destroyed) return;
      p.meta = f.meta;
      p.slice = f.arrays.slice.data;
      if (!range0) { range0 = [p.meta.range[0], p.meta.range[1], p.meta.min, p.meta.max]; if (!userRange) { lo = range0[0]; hi = range0[1]; syncRange(); } }
      draw(p);
      if (a === focus) drawSide(p.meta);
      loadOverlay(p);
    } catch (e) { showError(e, "Volume"); }
  }
  const loadSoon = [0, 1, 2].map((a) => debounce(() => load(a), 60));

  // ---- the mask over the scan ----------------------------------------------------------------
  async function loadOverlay(p) {
    if (destroyed) return;
    const seq = ++p.ovSeq;
    if (!ovId || !p.meta) { if (p.ov) { p.ov = null; draw(p); } return; }
    const index = p.meta.index, stride = p.meta.stride;
    try {
      const f = await api.frame(`/api/datasets/${d.id}/volume/overlay`, { from: ovId, axis: p.a, index, stride, transform: ovTransform() });
      if (seq !== p.ovSeq || destroyed) return;
      const first = !panes.some((q) => q.ov);
      p.ov = { labels: f.arrays.overlay.data, shape: f.meta.shape, index, stride, values: f.meta.values, sameGrid: f.meta.same_grid };
      draw(p);
      if (first && !(maskValues && maskValues.of === ovId)) drawMask();
    } catch (e) {
      if (seq !== p.ovSeq || destroyed) return;
      p.ov = null;
      draw(p);
      if (p.a === focus) { showError(e, "Mask"); setOverlay(null); }
    }
  }

  async function setOverlay(id) {
    ovId = id || null;
    ovInfo = null;
    const ch = ovId ? maskChoices().find((c) => c.id === ovId) : null;
    ovSes = ch && ch.ses !== undefined ? ch.ses : null;
    if (ovId) {
      try { ovInfo = await api.get(`/api/datasets/${ovId}`); }
      catch (e) { showError(e, "Mask"); ovId = null; }
    }
    ovOn = true;
    panes.forEach((p) => { p.ov = null; p.ovCache = null; loadOverlay(p); });
    drawMask();
    drawLesions();
    if (trip.current() === "lesions" || (!trip.current() && lesionSource())) trip.use("lesions");
  }

  function toggleMask() {
    if (!ovId) { if (maskChoices().length) toast("Choose a mask under Mask over the scan first.", "info", 3000); return; }
    ovOn = !ovOn;
    drawAll();
    drawMask();
  }

  // masks of this scan's study first, then any other open volume
  function maskChoices() {
    const out = [];
    const open = datasets.get() || [];
    const subj = study && study.subjects && study.subjects[0];
    if (subj) {
      for (const ses of subj.sessions) {
        for (const v of ses.volumes) {
          if (!/^MASK/.test(v.sequence) || v.path === d.target) continue;
          const o = open.find((x) => x.target === v.path && x.state !== "closed");
          out.push({ key: v.path, path: v.path, id: o ? o.id : null, ses: ses.id,
            label: `Timepoint ${ses.id} mask${ses.id === study.session ? ", this scan's" : ""}`, here: ses.id === study.session });
        }
      }
    }
    for (const x of open) {
      if (x.family !== "volume" || x.id === d.id || x.state === "closed" || out.some((o) => o.path === x.target)) continue;
      out.push({ key: x.id, id: x.id, path: x.target, label: x.name });
    }
    return out;
  }

  async function chooseMask(choice) {
    if (!choice) return setOverlay(null);
    if (choice.id) return setOverlay(choice.id);
    try {
      toast(`Opening ${choice.path.split(/[\\/]/).pop()}`, "info", 2000);
      const r = await api.post("/api/datasets", { target: choice.path, kind: "volume", reuse: true });
      if (r.job) await waitJob(r.job);
      await refreshDatasets();
      if (!destroyed) setOverlay(r.dataset.id);
    } catch (e) { showError(e, "Mask"); }
  }

  function drawMask() {
    const choices = maskChoices();
    if (!choices.length && !info.mask) { mount(maskHost); return; }
    const sel = h("select.select", { "aria-label": "Mask over the scan" },
      h("option", { value: "" }, "No mask"),
      choices.map((c) => h("option", { value: c.key, selected: (c.id && c.id === ovId) || false }, c.label)));
    sel.addEventListener("change", () => chooseMask(choices.find((c) => c.key === sel.value) || null));
    const here = choices.find((c) => c.here);
    // what the colours mean: every label of the mask once its lesions are counted, else those on show
    const vals = maskValues && maskValues.of === ovId ? maskValues.values : panes.map((p) => (p.ov && p.ov.values) || []).flat();
    const legend = [...new Set(vals)].sort((x, y) => x - y).slice(0, 8);
    mount(maskHost,
      h("h3", info.mask ? "Another mask over this one" : "Mask over the scan"),
      h("div.row", h("div.grow", sel),
        ovId ? h("button.btn.small", { title: "Show or hide the mask (M)", "aria-pressed": String(ovOn), onclick: toggleMask }, ovOn ? "Hide" : "Show") : null),
      !ovId && here ? h("button.btn.small.primary", { onclick: () => chooseMask(here) }, "Show this scan's mask") : null,
      ovId && ovTransform() ? h("p.small.muted", `From timepoint ${ovSes}: drawn through the alignment of the two timepoints, nearest voxel.`)
        : ovId && ovSes !== null && study && ovSes !== study.session && align ? h("p.small.muted", `From timepoint ${ovSes}, placed by the scanner's millimetres: the timepoints are not aligned, so it may not lie on its lesions. Align them in the study.`)
          : ovId && ovInfo && !G.sameGrid(info, ovInfo) ? h("p.small.muted", "On another voxel grid: drawn through both affines, nearest voxel.") : null,
      ovId && legend.length ? h("div.mask-legend", legend.map((v) => h("span", h("i.swatch", { style: { background: G.cssColour(v) } }), `label ${v}`))) : null,
      lesionSource() ? h("button.btn.small", { title: "Size, shape, place and brightness of every lesion of the mask", onclick: () => measureLesions() }, icon("rows", 14), "Measure the lesions") : null);
  }

  // ---- the lesions measured ------------------------------------------------------------------
  let measured = null;
  async function measureLesions() {
    const src = lesionSource();
    if (!src) return;
    // the scan under the mask gives the intensities — when it is of the mask's own timepoint
    const other = ovSes !== null && ovSes !== undefined && study && ovSes !== study.session;
    const scans = src === d.id || other ? "" : d.id;
    mount(lesHost, h("h2", "Lesions"), h("p.muted", "Measuring…"));
    lesHost.scrollIntoView({ block: "start" });
    try {
      const r = await api.get(`/api/datasets/${src}/volume/lesions`, { scans: scans || undefined });
      if (destroyed) return;
      measured = { src, scans, r };
      drawLesions();
    } catch (e) { mount(lesHost, h("h2", "Lesions"), errorNote(e)); }
  }
  function drawLesions() {
    if (!measured || measured.src !== lesionSource()) { mount(lesHost); measured = null; return; }
    const { src, scans, r } = measured;
    mount(lesHost,
      h("div.row.spread", h("h2", "Lesions"),
        h("button.btn.small", { onclick: () => api.download(`/api/datasets/${src}/volume/lesions`, { scans: scans || undefined, format: "csv" }) }, icon("download", 13), "CSV")),
      h("p.small", `${summarise(r)}${r.sequences.length ? ` Brightness from ${r.sequences.join(", ")} against the ${r.ring_mm} mm of tissue around each lesion.` : ""}`),
      lesionTable(r, { onRow: (c) => { const pl = lesionPlace({ at: c.at, world: c.at_world }); if (pl) { goPlaceHere(pl); panes[focus].el.scrollIntoView({ block: "nearest" }); } else toast("This lesion lies outside the scan.", "info", 3000); } }));
  }

  // a mask of another timepoint is drawn through the alignment of the study, when there is one:
  // this scan's millimetres -> the first timepoint's -> the mask's timepoint's
  function sesMatrix(ses) {
    const row = align && align.sessions.find((x) => x.session === String(ses));
    return row && row.matrix && !G.isIdentity(row.matrix) ? row.matrix : null;
  }
  function ovMatrix() {
    if (!align || !study || ovSes === null || ovSes === undefined || ovSes === study.session) return null;
    const M = G.matMul(sesMatrix(ovSes), G.matInv(sesMatrix(study.session)));
    return M && !G.isIdentity(M) ? M : null;
  }
  function ovTransform() { const M = ovMatrix(); return M ? G.matText(M) : undefined; }

  // where a lesion of the mask lies in this scan's voxels
  function lesionSource() { return info.mask ? d.id : ovId; }
  function lesionPlace(c) {
    const M = lesionSource() === ovId ? ovMatrix() : null;
    if (lesionSource() === d.id || (!M && ovInfo && G.sameGrid(info, ovInfo))) return { index: c.at, axis: focus };
    const w = c.world && M ? G.matApply(G.matInv(M), c.world) : c.world;
    const i = w ? G.toIndex(info, w) : null;
    if (!i || !G.inside(shape, i)) return null;
    return { index: G.clampIndex(shape, i), axis: focus };
  }
  async function lesionStops() {
    const src = lesionSource();
    if (!src) throw new Error("Choose a mask under Mask over the scan: its lesions are what this steps through.");
    const r = await api.get(`/api/datasets/${src}/volume/components`, { limit: 500 });
    if (src === ovId && r.values) { maskValues = { of: src, values: r.values }; drawMask(); }
    const note = r.approximate ? `, read at every ${r.stride}th voxel` : "";
    lesionSummary = `${int(r.n)} lesion${r.n === 1 ? "" : "s"}, ${num(r.mm3)} mm³ in all${note}.`;
    return r.components.map((c) => ({ label: `${num(c.mm3)} mm³`, sub: `${int(c.voxels)} voxels${c.world ? `, at ${G.mm(c.world)} mm` : ""}`, place: lesionPlace(c) }))
      .filter((s) => s.place);
  }

  function syncRange() {
    if (!range0) return;
    const a = range0[2], b = range0[3];
    loIn.value = Math.round(((lo - a) / Math.max(b - a, 1e-12)) * 1000);
    hiIn.value = Math.round(((hi - a) / Math.max(b - a, 1e-12)) * 1000);
  }
  const onRange = () => {
    if (!range0) return;
    userRange = true;
    const a = range0[2], b = range0[3];
    lo = a + (Number(loIn.value) / 1000) * (b - a);
    hi = a + (Number(hiIn.value) / 1000) * (b - a);
    if (hi <= lo) hi = lo + (b - a) / 1000;
    drawAll();
  };
  loIn.addEventListener("input", onRange);
  hiIn.addEventListener("input", onRange);

  // ---- the place ----------------------------------------------------------------------
  const currentPlace = () => ({ tab: "volume", index: [...idx], axis: focus });
  const placeSoon = debounce(() => {
    if (destroyed) return;
    const j = jumping;
    jumping = false;
    setPlace(d, "volume", currentPlace(), { jump: j });
    drawStudy();
  }, 350);
  function goPlaceHere(p) {
    if (Array.isArray(p.index) && p.index.length === 3) {
      p.index.forEach((v, a) => { const nv = Math.max(0, Math.min(shape[a] - 1, Math.round(v))); if (nv !== idx[a]) { idx[a] = nv; loadSoon[a](); } });
    }
    if (Number.isFinite(p.axis) && p.axis >= 0 && p.axis < 3) { focus = p.axis; panes[focus].el.focus({ preventScroll: true }); }
    jumping = true;
    drawAll();
    placeSoon();
  }

  const trip = tour([
    { id: "lesions", label: "The lesions of the mask, largest first", empty: "The mask is empty.",
      hint: "Each piece of the mask that touches no other (26-connected), largest first. N steps to the next.",
      summary: () => lesionSummary, load: lesionStops },
    { id: "bookmarks", label: "The bookmarks", empty: "No bookmarks yet: B keeps the voxel on show.",
      load: async () => (await api.get("/api/bookmarks", { dataset: d.id })).bookmarks.map((x) => ({ label: x.name, sub: x.text, place: x.place })) },
  ], (s) => goPlaceHere(s.place || {}), { title: "Step through" });
  mount(tripHost, trip);

  const bookmarks = bookmarksPanel(d, { getPlace: () => currentPlace(), goTo: (p) => goPlaceHere(p), emptyText: "Press B to keep the voxel on show under a name." });
  mount(bmHost, bookmarks);

  function drawSide(meta) {
    mount(sideInfo, h("h2", "Volume"),
      kv([["Shape", shape.join(" × ")], ["Type", info.dtype], ["Voxel", info.voxel_mm ? info.voxel_mm.map((v) => v.toFixed(2)).join(" × ") + " mm" : "—"],
        ["Orientation", info.axcodes ? info.axcodes.join("") : "unknown"], ["Space", frameText(info.frame)], ["Sequence", info.sequence || "—"],
        ["Stored", info.gzipped ? "gzip: slices are read from the start" : "random access"],
        meta ? ["This slice", `${meta.shape.join(" × ")}, read in ${secs(meta.seconds)}`] : null,
        meta && meta.cost ? ["Read for it", meta.cost.read_human || bytes(meta.cost.read_bytes)] : null,
        meta ? ["Values", `${num(meta.min)} to ${num(meta.max)}`] : null], true),
      h("p.small.muted", "Click a slice to move the other two through that point; wheel, arrow keys or Page Up and Down step through a slice's own axis. The letters on the edges are the patient's sides: R and L, A and P, S and I."));
  }

  // ---- the study this scan belongs to --------------------------------------------------------
  function studyHref() {
    if (!study || !study.root || !study.subject) return null;
    const q = new URLSearchParams({ root: study.root, subject: study.subject, plane: planeName(focus) || "axial" });
    const w = G.toWorld(info, idx);
    if (w) q.set("at", w.map((v) => v.toFixed(1)).join(","));
    return `#/study?${q.toString().replace(/%2C/g, ",")}`;
  }
  function drawStudy() {
    const subj = study && study.root && study.subject && study.subjects && study.subjects[0];
    if (!subj) { mount(studyHost); return; }
    const seqs = [...new Set(subj.sessions.flatMap((s) => s.volumes.map((v) => v.sequence)))];
    mount(studyHost, h("h3", "Study"),
      h("p.small", `${info.sequence && info.sequence !== "unknown" ? info.sequence : "This scan"}, timepoint ${study.session} of subject ${study.subject}. `,
        `${subj.sessions.length} timepoint${subj.sessions.length === 1 ? "" : "s"}: ${seqs.join(", ")}.`),
      h("a.btn.small", { href: studyHref(), title: "Every scan of this subject side by side, at this point in scanner space" }, icon("compare", 14), "Open the study here"));
  }
  async function loadStudy() {
    try {
      study = await api.get("/api/study", { path: d.target });
      if (destroyed) return;
      const subj = study && study.root && study.subject && study.subjects && study.subjects[0];
      if (subj && subj.sessions.length > 1) {
        try { align = await api.get("/api/study/alignment", { root: study.root, subject: study.subject }); }
        catch { align = null; }
        if (destroyed) return;
      }
    } catch { study = null; }
    drawStudy();
    drawMask();
    // a mask of this scan's own session already open is shown straight away
    const here = maskChoices().find((c) => c.here && c.id);
    if (here && !ovId) setOverlay(here.id);
    else if (info.mask && !trip.current()) trip.use("lesions");
  }

  async function loadMips() {
    try {
      const f = await api.frame(`/api/datasets/${d.id}/overview`, { n: 160, full: 1 });
      const a = decodeAll(f);
      const names = ["axial_mip", "coronal_mip", "sagittal_mip"].filter((nm) => f.arrays[`series.${nm}`]);
      mount(mips, names.map((nm) => {
        const e = f.arrays[`series.${nm}`];
        const [hh, w] = e.shape;
        const data = a[`series.${nm}`];
        const collapsed = (info.plane_axes || {})[nm.replace("_mip", "")] ?? names.indexOf(nm);
        const lay = G.layout(info, collapsed);
        let mx = 0; for (const v of data) if (v > mx) mx = v;
        const grey = G.greyCanvas(data, hh, w, lay, 0, Math.max(mx, 1e-12));
        const cv = h("canvas.vol-mip", { width: grey.width, height: grey.height, title: "Click to go there" });
        cv.getContext("2d").drawImage(grey, 0, 0);
        const vm = info.voxel_mm || [1, 1, 1];
        cv.style.aspectRatio = `${shape[lay.colAx] * (vm[lay.colAx] || 1)} / ${shape[lay.rowAx] * (vm[lay.rowAx] || 1)}`;
        cv.addEventListener("click", (ev) => {
          const r = cv.getBoundingClientRect();
          const v = G.fromFrac(lay, shape, (ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height);
          if (!v) return;
          const place = { index: [...idx], axis: collapsed };
          place.index[lay.rowAx] = v.row;
          place.index[lay.colAx] = v.col;
          goPlaceHere(place);
        });
        return h("figure.vol-fig", cv, h("figcaption.small.muted", nm.replace("_mip", "").replace(/^./, (s) => s.toUpperCase())));
      }));
    } catch (e) { mount(mips, errorNote(e)); }
  }

  const clearCommands = setScreenCommands(`Volume ${d.name}`, [
    { id: "vol-step", title: "Step through the slices of the focused view", keys: "↑ ↓", icon: "volume", run: () => panes[focus].el.focus() },
    { id: "vol-page", title: "Ten slices at a time", keys: "PageUp PageDown", icon: "volume", run: () => step(focus, 10) },
    { id: "vol-ends", title: "The first or last slice", keys: "Home End", icon: "volume", run: () => setIndex(focus, 0) },
    { id: "vol-centre", title: "Back to the centre voxel", icon: "target", run: () => goPlaceHere({ index: shape.map((n) => Math.floor(n / 2)) }) },
    { id: "vol-lesion", title: "Next lesion of the mask", keys: "N", icon: "next", run: () => trip.next() },
    { id: "vol-mask", title: "Show or hide the mask", keys: "M", icon: "layers", run: () => toggleMask() },
    { id: "vol-study", title: "Open this subject's study here", sub: "every scan side by side, at this point", icon: "compare", run: () => { const href = studyHref(); if (href) location.hash = href; else toast("No study layout was recognised around this scan.", "info", 3000); } },
    { id: "vol-bookmark", title: "Bookmark this voxel", keys: "B", icon: "bookmark", run: () => bookmarks.add() },
    { id: "vol-bm-go", title: "Go to bookmark 1 to 9", keys: "1 … 9", icon: "bookmark", run: () => bookmarks.goIndex(0) },
  ], (q) => {
    const n = q.trim().split(/[\s,;]+/).filter(Boolean).map(Number);
    if (n.length === 3 && n.every(Number.isFinite)) {
      const out = [{ title: `Go to voxel ${n.join(", ")}`, sub: d.name, icon: "target", run: () => goPlaceHere({ index: n }) }];
      const i = G.toIndex(info, n);
      if (i && G.inside(shape, i)) out.push({ title: `Go to ${G.mm(n)} mm`, sub: `scanner space, voxel ${G.clampIndex(shape, i).join(", ")}`, icon: "target", run: () => goPlaceHere({ index: G.clampIndex(shape, i) }) });
      return out;
    }
    const m = /^slice\s+(\d+)$/i.exec(q.trim());
    if (m) return [{ title: `Slice ${m[1]} of the ${axisName(focus).toLowerCase()} view`, icon: "volume", run: () => setIndex(focus, Number(m[1])) }];
    const l = /^lesion\s+(\d+)$/i.exec(q.trim());
    if (l) return [{ title: `Lesion ${l[1]}, by size`, icon: "next", run: async () => { if (trip.current() !== "lesions") await trip.use("lesions"); trip.goto(Number(l[1]) - 1); } }];
    return [];
  });

  const offDs = datasets.sub(() => { if (!destroyed) drawMask(); }, false);
  const ro = new ResizeObserver(() => drawAll());
  panes.forEach((p) => ro.observe(p.el));
  drawSide(null);
  drawAll();
  load(focus);
  panes.filter((p) => p.a !== focus).forEach((p) => load(p.a));
  loadMips();
  loadStudy();
  placeSoon();
  return {
    update(nr) { const p = parsePlace(nr.query || {}); if (!isEmpty(p)) goPlaceHere(p); },
    cleanup: () => { destroyed = true; ro.disconnect(); offDs(); clearCommands(); placeSoon.cancel(); loadSoon.forEach((f) => f.cancel()); hideTip(); },
  };
}

function frameText(f) {
  return { scanner: "scanner (mm)", aligned: "aligned (mm)", Talairach: "Talairach (mm)", MNI: "MNI (mm)", template: "template (mm)",
    "voxel grid": "voxel grid only: the header names no space", none: "unknown" }[f] || f || "unknown";
}

export { int, icon, toast };
