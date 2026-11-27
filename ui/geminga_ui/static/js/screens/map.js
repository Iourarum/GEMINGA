// The map: a Stereo-seq chip (or a GEM) drawn on the GPU, navigated by the explorer's rules.
//
// Every camera move is priced first (/map/estimate: the explorer's plan for the new view, read
// from metadata) and the price is shown as the ghost in the budget strip; when the camera rests,
// the frame is asked for (/map/frame) and arrives only if memory did not already cover the view.

import { h, s, icon, mount, clear, debounce, throttle } from "../dom.js";
import { api, waitJob } from "../api.js";
import { settings, ghost, isDark, refreshDatasets } from "../state.js";
import { bytes, int, num, secs, win, pct, compact as formatCompact } from "../format.js";
import { Camera } from "../gfx/camera.js";
import { createRenderer } from "../gfx/renderer.js";
import { lut, cssGradient, NAMES as CMAPS } from "../gfx/colormaps.js";
import { decodeAll } from "../frame.js";
import { tip, hideTip, showError, toast, seg, hbars, dialog, kv, intentTag, statusMark, runJob, errorNote, popover, menu, copyButton, progress } from "../components/ui.js";
import { go } from "../router.js";
import { setPlace, parsePlace, recall, isEmpty, round, remember, placeHref } from "../nav.js";
import { setScreenCommands } from "../actions.js";
import { bookmarksPanel, tour } from "../components/places.js";
import { datasets as openDatasets } from "../state.js";

const INTENTS = ["interesting", "double-check", "need-data", "compare", "exclude"];

// opts.compact: no side panel and no address bar (two maps side by side in Compare);
// opts.onView(window): called as the view comes to rest, for the screen that links two views.
export async function render(root, d, query = {}, opts = {}) {
  const info = await api.get(`/api/datasets/${d.id}`);
  const full = info.full_window;
  const st = settings.get() || {};
  const dpr = () => window.devicePixelRatio || 1;
  const compact = !!opts.compact;
  // where to start: a link's place, else where this dataset was last shown in this browser
  let start = parsePlace(query);
  const fromLink = !isEmpty(start);
  if (!fromLink && !compact) start = recall(d) || {};

  // ---- DOM ------------------------------------------------------------------------------
  const bg = h("canvas.map-bg");
  let gpu = h("canvas.map-gpu");
  const overlay = s("svg", { class: "map-overlay" });
  const selLayer = s("g"), drawLayer = s("g"), hoverLayer = s("g");
  overlay.append(selLayer, hoverLayer, drawLayer);
  const status = h("div.map-status");
  const scalebar = h("div.scalebar", h("i"), h("span"));
  const busy = h("div.map-busy", { hidden: true }, icon("spinner", 14, { class: "spin" }), h("span", "Reading"));
  const mini = h("canvas.minimap", { width: 180, height: 180, "aria-label": "Overview; click to go there" });
  const toolSeg = seg([
    { id: "pan", label: "Pan", icon: "pan", title: "Drag to pan, wheel to zoom (P)" },
    { id: "rect", label: "Rectangle", icon: "rect", title: "Drag a rectangle to pin a region (R)" },
    { id: "lasso", label: "Freehand", icon: "lasso", title: "Draw around a region to pin it (F)" },
  ], "pan", (t) => setTool(t), "Tool");
  const gotoBox = h("input.input.mono.goto", { placeholder: "go to x, y", "aria-label": "Go to chip coordinates: x, y or x0, x1, y0, y1", title: "x, y centres the view there; x0, x1, y0, y1 shows that window (Enter)" });
  gotoBox.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); if (gotoText(gotoBox.value)) { gotoBox.value = ""; stage.focus({ preventScroll: true }); } else toast("Give x, y or x0, x1, y0, y1 in chip units.", "warn", 3000); }
    if (e.key === "Escape") { gotoBox.value = ""; stage.focus({ preventScroll: true }); }
  });
  const toolbar = compact
    ? h("div.map-toolbar", h("button.btn.icon", { title: "Fit the whole dataset (0)", "aria-label": "Fit", onclick: () => fit() }, icon("fit")), busy)
    : h("div.map-toolbar",
      toolSeg,
      h("button.btn.icon", { title: "Fit the whole dataset (0)", "aria-label": "Fit", onclick: () => fit() }, icon("fit")),
      h("button.btn", { title: "Pin what is on screen as a region", onclick: () => pinView() }, icon("pin", 14), "Pin view"),
      h("button.btn.icon", { title: "Bookmark this view (B)", "aria-label": "Bookmark this view", onclick: () => bookmarks && bookmarks.add() }, icon("bookmark")),
      gotoBox,
      h("button.btn.icon", { title: "More ways to move", "aria-label": "More ways to move", onclick: (e) => moreMenu(e.currentTarget) }, icon("dots")),
      busy);
  const stage = h("div.map-stage", { tabIndex: 0, "aria-label": `Map of ${d.name}. Arrow keys pan, plus and minus zoom; N steps through the tour, B bookmarks, question mark lists every key.` },
    bg, gpu, overlay, toolbar, h("div.map-foot", scalebar, status), mini);
  const side = h("aside.map-side");
  mount(root, h(`div.map-screen${compact ? ".compact" : ""}`, stage, compact ? null : side));

  // ---- state ----------------------------------------------------------------------------
  let cam = Camera.fit(full, Math.max(stage.clientWidth, 1), Math.max(stage.clientHeight, 1));
  let intended = null;                       // the window the first view is fitted to
  let r = null;
  let meta = null, lastSeq = null, frameBytes = 0, wire = { packed: 0, raw: 0 };
  let tool = "pan";
  let cmap = st.colormap || "ink", logScale = true, holdScale = false, vrange = [0, 1];
  let records = [], activeSel = null;
  let genes = info.genes_selected || [];
  // a Visium slide is read against its H&E: shown from the start, under the spots
  const morph = { on: info.pyramid === "spots" && !!info.has_image, mode: "under", opacity: 0.85, has: !!info.has_image, seq: 0 };
  // what a level, a point and its value are called: GEF bins, GEM zooms, Visium spots
  const gefLike = info.pyramid === "gef";
  const levelName = (r) => (gefLike ? `bin${r}` : `zoom ${r}`);
  const spots = info.pyramid === "spots";
  const valueName = () => (meta && meta.value) || (spots ? "UMI" : "MID");
  const unitName = () => (meta && meta.unit) || (meta && meta.cells ? "bin" : spots ? "spot" : "point");
  const tele = { requests: 0, reloads: 0 };
  let nextRung = null, rasterMeta = null, rasterImg = null, rasterData = null;
  // where you have looked: the overview veiled except where the journal has a read at the level
  // on show or finer — what is still unexplored is what stays grey
  const seen = { on: false, mask: null, meta: null, seq: 0 };
  try { seen.on = localStorage.getItem("geminga.map.seen") === "1"; } catch { /* a convenience */ }
  let destroyed = false;
  let heldRung = Number.isFinite(start.rung) ? start.rung : null;   // a level the analyst holds
  let jumping = false;              // the next resting view is a jump: it gets a history entry
  let lastTop = null, topAt = -1;   // the last "top genes in view", for G
  let bookmarks = null, trip = null, tripStops = [], tripAt = -1;
  const rungs = info.bins || info.zoom_levels || [];
  if (heldRung !== null && !rungs.includes(heldRung)) heldRung = null;
  const unitNm = info.resolution || null;                  // nm per chip unit (SAW: 500)

  // ---- renderer -------------------------------------------------------------------------
  try {
    r = await createRenderer(gpu, st.renderer || "auto");
    if (r.canvas && r.canvas !== gpu) gpu = r.canvas;
  } catch (e) {
    mount(stage, h("div.screen", errorNote(e)));
    return {};
  }
  r.setLUT(lut(cmap, isDark()));

  function resize() {
    const w = Math.max(1, stage.clientWidth), hh = Math.max(1, stage.clientHeight);
    const k = dpr();
    for (const c of [bg, gpu]) { c.width = Math.round(w * k); c.height = Math.round(hh * k); c.style.width = w + "px"; c.style.height = hh + "px"; }
    overlay.setAttribute("width", w); overlay.setAttribute("height", hh);
    // a stage laid out only now (the screen was hidden, or a pane of Compare not yet sized): the
    // first view was fitted to nothing, so fit it again to what it was meant to show
    const degenerate = cam.w <= 2 || cam.h <= 2;
    cam.w = w; cam.h = hh;
    if (degenerate && w > 2 && hh > 2 && intended) { cam = Camera.fit(intended, w, hh, intended === full ? 1 : 1.02); changed(); }
    requestDraw();
  }

  // ---- drawing --------------------------------------------------------------------------
  let rafPending = false;
  function requestDraw() {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => { rafPending = false; draw(); });
  }

  function draw() {
    if (destroyed) return;
    drawGrid();
    if (meta) r.render(cam, { vrange, log: logScale, cells: !!meta.cells, minPx: 1.5, image: morph.on ? morph.mode : "off", imageOpacity: morph.opacity });
    else r.render(cam, { vrange, log: logScale, cells: false, image: morph.on ? morph.mode : "off", imageOpacity: morph.opacity });
    drawSelections();
    drawMiniView();
    drawScale();
  }

  // graph paper in chip units: minor lines at a round step at least 14 px apart, every fifth one darker
  function drawGrid() {
    const ctx = bg.getContext("2d");
    const k = dpr();
    ctx.setTransform(k, 0, 0, k, 0, 0);
    const css = getComputedStyle(document.documentElement);
    ctx.fillStyle = css.getPropertyValue("--desk").trim();
    ctx.fillRect(0, 0, cam.w, cam.h);
    const [ax, ay] = cam.toPx(full[0], full[2]);
    const [bx, by] = cam.toPx(full[1], full[3]);
    ctx.fillStyle = css.getPropertyValue("--paper").trim();
    ctx.fillRect(ax, ay, bx - ax, by - ay);
    const upp = cam.unitsPerPx;
    const raw = upp * 14;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((m) => m * mag).find((v) => v >= raw) || 10 * mag;
    const [vx0, vx1, vy0, vy1] = cam.visible;
    const minor = css.getPropertyValue("--grid-minor").trim(), major = css.getPropertyValue("--grid-major").trim();
    ctx.lineWidth = 1;
    const lines = (lo, hi, along) => {
      const start = Math.ceil(Math.max(lo, along ? full[0] : full[2]) / step) * step;
      const end = Math.min(hi, along ? full[1] : full[3]);
      for (let v = start; v <= end; v += step) {
        const isMajor = Math.round(v / step) % 5 === 0;
        ctx.strokeStyle = isMajor ? major : minor;
        ctx.beginPath();
        if (along) { const [px] = cam.toPx(v, 0); const x = Math.round(px) + 0.5; ctx.moveTo(x, Math.max(ay, 0)); ctx.lineTo(x, Math.min(by, cam.h)); }
        else { const [, py] = cam.toPx(0, v); const y = Math.round(py) + 0.5; ctx.moveTo(Math.max(ax, 0), y); ctx.lineTo(Math.min(bx, cam.w), y); }
        ctx.stroke();
      }
    };
    lines(vx0, vx1, true);
    lines(vy0, vy1, false);
    ctx.strokeStyle = css.getPropertyValue("--rule-strong").trim();
    ctx.strokeRect(Math.round(ax) + 0.5, Math.round(ay) + 0.5, Math.round(bx - ax), Math.round(by - ay));
  }

  function drawScale() {
    const upp = cam.unitsPerPx;
    const target = 110 * upp;
    const mag = 10 ** Math.floor(Math.log10(target));
    const len = [1, 2, 5, 10].map((m) => m * mag).reverse().find((v) => v <= target) || mag;
    const px = len / upp;
    scalebar.firstChild.style.width = `${px}px`;
    const um = unitNm ? (len * unitNm) / 1000 : null;
    scalebar.lastChild.textContent = um !== null ? (um >= 1000 ? `${num(um / 1000)} mm` : `${num(um)} µm`) + ` (${formatCompact(len)} units)` : `${formatCompact(len)} units`;
  }

  // ---- selections overlay ---------------------------------------------------------------
  function drawSelections() {
    clear(selLayer);
    for (const rec of records) {
      const g = rec.geometry || {};
      let shape;
      if (rec.kind === "rect") {
        const [x0, y0] = cam.toPx(g.x0, g.y0), [x1, y1] = cam.toPx(g.x1, g.y1);
        shape = s("rect", { x: Math.min(x0, x1), y: Math.min(y0, y1), width: Math.abs(x1 - x0), height: Math.abs(y1 - y0) });
      } else if (rec.kind === "polygon" && g.points) {
        shape = s("polygon", { points: g.points.map(([x, y]) => cam.toPx(x, y).join(",")).join(" ") });
      } else continue;
      const on = activeSel && activeSel.id === rec.id;
      shape.setAttribute("class", `sel ${rec.intent}${on ? " on" : ""}${rec.intent === "candidate" ? " cand" : ""}`);
      selLayer.append(shape);
      const b = rec.bounds;
      if (b) {
        const [lx, ly] = cam.toPx(b[0], b[2]);
        if (lx > -200 && ly > -40 && lx < cam.w && ly < cam.h) {
          selLayer.append(s("text", { x: lx + 4, y: ly - 6, class: `sel-label${on ? " on" : ""}` }, `${rec.name} (${rec.intent})`));
        }
      }
    }
  }

  // ---- minimap --------------------------------------------------------------------------
  async function loadMini() {
    try {
      const f = await api.frame(`/api/datasets/${d.id}/map/raster`, { shape: 180 });
      rasterMeta = f.meta;
      const a = decodeAll(f).image;
      rasterData = a;
      const [hh, w] = f.meta.shape;
      const table = lut(cmap, isDark());
      const lo = f.meta.vrange ? f.meta.vrange[0] : 0, hi = f.meta.vrange ? f.meta.vrange[1] : 1;
      const im = new ImageData(w, hh);
      for (let i = 0; i < w * hh; i++) {
        const v = a[i];
        if (!(v > 0)) { im.data[i * 4 + 3] = 0; continue; }
        const t = Math.max(0, Math.min(1, (Math.log1p(v) - lo) / Math.max(hi - lo, 1e-9)));
        const k = Math.round(t * 255) * 4;
        im.data[i * 4] = table[k]; im.data[i * 4 + 1] = table[k + 1]; im.data[i * 4 + 2] = table[k + 2]; im.data[i * 4 + 3] = 255;
      }
      rasterImg = await createImageBitmap(im);
      drawMiniView();
    } catch { mini.hidden = true; }
  }

  function miniGeom() {
    const w = mini.clientWidth || 180, hh = mini.clientHeight || 180;
    const [x0, x1, y0, y1] = full;
    const sc = Math.min(w / (x1 - x0), hh / (y1 - y0));
    return { w, hh, sc, ox: (w - (x1 - x0) * sc) / 2, oy: (hh - (y1 - y0) * sc) / 2 };
  }

  function drawMiniView() {
    const k = dpr();
    const g = miniGeom();
    if (mini.width !== Math.round(g.w * k)) { mini.width = Math.round(g.w * k); mini.height = Math.round(g.hh * k); }
    const ctx = mini.getContext("2d");
    ctx.setTransform(k, 0, 0, k, 0, 0);
    const css = getComputedStyle(document.documentElement);
    ctx.fillStyle = css.getPropertyValue("--paper").trim();
    ctx.fillRect(0, 0, g.w, g.hh);
    const [x0, x1, y0, y1] = full;
    if (rasterImg && rasterMeta) {
      const [rx0, rx1, ry0, ry1] = rasterMeta.window;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(rasterImg, g.ox + (rx0 - x0) * g.sc, g.oy + (ry0 - y0) * g.sc, (rx1 - rx0) * g.sc, (ry1 - ry0) * g.sc);
    }
    if (seen.on && seen.mask && seen.meta) {
      // a veil the colour of the page over the whole extent, cut away where a read was made
      const [sx0, sx1, sy0, sy1] = seen.meta.extent;
      const vx = g.ox + (sx0 - x0) * g.sc, vy = g.oy + (sy0 - y0) * g.sc, vw = (sx1 - sx0) * g.sc, vh = (sy1 - sy0) * g.sc;
      const veil = new OffscreenCanvas(Math.max(1, Math.round(vw * k)), Math.max(1, Math.round(vh * k)));
      const vc = veil.getContext("2d");
      vc.fillStyle = css.getPropertyValue("--paper").trim();
      vc.globalAlpha = 0.72;
      vc.fillRect(0, 0, veil.width, veil.height);
      vc.globalAlpha = 1;
      vc.globalCompositeOperation = "destination-out";
      vc.imageSmoothingEnabled = false;
      vc.drawImage(seen.mask, 0, 0, veil.width, veil.height);
      ctx.drawImage(veil, vx, vy, vw, vh);
    }
    // the tour's stops, the one on show ringed
    if (tripStops.length) {
      const ink = css.getPropertyValue("--ink").trim(), paper = css.getPropertyValue("--paper").trim();
      tripStops.forEach((stp, i) => {
        const w = stp.place && stp.place.window;
        if (!w) return;
        const cx = g.ox + ((w[0] + w[1]) / 2 - x0) * g.sc, cy = g.oy + ((w[2] + w[3]) / 2 - y0) * g.sc;
        ctx.beginPath();
        ctx.arc(cx, cy, i === tripAt ? 4 : 2.5, 0, Math.PI * 2);
        ctx.fillStyle = i === tripAt ? css.getPropertyValue("--yellow").trim() : ink;
        ctx.strokeStyle = paper; ctx.lineWidth = 1.5;
        ctx.fill(); ctx.stroke();
      });
    }
    const [vx0, vx1, vy0, vy1] = cam.visible;
    ctx.strokeStyle = css.getPropertyValue("--red").trim();
    ctx.lineWidth = 1.5;
    const rx = g.ox + (Math.max(vx0, x0) - x0) * g.sc, ry = g.oy + (Math.max(vy0, y0) - y0) * g.sc;
    const rw = (Math.min(vx1, x1) - Math.max(vx0, x0)) * g.sc, rh = (Math.min(vy1, y1) - Math.max(vy0, y0)) * g.sc;
    ctx.strokeRect(rx, ry, Math.max(rw, 2), Math.max(rh, 2));
  }

  function miniTo(e) {
    const rct = mini.getBoundingClientRect();
    const g = miniGeom();
    const wx = full[0] + (e.clientX - rct.left - g.ox) / g.sc, wy = full[2] + (e.clientY - rct.top - g.oy) / g.sc;
    cam.cx = wx; cam.cy = wy; cam.clamp(full);
    jumping = true;
    changed();
  }
  mini.addEventListener("pointerdown", (e) => { e.stopPropagation(); mini.setPointerCapture(e.pointerId); miniTo(e); });
  mini.addEventListener("pointermove", (e) => { if (e.buttons) miniTo(e); });

  // ---- data -----------------------------------------------------------------------------
  let inflight = false, dirty = false, forceNext = false;
  async function fetchFrame(force = false) {
    if (destroyed) return;
    if (inflight) { dirty = true; forceNext = forceNext || force; return; }
    inflight = true; dirty = false;
    const vis = cam.visible;
    busy.hidden = false;
    try {
      const f = await api.frame(`/api/datasets/${d.id}/map/frame`, { vis: vis.map((v) => v.toFixed(2)).join(","), seq: lastSeq, force: force ? 1 : 0, rung: heldRung ?? undefined });
      tele.requests++;
      if (f.meta.empty) return;
      if (f.arrays.x) {
        tele.reloads++;
        meta = f.meta;
        lastSeq = meta.seq;
        frameBytes = meta.bytes;
        wire = { packed: f.wire, raw: f.rawBytes };
        if (!holdScale) vrange = meta.vrange;
        r.setPoints(f.arrays, meta);
        if (meta.stepped) toast(`Read at ${levelName(meta.stepped.to)} instead of ${levelName(meta.stepped.from)}: ${meta.stepped.reason}`, "warn", 8000);
      } else if (meta) {
        meta = { ...meta, ...f.meta };
      }
      ghost.set(null);
      drawSide();
      requestDraw();
      if (seen.on) loadSeen();
    } catch (e) {
      if (e.status === 409) toast(e.message, "warn", 9000); else showError(e, "Map");
    } finally {
      inflight = false;
      busy.hidden = true;
      if (dirty && !destroyed) { const f = forceNext; forceNext = false; fetchFrame(f); }
    }
  }
  const frameSoon = debounce(() => fetchFrame(false), 200);

  const estimate = throttle(async () => {
    if (destroyed) return;
    try {
      const e = await api.get(`/api/datasets/${d.id}/map/estimate`, { vis: cam.visible.map((v) => v.toFixed(2)).join(","), rung: heldRung ?? undefined });
      if (e.empty) return;
      nextRung = e.rung;
      if (e.cached) ghost.set({ dataset: d.id, bytes: 0, cached: true });
      else ghost.set({ dataset: d.id, bytes: e.price.peak_bytes, fits: e.price.fits, free: e.price.free_after_release, releases: frameBytes, label: `Next view, ${levelName(e.rung)}${heldRung !== null ? " (held)" : ""}` });
      drawLadder();
    } catch { /* an estimate is a courtesy */ }
  }, 160);

  const morphSoon = debounce(async () => {
    if (!morph.on || destroyed) return;
    const seq = ++morph.seq;
    const vis = cam.visible.map((v, i) => (i % 2 === 0 ? Math.max(v, full[i]) : Math.min(v, full[i])));
    const shape = Math.min(1024, Math.round(Math.max(cam.w, cam.h) * Math.min(dpr(), 1.5)));
    try {
      const f = await api.frame(`/api/datasets/${d.id}/map/morphology`, { window: vis.map((v) => Math.round(v)).join(","), shape });
      if (seq !== morph.seq || f.meta.empty) return;
      const [hh, w] = f.meta.shape;
      r.setImage(f.arrays.image.data, w, hh, f.meta.channels, f.meta.window);
      requestDraw();
    } catch (e) { if (e.status === 409) toast(e.message, "warn"); }
  }, 280);

  function changed() {
    cam.clamp(full);
    requestDraw();
    estimate();
    frameSoon();
    morphSoon();
    placeSoon();
  }

  function fit() { cam = Camera.fit(full, cam.w, cam.h); jumping = true; changed(); }

  // ---- the place: the address bar, this browser's memory, a linked view -------------------
  function visibleWindow() {
    const v = cam.visible;
    const w = [Math.max(v[0], full[0]), Math.min(v[1], full[1]), Math.max(v[2], full[2]), Math.min(v[3], full[3])];
    return round(w, Math.max(w[1] - w[0], w[3] - w[2]));
  }
  function currentPlace() {
    const p = { tab: "map", window: visibleWindow() };
    if (heldRung !== null) p.rung = heldRung;
    if (genes.length) p.genes = genes;
    return p;
  }
  const placeSoon = debounce(() => {
    if (destroyed) return;
    const jump = jumping;
    jumping = false;
    if (compact) { if (opts.onView) opts.onView(cam.visible); return; }
    setPlace(d, "map", currentPlace(), { jump });
  }, 350);

  // A jump: the view goes to a window (with room around it unless pad is 0) and gets an entry
  // in the history, so Back returns to where it was.
  function jumpTo(w, pad = 0.02) {
    if (!w || w.length < 4) return;
    cam = Camera.fit(w, cam.w, cam.h, 1 + pad);
    jumping = true;
    hideTip(); clear(hoverLayer); status.textContent = "";      // what was under the pointer is elsewhere now
    changed();
  }
  function centreOn(x, y) {
    cam.cx = x; cam.cy = y;
    jumping = true;
    hideTip(); clear(hoverLayer); status.textContent = "";
    changed();
  }
  function gotoText(text) {
    const n = String(text).split(/[\s,;]+/).filter(Boolean).map(Number);
    if (!n.length || !n.every(Number.isFinite)) return false;
    if (n.length === 2) { centreOn(n[0], n[1]); return true; }
    if (n.length === 4 && n[1] > n[0] && n[3] > n[2]) { jumpTo(n, 0); return true; }
    return false;
  }
  function setHeld(r) {
    heldRung = r;
    drawLadder();
    jumping = true;
    changed();
    fetchFrame(true);
  }

  // ---- input ----------------------------------------------------------------------------
  const pointers = new Map();
  let drag = null, drawing = null, pinchDist = null;

  stage.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rct = stage.getBoundingClientRect();
    const dy = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
    cam.zoomAbout(Math.pow(1.25, -dy / 100), e.clientX - rct.left, e.clientY - rct.top);
    changed();
  }, { passive: false });

  stage.addEventListener("pointerdown", (e) => {
    if (e.target.closest(".map-toolbar, .minimap")) return;
    stage.focus({ preventScroll: true });
    stage.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
    const rct = stage.getBoundingClientRect();
    const px = e.clientX - rct.left, py = e.clientY - rct.top;
    if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinchDist = Math.hypot(a[0] - b[0], a[1] - b[1]); drawing = null; drag = null; return; }
    if (tool === "pan") {
      const hit = hitSelection(px, py);
      drag = { x: e.clientX, y: e.clientY, moved: false, hit };
    } else {
      const [wx, wy] = cam.toWorld(px, py);
      drawing = { kind: tool, start: [wx, wy], pts: [[wx, wy]] };
    }
  });

  stage.addEventListener("pointermove", (e) => {
    const rct = stage.getBoundingClientRect();
    const px = e.clientX - rct.left, py = e.clientY - rct.top;
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, [e.clientX, e.clientY]);
    if (pointers.size === 2 && pinchDist) {
      const [a, b] = [...pointers.values()];
      const dist = Math.hypot(a[0] - b[0], a[1] - b[1]);
      cam.zoomAbout(dist / pinchDist, (a[0] + b[0]) / 2 - rct.left, (a[1] + b[1]) / 2 - rct.top);
      pinchDist = dist;
      changed();
      return;
    }
    const [wx, wy] = cam.toWorld(px, py);
    status.textContent = `x ${int(wx)}  y ${int(wy)}${meta ? `   ${levelName(meta.rung)}` : ""}`;
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
      if (drag.moved) { cam.panPx(dx, dy); drag.x = e.clientX; drag.y = e.clientY; hideTip(); clear(hoverLayer); changed(); }
      return;
    }
    if (drawing) {
      if (drawing.kind === "lasso") {
        const last = drawing.pts[drawing.pts.length - 1];
        const [lx, ly] = cam.toPx(last[0], last[1]);
        if (Math.hypot(px - lx, py - ly) > 4) drawing.pts.push([wx, wy]);
      }
      drawing.end = [wx, wy];
      drawPreview();
      return;
    }
    hover(e.clientX, e.clientY, wx, wy);
  });

  const endPointer = (e) => {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinchDist = null;
    if (drag) {
      if (!drag.moved && drag.hit) selectRecord(drag.hit);
      else if (!drag.moved && !drag.hit && activeSel) { activeSel = null; drawSide(); requestDraw(); }
      drag = null;
    }
    if (drawing) {
      const dd = drawing;
      drawing = null;
      clear(drawLayer);
      finishDrawing(dd);
    }
  };
  stage.addEventListener("pointerup", endPointer);
  stage.addEventListener("pointercancel", endPointer);
  stage.addEventListener("pointerleave", () => { hideTip(); clear(hoverLayer); });

  stage.addEventListener("keydown", (e) => {
    const k = e.key;
    const step = 60;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (!compact) {
      if (k === "b" || k === "B") { e.preventDefault(); if (bookmarks) bookmarks.add(); return; }
      if (k === "n") { e.preventDefault(); if (trip) trip.next(); return; }
      if (k === "N") { e.preventDefault(); if (trip) trip.prev(); return; }
      if (k === "g" || k === "G") { e.preventDefault(); cycleGene(k === "G" ? -1 : 1); return; }
      if (k === "l" || k === "L") { e.preventDefault(); setHeld(heldRung === null ? (meta ? meta.rung : rungs[0]) : null); return; }
      if (k === "[" || k === "]") { e.preventDefault(); stepLevel(k === "[" ? -1 : 1); return; }
      if (/^[1-9]$/.test(k)) { if (bookmarks && bookmarks.goIndex(Number(k) - 1)) e.preventDefault(); return; }
    }
    if (k === "ArrowLeft") cam.panPx(step, 0);
    else if (k === "ArrowRight") cam.panPx(-step, 0);
    else if (k === "ArrowUp") cam.panPx(0, step);
    else if (k === "ArrowDown") cam.panPx(0, -step);
    else if (k === "+" || k === "=") cam.zoomAbout(1.25, cam.w / 2, cam.h / 2);
    else if (k === "-" || k === "_") cam.zoomAbout(0.8, cam.w / 2, cam.h / 2);
    else if (k === "0") return fit();
    else if (k === "r" || k === "R") return pressTool("rect");
    else if (k === "f" || k === "F") return pressTool("lasso");
    else if (k === "p" || k === "P" || k === "Escape") { if (drawing) { drawing = null; clear(drawLayer); } return pressTool("pan"); }
    else return;
    e.preventDefault();
    changed();
  });

  function setTool(t) { tool = t; stage.dataset.tool = t; }
  function pressTool(t) { const b = toolSeg.querySelectorAll("button")[["pan", "rect", "lasso"].indexOf(t)]; if (b) b.click(); }

  function drawPreview() {
    clear(drawLayer);
    if (!drawing) return;
    if (drawing.kind === "rect" && drawing.end) {
      const [x0, y0] = cam.toPx(...drawing.start), [x1, y1] = cam.toPx(...drawing.end);
      drawLayer.append(s("rect", { class: "drawing", x: Math.min(x0, x1), y: Math.min(y0, y1), width: Math.abs(x1 - x0), height: Math.abs(y1 - y0) }));
    } else if (drawing.kind === "lasso") {
      drawLayer.append(s("polyline", { class: "drawing", points: drawing.pts.map(([x, y]) => cam.toPx(x, y).join(",")).join(" ") }));
    }
  }

  const hover = throttle(async (cx, cy, wx, wy) => {
    if (!meta || drag || drawing) return;
    try {
      const a = await api.get(`/api/datasets/${d.id}/map/at`, { x: wx.toFixed(2), y: wy.toFixed(2) });
      clear(hoverLayer);
      if (!a.hit) { hideTip(); return; }
      const size = a.size;
      const [x0, y0] = cam.toPx(a.cells ? a.x : a.x - size / 2, a.cells ? a.y : a.y - size / 2);
      const [x1, y1] = cam.toPx((a.cells ? a.x : a.x - size / 2) + size, (a.cells ? a.y : a.y - size / 2) + size);
      hoverLayer.append(s("rect", { class: "hover", x: x0, y: y0, width: Math.max(2, x1 - x0), height: Math.max(2, y1 - y0) }));
      tip(cx, cy, [h("b", `${int(a.value)} ${valueName()}`), a.genes && a.genes.length ? ` (${a.genes.slice(0, 3).join(", ")}${a.genes.length > 3 ? "…" : ""})` : " (all genes)", h("br"),
        a.cells ? `${gefLike ? levelName(a.rung) : unitName()} at x ${int(a.x)}, y ${int(a.y)}` : `${unitName()} at x ${num(a.x)}, y ${num(a.y)}`]);
    } catch { /* hover is best effort */ }
  }, 70);

  // ---- regions --------------------------------------------------------------------------
  async function loadRecords() {
    try {
      const rr = await api.get(`/api/datasets/${d.id}/selections`);
      records = rr.records.filter((x) => x.kind === "rect" || x.kind === "polygon");
      if (activeSel) activeSel = records.find((x) => x.id === activeSel.id) || null;
      drawSide();
      requestDraw();
    } catch { /* none yet */ }
  }

  function hitSelection(px, py) {
    const [wx, wy] = cam.toWorld(px, py);
    const hits = records.filter((rec) => {
      const g = rec.geometry || {};
      if (rec.kind === "rect") return wx >= g.x0 && wx < g.x1 && wy >= g.y0 && wy < g.y1;
      if (rec.kind === "polygon" && g.points) return inPoly(wx, wy, g.points);
      return false;
    });
    // the smallest region under the pointer is the one meant
    hits.sort((a, b) => area(a) - area(b));
    return hits[0] || null;
  }

  function selectRecord(rec) { activeSel = rec; drawSide(); requestDraw(); }

  function finishDrawing(dd) {
    if (dd.kind === "rect") {
      if (!dd.end) return;
      const [x0, y0] = dd.start, [x1, y1] = dd.end;
      const [p0, q0] = cam.toPx(x0, y0), [p1, q1] = cam.toPx(x1, y1);
      if (Math.abs(p1 - p0) < 6 || Math.abs(q1 - q0) < 6) return;
      pinDialog({ bounds: [Math.min(x0, x1), Math.max(x0, x1), Math.min(y0, y1), Math.max(y0, y1)] });
    } else if (dd.pts.length >= 3) {
      pinDialog({ points: dd.pts });
    }
  }

  function pinView() {
    const v = cam.visible;
    pinDialog({ bounds: [Math.max(v[0], full[0]), Math.min(v[1], full[1]), Math.max(v[2], full[2]), Math.min(v[3], full[3])] });
  }

  function pinDialog(geom) {
    const name = h("input.input", { placeholder: "a name you will search for later" });
    const intent = h("select.select", INTENTS.map((i) => h("option", { value: i }, i)));
    const note = h("textarea.input", { placeholder: "why it caught your eye (optional)" });
    const err = h("div");
    dialog({ title: "Pin a region", body: h("div.stack",
      h("p.small.muted", geom.points ? `A freehand region of ${geom.points.length} points.` : `x ${win(geom.bounds.slice(0, 2))}, y ${win(geom.bounds.slice(2))}, at ${meta ? levelName(meta.rung) : "?"}.`),
      h("label.field", h("span", "Name"), name), h("label.field", h("span", "Why"), intent), h("label.field", h("span", "Note"), note), err),
    actions: [{ label: "Cancel" }, { label: "Pin", primary: true, run: async () => {
      try {
        const rec = await api.post(`/api/datasets/${d.id}/selections`, { ...geom, name: name.value.trim(), intent: intent.value, note: note.value.trim() });
        toast(`Pinned ${rec.name}`, "good");
        await loadRecords();
        selectRecord(records.find((x) => x.id === rec.id) || rec);
        return true;
      } catch (e) { mount(err, errorNote(e)); return false; }
    } }] });
  }

  function goToRecord(rec, pad = 0.25) {
    const b = rec.bounds;
    if (!b) return;
    const w = b[1] - b[0], hh = b[3] - b[2];
    cam = Camera.fit([b[0] - w * pad, b[1] + w * pad, b[2] - hh * pad, b[3] + hh * pad], cam.w, cam.h, 1);
    jumping = true;
    changed();
  }

  // a level finer ([) or coarser (]), held
  function stepLevel(k) {
    const cur = heldRung !== null ? heldRung : meta ? meta.rung : null;
    const i = rungs.indexOf(cur);
    const j = i < 0 ? 0 : Math.max(0, Math.min(rungs.length - 1, i + k));
    if (rungs[j] === heldRung) return;
    setHeld(rungs[j]);
    toast(`Holding ${levelName(rungs[j])}; L lets the explorer choose again.`, "info", 2500);
  }

  // G: the next of the top genes in view (the explorer's key), ranking them first if need be
  async function cycleGene(k) {
    if (!gefLike && !spots) { toast("A GEM has no gene list.", "warn", 2500); return; }
    if (!lastTop || !lastTop.length) {
      try {
        const res = await api.get(`/api/datasets/${d.id}/map/profile`, { window: cam.visible.map((x) => x.toFixed(1)).join(","), k: 12 });
        lastTop = res.genes.map((g) => g.gene);
        topAt = -1;
      } catch (e) { showError(e); return; }
    }
    if (!lastTop.length) return;
    topAt = topAt + k;
    if (topAt >= lastTop.length || topAt < -1) topAt = -1;
    if (topAt === -1) { toast("All genes", "info", 1500); setGenes([]); return; }
    toast(`${lastTop[topAt]}, ${topAt + 1} of the top ${lastTop.length} in view (G for the next)`, "info", 2500);
    setGenes([lastTop[topAt]]);
  }

  // ---- tours ----------------------------------------------------------------------------
  const zoomedIn = () => Math.max(cam.visible[1] - cam.visible[0], cam.visible[3] - cam.visible[2]) < 0.34 * Math.max(full[1] - full[0], full[3] - full[2]);
  // a place for a spot: the view's own size when zoomed in, the spot's window otherwise
  function around(x, y, w) {
    if (zoomedIn()) {
      const v = cam.visible, hw = (v[1] - v[0]) / 2, hh = (v[3] - v[2]) / 2;
      return [x - hw, x + hw, y - hh, y + hh];
    }
    return w;
  }
  // tiles the size of the view over the whole extent, back and forth row by row
  function tiles(keep) {
    const v = cam.visible;
    const tw = Math.max(v[1] - v[0], 1), th = Math.max(v[3] - v[2], 1);
    const nx = Math.max(1, Math.ceil((full[1] - full[0]) / tw)), ny = Math.max(1, Math.ceil((full[3] - full[2]) / th));
    if (nx * ny > 2500) throw new Error(`At this zoom the chip is ${int(nx * ny)} tiles; zoom out a little for a tour of it.`);
    const out = [];
    for (let r = 0; r < ny; r++) {
      for (let c0 = 0; c0 < nx; c0++) {
        const c = r % 2 ? nx - 1 - c0 : c0;
        const w = [full[0] + c * tw, full[0] + (c + 1) * tw, full[2] + r * th, full[2] + (r + 1) * th];
        const k = keep(w, r, c);
        if (k) out.push({ label: k.label || `Row ${r + 1}, tile ${c + 1}`, sub: k.sub, place: { window: w } });
      }
    }
    return out;
  }
  // the share of a window's raster pixels that hold any reads (the minimap's raster)
  function tissue(w, mask = null) {
    if (!rasterData || !rasterMeta) return 1;
    const [rx0, rx1, ry0, ry1] = rasterMeta.window;
    const [hh, ww] = rasterMeta.shape;
    const j0 = Math.max(0, Math.floor((w[0] - rx0) / (rx1 - rx0) * ww)), j1 = Math.min(ww, Math.ceil((w[1] - rx0) / (rx1 - rx0) * ww));
    const i0 = Math.max(0, Math.floor((w[2] - ry0) / (ry1 - ry0) * hh)), i1 = Math.min(hh, Math.ceil((w[3] - ry0) / (ry1 - ry0) * hh));
    let n = 0, on = 0, fresh = 0;
    for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) {
      n++;
      if (rasterData[i * ww + j] > 0) { on++; if (mask && !(mask[i * ww + j] > 0)) fresh++; }
    }
    return mask ? { tissue: n ? on / n : 0, fresh: on ? fresh / on : 0 } : (n ? on / n : 0);
  }
  const tourSources = [
    { id: "regions", label: "The regions pinned here", hint: "In reading order, top to bottom. Pin more with R, F or “Pin view”.", empty: "No region is pinned on this map yet.",
      load: async () => {
        const rs = [...records].filter((x) => x.bounds);
        const band = Math.max(full[3] - full[2], 1) / 12;
        rs.sort((a, b) => Math.floor(a.bounds[2] / band) - Math.floor(b.bounds[2] / band) || a.bounds[0] - b.bounds[0]);
        return rs.map((x) => ({ label: x.name, sub: x.intent === "candidate" ? "candidate" : `${x.intent}, ${x.status}`, place: { window: padded(x.bounds) }, record: x }));
      } },
    { id: "hotspots", label: "Where the genes on show are densest", hint: "Peaks of a coarse map of the genes in the filter (all genes when there is none), at least a few bins apart.",
      load: async () => {
        const r2 = await api.get(`/api/datasets/${d.id}/map/hotspots`, { genes: genes.length ? genes : undefined, k: 12 });
        return r2.spots.map((sp, i) => ({ label: `Peak ${i + 1}: about ${int(sp.smoothed)} ${valueName()} per ${r2.bin ? `bin${r2.bin} bin` : "raster cell"}`, sub: `x ${int(sp.x)}, y ${int(sp.y)}${r2.genes.length ? `, ${r2.genes.join(", ")}` : ", all genes"}`,
          place: { window: around(sp.x, sp.y, sp.window) } }));
      } },
    { id: "tiles", label: "Every tile of the tissue at this zoom", hint: "The chip cut into views the size of this one, back and forth row by row; tiles without reads are left out.",
      load: async () => tiles((w) => (tissue(w) > 0.02 ? {} : null)) },
    { id: "unseen", label: "Tissue not yet seen at this detail", hint: "Tiles the size of this view whose tissue the journal has never read at this level or finer.", empty: "Everything with reads here has been looked at this closely.",
      load: async () => {
        const rung = heldRung !== null ? heldRung : meta ? meta.rung : rungs[0];
        const side2 = rasterMeta ? rasterMeta.shape[0] : 180;
        const f = await api.frame(`/api/datasets/${d.id}/coverage`, { shape: side2, finer_than: rung });
        const cov = decodeAll(f).coverage;
        return tiles((w) => {
          const t = tissue(w, cov);
          return t.tissue > 0.02 && t.fresh > 0.6 ? { sub: `${pct(t.fresh)} of its tissue not seen at ${levelName(rung)} or finer` } : null;
        });
      } },
    { id: "patterns", label: "Genes with a spatial pattern, strongest first", hint: "Each gene in turn over the whole tissue, ranked by Moran's I of its share of the reads (Genes, below, has the list).",
      empty: "No gene was tested.",
      load: async () => {
        const res = await patterns();
        return res.genes.filter((g) => g.I !== null).map((g) => ({ label: g.gene, sub: `Moran's I ${g.I.toFixed(2)}${g.q !== null ? `, q ${fmtQ(g.q)}` : ""}`, place: { genes: [g.gene], window: [...full] } }));
      } },
    { id: "bookmarks", label: "The bookmarks", empty: "No bookmarks yet: B keeps the view on show.",
      load: async () => {
        const b = await api.get("/api/bookmarks", { dataset: d.id });
        return b.bookmarks.map((x) => ({ label: x.name, sub: x.text, place: x.place }));
      } },
  ];
  // genes ranked by spatial pattern: asked for once per map and kept (the server keeps it too)
  let patternsRes = null;
  async function patterns(again = false) {
    if (patternsRes && !again) return patternsRes;
    const r0 = await api.post(`/api/datasets/${d.id}/map/patterns`, { top: 50, again });
    if (r0.result) patternsRes = r0.result;
    else patternsRes = (await waitJob(r0.job, (j) => { if (patternsHost.isConnected && j.message) mount(patternsHost, progress(j.progress), h("p.small.muted", j.message)); })).result;
    return patternsRes;
  }
  const fmtQ = (q) => (q < 0.001 ? q.toExponential(0) : q.toFixed(3));
  function padded(b, pad = 0.25) {
    const w = b[1] - b[0], hh = b[3] - b[2];
    return [b[0] - w * pad, b[1] + w * pad, b[2] - hh * pad, b[3] + hh * pad];
  }
  function goStop(stp, i) {
    tripAt = i;
    if (stp.record) { selectRecord(stp.record); }
    goPlaceHere(stp.place || {});
  }
  // a place on this map: its window, its held level, its genes
  function goPlaceHere(p) {
    if (Number.isFinite(p.rung) && rungs.includes(p.rung) && p.rung !== heldRung) heldRung = p.rung;
    if (p.genes && p.genes.join(",") !== genes.join(",")) setGenes(p.genes);
    if (p.window && p.window.length >= 4) jumpTo(p.window, 0.02);
    else { jumping = true; changed(); }
    drawLadder();
  }

  // ---- the same place elsewhere --------------------------------------------------------
  async function alignOthers(mode = "frac") {
    let dlg = null;
    try {
      const res = await api.post("/api/workspace/align", { from: d.id, window: visibleWindow(), mode });
      const all = openDatasets.get() || [];
      const rows = res.targets.map((t) => {
        const td = all.find((x) => x.id === t.id);
        if (t.window && td) remember(td, t.family, { tab: t.tab, window: t.window });
        return h("li", h("div.row.spread",
          h("span", h("b", t.name), h("span.small.muted", ` ${t.family}`)),
          t.window ? h("a.btn.small", { href: placeHref(t.id, t.family, { tab: t.tab, window: t.window }) }, "Go there")
            : h("span.small.muted", t.skipped)),
          t.window && t.price ? h("p.small.muted", `${t.price.fits ? "fits its slice" : "would not fit its slice"}: ${bytes(t.price.peak_bytes)} at ${levelName(t.rung)}`) : null);
      });
      dlg = dialog({ title: mode === "frac" ? "The same relative place in the others" : "The same coordinates in the others", body: h("div.stack",
        h("p.small", mode === "frac"
          ? "Each open dataset is placed at the same fraction of its own extent as this view is of this chip — for sections that share structure, not coordinates. They open there next time you go to them."
          : "Each open dataset is placed at these coordinates, cut to its extent — for data that share a frame, such as a chip and an image registered to it."),
        rows.length ? h("ul.align-list", rows) : h("p.muted", "No other dataset is open."),
        h("div.row", h("button.btn.small", { onclick: () => { if (dlg) dlg.close(); alignOthers(mode === "frac" ? "absolute" : "frac"); } },
          mode === "frac" ? "Use the same coordinates instead" : "Use the same relative place instead"),
          rows.length ? h("a.btn.small", { href: `#/compare?a=${d.id}` }, icon("compare", 14), "Compare side by side") : null)),
        actions: [{ label: "Close" }] });
    } catch (e) { showError(e); }
  }

  const loadSeen = debounce(async () => {
    if (!seen.on || destroyed) return;
    const s0 = ++seen.seq;
    const rung = heldRung !== null ? heldRung : meta ? meta.rung : null;
    try {
      const f = await api.frame(`/api/datasets/${d.id}/coverage`, { shape: 128, finer_than: rung ?? undefined });
      if (s0 !== seen.seq || destroyed) return;
      const a = f.arrays.coverage.data;
      const [hh, w] = f.meta.shape;
      const im = new ImageData(w, hh);
      for (let i = 0; i < w * hh; i++) if (a[i] > 0) { im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = 255; im.data[i * 4 + 3] = 255; }
      seen.mask = await createImageBitmap(im);
      seen.meta = f.meta;
      mini.title = `Clear where you have looked at ${rung !== null ? levelName(rung) : "any level"} or finer (${pct(f.meta.seen_fraction)} of the extent); grey where you have not.`;
      drawMiniView();
    } catch { /* the overview stays as it is */ }
  }, 700);

  function toggleSeen() {
    seen.on = !seen.on;
    try { localStorage.setItem("geminga.map.seen", seen.on ? "1" : "0"); } catch { /* a convenience */ }
    if (seen.on) { loadSeen(); toast("The overview is grey wherever you have not looked yet at this level.", "info", 3500); }
    else { seen.mask = null; mini.title = "Overview; click to go there"; drawMiniView(); }
  }

  function moreMenu(anchor) {
    menu(anchor, [
      { label: "Show the same place in the other open datasets", icon: "target", run: () => alignOthers("frac") },
      { label: "Compare with another map or image", icon: "compare", run: () => go(`/compare?a=${d.id}`) },
      { label: "Somewhere not yet seen at this detail", icon: "eye", run: () => { if (trip) { trip.use("unseen").then(() => trip.next()); } } },
      { label: "Where the genes on show are densest", icon: "peak", run: () => { if (trip) { trip.use("hotspots").then(() => trip.next()); } } },
      { label: seen.on ? "Stop marking where you have looked" : "Mark where you have looked, on the overview", icon: "eye", run: toggleSeen },
      { label: "Copy a link to this view", icon: "link", run: async () => {
        try { await navigator.clipboard.writeText(location.origin + location.pathname + placeHref(d.id, "map", currentPlace())); toast("Link copied; it opens this view in a signed-in browser.", "good", 3000); }
        catch { toast("The browser would not copy.", "warn"); }
      } },
    ]);
  }

  // ---- the side panel -------------------------------------------------------------------
  const ladderHost = h("div"), onScreen = h("div"), colourHost = h("div"), genesHost = h("div"), morphHost = h("div"), regionsHost = h("div"), activeHost = h("div");
  const patternsHost = h("div.patterns");
  if (!compact) {
    trip = tour(tourSources, goStop, { title: "Step through", onLoad: (stops) => { tripStops = stops; tripAt = -1; requestDraw(); } });
    bookmarks = bookmarksPanel(d, { getPlace: () => currentPlace(), goTo: (p) => goPlaceHere(p) });
  }
  mount(side,
    h("section", h("h3", "Level of detail"), ladderHost),
    compact ? null : h("section", trip),
    compact ? null : h("section", bookmarks),
    h("section", h("h3", "On screen"), onScreen),
    h("section", h("h3", "Colour"), colourHost),
    h("section", h("h3", "Genes"), genesHost),
    morph.has ? h("section", h("h3", "Morphology"), morphHost) : null,
    h("section", h("div.row.spread", h("h3", "Regions"), h("a.btn.small.quiet", { href: `#/library?dataset=${info.dataset_key ? info.dataset_key.key : ""}` }, "Library")), activeHost, regionsHost));

  function drawLadder() {
    if (compact) return;
    const levels = info.levels || rungs.map((b) => ({ bin: b }));
    mount(ladderHost,
      h("ol.ladder.pick", levels.map((l) => {
        const b = l.bin;
        const cur = meta && meta.rung === b, next = nextRung === b && !cur, held = heldRung === b;
        return h(`li${cur ? ".cur" : ""}${next ? ".next" : ""}${held ? ".held" : ""}`,
          h("button", { type: "button", "aria-pressed": String(held), title: held ? "Let the explorer choose again (L)" : `Hold ${levelName(b)} while you move`,
            onclick: () => setHeld(held ? null : b) },
            h("span.b", levelName(b)),
            l.observations !== undefined ? h("span.n", formatCompact(l.observations)) : h("span"),
            held ? h("span.tag", "held") : cur ? h("span.tag", "on screen") : next ? h("span.tag", "next") : h("span.tag")));
      })),
      heldRung !== null
        ? h("div.row", h("p.small.grow", `Held at ${levelName(heldRung)}: every view is read at this level, priced first. `),
          h("button.btn.small", { onclick: () => setHeld(null) }, "Let the explorer choose"))
        : h("p.small.muted", `The explorer shows the finest level whose view, with a margin for panning, holds at most ${int(st.point_cap || 600000)} observations. Choose a level to hold it; [ and ] step finer and coarser.`));
  }

  function drawSide() {
    if (compact) return;
    drawLadder();
    const served = tele.requests ? 1 - tele.reloads / tele.requests : 0;
    mount(onScreen, meta ? kv([
      [meta.cells ? "Bins drawn" : "Points drawn", int(meta.points)],
      ["Observations read", int(meta.observations)],
      ["Held for the screen", bytes(meta.bytes)],
      ["Last read", secs(meta.seconds)],
      ["Over the wire", wire.packed ? `${bytes(wire.packed)}${wire.raw && wire.packed < wire.raw * 0.95 ? ` (bit-packed from ${bytes(wire.raw)})` : ""}` : "—"],
      ["Views served from memory", tele.requests ? `${pct(served)} of ${int(tele.requests)}` : "—"],
      ["Drawn with", `${r.api === "webgpu" ? "WebGPU" : "WebGL2"}, ${r.decode === "gpu" ? "unpacked on the GPU" : "unpacked on the CPU"}`],
    ], true) : h("p.muted.small", "Reading the first view…"));
    drawColour();
    drawGenes();
    if (morph.has) drawMorph();
    drawRegions();
  }

  function drawColour() {
    const lo = Math.expm1(vrange[0]), hi = Math.expm1(vrange[1]);
    const sel = h("select.select", { "aria-label": "Colour scale" }, CMAPS.map((n) => h("option", { value: n, selected: n === cmap }, n === "ink" ? "ink (blue)" : n)));
    sel.addEventListener("change", () => { cmap = sel.value; r.setLUT(lut(cmap, isDark())); loadMini(); drawColour(); requestDraw(); });
    const logBox = h("input", { type: "checkbox", checked: logScale });
    logBox.addEventListener("change", () => { logScale = logBox.checked; if (meta) vrange = logScale ? meta.vrange : [Math.expm1(meta.vrange[0]), Math.expm1(meta.vrange[1])]; drawColour(); requestDraw(); });
    const hold = h("input", { type: "checkbox", checked: holdScale });
    hold.addEventListener("change", () => { holdScale = hold.checked; });
    mount(colourHost,
      h("div.ramp", { style: { background: cssGradient(cmap, isDark()) } }),
      h("div.ramp-labels", h("span", logScale ? num(lo) : num(vrange[0])), h("span", `${valueName()} per ${unitName()}${logScale ? ", log" : ""}`), h("span", logScale ? num(hi) : num(vrange[1]))),
      h("div.row", { style: { marginTop: "8px" } }, h("div.grow", sel)),
      h("div.row", { style: { marginTop: "6px" } }, h("label.check", logBox, "Log scale"), h("label.check", hold, "Hold the scale")));
  }

  let geneSuggest = null;
  function drawGenes() {
    const input = h("input.input.mono", { placeholder: gefLike || spots ? "Find a gene" : "no gene list in a GEM", disabled: !gefLike && !spots, "aria-label": "Find a gene" });
    const chips = h("div.row.tight", genes.map((g) => h("span.chip.removable.on", h("span.mono", g), h("button", { "aria-label": `Remove ${g}`, onclick: () => setGenes(genes.filter((x) => x !== g)) }, "×"))));
    const top = h("div");
    const topBtn = h("button.btn.small", { onclick: () => topGenes(topBtn, top) }, "Top genes in view");
    const patBtn = h("button.btn.small", { title: "Rank the most widespread genes by how much their share of the reads clusters in space", onclick: () => showPatterns(patBtn) }, "Genes with a pattern");
    input.addEventListener("input", debounce(async () => {
      const q = input.value.trim();
      if (geneSuggest) { geneSuggest.close(); geneSuggest = null; }
      if (!q) return;
      try {
        const res = await api.get(`/api/datasets/${d.id}/map/genes`, { q, limit: 12 });
        if (!res.genes.length) return;
        geneSuggest = popover(input, h("ul.menu", res.genes.map((g) => h("li", h("button", { onclick: () => { geneSuggest.close(); geneSuggest = null; input.value = ""; setGenes([...new Set([...genes, g.gene])]); } },
          h("span.mono", g.gene), h("span.sub", g.unit === "spots" ? `seen in ${int(g.bins)} spots` : `${int(g.bins)} bins at bin${g.bin}`))))));
      } catch { /* none */ }
    }, 160));
    input.addEventListener("keydown", (e) => { if (e.key === "Enter" && input.value.trim()) { setGenes([...new Set([...genes, input.value.trim()])]); input.value = ""; } });
    mount(genesHost, input, genes.length ? h("div", { style: { marginTop: "8px" } }, chips, h("button.btn.small.quiet", { onclick: () => setGenes([]) }, "Show all genes")) : h("p.small.muted", { style: { marginTop: "6px" } }, "Showing the total of every gene."),
      h("div.row", { style: { marginTop: "8px" } }, topBtn, gefLike || spots ? patBtn : null), top, patternsHost);
    if (patternsRes) drawPatterns();
  }

  async function showPatterns(btn) {
    btn.disabled = true;
    mount(patternsHost, h("p.small.muted", "Ranking the 50 most widespread genes by Moran's I…"), progress(null));
    try { await patterns(); drawPatterns(); }
    catch (e) { mount(patternsHost, errorNote(e)); }
    finally { btn.disabled = false; }
  }
  function drawPatterns() {
    const res = patternsRes;
    const sig = res.genes.filter((g) => g.q !== null && g.q < 0.05).length;
    mount(patternsHost,
      h("p.small.muted", `Moran's I of each gene's share of the reads on a ${res.shape[0]} × ${res.shape[1]} raster of the tissue (${int(res.tissue_pixels)} pixels, 8 neighbours). ${sig} of ${res.tested} have q under 0.05. Choose one to map it; N steps through them.`),
      hbars(res.genes.slice(0, 20).map((g) => ({ label: g.gene, value: Math.max(g.I || 0, 0), q: g.q })),
        { fmt: (v) => v.toFixed(2), max: Math.max(0.05, ...res.genes.map((g) => g.I || 0)), onPick: (row) => { setGenes([row.label]); if (trip && trip.current() !== "patterns") trip.use("patterns"); } }),
      h("div.row", h("button.btn.small.quiet", { onclick: () => { if (trip) trip.use("patterns").then(() => trip.next()); } }, icon("next", 14), "Step through them"),
        h("button.btn.small.quiet", { onclick: async () => { mount(patternsHost, progress(null)); try { await patterns(true); drawPatterns(); } catch (e) { mount(patternsHost, errorNote(e)); } } }, icon("refresh", 14), "Again")));
  }

  // quiet: the address already says so (a link, Back): no new history entry
  async function setGenes(list, quiet = false) {
    try {
      const res = await api.put(`/api/datasets/${d.id}/map/genes`, { genes: list });
      genes = res.genes || [];
      meta = null;
      drawSide();
      fetchFrame(true);
      if (!quiet) jumping = true;      // a gene filter is a step Back can undo
      placeSoon();
    } catch (e) { showError(e); }
  }

  async function topGenes(btn, host) {
    btn.disabled = true;
    mount(host, h("p.small.muted", "Reading the view once to rank its genes…"));
    try {
      const v = cam.visible;
      const res = await api.get(`/api/datasets/${d.id}/map/profile`, { window: v.map((x) => x.toFixed(1)).join(","), k: 12 });
      lastTop = res.genes.map((g) => g.gene);
      topAt = -1;
      mount(host, h("p.small.muted", `${levelName(res.rung)}, ${secs(res.seconds)}. Choose one to map it.`),
        hbars(res.genes.map((g) => ({ label: g.gene, value: g.mid })), { fmt: int, onPick: (row) => setGenes([row.label]) }));
    } catch (e) { mount(host, errorNote(e)); }
    finally { btn.disabled = false; }
  }

  function drawMorph() {
    const on = h("input", { type: "checkbox", checked: morph.on });
    on.addEventListener("change", () => { morph.on = on.checked; if (morph.on) morphSoon.flush(); else { r.setImage(null); requestDraw(); } drawMorph(); });
    const op = h("input", { type: "range", min: 0.1, max: 1, step: 0.05, value: morph.opacity, "aria-label": "Opacity" });
    op.addEventListener("input", () => { morph.opacity = Number(op.value); requestDraw(); });
    mount(morphHost,
      h("label.check", on, "Show the registered image"),
      morph.on ? h("div.stack", { style: { marginTop: "8px" } },
        seg([{ id: "under", label: "Under the bins" }, { id: "over", label: "Over the bins" }], morph.mode, (m) => { morph.mode = m; requestDraw(); }, "Image placement"),
        h("label.field", h("span", "Opacity"), op)) : null);
  }

  function drawRegions() {
    if (activeSel) {
      const a = activeSel;
      const enriched = (a.summary && a.summary.enriched) || [];
      const descBtn = h("button.btn.small", "Describe");
      const simBtn = h("button.btn.small", "More like this");
      const geneBtn = h("button.btn.small", "Top genes");
      descBtn.addEventListener("click", async () => { try { await runJob(descBtn, () => api.post(`/api/library/${a.id}/describe`)); await loadRecords(); } catch { /* shown */ } });
      simBtn.addEventListener("click", async () => { try { const res = await runJob(simBtn, () => api.post(`/api/library/${a.id}/similar`, { k: 6 })); toast(`${res.candidates.length} candidate${res.candidates.length === 1 ? "" : "s"} found`, "good"); await loadRecords(); } catch { /* shown */ } });
      geneBtn.addEventListener("click", () => { goToRecord(a, 0.05); const host = activeHost.querySelector(".active-genes"); if (host) topGenesFor(a, host); });
      mount(activeHost, h("div.active-sel",
        h("div.row.spread", h("b", a.name), h("button.btn.small.quiet.icon", { "aria-label": "Close", onclick: () => { activeSel = null; drawSide(); requestDraw(); } }, icon("close", 14))),
        h("div.row.tight", intentTag(a.intent), statusMark(a.status)),
        kv([["Where", h("span.mono.small", win(a.bounds))], ["Level", a.level && a.level.bin ? `bin${a.level.bin}` : "—"], a.note ? ["Note", a.note] : null], true),
        enriched.length ? h("div", h("p.small.ink2", "Enriched here (fold over the section):"), hbars(enriched.slice(0, 8).map((g) => ({ label: g.gene, value: g.fold || g.log2fc || g.score || 0 })), { fmt: num })) : null,
        h("div.row.tight", h("button.btn.small", { onclick: () => goToRecord(a) }, "Go to"), geneBtn, descBtn, simBtn,
          h("a.btn.small.quiet", { href: `#/library/${a.id}` }, "In the library")),
        h("div.active-genes")));
    } else clear(activeHost);
    if (!records.length) {
      mount(regionsHost, h("p.small.muted", "Pin a region with the rectangle or freehand tool (R, F) or “Pin view”. Pinned regions are kept in your library and their reads in the journal."));
      return;
    }
    mount(regionsHost, h("ul.reglist", records.slice(0, 60).map((rec) => h(`li${activeSel && activeSel.id === rec.id ? ".on" : ""}`,
      h("button", { onclick: () => { selectRecord(rec); goToRecord(rec); } }, h("span.ellipsis", rec.name), h("span.muted.small", rec.intent === "candidate" ? `candidate${rec.score ? " " + num(rec.score) : ""}` : rec.status))))));
  }

  async function topGenesFor(rec, host) {
    mount(host, h("p.small.muted", "Ranking the genes inside it…"));
    try {
      const res = await api.get(`/api/datasets/${d.id}/map/profile`, { window: rec.bounds.join(","), k: 10 });
      mount(host, hbars(res.genes.map((g) => ({ label: g.gene, value: g.mid })), { fmt: int, onPick: (row) => setGenes([row.label]) }));
    } catch (e) { mount(host, errorNote(e)); }
  }

  // ---- start ----------------------------------------------------------------------------
  const ro = new ResizeObserver(() => { resize(); });
  ro.observe(stage);
  resize();
  cam = Camera.fit(full, cam.w, cam.h);
  const w0 = start.window;
  if (w0 && w0.length === 4 && w0[1] > w0[0] && w0[3] > w0[2]) cam = Camera.fit(w0, cam.w, cam.h, 1.02);
  intended = w0 && w0.length === 4 && w0[1] > w0[0] && w0[3] > w0[2] ? w0 : full;
  if (fromLink && start.genes && start.genes.join(",") !== genes.join(",") && info.pyramid === "gef") {
    setGenes(start.genes, true);                 // a link that names genes shows them
  } else {
    fetchFrame(false);
  }
  drawSide();
  loadMini();
  loadRecords();
  if (!compact) { placeSoon(); stage.focus({ preventScroll: true }); }

  const clearCommands = compact ? () => {} : setScreenCommands(`Map of ${d.name}`, [
    { id: "map-fit", title: "Fit the whole dataset", keys: "0", icon: "fit", run: () => fit() },
    { id: "map-bookmark", title: "Bookmark this view", keys: "B", icon: "bookmark", run: () => bookmarks.add() },
    { id: "map-bm-go", title: "Go to bookmark 1 to 9", keys: "1 … 9", icon: "bookmark", run: () => bookmarks.goIndex(0) },
    { id: "map-next", title: "Next stop of the tour", keys: "N", icon: "next", run: () => trip.next() },
    { id: "map-prev", title: "Previous stop of the tour", keys: "Shift N", icon: "prev", run: () => trip.prev() },
    { id: "map-tour-regions", title: "Step through the regions pinned here", icon: "route", run: () => trip.use("regions").then(() => trip.next()) },
    { id: "map-tour-hot", title: genes.length ? "Step through where these genes are densest" : "Step through where the reads are densest", icon: "peak", run: () => trip.use("hotspots").then(() => trip.next()) },
    { id: "map-tour-tiles", title: "Step through every tile of the tissue at this zoom", icon: "grid", run: () => trip.use("tiles").then(() => trip.next()) },
    { id: "map-tour-unseen", title: "Somewhere not yet seen at this detail", icon: "eye", run: () => trip.use("unseen").then(() => trip.next()) },
    { id: "map-gene", title: "Next of the top genes in view", keys: "G", icon: "gene", run: () => cycleGene(1) },
    { id: "map-hold", title: "Hold the level on show, or let the explorer choose", keys: "L", icon: "layers", run: () => setHeld(heldRung === null ? (meta ? meta.rung : rungs[0]) : null) },
    { id: "map-seen", title: "Mark where you have looked, on the overview", sub: "the rest of the overview greys out", icon: "eye", run: () => toggleSeen() },
    { id: "map-finer", title: "Hold a finer level", keys: "[", icon: "layers", run: () => stepLevel(-1) },
    { id: "map-coarser", title: "Hold a coarser level", keys: "]", icon: "layers", run: () => stepLevel(1) },
    { id: "map-rect", title: "Pin a rectangle", keys: "R", icon: "rect", run: () => pressTool("rect") },
    { id: "map-lasso", title: "Pin a freehand region", keys: "F", icon: "lasso", run: () => pressTool("lasso") },
    { id: "map-pan", title: "Pan", keys: "P or Esc", icon: "pan", run: () => pressTool("pan") },
    { id: "map-pin-view", title: "Pin the view as a region", icon: "pin", run: () => pinView() },
    { id: "map-align", title: "Show the same place in the other open datasets", icon: "target", run: () => alignOthers("frac") },
    { id: "map-compare", title: "Compare with another map or image", icon: "compare", run: () => go(`/compare?a=${d.id}`) },
    { id: "map-zoom", title: "Zoom in or out", keys: "+ −", icon: "search", run: () => { cam.zoomAbout(1.25, cam.w / 2, cam.h / 2); changed(); } },
    { id: "map-pan-keys", title: "Pan the map", keys: "← ↑ → ↓", icon: "pan", run: () => stage.focus() },
    { id: "map-goto", title: "Go to chip coordinates", sub: "type x, y or x0, x1, y0, y1", icon: "target", run: () => gotoBox.focus() },
  ], (q) => {
    const out = [];
    const n = q.split(/[\s,;]+/).filter(Boolean).map(Number);
    if ((n.length === 2 || n.length === 4) && n.every(Number.isFinite)) {
      out.push({ title: n.length === 2 ? `Go to x ${int(n[0])}, y ${int(n[1])}` : `Show x ${int(n[0])}–${int(n[1])}, y ${int(n[2])}–${int(n[3])}`, sub: `on ${d.name}`, icon: "target", run: () => gotoText(q) });
    }
    const m = /^(?:bin\s*|zoom\s*)(\d+)$/i.exec(q.trim());
    if (m && rungs.includes(Number(m[1]))) out.push({ title: `Hold ${info.pyramid === "gef" ? "bin" : "zoom "}${m[1]}`, sub: "every view is read at this level", icon: "layers", run: () => setHeld(Number(m[1])) });
    const g = /^gene\s+(\S+)$/i.exec(q.trim());
    if (g && info.pyramid === "gef") out.push({ title: `Show ${g[1]}`, sub: `filter ${d.name} to this gene`, icon: "gene", run: () => setGenes([g[1]]) });
    return out;
  });
  const mq = matchMedia("(prefers-color-scheme: dark)");
  const onScheme = () => { r.setLUT(lut(cmap, isDark())); loadMini(); drawColour(); requestDraw(); };
  mq.addEventListener("change", onScheme);

  return {
    // Back, Forward, or a link to this same map: go to the place it names
    update(nr) {
      const p = parsePlace(nr.query || {});
      if (isEmpty(p)) return;
      const rungChanged = (Number.isFinite(p.rung) ? p.rung : null) !== heldRung;
      heldRung = Number.isFinite(p.rung) && rungs.includes(p.rung) ? p.rung : null;
      if ((p.genes || []).join(",") !== genes.join(",")) setGenes(p.genes || [], true);
      if (p.window && p.window.length === 4) {
        const v = cam.visible, near = (a, b) => Math.abs(a - b) <= 0.02 * Math.max(v[1] - v[0], v[3] - v[2]);
        const want = Camera.fit(p.window, cam.w, cam.h, 1.02).visible;
        if (!want.every((x, i) => near(x, v[i]))) { cam = Camera.fit(p.window, cam.w, cam.h, 1.02); changed(); }
        else if (rungChanged) changed();
      } else if (rungChanged) changed();
      drawLadder();
    },
    // for Compare: where it is, and being moved by the other view
    getView: () => cam.visible,
    setView(w) {
      if (!w || w.length < 4) return;
      intended = [...w];                     // what to show once there is a size, if not yet
      cam = Camera.fit(w, cam.w, cam.h, 1);
      cam.clamp(full);
      requestDraw(); estimate(); frameSoon(); morphSoon();
    },
    extent: full,
    family: "map",
    cleanup() {
      destroyed = true;
      ro.disconnect();
      mq.removeEventListener("change", onScheme);
      ghost.set(null);
      hideTip();
      if (geneSuggest) geneSuggest.close();
      clearCommands();
      placeSoon.cancel(); frameSoon.cancel(); morphSoon.cancel(); loadSeen.cancel();
      r.destroy();
    },
    // for the page's own tests: what the GPU unpacked, next to what the CPU unpacks
    selfCheck: async () => ({ api: r.api, decode: r.decode }),
  };
}

function inPoly(x, y, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function area(rec) {
  const b = rec.bounds || [0, 0, 0, 0];
  return (b[1] - b[0]) * (b[3] - b[2]);
}

export { go, refreshDatasets, waitJob };
