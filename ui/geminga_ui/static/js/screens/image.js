// An image (TIFF, OME-TIFF, Zarr): pan and zoom; each resting view is read at the zoom that
// fits the screen, priced first. A thumbnail of the whole image sits in the corner as a map of
// where to go; bookmarks, a tour of every tile and of the parts not yet seen at this detail,
// and a go-to box move through it. The address bar keeps the window on show.
//
// opts.compact: no side panel and no address bar (Compare); opts.onView(window) reports the
// view as it rests, as (x0, x1, y0, y1) — the order Compare and the map share.

import { h, icon, mount, debounce, throttle } from "../dom.js";
import { api } from "../api.js";
import { ghost } from "../state.js";
import { bytes, int, num, secs, pct } from "../format.js";
import { kv, errorNote, showError, seg, toast } from "../components/ui.js";
import { decodeAll } from "../frame.js";
import { setPlace, parsePlace, recall, isEmpty, round } from "../nav.js";
import { setScreenCommands } from "../actions.js";
import { bookmarksPanel, tour } from "../components/places.js";

export async function render(root, d, query = {}, opts = {}) {
  const info = await api.get(`/api/datasets/${d.id}`);
  const full = info.full_window;                 // (y0, y1, x0, x1, ...)
  const H = full[1] - full[0], W = full[3] - full[2];
  const compact = !!opts.compact;
  let start = parsePlace(query);
  const fromLink = !isEmpty(start);
  if (!fromLink && !compact) start = recall(d) || {};

  const c = h("canvas");
  const infoLine = h("div.viewer-info");
  const mini = h("canvas.minimap.img-mini", { width: 160, height: 160, "aria-label": "The whole image; click to go there" });
  const gotoBox = h("input.input.mono.goto", { placeholder: "go to x, y", "aria-label": "Go to pixel x, y, or a window x0, x1, y0, y1", title: "x, y in pixels (column, row) centres the view there; x0, x1, y0, y1 shows that window" });
  const tools = compact ? null : h("div.viewer-tools",
    h("button.btn.small.icon", { title: "Fit the whole image (0)", "aria-label": "Fit", onclick: () => { fit(); jump(); } }, icon("fit", 14)),
    h("button.btn.small", { title: "One image pixel per screen pixel (A)", onclick: () => actual() }, "1:1"),
    h("button.btn.small.icon", { title: "Bookmark this view (B)", "aria-label": "Bookmark this view", onclick: () => bookmarks.add() }, icon("bookmark", 14)),
    gotoBox);
  const viewer = h("div.viewer", { style: { height: compact ? "100%" : "min(72vh, 820px)" }, tabIndex: 0, "aria-label": `Image ${d.name}. Arrow keys pan, plus and minus zoom.` }, c, infoLine, tools, mini);
  const side = h("aside.panel.pad.stack");
  const sideInfo = h("div"), tripHost = h("div"), bmHost = h("div");
  mount(side, sideInfo, tripHost, bmHost);
  if (compact) mount(root, h("div.viewer-compact", viewer));
  else mount(root, h("div.screen.wide", h("div.viewer-wrap", viewer, side)));

  // camera over pixels: center (x, y) and pixels-per-screen-pixel
  let cx = W / 2, cy = H / 2, k = 1;
  let tile = null;                 // { bmp, win:[y0,y1,x0,x1], meta }
  let channel = Number.isFinite(start.channel) ? start.channel : null;
  let thumb = null;                // { bmp, w, h }
  let jumping = false, destroyed = false;
  let tripStops = [], tripAt = -1;
  const shape = info.shape || [];
  const nch = shape.length >= 3 ? Math.min(...shape.slice(-1), 64) : 1;

  function size() { return [viewer.clientWidth || 1, viewer.clientHeight || 1]; }
  function fit() { const [w, hh] = size(); k = Math.max(W / w, H / hh) * 1.02; cx = W / 2; cy = H / 2; }
  function visible() {
    const [w, hh] = size();
    return [Math.max(0, cy - (hh / 2) * k), Math.min(H, cy + (hh / 2) * k), Math.max(0, cx - (w / 2) * k), Math.min(W, cx + (w / 2) * k)];
  }
  function showWindow(w) {          // (y0, y1, x0, x1)
    const [vw, vh] = size();
    cy = (w[0] + w[1]) / 2; cx = (w[2] + w[3]) / 2;
    k = Math.max((w[3] - w[2]) / vw, (w[1] - w[0]) / vh, 0.05) * 1.02;
  }
  function clampCam() {
    k = Math.min(Math.max(k, 0.05), Math.max(W, H));
    cx = Math.min(Math.max(cx, 0), W); cy = Math.min(Math.max(cy, 0), H);
  }

  function draw() {
    const [w, hh] = size();
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(w * dpr); c.height = Math.round(hh * dpr);
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--desk");
    ctx.fillRect(0, 0, w, hh);
    const toPx = (x, y) => [w / 2 + (x - cx) / k, hh / 2 + (y - cy) / k];
    const [ax, ay] = toPx(0, 0), [bx, by] = toPx(W, H);
    ctx.fillStyle = "#000";
    ctx.fillRect(ax, ay, bx - ax, by - ay);
    if (thumb) {                   // the thumbnail under the tile, so a pan never shows black
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(thumb.bmp, ax, ay, bx - ax, by - ay);
    }
    if (tile) {
      const [y0, y1, x0, x1] = tile.win;
      const [px0, py0] = toPx(x0, y0), [px1, py1] = toPx(x1, y1);
      ctx.imageSmoothingEnabled = (px1 - px0) / tile.bmp.width < 2;
      ctx.drawImage(tile.bmp, px0, py0, px1 - px0, py1 - py0);
    }
    const v = visible();
    infoLine.textContent = `x ${int(v[2])}–${int(v[3])}  y ${int(v[0])}–${int(v[1])}${tile ? `  every ${tile.meta.stride}${tile.meta.stride === 1 ? "st" : "th"} pixel` : ""}`;
    drawMini();
  }

  // the corner map: the whole image, the view, the tour's stops
  function drawMini() {
    const dpr = window.devicePixelRatio || 1;
    const mw = mini.clientWidth || 160, mh = mini.clientHeight || 160;
    if (mini.width !== Math.round(mw * dpr)) { mini.width = Math.round(mw * dpr); mini.height = Math.round(mh * dpr); }
    const ctx = mini.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const css = getComputedStyle(document.documentElement);
    ctx.fillStyle = css.getPropertyValue("--paper").trim();
    ctx.fillRect(0, 0, mw, mh);
    const sc = Math.min(mw / W, mh / H), ox = (mw - W * sc) / 2, oy = (mh - H * sc) / 2;
    mini._geo = { sc, ox, oy };
    if (thumb) { ctx.imageSmoothingEnabled = true; ctx.drawImage(thumb.bmp, ox, oy, W * sc, H * sc); }
    else { ctx.fillStyle = "#000"; ctx.fillRect(ox, oy, W * sc, H * sc); }
    tripStops.forEach((s, i) => {
      const w = s.place && s.place.window;
      if (!w) return;
      ctx.beginPath();
      ctx.arc(ox + ((w[2] + w[3]) / 2) * sc, oy + ((w[0] + w[1]) / 2) * sc, i === tripAt ? 4 : 2.5, 0, Math.PI * 2);
      ctx.fillStyle = i === tripAt ? css.getPropertyValue("--yellow").trim() : css.getPropertyValue("--ink").trim();
      ctx.strokeStyle = css.getPropertyValue("--paper").trim(); ctx.lineWidth = 1.5;
      ctx.fill(); ctx.stroke();
    });
    const v = visible();
    ctx.strokeStyle = css.getPropertyValue("--red").trim();
    ctx.lineWidth = 1.5;
    ctx.strokeRect(ox + v[2] * sc, oy + v[0] * sc, Math.max(2, (v[3] - v[2]) * sc), Math.max(2, (v[1] - v[0]) * sc));
  }
  function miniTo(e) {
    const g = mini._geo;
    if (!g) return;
    const r = mini.getBoundingClientRect();
    cx = (e.clientX - r.left - g.ox) / g.sc; cy = (e.clientY - r.top - g.oy) / g.sc;
    clampCam();
    jumping = true;
    changed();
  }
  mini.addEventListener("pointerdown", (e) => { e.stopPropagation(); mini.setPointerCapture(e.pointerId); miniTo(e); });
  mini.addEventListener("pointermove", (e) => { if (e.buttons) { e.stopPropagation(); miniTo(e); } });

  async function loadThumb() {
    try {
      const f = await api.frame(`/api/datasets/${d.id}/overview`, { n: 256, full: 1 });
      const a = decodeAll(f)["series.thumbnail"];
      const e = f.arrays["series.thumbnail"];
      if (!a || !e) return;
      const [th, tw, ch = 1] = e.shape;
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < a.length; i += Math.max(1, Math.floor(a.length / 20000))) { const v = a[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
      if (!(hi > lo)) hi = lo + 1;
      const im = new ImageData(tw, th);
      for (let i = 0; i < tw * th; i++) {
        if (ch >= 3) for (let q = 0; q < 3; q++) im.data[i * 4 + q] = ((a[i * ch + q] - lo) / (hi - lo)) * 255;
        else im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = ((a[i] - lo) / (hi - lo)) * 255;
        im.data[i * 4 + 3] = 255;
      }
      thumb = { bmp: await createImageBitmap(im), w: tw, h: th };
      draw();
    } catch { mini.hidden = true; }
  }

  async function loadTile() {
    const v = visible().map(Math.round);
    if (v[1] <= v[0] || v[3] <= v[2]) return;
    const [w, hh] = size();
    const max = Math.round(Math.max(w, hh) * Math.min(window.devicePixelRatio || 1, 2));
    try {
      const f = await api.frame(`/api/datasets/${d.id}/image`, { window: v.join(","), max, channel });
      const m = f.meta;
      const [th, tw] = m.shape;
      const u8 = f.arrays.image.data;
      const im = new ImageData(tw, th);
      for (let i = 0; i < tw * th; i++) {
        if (m.channels >= 3) { im.data[i * 4] = u8[i * m.channels]; im.data[i * 4 + 1] = u8[i * m.channels + 1]; im.data[i * 4 + 2] = u8[i * m.channels + 2]; }
        else { im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = u8[i]; }
        im.data[i * 4 + 3] = 255;
      }
      tile = { bmp: await createImageBitmap(im), win: m.window, meta: m };
      ghost.set(null);
      drawSide(m);
      draw();
    } catch (e) { if (e.status === 409) showError(e); else showError(e, "Image"); }
  }
  const loadSoon = debounce(loadTile, 220);

  const price = throttle(async () => {
    const v = visible().map(Math.round);
    try {
      const cst = await api.get(`/api/datasets/${d.id}/cost`, { window: [...v, ...full.slice(4)].join(",") });
      ghost.set({ dataset: d.id, bytes: cst.peak_bytes, fits: cst.fits_whole !== false, free: cst.budget_available, label: "This view at full detail" });
    } catch { /* courtesy */ }
  }, 200);

  // ---- the place ----------------------------------------------------------------------
  function currentPlace() {
    const v = visible();
    const p = { tab: "image", window: round(v, Math.max(v[1] - v[0], v[3] - v[2])) };
    if (channel !== null) p.channel = channel;
    return p;
  }
  const placeSoon = debounce(() => {
    if (destroyed) return;
    const j = jumping;
    jumping = false;
    if (compact) { if (opts.onView) { const v = visible(); opts.onView([v[2], v[3], v[0], v[1]]); } return; }
    setPlace(d, "image", currentPlace(), { jump: j });
  }, 350);
  function changed() { clampCam(); draw(); loadSoon(); price(); placeSoon(); }
  function jump() { jumping = true; changed(); }
  function goPlaceHere(p) {
    if (Number.isFinite(p.channel) && p.channel !== channel) { channel = p.channel; tile = null; }
    if (p.window && p.window.length >= 4) showWindow(p.window);
    jump();
  }
  function actual() {
    k = 1 / Math.min(window.devicePixelRatio || 1, 2);
    jump();
  }
  function gotoText(text) {
    const n = String(text).split(/[\s,;]+/).filter(Boolean).map(Number);
    if (!n.length || !n.every(Number.isFinite)) return false;
    if (n.length === 2) { cx = n[0]; cy = n[1]; jump(); return true; }
    if (n.length === 4 && n[1] > n[0] && n[3] > n[2]) { showWindow([n[2], n[3], n[0], n[1]]); jump(); return true; }
    return false;
  }
  gotoBox.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); if (gotoText(gotoBox.value)) { gotoBox.value = ""; viewer.focus({ preventScroll: true }); } else toast("Give x, y or x0, x1, y0, y1 in pixels.", "warn", 3000); }
    if (e.key === "Escape") { gotoBox.value = ""; viewer.focus({ preventScroll: true }); }
  });

  // ---- tours and bookmarks ------------------------------------------------------------
  function tiles(keep) {
    const v = visible();
    const tw = Math.max(v[3] - v[2], 1), th = Math.max(v[1] - v[0], 1);
    const nx = Math.max(1, Math.ceil(W / tw)), ny = Math.max(1, Math.ceil(H / th));
    if (nx * ny > 2500) throw new Error(`At this zoom the image is ${int(nx * ny)} tiles; zoom out a little for a tour of it.`);
    const out = [];
    for (let r = 0; r < ny; r++) for (let c0 = 0; c0 < nx; c0++) {
      const cc = r % 2 ? nx - 1 - c0 : c0;
      const w = [r * th, Math.min(H, (r + 1) * th), cc * tw, Math.min(W, (cc + 1) * tw)];
      const kk = keep(w);
      if (kk) out.push({ label: `Row ${r + 1}, tile ${cc + 1}`, sub: kk.sub, place: { window: w } });
    }
    return out;
  }
  const trip = compact ? null : tour([
    { id: "tiles", label: "Every tile at this zoom", hint: "The image cut into views the size of this one, back and forth row by row.", load: async () => tiles(() => ({})) },
    { id: "unseen", label: "Parts not yet seen at this detail", hint: "Tiles the size of this view that the journal has never read at this step or finer.", empty: "All of it has been looked at this closely.",
      load: async () => {
        const stride = tile ? tile.meta.stride : 1;
        const side2 = 128;
        const f = await api.frame(`/api/datasets/${d.id}/coverage`, { shape: side2, finer_than: stride });
        const cov = decodeAll(f).coverage;
        return tiles((w) => {
          const j0 = Math.floor(w[2] / W * side2), j1 = Math.ceil(w[3] / W * side2), i0 = Math.floor(w[0] / H * side2), i1 = Math.ceil(w[1] / H * side2);
          let n = 0, fresh = 0;
          for (let i = i0; i < i1; i++) for (let j = j0; j < j1; j++) { n++; if (!(cov[i * side2 + j] > 0)) fresh++; }
          return n && fresh / n > 0.6 ? { sub: `${pct(fresh / n)} not seen at every ${stride}${stride === 1 ? "st" : "th"} pixel or finer` } : null;
        });
      } },
    { id: "bookmarks", label: "The bookmarks", empty: "No bookmarks yet: B keeps the view on show.",
      load: async () => (await api.get("/api/bookmarks", { dataset: d.id })).bookmarks.map((x) => ({ label: x.name, sub: x.text, place: x.place })) },
  ], (s, i) => { tripAt = i; goPlaceHere(s.place || {}); }, { title: "Step through", onLoad: (st) => { tripStops = st; tripAt = -1; drawMini(); } });
  const bookmarks = compact ? null : bookmarksPanel(d, { getPlace: () => currentPlace(), goTo: (p) => goPlaceHere(p) });
  if (!compact) { mount(tripHost, trip); mount(bmHost, bookmarks); }

  function drawSide(m) {
    if (compact) return;
    mount(sideInfo,
      h("h2", "Image"),
      kv([["Shape", (info.shape || []).join(" × ")], ["Type", info.dtype], ["Tile", info.tile && info.tile[0] ? info.tile.join(" × ") : "—"],
        m ? ["This view", `every ${m.stride} px, ${m.shape.join(" × ")} drawn`] : null,
        m ? ["Display range", `${num(m.range[0])} to ${num(m.range[1])} (${m.dtype})`] : null,
        m ? ["Read", secs(m.seconds)] : null,
        m && m.cost ? ["At full detail", `${bytes(m.cost.peak_bytes)}${m.cost.decode_human ? `, decodes ${m.cost.decode_human}` : ""}`] : null], true),
      nch > 1 && nch <= 16 ? h("div", h("p.small.ink2", "Channel"), seg([...Array(nch).keys()].map((i) => ({ id: i, label: String(i) })), channel ?? 0, (i) => { channel = i; loadTile(); placeSoon(); }, "Channel")) : null,
      h("p.small.muted", "Wheel to zoom, drag to pan, click the corner map to jump. Each resting view is read once, at the coarsest step that still fills the screen."));
  }

  // ---- input --------------------------------------------------------------------------
  let drag = null;
  viewer.addEventListener("pointerdown", (e) => { if (e.target.closest(".viewer-tools, .minimap")) return; viewer.setPointerCapture(e.pointerId); drag = [e.clientX, e.clientY]; });
  viewer.addEventListener("pointermove", (e) => { if (!drag) return; cx -= (e.clientX - drag[0]) * k; cy -= (e.clientY - drag[1]) * k; drag = [e.clientX, e.clientY]; changed(); });
  viewer.addEventListener("pointerup", () => { drag = null; });
  viewer.addEventListener("wheel", (e) => {
    e.preventDefault();
    const r = viewer.getBoundingClientRect();
    const [w, hh] = size();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const wx = cx + (mx - w / 2) * k, wy = cy + (my - hh / 2) * k;
    const f = Math.pow(1.25, (e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY) / 100);
    k = Math.min(Math.max(k * f, 0.05), Math.max(W, H));
    cx = wx - (mx - w / 2) * k; cy = wy - (my - hh / 2) * k;
    changed();
  }, { passive: false });
  viewer.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.target !== viewer) return;
    const s = 60 * k;
    if (!compact) {
      if (e.key === "b" || e.key === "B") { e.preventDefault(); bookmarks.add(); return; }
      if (e.key === "n") { e.preventDefault(); trip.next(); return; }
      if (e.key === "N") { e.preventDefault(); trip.prev(); return; }
      if (e.key === "a" || e.key === "A") { e.preventDefault(); actual(); return; }
      if (/^[1-9]$/.test(e.key)) { if (bookmarks.goIndex(Number(e.key) - 1)) e.preventDefault(); return; }
    }
    if (e.key === "ArrowLeft") cx -= s; else if (e.key === "ArrowRight") cx += s; else if (e.key === "ArrowUp") cy -= s; else if (e.key === "ArrowDown") cy += s;
    else if (e.key === "+" || e.key === "=") k /= 1.25; else if (e.key === "-") k *= 1.25; else if (e.key === "0") { fit(); jumping = true; } else return;
    e.preventDefault(); changed();
  });

  const clearCommands = compact ? () => {} : setScreenCommands(`Image ${d.name}`, [
    { id: "img-fit", title: "Fit the whole image", keys: "0", icon: "fit", run: () => { fit(); jump(); } },
    { id: "img-actual", title: "One image pixel per screen pixel", keys: "A", icon: "search", run: () => actual() },
    { id: "img-bookmark", title: "Bookmark this view", keys: "B", icon: "bookmark", run: () => bookmarks.add() },
    { id: "img-bm-go", title: "Go to bookmark 1 to 9", keys: "1 … 9", icon: "bookmark", run: () => bookmarks.goIndex(0) },
    { id: "img-next", title: "Next stop of the tour", keys: "N", icon: "next", run: () => trip.next() },
    { id: "img-prev", title: "Previous stop of the tour", keys: "Shift N", icon: "prev", run: () => trip.prev() },
    { id: "img-tiles", title: "Step through every tile at this zoom", icon: "grid", run: () => trip.use("tiles").then(() => trip.next()) },
    { id: "img-unseen", title: "Somewhere not yet seen at this detail", icon: "eye", run: () => trip.use("unseen").then(() => trip.next()) },
    { id: "img-pan", title: "Pan the image", keys: "← ↑ → ↓", icon: "pan", run: () => viewer.focus() },
    { id: "img-zoom", title: "Zoom in or out", keys: "+ −", icon: "search", run: () => { k /= 1.25; changed(); } },
    { id: "img-goto", title: "Go to pixel coordinates", sub: "type x, y or x0, x1, y0, y1", icon: "target", run: () => gotoBox.focus() },
    { id: "img-compare", title: "Compare with another image or map", icon: "compare", run: () => { location.hash = `#/compare?a=${d.id}`; } },
  ], (q) => {
    const n = q.split(/[\s,;]+/).filter(Boolean).map(Number);
    if ((n.length === 2 || n.length === 4) && n.every(Number.isFinite)) {
      return [{ title: n.length === 2 ? `Go to pixel x ${int(n[0])}, y ${int(n[1])}` : `Show x ${int(n[0])}–${int(n[1])}, y ${int(n[2])}–${int(n[3])}`, sub: `on ${d.name}`, icon: "target", run: () => gotoText(q) }];
    }
    return [];
  });

  // fitted before the viewer had a size (hidden, or a pane of Compare not yet laid out): fit
  // again, to what it was meant to show, once it has one
  let unsized = viewer.clientWidth < 3 || viewer.clientHeight < 3;
  let pending = null;                    // a window asked for (Compare) before there was a size
  const ro = new ResizeObserver(() => {
    if (unsized && viewer.clientWidth >= 3 && viewer.clientHeight >= 3) {
      unsized = false;
      if (pending) showWindow(pending);
      else { fit(); if (start.window && start.window.length >= 4) showWindow(start.window); }
    }
    draw();
  });
  ro.observe(viewer);
  fit();
  if (start.window && start.window.length >= 4) showWindow(start.window);
  drawSide(null);
  draw();
  loadThumb();
  loadTile();
  if (!compact) placeSoon();
  return {
    update(nr) {
      const p = parsePlace(nr.query || {});
      if (isEmpty(p)) return;
      if (Number.isFinite(p.channel) && p.channel !== channel) { channel = p.channel; tile = null; }
      if (p.window && p.window.length >= 4) showWindow(p.window);
      changed();
    },
    getView: () => { const v = visible(); return [v[2], v[3], v[0], v[1]]; },
    setView(w) {                      // (x0, x1, y0, y1)
      if (!w || w.length < 4) return;
      if (unsized) pending = [w[2], w[3], w[0], w[1]];
      showWindow([w[2], w[3], w[0], w[1]]);
      clampCam(); draw(); loadSoon(); price();
    },
    extent: [0, W, 0, H],
    family: "image",
    cleanup: () => { destroyed = true; ro.disconnect(); ghost.set(null); clearCommands(); placeSoon.cancel(); },
  };
}
