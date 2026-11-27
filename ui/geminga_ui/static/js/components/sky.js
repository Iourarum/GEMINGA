// The sky: every dataset under your folders as a star, laid out as a star atlas lays out its
// constellations. One constellation per kind of data; inside it one cluster per folder, its stars
// joined by lines (dotted between a kind's folders). A star's size is the file's size on disk,
// its brightness how recently you looked at it — never looked at is a hollow ring — and a red
// ring marks what is open now. Positions come from the paths, so the sky is the same tomorrow.
//
// Pointing at a star names it; a click (or Enter) picks it and the card beside the sky shows its
// picture and what to do with it. Arrow keys move between stars, Escape lets go.

import { h, s, icon, mount, clear } from "../dom.js";
import { bytes, int, ago, basename } from "../format.js";
import { tip, hideTip, kindChip } from "./ui.js";
import { plate } from "./plate.js";
import { peekHref } from "./peekview.js";
import { GROUPS, groupOf } from "./groups.js";

export { GROUPS, groupOf };

const MAX_STARS = 600;
const GOLDEN = Math.PI * (3 - Math.sqrt(5));
let introPlayed = false;                       // the sky draws itself in once per page load

function hash(str) {                           // FNV-1a, as a number in [0, 1)
  let x = 2166136261;
  for (let i = 0; i < str.length; i++) { x ^= str.charCodeAt(i); x = Math.imul(x, 16777619); }
  return (x >>> 0) / 4294967296;
}

// how recently: 1 open or today, down to 0.6 looked at long ago; 0 never
function recency(e, now) {
  if (e.open_as) return 1;
  const last = e.trail && e.trail.last;
  if (!last) return 0;
  const days = (now - last) / 86400;
  return days < 1 ? 1 : days < 7 ? 0.88 : days < 30 ? 0.75 : 0.62;
}

// magnitude: a 1 KB file is a pinprick, a 10 GB one a bright disc
const radius = (e) => Math.max(2, Math.min(9, 2 + 1.35 * Math.log10(1 + (e.size || 0) / 65536)));

// the cheapest tree joining points: Prim's, fine for the few dozen stars of a folder
function tree(pts) {
  const n = pts.length, out = [];
  if (n < 2) return out;
  const inTree = new Array(n).fill(false), best = new Array(n).fill(Infinity), from = new Array(n).fill(-1);
  best[0] = 0;
  for (let k = 0; k < n; k++) {
    let u = -1;
    for (let i = 0; i < n; i++) if (!inTree[i] && (u < 0 || best[i] < best[u])) u = i;
    inTree[u] = true;
    if (from[u] >= 0) out.push([from[u], u]);
    for (let v = 0; v < n; v++) {
      if (inTree[v]) continue;
      const d = (pts[u].x - pts[v].x) ** 2 + (pts[u].y - pts[v].y) ** 2;
      if (d < best[v]) { best[v] = d; from[v] = u; }
    }
  }
  return out;
}

// Where everything goes, for a sky W × H pixels.
function layout(entries, W, H, narrow) {
  const now = Date.now() / 1000;
  const groups = [];
  for (const g of GROUPS) {
    const items = entries.filter((e) => groupOf(e) === g.id);
    if (items.length) groups.push({ ...g, items });
  }
  const total = entries.length;
  const share = narrow ? 0.55 : 0.5;           // how much of the sky the constellations cover
  for (const g of groups) g.R = Math.max(30, Math.sqrt((W * H * share * g.items.length / total) / Math.PI));
  if (!narrow) {
    // along the ecliptic: left to right, gently up and down
    const pad = 26;
    let need = groups.reduce((a, g) => a + 2 * g.R + pad, pad);
    const k = Math.min(1, (W - 40) / need, ...groups.map((g) => (H * 0.4) / g.R));
    groups.forEach((g) => { g.R *= k; });
    need = groups.reduce((a, g) => a + 2 * g.R + pad, 0) - pad;
    let x = (W - need) / 2;
    groups.forEach((g, i) => {
      g.cx = x + g.R;
      g.cy = H * 0.54 + Math.sin(i * 1.7 + 0.9) * Math.min(H * 0.14, H * 0.5 - g.R - 18);
      x += 2 * g.R + pad;
    });
  } else {
    // down the page, left and right in turn
    const pad = 30;
    const k = Math.min(1, ...groups.map((g) => (W * 0.36) / g.R));
    groups.forEach((g) => { g.R *= k; });
    let y = 36;
    groups.forEach((g, i) => {
      g.cx = W * (i % 2 ? 0.64 : 0.36);
      g.cy = y + g.R;
      y += 2 * g.R * 0.62 + pad;                  // left and right in turn, so they may overlap in height
    });
    H = Math.max(...groups.map((g) => g.cy + g.R)) + 24;
  }
  const stars = [], lines = [];
  for (const g of groups) {
    const folders = new Map();
    for (const e of g.items) {
      const f = e.folder || "";
      if (!folders.has(f)) folders.set(f, []);
      folders.get(f).push(e);
    }
    const fl = [...folders.entries()].sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0]));
    const unit = (g.R * 1.12) / Math.sqrt(g.items.length);
    const turn = hash(g.id) * Math.PI * 2;
    const anchors = [];
    fl.forEach(([folder, xs], k) => {
      // folders on a sunflower spiral round the constellation's centre, the largest in the middle
      const rho = fl.length === 1 ? 0 : g.R * 0.82 * Math.sqrt((k + 0.5) / fl.length);
      const th = k * GOLDEN + turn;
      const fx = g.cx + rho * Math.cos(th), fy = g.cy + rho * Math.sin(th);
      const rf = unit * Math.sqrt(xs.length) * 0.95;
      const spin = hash(folder) * Math.PI * 2;
      const pts = [];
      [...xs].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true })).forEach((e, j) => {
        const rr = xs.length === 1 ? 0 : rf * Math.sqrt((j + 0.5) / xs.length);
        const a = j * GOLDEN + spin;
        const jx = (hash(e.path) - 0.5) * unit * 0.7, jy = (hash(e.path + "|") - 0.5) * unit * 0.7;
        const st = {
          e, g: g.id, x: fx + rr * Math.cos(a) + jx, y: fy + rr * Math.sin(a) + jy,
          r: radius(e), b: recency(e, now), open: !!e.open_as,
        };
        stars.push(st);
        pts.push(st);
      });
      // a folder's stars joined by the shortest lines (the brightest few dozen of a large one)
      const joined = pts.length > 40 ? [...pts].sort((a, b) => b.b - a.b || b.r - a.r).slice(0, 40) : pts;
      for (const [i, j] of tree(joined)) lines.push({ a: joined[i], b: joined[j], kind: "folder" });
      anchors.push([...pts].sort((a, b) => b.b - a.b || b.r - a.r)[0]);
    });
    // a kind's folders joined to one another, faintly: the constellation's figure
    for (const [i, j] of tree(anchors)) lines.push({ a: anchors[i], b: anchors[j], kind: "kind" });
  }
  // stay inside the sky, below the names
  for (const st of stars) {
    st.x = Math.max(st.r + 4, Math.min(W - st.r - 4, st.x));
    st.y = Math.max(st.r + 26, Math.min(H - st.r - 4, st.y));
  }
  for (const g of groups) {
    const mine = stars.filter((st) => st.g === g.id);
    g.top = Math.min(...mine.map((st) => st.y - st.r));
    g.mid = mine.reduce((a, st) => a + st.x, 0) / mine.length;
  }
  return { groups, stars, lines, W, H };
}

function graticule(W, H) {
  // a chart's declination arcs and hour lines, centred far below the sky
  const cx = W / 2, cy = H * 2.4, out = [];
  for (let i = 0; i < 5; i++) {
    const r = H * (1.55 + i * 0.27);
    out.push(s("circle", { cx, cy, r, class: "grat" }));
  }
  for (let i = -6; i <= 6; i++) {
    const a = -Math.PI / 2 + i * 0.13;
    out.push(s("line", { x1: cx + Math.cos(a) * H * 1.2, y1: cy + Math.sin(a) * H * 1.2, x2: cx + Math.cos(a) * H * 3.2, y2: cy + Math.sin(a) * H * 3.2, class: "grat" }));
  }
  return s("g", { "aria-hidden": "true" }, out);
}

function describe(e) {
  const seen = e.open_as ? "open now" : e.trail ? `looked at ${ago(e.trail.last)}` : "not looked at yet";
  return `${e.name}, ${e.kind || "file"}, ${e.size !== null && e.size !== undefined ? bytes(e.size) : "a folder"}, ${seen}`;
}

// entries: /api/index rows. onOpen(e) opens one; returns { el, destroy, pick(path) }.
export function sky(entries, { onOpen, title = "Your datasets as a sky" } = {}) {
  const now = Date.now() / 1000;
  let shown = entries;
  if (entries.length > MAX_STARS) {
    const score = (e) => (e.open_as ? 1e13 : 0) + ((e.trail && e.trail.last) || 0) * 10 + Math.log10(1 + (e.size || 0));
    shown = [...entries].sort((a, b) => score(b) - score(a)).slice(0, MAX_STARS);
  }
  const host = h("div.sky-chart");
  const card = h("aside.sky-card", { hidden: true, "aria-live": "polite" });
  const live = h("p.sr-only", { "aria-live": "polite" });
  const el = h("div.sky", host, card, live);
  let L = null, svg = null, focusI = -1, pickedPath = null, drawnW = 0;
  const narrowNow = () => el.clientWidth < 640;

  function draw(intro) {
    const W = Math.max(280, Math.round(host.clientWidth || el.clientWidth || 900));
    const narrow = narrowNow();
    const H0 = narrow ? Math.round(W * 1.2) : Math.round(Math.max(300, Math.min(470, W * 0.38)));
    L = layout(shown, W, H0, narrow);
    drawnW = W;
    const { W: w, H } = L;
    const starEls = L.stars.map((st, i) => {
      const g = s("g", { class: `star${st.b ? "" : " never"}${st.open ? " open" : ""}`, transform: `translate(${st.x.toFixed(1)} ${st.y.toFixed(1)})`, "data-i": i });
      g.style.setProperty("--b", String(st.b || 0.55));
      g.append(s("circle", { class: "glow", r: (st.r * 3.2).toFixed(1) }), s("circle", { class: "core", r: st.r.toFixed(1) }));
      if (st.open) g.append(s("circle", { class: "ring", r: (st.r + 4).toFixed(1) }));
      return g;
    });
    const lineEls = L.lines.map((ln) => {
      const len = Math.hypot(ln.b.x - ln.a.x, ln.b.y - ln.a.y);
      const el2 = s("line", { class: `link ${ln.kind}`, x1: ln.a.x.toFixed(1), y1: ln.a.y.toFixed(1), x2: ln.b.x.toFixed(1), y2: ln.b.y.toFixed(1) });
      el2.style.setProperty("--len", len.toFixed(1));
      return el2;
    });
    // a kind's name over its constellation; the stars looked at most recently named — every name
    // where it overlaps nothing already placed, or not at all
    const boxes = [];
    const free = (b) => b.x0 >= 2 && b.x1 <= w - 2 && b.y0 >= 2 && !boxes.some((o) => b.x0 < o.x1 && b.x1 > o.x0 && b.y0 < o.y1 && b.y1 > o.y0);
    // a star keeps a little dark around it (its glow), so no name runs over one — not even
    // another constellation's, where they share a height on a narrow screen
    const air = (st) => ({ x0: st.x - st.r - 5, x1: st.x + st.r + 5, y0: st.y - st.r - 4, y1: st.y + st.r + 4 });
    for (const st of L.stars) boxes.push(air(st));
    const labels = L.groups.map((g) => {
      const text = `${g.label} ${int(g.items.length)}`;
      const tw = text.length * 7.2;
      const y0 = Math.max(16, g.top - 10);
      const at = (dx, dy) => { const x = g.mid + dx, y = Math.max(16, y0 + dy); return { x, y, b: { x0: x - tw / 2, x1: x + tw / 2, y0: y - 12, y1: y + 3 } }; };
      // straight above it, higher, then a little to either side
      const tries = [0, 1, 2, 3, 4].map((k) => at(0, -15 * k));
      for (const dx of [-50, 50, -100, 100]) for (const k of [0, 1, 2]) tries.push(at(dx, -15 * k));
      const p = tries.find((t) => free(t.b)) || tries[0];
      boxes.push(p.b);
      return s("text", { class: "glabel", x: p.x.toFixed(1), y: p.y.toFixed(1), "text-anchor": "middle" },
        s("tspan", { class: "gname" }, g.label), s("tspan", { class: "gcount", dx: 6 }, int(g.items.length)));
    });
    const named = L.stars.filter((st) => st.b > 0).sort((a, b) => (b.open - a.open) || ((b.e.trail && b.e.trail.last) || 0) - ((a.e.trail && a.e.trail.last) || 0));
    const starLabels = [];
    for (const st of named) {
      if (starLabels.length >= (narrow ? 3 : 5)) break;
      const name = st.e.name.length > 28 ? st.e.name.slice(0, 27) + "…" : st.e.name;
      const tw = name.length * 7;
      const own = air(st);
      const i = boxes.findIndex((o) => o.x0 === own.x0 && o.y0 === own.y0);
      if (i >= 0) boxes.splice(i, 1);                      // a star does not hide its own name
      let placed = null;
      for (const side of [1, -1]) {
        const x = st.x + side * (st.r + 7);
        const b = side > 0 ? { x0: x, x1: x + tw, y0: st.y - 8, y1: st.y + 5 } : { x0: x - tw, x1: x, y0: st.y - 8, y1: st.y + 5 };
        if (free(b)) { placed = { x, side, b }; break; }
      }
      if (i >= 0) boxes.push(own);
      if (!placed) continue;
      boxes.push(placed.b);
      starLabels.push(s("text", { class: "slabel", x: placed.x.toFixed(1), y: (st.y + 4).toFixed(1), "text-anchor": placed.side > 0 ? "start" : "end" }, name));
    }
    const halo = s("circle", { class: "halo", r: 0, cx: -99, cy: -99 });
    const focusRing = s("circle", { class: "focus", r: 0, cx: -99, cy: -99 });
    svg = s("svg", { viewBox: `0 0 ${w} ${H}`, width: w, height: H, role: "application", tabindex: 0, "aria-label": `${title}: ${int(shown.length)} datasets in ${L.groups.length} kinds. Arrow keys move between them, Enter picks one.` },
      s("defs", {},
        s("radialGradient", { id: "sky-glow" }, s("stop", { offset: "0%", "stop-color": "currentColor", "stop-opacity": 0.55 }), s("stop", { offset: "100%", "stop-color": "currentColor", "stop-opacity": 0 })),
        s("linearGradient", { id: "sky-night", x1: 0, y1: 0, x2: 0, y2: 1 }, s("stop", { offset: "0%", class: "night-top" }), s("stop", { offset: "100%", class: "night-low" }))),
      s("rect", { class: "sky-bg", x: 0, y: 0, width: w, height: H }),
      graticule(w, H),
      s("g", { class: "links" }, lineEls),
      s("g", { class: "stars" }, starEls),
      s("g", { class: "labels", "aria-hidden": "true" }, labels, starLabels),
      halo, focusRing);
    if (intro) {
      // the brightest first, then the lines that join them, then the names
      const order = L.stars.map((st, i) => [st.b * 10 + st.r, i]).sort((a, b) => b[0] - a[0]);
      order.forEach(([, i], rank) => starEls[i].style.setProperty("--d", `${Math.round((rank / order.length) * 900)}ms`));
      lineEls.forEach((le, i) => le.style.setProperty("--d", `${700 + Math.round((i / Math.max(lineEls.length, 1)) * 600)}ms`));
      svg.classList.add("intro");
      const played = svg;
      setTimeout(() => played.classList.remove("intro"), 2100);
    }
    mount(host, svg);
    if (pickedPath) pick(pickedPath, false);
  }

  function nearest(px, py, maxd = 22) {
    let best = -1, bd = maxd * maxd;
    L.stars.forEach((st, i) => {
      const d = (st.x - px) ** 2 + (st.y - py) ** 2 - st.r * st.r;
      if (d < bd) { bd = d; best = i; }
    });
    return best;
  }

  function local(ev) {
    const r = svg.getBoundingClientRect();
    return [((ev.clientX - r.left) * L.W) / r.width, ((ev.clientY - r.top) * L.H) / r.height];
  }

  function place(c, st, extra) {
    c.setAttribute("cx", st.x.toFixed(1));
    c.setAttribute("cy", st.y.toFixed(1));
    c.setAttribute("r", (st.r + extra).toFixed(1));
  }

  function showFocus(i) {
    focusI = i;
    const fr = svg.querySelector(".focus");
    if (i < 0) { fr.setAttribute("r", 0); return; }
    place(fr, L.stars[i], 7);
    live.textContent = describe(L.stars[i].e);
  }

  function pick(path, announce = true) {
    const i = L.stars.findIndex((st) => st.e.path === path);
    const halo = svg && svg.querySelector(".halo");
    if (i < 0 || !halo) { pickedPath = null; card.hidden = true; return; }
    pickedPath = path;
    place(halo, L.stars[i], 5);
    // the card opens on the side away from the star, so it never hides what was picked
    card.classList.toggle("left", L.stars[i].x > L.W * 0.55);
    drawCard(L.stars[i].e);
    if (announce) live.textContent = `Picked ${describe(L.stars[i].e)}`;
  }

  function unpick() {
    pickedPath = null;
    const halo = svg && svg.querySelector(".halo");
    if (halo) halo.setAttribute("r", 0);
    card.hidden = true;
    clear(card);
  }

  function drawCard(e) {
    const actions = [
      e.exists !== false ? h("a.btn.small", { href: peekHref(e.path) }, icon("eye", 14), "Look inside") : null,
      onOpen && (e.family || e.open_as) && e.exists !== false
        ? h("button.btn.small.primary", { type: "button", onclick: () => onOpen(e) }, e.open_as ? "Go to it" : e.trail ? "Reopen" : "Open") : null,
      h("a.btn.small.quiet", { href: `#/datasets?q=${encodeURIComponent(e.name)}` }, "In Datasets"),
    ];
    const seen = e.open_as ? "open now" : e.trail ? `looked at ${ago(e.trail.last)}, ${int(e.trail.n)} pieces` : "not looked at yet";
    mount(card,
      h("button.btn.small.quiet.icon.sky-close", { type: "button", "aria-label": "Close", onclick: () => { unpick(); svg.focus(); } }, icon("close", 14)),
      plate(e, { href: peekHref(e.path), caption: false }),
      h("h3.sky-name", { title: e.path }, e.name),
      h("div.row.tight", kindChip(e.kind), h("span.small.muted", e.size !== null && e.size !== undefined ? bytes(e.size) : "folder")),
      h("p.small.muted", seen),
      h("p.small.muted.mono.sky-path", { title: e.path }, e.folder ? basename(e.folder) + "/" : ""),
      h("div.row.tight", actions));
    card.hidden = false;
  }

  host.addEventListener("pointermove", (ev) => {
    if (!svg) return;
    const [x, y] = local(ev);
    const i = nearest(x, y);
    svg.classList.toggle("pointing", i >= 0);
    if (i < 0) { hideTip(); return; }
    const e = L.stars[i].e;
    tip(ev.clientX, ev.clientY, [h("b", e.name), h("div", `${e.kind || "file"}, ${e.size !== null && e.size !== undefined ? bytes(e.size) : "folder"}`),
      h("div", e.open_as ? "open now" : e.trail ? `looked at ${ago(e.trail.last)}` : "not looked at yet")]);
  });
  host.addEventListener("pointerleave", () => { hideTip(); if (svg) svg.classList.remove("pointing"); });
  host.addEventListener("click", (ev) => {
    if (!svg || ev.target.closest(".sky-card")) return;
    const [x, y] = local(ev);
    const i = nearest(x, y);
    if (i >= 0) { pick(L.stars[i].e.path); showFocus(i); } else unpick();
  });
  host.addEventListener("keydown", (ev) => {
    if (!L || !L.stars.length) return;
    const k = ev.key;
    if (k === "Escape") { if (pickedPath) { unpick(); ev.preventDefault(); } return; }
    if (k === "Enter" || k === " ") {
      if (focusI >= 0) { ev.preventDefault(); pick(L.stars[focusI].e.path); }
      return;
    }
    const dir = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[k];
    if (!dir) return;
    ev.preventDefault();
    if (focusI < 0) { showFocus(L.stars.reduce((bi, st, i, a) => (st.b * 10 + st.r > a[bi].b * 10 + a[bi].r ? i : bi), 0)); return; }
    // the nearest star roughly that way
    const from = L.stars[focusI];
    let best = -1, bs = Infinity;
    L.stars.forEach((st, i) => {
      if (i === focusI) return;
      const dx = st.x - from.x, dy = st.y - from.y;
      const along = dx * dir[0] + dy * dir[1];
      if (along <= 0) return;
      const across = Math.abs(dx * dir[1] - dy * dir[0]);
      const score = along + across * 2.2;
      if (score < bs) { bs = score; best = i; }
    });
    if (best >= 0) showFocus(best);
  });
  host.addEventListener("focusout", (ev) => { if (!el.contains(ev.relatedTarget)) showFocus(-1); });

  const ro = new ResizeObserver(() => {
    const w = Math.round(host.clientWidth);
    if (svg && Math.abs(w - drawnW) > 24) draw(false);
  });

  // first drawn once the element is in the page and has a width
  requestAnimationFrame(() => {
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    draw(!introPlayed && !reduce);
    introPlayed = true;
    ro.observe(host);
  });

  return {
    el,
    pick: (path) => pick(path),
    destroy: () => { ro.disconnect(); hideTip(); },
  };
}

// What the marks mean, drawn with the marks themselves.
export function skyLegend() {
  const dot = (r, cls = "") => s("svg", { width: 22, height: 18, viewBox: "0 0 22 18", "aria-hidden": "true", class: `lg ${cls}` }, s("circle", { cx: 11, cy: 9, r }));
  return h("ul.sky-legend",
    h("li", h("span.lg-group", dot(1.8), dot(3.6), dot(6)), "size on disk"),
    h("li", h("span.lg-group", dot(4, "b1"), dot(4, "b2"), dot(4, "b3"), dot(4, "never")), "looked at today, this month, earlier, never"),
    h("li", s("svg", { width: 22, height: 18, viewBox: "0 0 22 18", class: "lg open", "aria-hidden": "true" }, s("circle", { cx: 11, cy: 9, r: 3.5 }), s("circle", { class: "ring", cx: 11, cy: 9, r: 7 })), "open now"),
    h("li", s("svg", { width: 30, height: 18, viewBox: "0 0 30 18", class: "lg", "aria-hidden": "true" }, s("line", { x1: 4, y1: 12, x2: 26, y2: 6, class: "link folder" })), "in the same folder"));
}
