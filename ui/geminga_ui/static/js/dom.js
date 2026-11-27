// Building DOM without a framework: h("div.cls", {attrs}, children...).

export function h(sel, attrs, ...kids) {
  if (attrs == null || typeof attrs !== "object" || attrs instanceof Node || Array.isArray(attrs)) {
    if (attrs !== undefined && attrs !== null) kids.unshift(attrs);
    attrs = {};
  }
  const m = /^([a-z0-9-]+)?((?:[.#][\w-]+)*)$/i.exec(sel) || [];
  const el = document.createElement(m[1] || "div");
  for (const part of (m[2] || "").match(/[.#][\w-]+/g) || []) {
    if (part[0] === ".") el.classList.add(part.slice(1));
    else el.id = part.slice(1);
  }
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className += (el.className ? " " : "") + v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k === "style") el.style.cssText = v;        // CSSOM, which the page's CSP allows
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "html") el.innerHTML = v;
    else if (k === "dataset") Object.assign(el.dataset, v);
    else if (k in el && typeof v !== "string" && k !== "list") el[k] = v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  append(el, kids);
  return el;
}

export function append(el, kids) {
  for (const k of kids.flat(Infinity)) {
    if (k === null || k === undefined || k === false) continue;
    el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
  return el;
}

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

export function mount(el, ...kids) {
  clear(el);
  return append(el, kids);
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

// SVG ------------------------------------------------------------------------------------
const NS = "http://www.w3.org/2000/svg";
export function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k === "style") el.style.cssText = v;
    else el.setAttribute(k, String(v));
  }
  for (const k of kids.flat(Infinity)) if (k != null && k !== false) el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return el;
}

// Icons: 16px line icons, drawn for this interface (stroke = currentColor).
const P = {
  home: "M2.5 7.5 8 3l5.5 4.5V13a.5.5 0 0 1-.5.5H9.5v-3h-3v3H3a.5.5 0 0 1-.5-.5z",
  open: "M2 4.5h4l1.5 1.5H14v6.5a.5.5 0 0 1-.5.5h-11a.5.5 0 0 1-.5-.5z",
  journal: "M4 2.5h7.5a.5.5 0 0 1 .5.5v10a.5.5 0 0 1-.5.5H4a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1zM5.5 5.5h4M5.5 8h4M5.5 10.5h2.5",
  library: "M3 3h2.5v10H3zM6.5 3H9v10H6.5zM10.3 3.4l2.4-.6 2 9.7-2.4.6z",
  catalog: "M2.5 3.5h11v3h-11zM2.5 9.5h11v3h-11zM4.5 5h1M4.5 11h1",
  inventory: "M3 2.5h10v11H3zM5.5 5.5h5M5.5 8h5M5.5 10.5h3",
  fetch: "M8 2.5v8M5 7.5l3 3 3-3M3 13.5h10",
  gpu: "M3 4.5h10v7H3zM5.5 2.5v2M8 2.5v2M10.5 2.5v2M5.5 11.5v2M8 11.5v2M10.5 11.5v2M5.5 6.5h5v3h-5z",
  jobs: "M8 2.5a5.5 5.5 0 1 0 5.5 5.5M8 5v3l2 1.5",
  settings: "M8 5.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5zM8 1.8v1.7M8 12.5v1.7M2 8h1.7M12.3 8H14M3.7 3.7l1.2 1.2M11.1 11.1l1.2 1.2M3.7 12.3l1.2-1.2M11.1 4.9l1.2-1.2",
  map: "M2.5 4 6 2.5l4 1.5 3.5-1.5v9.5L10 13.5 6 12l-3.5 1.5zM6 2.5V12M10 4v9.5",
  rows: "M2.5 3.5h11v9h-11zM2.5 6.5h11M2.5 9.5h11M6.5 3.5v9",
  image: "M2.5 3.5h11v9h-11zM2.5 10.5l3-3 3 3 2-2 3 3M10.5 6.2a.8.8 0 1 0 0-.1",
  volume: "M3 5.5 8 3l5 2.5v5L8 13l-5-2.5zM3 5.5 8 8l5-2.5M8 8v5",
  sequence: "M2 5c2 0 2 6 4 6s2-6 4-6 2 6 4 6M2 11c2 0 2-6 4-6",
  folder: "M2 4.5h4l1.5 1.5H14v6.5a.5.5 0 0 1-.5.5h-11a.5.5 0 0 1-.5-.5z",
  file: "M4 2h5.5L12 4.5V14H4zM9.5 2v2.5H12",
  up: "M8 12.5v-9M4.5 7 8 3.5 11.5 7",
  close: "M4 4l8 8M12 4l-8 8",
  plus: "M8 3v10M3 8h10",
  chevron: "M4.5 6.5 8 10l3.5-3.5",
  book: "M3 3.2h4.2c.6 0 .8.5.8 1v8.6c0-.6-.3-1-.9-1H3zM13 3.2H8.8c-.6 0-.8.5-.8 1v8.6c0-.6.3-1 .9-1H13z",
  help: "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12zM6.3 6.4a1.8 1.8 0 1 1 2.6 1.6c-.6.3-.9.7-.9 1.3M8 11.3v.2",
  layers: "M8 2.5 14 5.5 8 8.5 2 5.5zM2.5 8.5 8 11.2l5.5-2.7M2.5 11 8 13.7l5.5-2.7",
  search: "M7 3a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM10 10l3.5 3.5",
  fit: "M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10",
  pan: "M8 2v12M2 8h12M8 2 6.5 3.5M8 2l1.5 1.5M8 14l-1.5-1.5M8 14l1.5-1.5M2 8l1.5-1.5M2 8l1.5 1.5M14 8l-1.5-1.5M14 8l-1.5 1.5",
  rect: "M3 3.5h10v9H3z",
  lasso: "M4 11c-2-1-2-5 2-6.5S14 3 13.5 6.5 9 10 6.5 9.5M6.5 9.5c-1 .8-1 2.5.5 3",
  layers: "M8 2.5 2.5 5.5 8 8.5l5.5-3zM2.5 8 8 11l5.5-3M2.5 10.5 8 13.5l5.5-3",
  pin: "M8 14s4.5-4.2 4.5-7.5a4.5 4.5 0 0 0-9 0C3.5 9.8 8 14 8 14zM8 5a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3z",
  park: "M5.5 3.5v9M10.5 3.5v9",
  play: "M5 3.5v9l7-4.5z",
  trash: "M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 9h5.8l.6-9",
  check: "M3 8.5 6.5 12 13 4.5",
  cross: "M4 4l8 8M12 4l-8 8",
  dots: "M3.5 8h.1M8 8h.1M12.5 8h.1",
  refresh: "M13 8a5 5 0 1 1-1.5-3.5M13 2.5v3h-3",
  download: "M8 2.5v8M5 7.5l3 3 3-3M3 13.5h10",
  external: "M9 2.5h4.5V7M13.5 2.5 7 9M11.5 9.5v4h-9v-9h4",
  link: "M6.5 9.5l3-3M5 8l-1.5 1.5a2.1 2.1 0 0 0 3 3L8 11M11 8l1.5-1.5a2.1 2.1 0 0 0-3-3L8 5",
  eye: "M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8zM8 6a2 2 0 1 0 0 4 2 2 0 0 0 0-4z",
  warn: "M8 2.5 14 13H2zM8 6.5v3M8 11.2v.1",
  info: "M8 2.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11zM8 7v4M8 5v.1",
  menu: "M2.5 4h11M2.5 8h11M2.5 12h11",
  cpu: "M4.5 4.5h7v7h-7zM6.5 2v2.5M9.5 2v2.5M6.5 11.5V14M9.5 11.5V14M2 6.5h2.5M2 9.5h2.5M11.5 6.5H14M11.5 9.5H14",
  ruler: "M2 10.5 10.5 2 14 5.5 5.5 14zM5 7.5l1.5 1.5M7 5.5l1 1M9 3.5l1.5 1.5",
  gene: "M5 2c0 4 6 4 6 6s-6 2-6 6M11 2c0 4-6 4-6 6s6 2 6 6M5.5 5h5M5.5 11h5",
  copy: "M5.5 5.5h8v8h-8zM2.5 10.5v-8h8",
  spinner: "M8 2a6 6 0 1 0 6 6",
  prev: "M10 3.5 5.5 8l4.5 4.5",
  next: "M6 3.5 10.5 8 6 12.5",
  bookmark: "M4.5 2.5h7v11L8 10.5l-3.5 3z",
  compare: "M2.5 3.5h5v9h-5zM8.5 3.5h5v9h-5z",
  target: "M8 3a5 5 0 1 0 0 10A5 5 0 0 0 8 3zM8 6.2a1.8 1.8 0 1 0 0 3.6 1.8 1.8 0 0 0 0-3.6zM8 1v2M8 13v2M1 8h2M13 8h2",
  grid: "M2.5 2.5h4.5v4.5H2.5zM9 2.5h4.5v4.5H9zM2.5 9h4.5v4.5H2.5zM9 9h4.5v4.5H9z",
  peak: "M1.5 13.5h13M2.5 13.5 6 6l2.5 4 2-3 3 6.5",
  route: "M3.5 12.5c0-3 2.5-3.5 4.5-4.5s4.5-1.5 4.5-4.5M3.5 12.5h.1M12.5 3.5h.1",
  keys: "M2 4.5h12v7H2zM4.5 7h.1M7 7h.1M9.5 7h.1M12 7h.1M5 9.5h6",
  history: "M2.5 8a5.5 5.5 0 1 0 1.6-3.9M2.5 2.5v2.6h2.6M8 5v3l2 1.5",
  console: "M2.5 3h11v8H7.5l-3 2.5V11h-2zM5 5.6l1.6 1.4L5 8.4M8.2 8.4H11",
  lock: "M4.5 7.5h7v6h-7zM6 7.5V5.5a2 2 0 0 1 4 0v2M8 10v1.2",
};

export function icon(name, size = 16, attrs = {}) {
  const d = P[name] || P.info;
  return s("svg", { width: size, height: size, viewBox: "0 0 16 16", fill: "none", stroke: "currentColor",
    "stroke-width": 1.5, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true", ...attrs },
    s("path", { d }));
}

// The mark: a pulsar — a dot with two beams (GEMINGA is one).
export function pulsar(size = 30) {
  return s("svg", { width: size, height: size, viewBox: "0 0 32 32", "aria-hidden": "true" },
    s("path", { d: "M3 29 13.4 18.6M18.6 13.4 29 3", stroke: "#E8412F", "stroke-width": 2.6, "stroke-linecap": "round" }),
    s("path", { d: "M6.5 31 14 23.5M8.5 29.5 4 25", stroke: "#F5C518", "stroke-width": 1.6, "stroke-linecap": "round", opacity: 0.9 }),
    s("circle", { cx: 16, cy: 16, r: 5, fill: "#FFFCF3" }),
    s("circle", { cx: 16, cy: 16, r: 5, fill: "none", stroke: "#2E77C4", "stroke-width": 2 }),
  );
}

export function debounce(fn, ms) {
  let t = null;
  const d = (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
  d.cancel = () => clearTimeout(t);
  d.flush = (...a) => { clearTimeout(t); fn(...a); };
  return d;
}

export function throttle(fn, ms) {
  let last = 0, t = null, pending = null;
  return (...a) => {
    const now = performance.now();
    pending = a;
    if (now - last >= ms) { last = now; fn(...a); pending = null; }
    else if (!t) t = setTimeout(() => { t = null; last = performance.now(); if (pending) fn(...pending); pending = null; }, ms - (now - last));
  };
}

export function onOutside(el, fn) {
  const handler = (e) => { if (!el.contains(e.target)) fn(e); };
  setTimeout(() => document.addEventListener("pointerdown", handler, true), 0);
  return () => document.removeEventListener("pointerdown", handler, true);
}
