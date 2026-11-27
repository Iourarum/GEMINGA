// Shared chart plumbing: a crisp canvas at any pixel ratio, nice ticks, theme colours read
// from the page's tokens, and the table view every chart offers beside the picture.

import { h, clear } from "../dom.js";
import { table } from "../components/ui.js";

export function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";
}

export function theme() {
  return { ink: css("--ink"), ink2: css("--ink-2"), muted: css("--muted"), rule: css("--rule"),
    ruleStrong: css("--rule-strong"), paper: css("--paper"), blue: css("--blue"), red: css("--red"),
    yellow: css("--yellow"), font: css("--font") };
}

export function canvas(height) {
  const c = h("canvas", { height });
  c.style.height = height + "px";
  return c;
}

// Size the canvas's backing store to its box at the device pixel ratio; returns a 2-D context
// in CSS pixels.
export function fit(c) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, c.clientWidth), hh = Math.max(1, c.clientHeight);
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(hh * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(hh * dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h: hh };
}

export function ticks(lo, hi, n = 5) {
  if (!(hi > lo)) return [lo];
  const span = hi - lo;
  const step0 = span / Math.max(n, 1);
  const mag = 10 ** Math.floor(Math.log10(step0));
  const err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}

// Trailing zeros go only after a decimal point: 100k stays 100k (it once read "1k").
const trimZeros = (s) => (s.includes(".") ? s.replace(/0+$/, "").replace(/\.$/, "") : s);
const scaled = (x) => (Math.abs(x) >= 100 ? x.toFixed(0) : trimZeros(x.toFixed(Math.abs(x) >= 10 ? 1 : 2)));

export function tickLabel(v) {
  const a = Math.abs(v);
  if (a >= 1e9) return scaled(v / 1e9) + "B";
  if (a >= 1e6) return scaled(v / 1e6) + "M";
  if (a >= 1e4) return scaled(v / 1e3) + "k";
  if (a !== 0 && a < 0.01) return v.toExponential(1);
  return String(+v.toPrecision(4));
}

// A chart block: title, a "Table" toggle, the picture, and the table it can swap to.
export function frame({ title, picture, rows, columns, legend, note }) {
  const body = h("div.chart", picture);
  let showing = "chart";
  const toggle = rows && columns ? h("button.btn.small.quiet", { type: "button", "aria-pressed": "false" }, "Table") : null;
  if (toggle) {
    toggle.addEventListener("click", () => {
      showing = showing === "chart" ? "table" : "chart";
      toggle.setAttribute("aria-pressed", String(showing === "table"));
      toggle.textContent = showing === "table" ? "Chart" : "Table";
      clear(body);
      body.append(showing === "table" ? table(columns, typeof rows === "function" ? rows() : rows, { maxRows: 1000 }) : picture);
      if (showing === "chart" && picture.redraw) picture.redraw();
    });
  }
  return h("figure.chart-block", { style: { margin: 0 } },
    title || toggle ? h("div.chart-head", title ? h("h3", title) : h("span"), toggle) : null,
    body, legend || null, note ? h("figcaption.small.muted", note) : null);
}

export function observe(el, fn) {
  const ro = new ResizeObserver(() => fn());
  ro.observe(el);
  return () => ro.disconnect();
}
