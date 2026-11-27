// A grid of values as an image, on the sequential blue ramp, with its legend and the value
// under the pointer.

import { h } from "../dom.js";
import { lut, cssGradient } from "../gfx/colormaps.js";
import { isDark } from "../state.js";
import { tip, hideTip } from "../components/ui.js";
import { tickLabel, observe } from "./chart.js";
import { int, num } from "../format.js";

// data: a typed array of w*h values, row-major (row = y).
export function heatmap(data, w, hgt, { label = "value", log = true, height = 280, extent = null, cmap = "ink", zeroClear = true } = {}) {
  const c = h("canvas.heat");
  c.style.width = "100%";
  c.style.height = height + "px";
  c.style.imageRendering = "pixelated";
  c.style.borderRadius = "4px";
  c.style.border = "1px solid var(--rule)";
  c.width = w;
  c.height = hgt;
  let vmax = 0, vmin = Infinity;
  for (let i = 0; i < data.length; i++) { const v = data[i]; if (v > vmax) vmax = v; if (v > 0 && v < vmin) vmin = v; }
  if (!isFinite(vmin)) vmin = 0;
  const tf = (v) => (log ? Math.log1p(Math.max(v, 0)) : v);
  const lo = zeroClear ? tf(vmin) : 0, hi = tf(vmax) || 1;
  const legend = h("div", { style: { marginTop: "6px" } });

  function draw() {
    const table = lut(cmap, isDark());
    const ctx = c.getContext("2d");
    const im = ctx.createImageData(w, hgt);
    for (let i = 0; i < w * hgt; i++) {
      const v = data[i];
      if (zeroClear && !(v > 0)) { im.data[i * 4 + 3] = 0; continue; }
      const t = Math.max(0, Math.min(1, (tf(v) - lo) / Math.max(hi - lo, 1e-12)));
      const k = Math.round(t * 255) * 4;
      im.data[i * 4] = table[k]; im.data[i * 4 + 1] = table[k + 1]; im.data[i * 4 + 2] = table[k + 2]; im.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    legend.replaceChildren(
      h("div.ramp", { style: { background: cssGradient(cmap, isDark()) } }),
      h("div.ramp-labels", h("span", zeroClear ? `${tickLabel(vmin)}` : "0"), h("span", label + (log ? " (log scale)" : "")), h("span", tickLabel(vmax))));
  }
  draw();
  c.addEventListener("pointermove", (e) => {
    const r = c.getBoundingClientRect();
    // the image is letterboxed by object-fit: contain
    const s = Math.min(r.width / w, r.height / hgt);
    const ox = (r.width - w * s) / 2, oy = (r.height - hgt * s) / 2;
    const j = Math.floor((e.clientX - r.left - ox) / s), i = Math.floor((e.clientY - r.top - oy) / s);
    if (i < 0 || j < 0 || i >= hgt || j >= w) return hideTip();
    const v = data[i * w + j];
    const where = extent
      ? `x ${int(extent[0] + (j + 0.5) / w * (extent[1] - extent[0]))}, y ${int(extent[2] + (i + 0.5) / hgt * (extent[3] - extent[2]))}`
      : `column ${j}, row ${i}`;
    tip(e.clientX, e.clientY, [h("b", num(v)), ` ${label}`, h("br"), where]);
  });
  c.addEventListener("pointerleave", hideTip);
  c.style.objectFit = "contain";
  const wrap = h("div.chart", c, legend);
  const mq = matchMedia("(prefers-color-scheme: dark)");
  const re = () => draw();
  mq.addEventListener("change", re);
  wrap.redraw = draw;
  observe(wrap, () => {});
  return wrap;
}
