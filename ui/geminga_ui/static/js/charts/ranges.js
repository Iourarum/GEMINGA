// Where a column's values lie along a table: one bar per row group, spanning its rows across
// and its smallest to largest value up — read from the Parquet footers, nothing decoded. With
// a range asked for, the groups that can hold it are drawn in blue and the rest recede.

import { h } from "../dom.js";
import { canvas, fit, theme, ticks, tickLabel, frame, observe, css } from "./chart.js";
import { tip, hideTip } from "../components/ui.js";
import { int, num } from "../format.js";

// groups: [{ lo, hi, min, max, may_hold }]; n: rows in the table.
export function ranges(groups, { n, title, height = 170, highlight = null, onPick } = {}) {
  const c = canvas(height);
  const pad = { l: 52, r: 12, t: 10, b: 28 };
  const gs = groups.filter((g) => typeof g.min === "number" && typeof g.max === "number");
  let geo = null, hover = -1;
  function draw() {
    const { ctx, w, h: H } = fit(c);
    const T = theme();
    ctx.clearRect(0, 0, w, H);
    if (!gs.length) return;
    let lo = Infinity, hi = -Infinity;
    for (const g of gs) { if (g.min < lo) lo = g.min; if (g.max > hi) hi = g.max; }
    if (!(hi > lo)) hi = lo + 1;
    const pw = w - pad.l - pad.r, ph = H - pad.t - pad.b;
    const X = (v) => pad.l + (v / Math.max(n, 1)) * pw;
    const Y = (v) => pad.t + ph - ((v - lo) / (hi - lo)) * ph;
    geo = { X, Y, pw, ph };
    ctx.font = `11px ${T.font}`; ctx.lineWidth = 1;
    ctx.strokeStyle = T.rule; ctx.fillStyle = T.muted;
    for (const v of ticks(lo, hi, 4)) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(tickLabel(v), pad.l - 6, y);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const v of ticks(0, n, Math.max(2, Math.floor(pw / 90)))) ctx.fillText(tickLabel(v), X(v), pad.t + ph + 6);
    ctx.textAlign = "right"; ctx.fillText("row", w - pad.r, pad.t + ph + 16);
    const on = css("--seq-450"), off = css("--rule-strong");
    gs.forEach((g, i) => {
      const x0 = X(g.lo) + 1, x1 = Math.max(x0 + 2, X(g.hi) - 1);      // a 2px gap between groups
      const y0 = Y(g.max), y1 = Math.max(y0 + 2, Y(g.min));
      ctx.fillStyle = highlight && !highlight(g) ? off : on;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(x0, y0, x1 - x0, y1 - y0, Math.min(2, (x1 - x0) / 2)); else ctx.rect(x0, y0, x1 - x0, y1 - y0);
      ctx.fill();
      if (i === hover) { ctx.strokeStyle = T.ink; ctx.lineWidth = 1.5; ctx.stroke(); ctx.lineWidth = 1; }
    });
  }
  c.addEventListener("pointermove", (e) => {
    if (!geo) return;
    const r = c.getBoundingClientRect();
    const row = ((e.clientX - r.left - pad.l) / geo.pw) * n;
    const i = gs.findIndex((g) => row >= g.lo && row < g.hi);
    if (i !== hover) { hover = i; draw(); }
    if (i < 0) return hideTip();
    const g = gs[i];
    tip(e.clientX, e.clientY, [h("b", `Rows ${int(g.lo)}–${int(g.hi)}`), h("br"), `${num(g.min)} to ${num(g.max)}`,
      highlight ? [h("br"), highlight(g) ? "can hold the range" : "cannot hold it"] : null, onPick ? [h("br"), "click to read it"] : null]);
  });
  c.addEventListener("pointerleave", () => { hover = -1; draw(); hideTip(); });
  if (onPick) {
    c.style.cursor = "pointer";
    c.addEventListener("click", () => { if (hover >= 0) { hideTip(); onPick(gs[hover]); } });
  }
  c.redraw = draw;
  requestAnimationFrame(draw);
  observe(c, draw);
  const legend = highlight ? h("div.legend",
    h("span", h("i.swatch", { style: { background: css("--seq-450") } }), "can hold the range"),
    h("span", h("i.swatch", { style: { background: css("--rule-strong") } }), "cannot")) : null;
  return frame({ title, picture: c, legend,
    rows: gs.map((g, i) => ({ i: i + 1, ...g })),
    columns: [{ key: "i", label: "Group", num: true }, { key: "lo", label: "From row", num: true, render: (g) => int(g.lo) },
      { key: "hi", label: "To row", num: true, render: (g) => int(g.hi) }, { key: "min", label: "Smallest", num: true, render: (g) => num(g.min) },
      { key: "max", label: "Largest", num: true, render: (g) => num(g.max) },
      ...(highlight ? [{ key: "may_hold", label: "Can hold it", render: (g) => (highlight(g) ? "yes" : "no") }] : [])] });
}
