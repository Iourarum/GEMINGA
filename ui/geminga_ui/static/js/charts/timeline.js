// One value at each of a few timepoints: a 2px line through 8px marks, the timepoints evenly
// spaced (they are visits, not dates), the last value labelled, a tooltip on each mark, and the
// table the chart can swap to. One series per chart: two measures of different scale are two
// charts side by side, never one chart with two axes.

import { h } from "../dom.js";
import { canvas, fit, theme, ticks, tickLabel, frame, observe, css } from "./chart.js";
import { tip, hideTip } from "../components/ui.js";
import { num } from "../format.js";

// points: [{ x: "1", y: 3, sub?: "1 new" }]; onPick(point) when a mark is clicked.
export function timeline(points, { title, label = "", height = 150, fmt = num, xLabel = "Timepoint", onPick, colour = "--seq-450" } = {}) {
  const c = canvas(height);
  c.setAttribute("role", "img");
  c.setAttribute("aria-label", `${title || label}: ${points.map((p) => `${xLabel.toLowerCase()} ${p.x} ${fmt(p.y)}`).join(", ")}`);
  const pad = { l: 44, r: 40, t: 14, b: 26 };
  let geo = null, hover = -1;
  function draw() {
    const { ctx, w, h: H } = fit(c);
    const T = theme();
    ctx.clearRect(0, 0, w, H);
    if (!points.length) return;
    const ys = points.map((p) => p.y).filter(Number.isFinite);
    let lo = Math.min(0, ...ys), hi = Math.max(...ys, 0);
    if (!(hi > lo)) hi = lo + 1;
    const pw = w - pad.l - pad.r, ph = H - pad.t - pad.b;
    const X = (i) => pad.l + (points.length === 1 ? pw / 2 : (i / (points.length - 1)) * pw);
    const Y = (v) => pad.t + ph - ((v - lo) / (hi - lo)) * ph;
    geo = { X, Y };
    ctx.font = `11px ${T.font}`; ctx.lineWidth = 1;
    for (const v of ticks(lo, hi, 3)) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.strokeStyle = v === 0 ? T.ruleStrong : T.rule;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.fillStyle = T.muted; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(tickLabel(v), pad.l - 6, y);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillStyle = T.muted;
    points.forEach((p, i) => ctx.fillText(String(p.x), X(i), pad.t + ph + 8));
    const col = css(colour);
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.lineJoin = "round";
    ctx.beginPath();
    let pen = false;
    points.forEach((p, i) => {
      if (!Number.isFinite(p.y)) { pen = false; return; }
      if (!pen) { ctx.moveTo(X(i), Y(p.y)); pen = true; } else ctx.lineTo(X(i), Y(p.y));
    });
    ctx.stroke();
    points.forEach((p, i) => {
      if (!Number.isFinite(p.y)) return;
      ctx.beginPath(); ctx.arc(X(i), Y(p.y), i === hover ? 5.5 : 4, 0, Math.PI * 2);
      ctx.fillStyle = col; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = T.paper; ctx.stroke();
    });
    const last = points.length - 1;
    if (Number.isFinite(points[last].y)) {
      ctx.fillStyle = T.ink; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.font = `600 11.5px ${T.font}`;
      ctx.fillText(fmt(points[last].y), X(last) + 9, Y(points[last].y));
    }
  }
  const nearest = (e) => {
    if (!geo) return -1;
    const r = c.getBoundingClientRect();
    const x = e.clientX - r.left;
    let best = -1, bd = 28;
    points.forEach((p, i) => { const d = Math.abs(geo.X(i) - x); if (d < bd) { bd = d; best = i; } });
    return best;
  };
  c.addEventListener("pointermove", (e) => {
    const i = nearest(e);
    if (i !== hover) { hover = i; draw(); }
    if (i < 0) return hideTip();
    const p = points[i];
    tip(e.clientX, e.clientY, [h("b", `${xLabel} ${p.x}`), h("br"), `${label}: ${fmt(p.y)}`, p.sub ? h("div.small", p.sub) : null]);
  });
  c.addEventListener("pointerleave", () => { hover = -1; draw(); hideTip(); });
  if (onPick) {
    c.style.cursor = "pointer";
    c.addEventListener("click", (e) => { const i = nearest(e); if (i >= 0) { hideTip(); onPick(points[i], i); } });
  }
  c.redraw = draw;
  requestAnimationFrame(draw);
  observe(c, draw);
  return frame({ title, picture: c, rows: points, columns: [
    { key: "x", label: xLabel },
    { key: "y", label, num: true, render: (r) => fmt(r.y) },
    ...(points.some((p) => p.sub) ? [{ key: "sub", label: "", sort: false }] : []),
  ] });
}
