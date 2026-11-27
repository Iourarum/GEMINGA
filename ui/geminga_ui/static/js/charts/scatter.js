// Points on two axes (PCA): small marks with a surface ring, the nearest one on hover.

import { h } from "../dom.js";
import { canvas, fit, theme, ticks, tickLabel, frame, observe } from "./chart.js";
import { tip, hideTip } from "../components/ui.js";
import { num } from "../format.js";

export function scatter({ x, y }, { title, xLabel = "x", yLabel = "y", height = 300 } = {}) {
  const c = canvas(height);
  const pad = { l: 46, r: 12, t: 10, b: 30 };
  let geo = null;
  function draw() {
    const { ctx, w, h: H } = fit(c);
    const T = theme();
    ctx.clearRect(0, 0, w, H);
    if (!x.length) return;
    let x0 = Math.min(...x), x1 = Math.max(...x), y0 = Math.min(...y), y1 = Math.max(...y);
    if (!(x1 > x0)) x1 = x0 + 1;
    if (!(y1 > y0)) y1 = y0 + 1;
    const pw = w - pad.l - pad.r, ph = H - pad.t - pad.b;
    const X = (v) => pad.l + ((v - x0) / (x1 - x0)) * pw;
    const Y = (v) => pad.t + ph - ((v - y0) / (y1 - y0)) * ph;
    geo = { X, Y };
    ctx.font = `11px ${T.font}`; ctx.strokeStyle = T.rule; ctx.fillStyle = T.muted; ctx.lineWidth = 1;
    for (const v of ticks(y0, y1, 4)) {
      const yy = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(tickLabel(v), pad.l - 6, yy);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const v of ticks(x0, x1, Math.max(2, Math.floor(pw / 90)))) ctx.fillText(tickLabel(v), X(v), pad.t + ph + 6);
    ctx.textAlign = "right"; ctx.fillText(xLabel, w - pad.r, pad.t + ph + 18);
    ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText(yLabel, 2, 0);
    const n = x.length;
    const rad = n > 5000 ? 1.6 : n > 1000 ? 2.4 : 3.5;
    ctx.fillStyle = T.blue;
    ctx.globalAlpha = n > 5000 ? 0.55 : 0.8;
    for (let i = 0; i < n; i++) { ctx.beginPath(); ctx.arc(X(x[i]), Y(y[i]), rad, 0, Math.PI * 2); ctx.fill(); }
    ctx.globalAlpha = 1;
  }
  c.addEventListener("pointermove", (e) => {
    if (!geo) return;
    const r = c.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = -1, bd = 64;
    for (let i = 0; i < x.length; i++) { const dx = geo.X(x[i]) - mx, dy = geo.Y(y[i]) - my; const d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    if (best < 0) return hideTip();
    tip(e.clientX, e.clientY, [`${xLabel} ${num(x[best])}`, h("br"), `${yLabel} ${num(y[best])}`]);
  });
  c.addEventListener("pointerleave", hideTip);
  c.redraw = draw;
  requestAnimationFrame(draw);
  observe(c, draw);
  return frame({ title, picture: c, note: `${x.length.toLocaleString()} points` });
}
