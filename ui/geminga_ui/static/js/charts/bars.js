// A histogram: thin bars with a surface gap, rounded tops on the baseline, one axis.

import { h } from "../dom.js";
import { canvas, fit, theme, ticks, tickLabel, frame, observe } from "./chart.js";
import { tip, hideTip } from "../components/ui.js";
import { int, num } from "../format.js";

export function histogram({ counts, edges }, { title, xLabel = "", height = 180, log = false } = {}) {
  const c = canvas(height);
  const pad = { l: 44, r: 10, t: 8, b: 30 };
  let geo = null;
  function draw() {
    const { ctx, w, h: H } = fit(c);
    const T = theme();
    ctx.clearRect(0, 0, w, H);
    const n = counts.length;
    if (!n) return;
    const maxC = Math.max(1, ...counts);
    const yv = (v) => (log ? Math.log10(1 + v) / Math.log10(1 + maxC) : v / maxC);
    const pw = w - pad.l - pad.r, ph = H - pad.t - pad.b;
    // gridlines: horizontal hairlines only
    ctx.font = `11px ${T.font}`;
    ctx.fillStyle = T.muted;
    ctx.strokeStyle = T.rule;
    ctx.lineWidth = 1;
    const yt = log ? [0, maxC] : ticks(0, maxC, 4);
    for (const v of yt) {
      const y = pad.t + ph - yv(v) * ph;
      ctx.beginPath(); ctx.moveTo(pad.l, Math.round(y) + 0.5); ctx.lineTo(w - pad.r, Math.round(y) + 0.5); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(tickLabel(v), pad.l - 6, y);
    }
    const bw = pw / n;
    const gap = Math.min(2, bw * 0.25);
    ctx.fillStyle = T.blue;
    geo = { bw, pw, ph };
    for (let i = 0; i < n; i++) {
      const v = counts[i];
      if (!v) continue;
      const bh = Math.max(1, yv(v) * ph);
      const x = pad.l + i * bw + gap / 2, y = pad.t + ph - bh, ww = Math.max(1, bw - gap);
      const r = Math.min(4, ww / 2, bh);
      ctx.beginPath();
      ctx.moveTo(x, pad.t + ph);
      ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y);
      ctx.lineTo(x + ww - r, y); ctx.quadraticCurveTo(x + ww, y, x + ww, y + r);
      ctx.lineTo(x + ww, pad.t + ph); ctx.closePath(); ctx.fill();
    }
    // baseline and x ticks
    ctx.strokeStyle = T.ruleStrong;
    ctx.beginPath(); ctx.moveTo(pad.l, pad.t + ph + 0.5); ctx.lineTo(w - pad.r, pad.t + ph + 0.5); ctx.stroke();
    const lo = edges[0], hi = edges[edges.length - 1];
    ctx.fillStyle = T.muted; ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const v of ticks(lo, hi, Math.max(2, Math.floor(pw / 80)))) {
      const x = pad.l + ((v - lo) / Math.max(hi - lo, 1e-12)) * pw;
      ctx.fillText(tickLabel(v), x, pad.t + ph + 6);
    }
    if (xLabel) { ctx.textAlign = "right"; ctx.fillText(xLabel, w - pad.r, pad.t + ph + 18); }
  }
  c.addEventListener("pointermove", (e) => {
    if (!geo) return;
    const r = c.getBoundingClientRect();
    const i = Math.floor((e.clientX - r.left - pad.l) / geo.bw);
    if (i < 0 || i >= counts.length) return hideTip();
    tip(e.clientX, e.clientY, [h("b", int(counts[i])), ` in ${num(edges[i])} – ${num(edges[i + 1])}`]);
  });
  c.addEventListener("pointerleave", hideTip);
  c.redraw = draw;
  requestAnimationFrame(draw);
  observe(c, draw);
  const rows = () => counts.map((v, i) => ({ from: edges[i], to: edges[i + 1], n: v }));
  return frame({ title, picture: c, rows, columns: [
    { key: "from", label: "From", num: true, render: (r) => num(r.from) },
    { key: "to", label: "To", num: true, render: (r) => num(r.to) },
    { key: "n", label: "Count", num: true, render: (r) => int(r.n) }] });
}
