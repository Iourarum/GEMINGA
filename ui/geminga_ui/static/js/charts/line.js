// Lines over a shared x: 2px strokes, a crosshair and tooltip, a legend for two or more.

import { h } from "../dom.js";
import { canvas, fit, theme, ticks, tickLabel, frame, observe, css } from "./chart.js";
import { tip, hideTip } from "../components/ui.js";
import { num } from "../format.js";

const SERIES = ["--seq-450", "--serious", "--good"];   // first three categorical-safe looks

// onPick(x): a click on the chart picks the x under the pointer (to go there).
export function lines({ x, series }, { title, xLabel = "", height = 180, yLabel = "", onPick } = {}) {
  const names = Object.keys(series);
  const c = canvas(height);
  const pad = { l: 46, r: 12, t: 10, b: 30 };
  let geo = null, hover = null;
  function draw() {
    const { ctx, w, h: H } = fit(c);
    const T = theme();
    ctx.clearRect(0, 0, w, H);
    if (!x.length) return;
    let lo = Infinity, hi = -Infinity;
    for (const n of names) for (const v of series[n]) if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (!(hi > lo)) { hi = lo + 1; }
    if (lo > 0 && lo < hi * 0.3) lo = 0;
    const x0 = x[0], x1 = x[x.length - 1];
    const pw = w - pad.l - pad.r, ph = H - pad.t - pad.b;
    const X = (v) => pad.l + ((v - x0) / Math.max(x1 - x0, 1e-12)) * pw;
    const Y = (v) => pad.t + ph - ((v - lo) / (hi - lo)) * ph;
    geo = { X, Y, pw, x0, x1 };
    ctx.font = `11px ${T.font}`; ctx.strokeStyle = T.rule; ctx.fillStyle = T.muted; ctx.lineWidth = 1;
    for (const v of ticks(lo, hi, 4)) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(tickLabel(v), pad.l - 6, y);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const v of ticks(x0, x1, Math.max(2, Math.floor(pw / 90)))) ctx.fillText(tickLabel(v), X(v), pad.t + ph + 6);
    if (xLabel) { ctx.textAlign = "right"; ctx.fillText(xLabel, w - pad.r, pad.t + ph + 18); }
    if (yLabel) { ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText(yLabel, 2, 0); }
    names.forEach((n, k) => {
      ctx.strokeStyle = css(SERIES[k % SERIES.length]);
      ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.beginPath();
      let pen = false;
      series[n].forEach((v, i) => {
        if (!Number.isFinite(v)) { pen = false; return; }
        const px = X(x[i]), py = Y(v);
        if (!pen) { ctx.moveTo(px, py); pen = true; } else ctx.lineTo(px, py);
      });
      ctx.stroke();
    });
    if (hover !== null) {
      const px = X(x[hover]);
      ctx.strokeStyle = T.ink2; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.round(px) + 0.5, pad.t); ctx.lineTo(Math.round(px) + 0.5, pad.t + ph); ctx.stroke();
      names.forEach((n, k) => {
        const v = series[n][hover];
        if (!Number.isFinite(v)) return;
        ctx.fillStyle = css(SERIES[k % SERIES.length]);
        ctx.strokeStyle = T.paper; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(px, Y(v), 4, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      });
    }
  }
  c.addEventListener("pointermove", (e) => {
    if (!geo) return;
    const r = c.getBoundingClientRect();
    const xv = geo.x0 + ((e.clientX - r.left - pad.l) / geo.pw) * (geo.x1 - geo.x0);
    let best = 0, bd = Infinity;
    for (let i = 0; i < x.length; i++) { const d = Math.abs(x[i] - xv); if (d < bd) { bd = d; best = i; } }
    hover = best; draw();
    tip(e.clientX, e.clientY, [h("b", `${xLabel || "x"} ${num(x[best])}`), ...names.flatMap((n) => [h("br"), `${n}: ${num(series[n][best])}`])]);
  });
  c.addEventListener("pointerleave", () => { hover = null; draw(); hideTip(); });
  if (onPick) {
    c.style.cursor = "pointer";
    c.addEventListener("click", () => { if (hover !== null) { hideTip(); onPick(x[hover]); } });
  }
  c.redraw = draw;
  requestAnimationFrame(draw);
  observe(c, draw);
  const legend = names.length >= 2 ? h("div.legend", names.map((n, k) => h("span", h("i.swatch", { style: { background: css(SERIES[k % SERIES.length]) } }), n))) : null;
  const rows = () => x.map((xv, i) => ({ x: xv, ...Object.fromEntries(names.map((n) => [n, series[n][i]])) }));
  return frame({ title, picture: c, legend, rows, columns: [{ key: "x", label: xLabel || "x", num: true, render: (r) => num(r.x) },
    ...names.map((n) => ({ key: n, label: n, num: true, render: (r) => num(r[n]) }))] });
}
