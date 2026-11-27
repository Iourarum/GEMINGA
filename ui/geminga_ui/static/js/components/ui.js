// Small parts every screen uses: toasts, dialogs, popovers, tooltips, tables, tabs, bars.

import { h, icon, clear, onOutside } from "../dom.js";
import { bytes, int, num } from "../format.js";
import { waitJob } from "../api.js";

// ---- toasts ---------------------------------------------------------------------------
let toastHost = null;
export function toast(text, kind = "info", ms = 5000) {
  if (!toastHost) { toastHost = h("div.toasts", { role: "status", "aria-live": "polite" }); document.body.append(toastHost); }
  const el = h(`div.toast.${kind}`, h("div", text), h("button.x", { "aria-label": "Dismiss", onclick: () => el.remove() }, "×"));
  toastHost.append(el);
  if (ms) setTimeout(() => el.remove(), ms);
  return el;
}

// An error the way the interface explains it: a budget refusal says what would fit.
export function errorText(e) {
  if (!e) return "Something went wrong.";
  if (e.name === "AbortError") return null;
  return e.message || String(e);
}

export function showError(e, prefix = "") {
  const t = errorText(e);
  if (t === null) return;
  toast((prefix ? prefix + ": " : "") + t, e && e.status === 409 ? "warn" : "error", 9000);
}

export function errorNote(e) {
  const t = errorText(e);
  if (t === null) return null;
  const budgetish = e && e.status === 409;
  return h(`div.note.${budgetish ? "warn" : "bad"}`, h("p", budgetish ? h("b", "Not within the budget. ") : null, t));
}

// ---- dialogs --------------------------------------------------------------------------
export function dialog({ title, body, actions = [], wide = false, onClose } = {}) {
  const prev = document.activeElement;
  const close = (v) => { back.remove(); document.removeEventListener("keydown", key); if (prev && prev.focus) prev.focus(); onClose && onClose(v); };
  const key = (e) => { if (e.key === "Escape") close(null); };
  const foot = h("footer", actions.map((a) => {
    const b = h(`button.btn${a.primary ? ".primary" : ""}${a.danger ? ".danger" : ""}`, { type: a.submit ? "submit" : "button" }, a.label);
    b.addEventListener("click", async (ev) => {
      if (a.submit) ev.preventDefault();
      if (!a.run) return close(a.value ?? null);
      b.disabled = true;
      try { const v = await a.run(); if (v !== false) close(v); }
      catch (err) { showError(err); }
      finally { b.disabled = false; }
    });
    return b;
  }));
  const box = h(`div.dialog${wide ? ".wide" : ""}`, { role: "dialog", "aria-modal": "true", "aria-label": title },
    h("header", h("h2", title), h("button.btn.quiet.icon", { "aria-label": "Close", onclick: () => close(null) }, icon("close"))),
    h("div.body", body), actions.length ? foot : null);
  const back = h("div.dialog-backdrop", { onclick: (e) => { if (e.target === back) close(null); } }, box);
  document.body.append(back);
  document.addEventListener("keydown", key);
  setTimeout(() => { const f = box.querySelector("input, select, textarea, .btn.primary"); if (f) f.focus(); }, 0);
  return { close, el: box };
}

export function confirm(title, text, label = "Continue", danger = false) {
  return new Promise((resolve) => {
    dialog({ title, body: h("p", text), onClose: (v) => resolve(v === true),
      actions: [{ label: "Cancel", value: false }, { label, primary: !danger, danger, value: true }] });
  });
}

// ---- popovers and menus ---------------------------------------------------------------
export function popover(anchor, content, { align = "start" } = {}) {
  const r = anchor.getBoundingClientRect();
  const el = h("div.popover", content);
  document.body.append(el);
  const w = el.offsetWidth, hgt = el.offsetHeight;
  let left = align === "end" ? r.right - w : r.left;
  left = Math.max(8, Math.min(left, innerWidth - w - 8));
  let top = r.bottom + 6;
  if (top + hgt > innerHeight - 8) top = Math.max(8, r.top - hgt - 6);
  el.style.left = left + "px";
  el.style.top = top + "px";
  const off = onOutside(el, () => close());
  const key = (e) => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", key);
  function close() { el.remove(); off(); document.removeEventListener("keydown", key); }
  return { el, close };
}

export function menu(anchor, items) {
  const p = popover(anchor, h("ul.menu", items.map((it) => h("li",
    h("button", { onclick: () => { p.close(); it.run(); }, disabled: it.disabled }, it.icon ? icon(it.icon) : null, it.label,
      it.sub ? h("span.sub", it.sub) : null)))));
  return p;
}

// ---- tooltips -------------------------------------------------------------------------
let tipEl = null;
export function tip(x, y, content) {
  if (!tipEl) { tipEl = h("div.tip", { role: "tooltip" }); document.body.append(tipEl); }
  clear(tipEl);
  if (content == null) { tipEl.hidden = true; return; }
  tipEl.append(...(Array.isArray(content) ? content : [content]).filter((x) => x !== null && x !== undefined && x !== false));
  tipEl.hidden = false;
  const w = tipEl.offsetWidth, hh = tipEl.offsetHeight;
  let left = x + 14, top = y + 14;
  if (left + w > innerWidth - 8) left = x - w - 14;
  if (top + hh > innerHeight - 8) top = y - hh - 14;
  tipEl.style.left = Math.max(4, left) + "px";
  tipEl.style.top = Math.max(4, top) + "px";
}
export const hideTip = () => tip(0, 0, null);

// ---- tables ---------------------------------------------------------------------------
// columns: [{ key, label, num, mono, render(row), sort(row) }]
export function table(columns, rows, { onRow, selected, empty = "Nothing to show.", sortable = true, caption, maxRows = 2000, rowKey } = {}) {
  let sortKey = null, dir = 1;
  const tbody = h("tbody");
  const head = h("tr", columns.map((c) => {
    const th = h(`th${c.num ? ".num" : ""}${sortable && c.sort !== false ? ".sortable" : ""}`, { scope: "col" }, c.label);
    if (sortable && c.sort !== false) {
      th.setAttribute("aria-sort", "none");
      th.addEventListener("click", () => {
        if (sortKey === c) dir = -dir; else { sortKey = c; dir = c.num ? -1 : 1; }
        head.querySelectorAll("th").forEach((x) => x.setAttribute("aria-sort", "none"));
        th.setAttribute("aria-sort", dir > 0 ? "ascending" : "descending");
        draw();
      });
    }
    return th;
  }));
  function val(c, r) {
    if (typeof c.sort === "function") return c.sort(r);
    const v = r[c.key];
    return v === null || v === undefined ? (c.num ? -Infinity : "") : v;
  }
  function draw() {
    clear(tbody);
    let rs = rows;
    if (sortKey) rs = [...rows].sort((a, b) => { const x = val(sortKey, a), y = val(sortKey, b); return (x > y ? 1 : x < y ? -1 : 0) * dir; });
    if (!rs.length) { tbody.append(h("tr", h("td.muted", { colSpan: columns.length }, empty))); return; }
    for (const r of rs.slice(0, maxRows)) {
      const tr = h("tr", columns.map((c) => {
        const v = c.render ? c.render(r) : r[c.key];
        return h(`td${c.num ? ".num" : ""}${c.mono ? ".mono" : ""}${c.cls ? "." + c.cls : ""}`, v === null || v === undefined ? "—" : v);
      }));
      if (onRow) { tr.classList.add("clickable"); tr.tabIndex = 0; tr.addEventListener("click", () => onRow(r, tr)); tr.addEventListener("keydown", (e) => { if (e.key === "Enter") onRow(r, tr); }); }
      if (selected && selected(r)) tr.classList.add("selected");
      if (rowKey) tr.dataset.key = rowKey(r);
      tbody.append(tr);
    }
  }
  draw();
  const t = h("table.t", caption ? h("caption.sr-only", caption) : null, h("thead", head), tbody);
  const wrap = h("div.table-wrap", t);
  wrap.update = (newRows) => { rows = newRows; draw(); };
  return wrap;
}

// ---- tabs -----------------------------------------------------------------------------
export function tabs(items, onPick, current) {
  const bar = h("div.tabs", { role: "tablist" });
  for (const it of items) {
    const b = h("button", { role: "tab", "aria-selected": String(it.id === current), onclick: () => {
      bar.querySelectorAll("button").forEach((x) => x.setAttribute("aria-selected", "false"));
      b.setAttribute("aria-selected", "true");
      onPick(it.id);
    } }, it.label);
    bar.append(b);
  }
  return bar;
}

export function seg(items, current, onPick, label) {
  const el = h("div.seg", { role: "group", "aria-label": label });
  for (const it of items) {
    const b = h("button", { type: "button", "aria-pressed": String(it.id === current), title: it.title || "" }, it.icon ? icon(it.icon) : null, it.label);
    b.addEventListener("click", () => { el.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", "true"); onPick(it.id); });
    el.append(b);
  }
  return el;
}

// ---- value bars -----------------------------------------------------------------------
export function hbars(rows, { value = (r) => r.value, label = (r) => r.label, fmt = num, onPick, max, color } = {}) {
  const m = max ?? Math.max(1e-12, ...rows.map(value));
  return h("div.hbars", rows.map((r) => {
    const v = value(r);
    const el = h(`div.hbar${onPick ? ".button" : ""}`, { title: `${label(r)}: ${fmt(v)}` },
      h("span.name", label(r)),
      h("span.track", h("span.fill", { style: { width: `${Math.max(0, Math.min(1, v / m)) * 100}%`, background: color ? color(r) : null } })),
      h("span.val", fmt(v)));
    if (onPick) { el.tabIndex = 0; el.addEventListener("click", () => onPick(r)); el.addEventListener("keydown", (e) => { if (e.key === "Enter") onPick(r); }); }
    return el;
  }));
}

// An ordinal/status breakdown: segments in order, each labelled with its count below.
export function ostrip(parts, { total } = {}) {
  const sum = total ?? parts.reduce((a, p) => a + p.n, 0);
  const bar = h("div.ostrip", { role: "img", "aria-label": parts.map((p) => `${p.label} ${p.n}`).join(", ") },
    parts.filter((p) => p.n > 0).map((p) => h(`i${p.hollow ? ".hollow" : ""}`, { style: { flexGrow: p.n, background: p.hollow ? "transparent" : p.color }, title: `${p.label}: ${p.n}` })));
  const legend = h("div.olegend", parts.map((p) => h("span",
    h(`i.swatch${p.hollow ? ".hollow" : ""}`, { style: { background: p.color } }), p.label, h("b", int(p.n)))));
  return h("div", sum ? bar : h("div.ostrip", h("i.hollow", { style: { flexGrow: 1 } })), legend);
}

export function progress(value) {
  const ind = value === null || value === undefined;
  return h(`div.progress${ind ? ".indeterminate" : ""}`, { role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": ind ? null : Math.round(value * 100) },
    h("i", { style: { width: ind ? null : `${Math.round(value * 100)}%` } }));
}

export function kv(pairs, compact = false) {
  return h(`dl.kv${compact ? ".compact" : ""}`, pairs.filter(Boolean).flatMap(([k, v]) => [h("dt", k), h("dd", v === null || v === undefined || v === "" ? "—" : v)]));
}

// Status of a library record: shape + label, never colour alone.
const STATUS_LOOK = {
  open: { color: "var(--ord-5)", icon: "info" },
  described: { color: "var(--ord-4)", icon: "info" },
  searched: { color: "var(--ord-3)", icon: "search" },
  "in-review": { color: "var(--ord-2)", icon: "eye" },
  confirmed: { color: "var(--good)", icon: "check", cls: "good" },
  refuted: { color: "var(--critical)", icon: "cross", cls: "critical" },
  resolved: { color: "var(--ink-2)", icon: "check" },
};
export function statusMark(st) {
  const look = STATUS_LOOK[st] || { color: "var(--muted)", icon: "info" };
  return h(`span.status${look.cls ? "." + look.cls : ""}`, icon(look.icon, 14, { style: `color:${look.color}` }), st);
}
export const STATUS_COLOR = Object.fromEntries(Object.entries(STATUS_LOOK).map(([k, v]) => [k, v.color]));

// The resolution statuses of an inventory, most available first; the last is hollow.
export const RESOLUTION = [
  { id: "local", label: "here", color: "var(--ord-1)" },
  { id: "streamable", label: "streamable", color: "var(--ord-2)" },
  { id: "fetchable", label: "one fetch away", color: "var(--ord-3)" },
  { id: "controlled", label: "needs approval", color: "var(--ord-4)" },
  { id: "manual", label: "by hand", color: "var(--ord-5)" },
  { id: "unresolved", label: "not found", color: "transparent", hollow: true },
];

export function intentTag(intent) {
  // intents are named, never told apart by colour alone
  const colors = { interesting: "var(--red)", "double-check": "var(--serious)", "need-data": "var(--blue)",
    compare: "#8c59bf", candidate: "var(--yellow)", exclude: "var(--muted)" };
  return h("span.chip", h("i.swatch", { style: { background: colors[intent] || "var(--muted)" } }), intent);
}

export function kindChip(kind) { return h("span.chip.kind", kind || "?"); }

export function copyButton(text, label = "Copy") {
  return h("button.btn.small", { onclick: async () => {
    try { await navigator.clipboard.writeText(typeof text === "function" ? text() : text); toast("Copied", "good", 1500); }
    catch { toast("The browser would not copy; select the text instead.", "warn"); }
  } }, icon("copy", 14), label);
}

// Run a job from a button: the button shows progress, the promise gives the result.
export async function runJob(button, start, { onStep, done } = {}) {
  const label = button ? button.textContent : "";
  if (button) { button.disabled = true; }
  try {
    const r = await start();
    const job = r && r.job;
    const finished = await waitJob(job, (j) => {
      if (button && j.progress !== null && j.progress !== undefined) button.textContent = `${label} ${Math.round(j.progress * 100)}%`;
      if (onStep) onStep(j);
    });
    if (done) done(finished ? finished.result : r);
    return finished ? finished.result : r;
  } catch (e) {
    if (e.job && e.job.state === "cancelled") toast("Cancelled", "info");
    else showError(e);
    throw e;
  } finally {
    if (button) { button.disabled = false; button.textContent = label; }
  }
}

export function sizeNote(n) { return bytes(n); }
