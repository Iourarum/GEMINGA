// The palette: one box that finds anything — an open dataset, a file under the roots, a place
// you bookmarked, a region in the library, a gene on an open map, a dataset you looked at last
// month, a command of the screen on show — and goes there. Ctrl K (⌘K) or / opens it.
//
// The server ranks what it holds (/api/find); the palette ranks its own commands and typed
// intents with the same rules (matchScore, the twin of navigation.match_score), and shows the
// groups in order of their best match.

import { h, icon, mount, clear } from "../dom.js";
import { api } from "../api.js";
import { datasets } from "../state.js";
import { go } from "../router.js";
import { commands, intents } from "../actions.js";
import { goPlace, openAndGo, reopen, regionPlace, recentPlaces, TAB } from "../nav.js";
import { bytes, ago } from "../format.js";
import { showError } from "./ui.js";
import { convertDialog, convertible } from "./convert.js";

// ---- ranking: the same rules as the server's --------------------------------------------
function wordScore(w, t, subsequence) {
  const i = t.indexOf(w);
  if (i === 0) return w.length === t.length ? 100 : 80;
  if (i > 0) return /[a-z0-9]/i.test(t[i - 1]) ? 40 : 60;
  if (!subsequence || w.length < 2) return 0;
  let j = 0, gaps = 0, last = -2;
  for (let k = 0; k < t.length; k++) {
    if (t[k] === w[j]) {
      if (last >= 0 && k !== last + 1) gaps++;
      last = k; j++;
      if (j === w.length) return Math.max(4, 24 - 4 * gaps);
    }
  }
  return 0;
}

export function matchScore(query, title, ...more) {
  const words = String(query || "").toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return 1;
  const t = String(title || "").toLowerCase();
  const rest = more.filter(Boolean).map((m) => String(m).toLowerCase());
  let total = 0;
  for (const w of words) {
    let best = wordScore(w, t, true);
    for (const m of rest) { if (best >= 60) break; best = Math.max(best, 0.6 * wordScore(w, m, false)); }
    if (best <= 0) return 0;
    total += best;
  }
  return total - Math.min(t.length, 80) * 0.05;
}

// ---- what the palette shows ---------------------------------------------------------------
const GROUP = {
  intent: "Do", command: "Commands", dataset: "Open now", place: "Recent places", bookmark: "Bookmarks",
  gene: "Genes on open maps", region: "Regions", record: "Library records", trail: "Looked at before",
  catalog: "Catalog", file: "Files under your folders",
};
const FAMILY_ICON = { map: "map", rows: "rows", image: "image", volume: "volume", sequence: "sequence" };
const ACCESSION = /^(GSE|GSM|GDS|SRR|SRX|SRP|SRS|ERR|ERX|ERP|DRR|DRX|PRJNA|PRJEB|PRJDB|SAMN|SAMEA|E-MTAB-|E-GEOD-|PXD|CNP|HRA|EGAS|EGAD|phs)\d/i;

function iconFor(it) {
  if (it.icon) return it.icon;
  if (it.type === "gene") return "gene";
  if (it.type === "bookmark" || it.type === "place") return "pin";
  if (it.type === "record") return "library";
  if (it.type === "trail") return "journal";
  if (it.type === "catalog") return "catalog";
  return FAMILY_ICON[it.family] || (it.type === "command" ? "dots" : "file");
}

function globalIntents(q) {
  const out = [];
  let t = q.trim();
  if (!t) return out;
  // "head <path>", "tail <path>", "peek <path>": look inside it
  const pm = /^(head|tail|peek)\s+(.+)$/i.exec(t);
  if (pm) {
    const end = pm[1].toLowerCase() === "tail" ? "tail" : "head";
    const target = pm[2].trim();
    out.push({ title: `${end === "tail" ? "The last" : "The first"} records of ${target}`, sub: "Look inside: shaped to what it is", icon: "eye",
      run: () => go(`/peek?path=${encodeURIComponent(target)}${end === "tail" ? "&end=tail" : ""}`) });
    return out;
  }
  if (t.includes("://") || /^([~/]|[A-Za-z]:\\)/.test(t)) {
    out.push({ title: `Look inside ${t}`, sub: t.includes("://") ? "its first records, read where it sits" : "its first records", icon: "eye",
      run: () => go(`/peek?path=${encodeURIComponent(t)}`) });
  }
  if (t.includes("://")) {
    out.push({ title: `Open ${t}`, sub: "a GEF or Parquet on a server", icon: "external", run: () => openFile(t) });
  } else if (/^([~/]|[A-Za-z]:\\)/.test(t)) {
    out.push({ title: `Open ${t}`, sub: "a path on the server", icon: "open", run: () => openFile(t) });
  } else if (/^[A-Za-z0-9][\w.-]*\/[\w.-]+$/.test(t)) {
    out.push({ title: `Open ${t} from the Hub`, sub: "a Hugging Face dataset id", icon: "external", run: () => openFile(t) });
  }
  const accs = t.split(/[\s,;]+/).filter((x) => ACCESSION.test(x));
  if (accs.length) out.push({ title: `Price the routes to ${accs.join(", ")}`, sub: "Fetch: every mirror, priced before anything moves", icon: "fetch", run: () => go(`/fetch?q=${encodeURIComponent(accs.join(" "))}`) });
  return out;
}

async function openFile(target, kind) {
  const { openTarget } = await import("../screens/open.js");
  openTarget(target, { kind });
}

// What choosing a result does.
async function activate(it) {
  try {
    if (it.run) return await it.run();
    switch (it.type) {
      case "dataset": case "gene": location.hash = it.href; return;
      case "record": location.hash = it.href; return;
      case "bookmark":
        if (it.open_as) return goPlace(it.open_as, it.family, it.place);
        return await openAndGo(it.path, it.family, it.place);
      case "region": {
        const place = regionPlace(it, it.family);
        if (it.open_as) return goPlace(it.open_as, it.family, place);
        if (it.path) return await openAndGo(it.path, it.family, place);
        location.hash = it.href; return;
      }
      case "place": {
        const open = (datasets.get() || []).find((d) => (it.key && d.key === it.key) || d.target === it.target);
        if (open) return goPlace(open.id, it.family, it.place);
        return await openAndGo(it.target, it.family, it.place);
      }
      case "trail": return await reopen({ key: it.key, path: it.path, family: it.family });
      case "catalog":
        if (it.open_as) { location.hash = `#/d/${it.open_as}`; return; }
        if (it.exists && it.family) return openFile(it.path);
        go("/catalog"); return;
      case "file":
        if (it.openable) return openFile(it.path, it.kind);
        if (convertible(it.path)) { await convertDialog(it.path); return; }
        go(`/open?path=${encodeURIComponent(it.sub || "")}`); return;
      default: if (it.href) location.hash = it.href;
    }
  } catch (e) { showError(e); }
}

// ---- the box ------------------------------------------------------------------------------
let openNow = null;

export function openPalette(initial = "") {
  if (openNow) { openNow.input.focus(); openNow.input.select(); return openNow; }
  const prev = document.activeElement;
  const input = h("input.palette-input", { type: "text", value: initial, placeholder: "Find a dataset, a file, a place, a region, a gene, a command…",
    "aria-label": "Find anything", role: "combobox", "aria-expanded": "true", "aria-controls": "palette-list", autocomplete: "off", spellcheck: false });
  const list = h("div.palette-list", { id: "palette-list", role: "listbox", "aria-label": "Results" });
  const foot = h("div.palette-foot", h("span", h("kbd", "↑"), h("kbd", "↓"), " choose"), h("span", h("kbd", "Enter"), " go"),
    h("span", h("kbd", "Tab"), " next group"), h("span", h("kbd", "Esc"), " close"), h("span.palette-status"));
  const box = h("div.palette", { role: "dialog", "aria-modal": "true", "aria-label": "Find anything" },
    h("div.palette-head", icon("search", 18), input), list, foot);
  const back = h("div.palette-backdrop", { onpointerdown: (e) => { if (e.target === back) close(); } }, box);
  document.body.append(back);

  let items = [], sel = 0, server = { results: [], counts: {}, index: null }, ctl = null, seq = 0;

  function close() {
    if (!openNow) return;
    openNow = null;
    if (ctl) ctl.abort();
    back.remove();
    document.removeEventListener("keydown", key, true);
    if (prev && prev.focus && document.contains(prev)) prev.focus({ preventScroll: true });
  }

  function local(q) {
    const out = [];
    for (const c of [...intents(q), ...globalIntents(q)]) out.push({ ...c, type: "intent", score: 1000 });
    const open = datasets.get() || [];
    if (!q) {
      for (const p of recentPlaces(6)) {
        const d = open.find((x) => (p.key && x.key === p.key) || x.target === p.target);
        out.push({ type: "place", title: p.name || p.target, sub: `${d ? "open, " : ""}last here ${ago(p.t)}`,
          family: p.family, key: p.key, target: p.target, place: p.place, score: 30 - out.length });
      }
    }
    for (const c of commands()) {
      const sc = q ? matchScore(q, c.title, c.sub, c.group) : 0.5;
      if (sc > 0) out.push({ ...c, type: "command", score: sc + (c.group && c.group !== "Everywhere" ? 4 : 0) - (q ? 0 : 20) });
    }
    return out;
  }

  function merge(q) {
    // the server's answer to another query (the one before this keystroke) is not shown
    const fresh = server.q === q.trim() ? server.results || [] : [];
    const all = [...local(q), ...fresh];
    const groups = new Map();
    for (const it of all) {
      const g = it.type === "command" ? (it.group || "Commands") : (GROUP[it.type] || it.type);
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(it);
    }
    const ordered = [...groups.entries()].map(([g, xs]) => {
      xs.sort((a, b) => (b.score || 0) - (a.score || 0));
      const cap = q ? (g === "Files under your folders" ? 8 : 6) : 8;
      return { g, xs: xs.slice(0, cap), best: g === "Do" ? 1e9 : Math.max(...xs.map((x) => x.score || 0)) };
    }).sort((a, b) => b.best - a.best);
    items = [];
    clear(list);
    for (const { g, xs } of ordered) {
      list.append(h("div.palette-group", { role: "presentation" }, g));
      for (const it of xs) {
        const i = items.length;
        items.push(it);
        const right = it.keys ? h("span.palette-keys", it.keys.split(" ").map((k) => h("kbd", k)))
          : it.type === "file" && !it.openable && convertible(it.path) ? h("span.small.muted", { title: "Enter writes it as Parquet beside it, then opens that" }, "converts to Parquet")
            : it.kind ? h("span.chip.kind", it.kind) : it.size ? h("span.small.muted", bytes(it.size)) : null;
        const row = h("div.palette-item", { role: "option", id: `pal-${i}`, "aria-selected": "false",
          onpointermove: () => { if (sel !== i) { sel = i; mark(); } }, onclick: () => choose(i) },
          h("span.palette-icon", icon(iconFor(it), 16)),
          h("span.palette-text", h("span.palette-title", highlight(it.title, q)), it.sub ? h("span.palette-sub", it.sub) : null),
          it.state && it.state !== "open" ? h("span.small.muted", it.state) : null,
          right);
        list.append(row);
      }
    }
    if (!items.length) {
      const idx = server.index;
      const waiting = server.q !== q.trim();
      list.append(h("div.palette-empty", waiting ? "Looking…" : q ? `Nothing matches “${q}”.` : "Type to find a dataset, a file, a place, a region or a gene.",
        idx && idx.state === "scanning" ? " The folders are still being indexed; files will appear as it finishes." : null));
    }
    sel = Math.min(sel, Math.max(items.length - 1, 0));
    mark();
    const st = foot.querySelector(".palette-status");
    const idx = server.index;
    st.textContent = idx ? (idx.state === "scanning" ? "indexing your folders…" : idx.files ? `${idx.files.toLocaleString()} files indexed` : "") : "";
  }

  function highlight(text, q) {
    const t = String(text || "");
    const w = String(q || "").trim().toLowerCase().split(/\s+/)[0];
    if (!w) return t;
    const i = t.toLowerCase().indexOf(w);
    if (i < 0) return t;
    return [t.slice(0, i), h("b", t.slice(i, i + w.length)), t.slice(i + w.length)];
  }

  function mark() {
    list.querySelectorAll(".palette-item").forEach((el, i) => el.setAttribute("aria-selected", String(i === sel)));
    const el = list.querySelector(`#pal-${sel}`);
    if (el) { el.scrollIntoView({ block: "nearest" }); input.setAttribute("aria-activedescendant", el.id); }
  }

  function choose(i) {
    const it = items[i];
    if (!it) return;
    close();
    activate(it);
  }

  let timer = null;
  function query() {
    const q = input.value;
    merge(q);
    clearTimeout(timer);
    timer = setTimeout(async () => {
      if (ctl) ctl.abort();
      ctl = new AbortController();
      const mine = ++seq;
      try {
        const r = await api.get("/api/find", { q: q.trim(), limit: 60 }, { signal: ctl.signal });
        if (mine !== seq || !openNow) return;
        server = r;
        merge(q);
      } catch (e) { if (e.name !== "AbortError") { /* the local half still answers */ } }
    }, q.trim() ? 90 : 0);
  }
  input.addEventListener("input", () => { sel = 0; query(); });

  function key(e) {
    if (!openNow) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); return; }
    if (e.key === "ArrowDown") { e.preventDefault(); sel = Math.min(items.length - 1, sel + 1); mark(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); sel = Math.max(0, sel - 1); mark(); }
    else if (e.key === "PageDown") { e.preventDefault(); sel = Math.min(items.length - 1, sel + 8); mark(); }
    else if (e.key === "PageUp") { e.preventDefault(); sel = Math.max(0, sel - 8); mark(); }
    else if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); choose(sel); }
    else if (e.key === "Tab") {
      e.preventDefault();
      // to the first item of the next (or previous) group
      const starts = [];
      let prevGroup = null;
      [...list.children].forEach((el) => {
        if (el.classList.contains("palette-group")) prevGroup = el;
        else if (el.classList.contains("palette-item") && prevGroup) { starts.push(Number(el.id.slice(4))); prevGroup = null; }
      });
      if (!starts.length) return;
      const cur = starts.filter((s) => s <= sel).length - 1;
      const next = e.shiftKey ? (cur - 1 + starts.length) % starts.length : (cur + 1) % starts.length;
      sel = starts[next];
      mark();
    }
  }
  document.addEventListener("keydown", key, true);
  openNow = { input, close };
  query();
  input.focus();
  if (initial) input.setSelectionRange(initial.length, initial.length);   // typing goes on from it
  else input.select();
  return openNow;
}

export function paletteOpen() { return !!openNow; }

// Moving elsewhere (Back, a link) closes it: it belongs to the screen it was opened on.
export function closePalette() { if (openNow) openNow.close(); }

export { TAB };
