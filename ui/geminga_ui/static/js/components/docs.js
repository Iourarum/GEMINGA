// The guides that ship with the interface: loading them, turning their links and pictures into
// ones that work here, cutting one section out, and the Help drawer that shows the section for
// the screen you are on.

import { h, icon, mount } from "../dom.js";
import { markdown, slug } from "./markdown.js";
import { active, datasets } from "../state.js";

const BASE = "docs/";
let indexP = null;
const pages = new Map();                  // id -> Promise<text>

export function docsIndex() {
  if (!indexP) indexP = fetch(`${BASE}index.json`).then((r) => { if (!r.ok) throw new Error("The guides are not installed with this copy of the interface."); return r.json(); });
  indexP.catch(() => { indexP = null; });
  return indexP;
}

export function docsPage(id) {
  if (!pages.has(id)) {
    const p = fetch(`${BASE}${encodeURIComponent(id)}.md`).then((r) => { if (!r.ok) throw new Error(`There is no guide called ${id}.`); return r.text(); });
    p.catch(() => pages.delete(id));
    pages.set(id, p);
  }
  return pages.get(id);
}

export const docHref = (page, anchor) => `#/docs/${page}${anchor ? `?h=${encodeURIComponent(anchor)}` : ""}`;

// Which screen is explained where: [guide, heading id, what the drawer calls it].
const HELP = [
  [/^\/$/, "ui", "your-datasets-as-a-sky", "Home"],
  [/^\/datasets/, "ui", "pictures-of-datasets", "Datasets"],
  [/^\/workspace/, "ui", "open-datasets-twenty-fifty-a-hundred", "Open datasets"],
  [/^\/open/, "start", "2-open-one", "Opening a dataset"],
  [/^\/peek/, "ui", "look-inside", "Look inside"],
  [/^\/compare/, "ui", "getting-around", "Getting around"],
  [/^\/study/, "ui", "timepoints-aligned", "Studies of scans"],
  [/^\/console/, "ui", "the-console", "The Console"],
  [/^\/journal/, "datasets", "where-exactly-a-dataset-was-accessed", "The journal"],
  [/^\/library/, "ui", "getting-around", "Getting around"],
  [/^\/catalog/, "ui", "the-catalog-and-setting-one-up", "The catalog"],
  [/^\/inventory/, "ui", "an-inventory-from-a-sheet", "An inventory"],
  [/^\/fetch/, "ui", "fetching-and-ibm-aspera", "Fetching"],
  [/^\/(gpu|jobs|settings)/, "ui", "the-ceiling-and-the-slices", "The ceiling and the slices"],
];
const BY_FAMILY = { map: ["ui", "the-map", "The map"], volume: ["ui", "volumes-in-scanner-space", "Volumes"],
  rows: ["ui", "look-inside", "Tables and cells"], image: ["ui", "pictures-of-datasets", "Images"], sequence: ["ui", "look-inside", "Reads"] };
export const HELP_TOPICS = [...HELP.map((x) => x.slice(1)), ...Object.values(BY_FAMILY), ["ui", "the-trail-where-you-were-with-notes", "The trail"]];

export function helpFor(path) {
  if (/^\/d\/[^/]+\/trail/.test(path)) return ["ui", "the-trail-where-you-were-with-notes", "The trail"];
  if (path.startsWith("/d/")) {
    const d = (datasets.get() || []).find((x) => x.id === active.get());
    return (d && BY_FAMILY[d.family]) || ["ui", "getting-around", "Getting around"];
  }
  for (const [re, ...rest] of HELP) if (re.test(path)) return rest;
  return ["start", "", "Start here"];
}

// One section of a guide: from the heading with this id to the next heading of its level or above.
export function section(text, anchor) {
  if (!anchor) return text;
  const lines = text.split("\n");
  let start = -1, level = 0, fence = false;
  for (let i = 0; i < lines.length; i++) {
    if (/^\s*(```|~~~)/.test(lines[i])) fence = !fence;
    if (fence) continue;
    const m = /^(#{1,6})\s+(.*?)\s*#*\s*$/.exec(lines[i]);
    if (!m) continue;
    if (start < 0) { if (slug(m[2]) === anchor) { start = i; level = m[1].length; } }
    else if (m[1].length <= level) return lines.slice(start, i).join("\n");
  }
  return start < 0 ? null : lines.slice(start).join("\n");
}

// The options that make a guide's links and pictures work inside the interface.
export function docOptions(page, known, extra = {}) {
  return {
    image: (src, alt) => {
      if (!src.startsWith("_static/")) return null;
      const url = `${BASE}img/${src.slice(8)}`;
      return h("a.md-img", { href: url, target: "_blank", rel: "noopener", title: "Open the picture at full size" }, h("img", { src: url, alt: alt || "", loading: "lazy" }));
    },
    link: (href, kids) => {
      if (href.startsWith("#")) return h("a", { href: docHref(page, href.slice(1)) }, ...kids);
      if (href.startsWith("_static/")) return h("a", { href: `${BASE}img/${href.slice(8)}`, target: "_blank", rel: "noopener" }, ...kids);
      const m = /^([\w-]+)\.md(?:#(.*))?$/.exec(href);
      if (m && known.has(m[1])) return h("a", { href: docHref(m[1], m[2] || "") }, ...kids);
      return h("span", { title: m ? "A page of the full documentation, not shipped with the interface" : href }, ...kids);
    },
    ...extra,
  };
}

// Every code block gets a Copy button; nothing else on the page changes.
export function copyButtons(root) {
  for (const pre of root.querySelectorAll("pre")) {
    if (pre.parentElement.classList.contains("md-code")) continue;
    const btn = h("button.btn.small.quiet.md-copy", { type: "button", "aria-label": "Copy the code" }, "Copy");
    btn.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(pre.textContent); btn.textContent = "Copied"; }
      catch { btn.textContent = "Select and copy"; }
      setTimeout(() => { btn.textContent = "Copy"; }, 1600);
    });
    const wrap = h("div.md-code");
    pre.replaceWith(wrap);
    wrap.append(pre, btn);
  }
}

// ---- the Help drawer ------------------------------------------------------------------------
let drawer = null;
export function closeHelp() { if (drawer) { drawer.close(); } }
export const helpOpen = () => !!drawer;

export async function openHelp(path) {
  if (drawer) { drawer.close(); return; }
  const [page, anchor, title] = helpFor(path || "/");
  const prev = document.activeElement;
  const body = h("div.help-body", h("p.muted", "Reading the guide…"));
  const el = h("aside.help-drawer", { role: "complementary", "aria-label": `Help: ${title}`, tabIndex: -1 },
    h("header", h("div", h("span.small.muted", "Help for this screen"), h("h2", title)),
      h("button.btn.quiet.icon", { "aria-label": "Close help", onclick: () => drawer.close() }, icon("close"))),
    body,
    h("footer", h("a.btn.small.primary", { href: docHref(page, anchor), onclick: () => drawer.close() }, "Open in Docs"),
      h("a.btn.small", { href: docHref("start"), onclick: () => drawer.close() }, "Start here"),
      h("span.small.muted", "F1 opens and closes this")));
  const key = (e) => { if (e.key === "Escape") { e.stopPropagation(); drawer.close(); } };
  drawer = { close: () => { el.remove(); document.removeEventListener("keydown", key, true); drawer = null; if (prev && prev.focus) prev.focus(); } };
  document.body.append(el);
  document.addEventListener("keydown", key, true);
  el.focus();
  try {
    const [ix, text] = await Promise.all([docsIndex(), docsPage(page)]);
    if (!drawer) return;
    const known = new Set(ix.pages.map((p) => p.id));
    const part = section(text, anchor) ?? text;
    const md = markdown(part, docOptions(page, known, { headings: { offset: 1, prefix: "help-" } }));
    const first = md.querySelector("h2, h3");
    if (first && anchor) first.remove();                    // the drawer's own title says it
    mount(body, md);
    copyButtons(body);
    body.addEventListener("click", (e) => { if (e.target.closest("a[href^='#/']")) drawer && drawer.close(); });
  } catch (e) { mount(body, h("p.note.bad", String(e.message || e))); }
}
