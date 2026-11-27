// Look inside: the first or last records of a dataset, the way head and tail show a text file —
// cells and genes for a single-cell file, spots and the tissue for a spatial one, rows for a
// table, reads for a FASTQ. A path under your folders, a URL, or an accession.

import { h, icon, mount } from "../dom.js";
import { api } from "../api.js";
import { go } from "../router.js";
import { errorNote, runJob, copyButton } from "../components/ui.js";
import { peekView, peekHref } from "../components/peekview.js";
import { setScreenCommands, typing } from "../actions.js";

const SIZES = [5, 10, 20, 50, 100, 200];
const RECENT_KEY = "geminga-peek-recent";

function recent() {
  try { return JSON.parse(localStorage.getItem(RECENT_KEY) || "[]").slice(0, 8); } catch { return []; }
}
function remember(path) {
  try {
    const list = [path, ...recent().filter((p) => p !== path)].slice(0, 8);
    localStorage.setItem(RECENT_KEY, JSON.stringify(list));
  } catch { /* a private window: nothing kept */ }
}

const isRemote = (t) => t.includes("://") || /^(SRR|ERR|DRR|SRX|ERX|DRX|SRP|ERP|DRP|SRS|ERS|PRJNA|PRJEB|PRJDB|GSE|GSM|E-MTAB|E-GEOD|CNP|CNX|CNR|CNS)[\w-]+$/i.test(t);

export async function render(root, r) {
  let state = { path: "", end: "head", n: 10, part: "" };
  const input = h("input.input.mono", { type: "text", placeholder: "a file or folder under your folders, an https:// or ftp:// link, or an accession (SRR…, GSE…)",
    "aria-label": "What to look inside", autocomplete: "off", spellcheck: false });
  const endSeg = h("div.seg", { role: "group", "aria-label": "Which end" });
  const ends = [["head", "Head", "The first records"], ["tail", "Tail", "The last records"]].map(([id, label, title]) => {
    const b = h("button", { type: "button", title, "aria-pressed": "false" }, label);
    b.addEventListener("click", () => { state.end = id; look(); });
    endSeg.append(b);
    return [id, b];
  });
  const nSel = h("select.select", { "aria-label": "How many records" }, SIZES.map((v) => h("option", { value: v }, `${v} records`)));
  nSel.addEventListener("change", () => { state.n = Number(nSel.value); look(); });
  const go_ = h("button.btn.primary", { type: "submit" }, icon("eye", 15), "Look inside");
  const out = h("div.peek-out");
  const form = h("form.peek-form", { onsubmit: (e) => { e.preventDefault(); state.path = input.value.trim(); state.part = ""; look(); } },
    h("div.grow", input), endSeg, nSel, go_);

  mount(root, h("section.screen.wide",
    h("div.screen-head", h("h1", "Look inside"),
      h("p.sub", "The first or last records of a dataset, the way head and tail show a text file — shaped to what it is. Only what is shown is read.")),
    form, out));

  function drawControls() {
    input.value = state.path;
    for (const [id, b] of ends) b.setAttribute("aria-pressed", String(id === state.end));
    nSel.value = String(state.n);
  }

  function empty() {
    const list = recent();
    mount(out, h("div.peek-empty.stack",
      h("p", "Give a path, a link or an accession, or pick a file on the ", h("a", { href: "#/open" }, "Open"), " screen and choose Look inside."),
      h("p.small.muted", "It reads single-cell files (h5ad, 10x HDF5 with CITE-seq antibodies, h5mu, Loom, h5Seurat), spatial data (Stereo-seq GEF and GEM, Visium and Visium HD, Xenium, CosMx, MERFISH, SpatialData), tables, reads, variants, alignments, images and scans."),
      list.length ? h("div", h("h3", "Looked inside lately"), h("ul.peek-recent", list.map((p) => h("li", h("a.mono", { href: peekHref(p) }, p))))) : null));
  }

  let seq = 0;
  async function look() {
    drawControls();
    if (!state.path) { empty(); return; }
    const q = new URLSearchParams({ path: state.path });
    if (state.end !== "head") q.set("end", state.end);
    if (state.n !== 10) q.set("n", String(state.n));
    if (state.part) q.set("part", state.part);
    history.replaceState(null, "", `#/peek?${q.toString()}`);
    const mine = ++seq;
    mount(out, h("p.muted", isRemote(state.path) ? "Reading it where it sits…" : "Reading…"));
    try {
      const d = await runJob(go_, () => api.get("/api/peek", { path: state.path, end: state.end, n: state.n, part: state.part || undefined }));
      if (mine !== seq) return;
      remember(state.path);
      const acts = h("div.row",
        d.openable && !d.remote ? h("button.btn", { onclick: async () => {
          const { openTarget } = await import("./open.js");
          openTarget(d.path, { kind: d.open_kind });
        } }, icon("open", 14), "Open as a dataset") : null,
        d.remote && !state.path.includes("://") ? h("a.btn", { href: `#/fetch?q=${encodeURIComponent(state.path)}` }, icon("fetch", 14), "Fetch") : null,
        copyButton(d.url || d.path, "Copy path"));
      mount(out, peekView(d, {
        onPart: (p) => { state.part = p; look(); },
        onPath: (p) => { state = { ...state, path: p, part: "" }; look(); },
        actions: acts,
      }));
    } catch (e) {
      if (mine !== seq) return;
      mount(out, errorNote(e), e.status === 413 && state.end === "tail"
        ? h("p", h("button.btn", { onclick: () => { state.end = "head"; look(); } }, "Look at its head instead")) : null);
    }
  }

  function onKey(e) {
    if (typing(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (document.querySelector(".dialog-backdrop, .palette-backdrop")) return;
    if (e.key === "h" && state.path) { e.preventDefault(); state.end = "head"; look(); }
    else if (e.key === "t" && state.path) { e.preventDefault(); state.end = "tail"; look(); }
    else if ((e.key === "+" || e.key === "=") && state.path) { e.preventDefault(); const i = SIZES.indexOf(state.n); state.n = SIZES[Math.min(SIZES.length - 1, i + 1)]; look(); }
    else if (e.key === "-" && state.path) { e.preventDefault(); const i = SIZES.indexOf(state.n); state.n = SIZES[Math.max(0, i - 1)]; look(); }
  }
  document.addEventListener("keydown", onKey);
  const clearCmds = setScreenCommands("Look inside", [
    { id: "peek-head", title: "The first records", keys: "H", icon: "up", run: () => { state.end = "head"; look(); } },
    { id: "peek-tail", title: "The last records", keys: "T", icon: "rows", run: () => { state.end = "tail"; look(); } },
    { id: "peek-more", title: "More records", keys: "+", icon: "plus", run: () => { const i = SIZES.indexOf(state.n); state.n = SIZES[Math.min(SIZES.length - 1, i + 1)]; look(); } },
    { id: "peek-less", title: "Fewer records", keys: "-", icon: "dots", run: () => { const i = SIZES.indexOf(state.n); state.n = SIZES[Math.max(0, i - 1)]; look(); } },
  ]);

  function fromQuery(query) {
    state = { path: query.path || "", end: query.end === "tail" ? "tail" : "head",
      n: SIZES.includes(Number(query.n)) ? Number(query.n) : 10, part: query.part || "" };
  }
  fromQuery(r.query || {});
  if (!state.path) input.focus();
  look();
  return {
    update: (nr) => { const q = nr.query || {}; if ((q.path || "") !== state.path || (q.end || "head") !== state.end || (q.part || "") !== state.part) { fromQuery(q); look(); } },
    cleanup: () => { clearCmds(); document.removeEventListener("keydown", onKey); seq++; },
  };
}

export function lookInside(path, end = "head") { go(peekHref(path, { end }).slice(1)); }
