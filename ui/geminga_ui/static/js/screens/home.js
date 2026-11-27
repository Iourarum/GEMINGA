// Home: your datasets as a sky, the workspace ceiling, what is open, and where you were — the
// last shown by what each dataset looks like.

import { h, icon, mount, clear } from "../dom.js";
import { api, on, waitJob } from "../api.js";
import { datasets, hello, jobs, refreshDatasets } from "../state.js";
import { bytes, int, ago, basename, win } from "../format.js";
import { budgetStrip } from "../components/budget-strip.js";
import { table, kindChip, showError, toast, progress, confirm, errorNote } from "../components/ui.js";
import { openTarget } from "./open.js";
import { go } from "../router.js";
import { reopen, goPlace, recallByKey } from "../nav.js";
import { openPalette } from "../components/palette.js";
import { sky, skyLegend } from "../components/sky.js";
import { plate } from "../components/plate.js";
import { peekHref } from "../components/peekview.js";
import { startTour, tourSeen } from "../components/tour.js";
import { firstFolder, noFolders } from "../components/firstfolder.js";

// What people come to do, in their words, each one click from Home.
const TASKS = [
  { icon: "open", title: "Open a dataset", text: "a file, a folder, a web address", run: () => openPalette() },
  { icon: "grid", title: "See what I have", text: "everything under your folders, by type", href: "#/datasets" },
  { icon: "history", title: "Go back to where I was", text: "each dataset at its last window", run: () => { const el = document.getElementById("home-recent"); if (el) el.scrollIntoView({ behavior: "smooth", block: "start" }); } },
  { icon: "layers", title: "Work on many at once", text: "twenty or a hundred open, taking turns", href: "#/workspace" },
  { icon: "catalog", title: "Catalog my folders", text: "what every file says it holds", href: "#/catalog?tab=setup" },
  { icon: "console", title: "Ask a model", text: "for datasets, or about yours", href: "#/console" },
  { icon: "book", title: "Learn the interface", text: "ten minutes, eight steps", href: "#/docs/start" },
];

export async function render(root) {
  const hh = hello.get() || {};
  const strip = budgetStrip({ hero: true });
  const openBox = quickOpen();
  const openList = h("div");
  const recent = h("div");
  const running = h("div");
  const skyHost = h("div.sky-host");
  const skyCaption = h("p.sky-caption", "Reading your folders…");
  let theSky = null, index = null;

  mount(root, h("section.screen",
    h("div.screen-head", h("h1", "Home"),
      h("p.sub", `GEMINGA ${hh.geminga} on ${hh.host}. Every dataset you open gets its own slice of this ceiling; nothing it reads can take memory from another.`)),
    tourSeen() ? null : h("div.note.home-welcome", h("p", h("b", "New here? "), "Six stops show you the things every screen has. It takes two minutes."),
      h("div.row", h("button.btn.small.primary", { type: "button", onclick: (e) => { e.currentTarget.closest(".home-welcome").remove(); startTour(); } }, "Take the tour"),
        h("a.btn.small", { href: "#/docs/start" }, "Read Start here"))),
    h("div.section", h("div.section-head", h("h2", "What do you want to do?")),
      h("div.tasks", TASKS.map((t) => h(t.href ? "a.task" : "button.task", t.href ? { href: t.href } : { type: "button", onclick: t.run },
        icon(t.icon, 20), h("b", t.title), h("span", t.text))))),
    h("div.section.sky-section",
      h("div.section-head", h("h2", "Your datasets"),
        h("a.btn.small.quiet", { href: "#/datasets" }, icon("grid", 14), "Every dataset, by type")),
      skyCaption, skyHost, skyLegend()),
    h("div.section.panel", strip),
    h("div.section", h("div.section-head", h("h2", "Find or open a dataset")), openBox),
    h("div.section", h("div.section-head", h("h2", "Open now")), openList),
    running,
    h("div.section", { id: "home-recent" }, h("div.section-head", h("h2", "Where you were"),
      h("a.btn.small.quiet", { href: "#/journal" }, icon("journal", 14), "Journal")), recent)));

  // ---- the sky ------------------------------------------------------------------------------
  async function loadSky() {
    let none = false;
    try {
      [index, none] = await Promise.all([api.get("/api/index"), noFolders()]);
    } catch (e) { mount(skyHost, errorNote(e)); return; }
    // The very first visit: there is no folder to look under yet. Ask for one right here.
    if (none) { if (theSky) theSky.destroy(); theSky = null; askForFolder(); return; }
    const entries = index.entries.filter((e) => e.exists !== false && !(e.dir && e.kind === "folder"));
    const ix = index.index || {};
    if (theSky) theSky.destroy();
    theSky = null;
    if (!entries.length) {
      skyCaption.textContent = ix.scanned_at ? "Nothing found under your folders yet." : "Your folders have not been looked through yet.";
      mount(skyHost, h("div.sky", h("div.sky-chart"), h("div.sky-empty",
        h("h3", ix.state === "scanning" ? "Looking through your folders…" : "No stars yet"),
        h("p", "Every dataset under your folders becomes a star here: GEF, h5ad, Parquet, TIFF, NIfTI, FASTQ, VCF, BAM."),
        h("div.row", { style: { justifyContent: "center" } },
          h("button.btn.primary", { type: "button", onclick: (ev) => scan(ev.currentTarget) }, icon("search", 14), "Find datasets under your folders"),
          h("a.btn", { href: "#/settings" }, "Choose the folders")))));
      return;
    }
    const total = entries.reduce((a, e) => a + (e.size || 0), 0);
    const folders = new Set(entries.map((e) => e.folder)).size;
    const seen = entries.filter((e) => e.trail || e.open_as).length;
    skyCaption.textContent = `${int(entries.length)} datasets in ${int(folders)} folders, ${bytes(total)} on disk; you have looked inside ${int(seen)} of them.`;
    theSky = sky(entries, { onOpen: (e) => openEntry(e) });
    mount(skyHost, theSky.el);
  }

  function askForFolder() {
    skyCaption.textContent = "No folder yet.";
    mount(skyHost, h("div.sky", h("div.sky-chart"), h("div.sky-empty.first-host", firstFolder({ after: () => scan(null) }))));
  }

  async function scan(btn) {
    if (btn) btn.disabled = true;
    try {
      const res = await api.post("/api/index/scan", {});
      mount(skyHost, h("div.sky", h("div.sky-chart"), h("div.sky-empty", h("h3", "Looking through your folders…"), progress(null))));
      await waitJob(res.job);
    } catch (e) { if (e.status !== 409) showError(e); }
    loadSky();
  }

  async function openEntry(e) {
    try {
      if (e.open_as) {
        const mem = recallByKey(e.key) || recallByKey(e.path);
        return goPlace(e.open_as, e.family, (mem && mem.place) || {});
      }
      if (e.trail && e.family) return await reopen({ key: e.trail.key, path: e.path, family: e.family });
      return openTarget(e.path, { kind: e.kind });
    } catch (err) { showError(err); }
  }

  const drawOpen = (list) => {
    if (!list.length) {
      mount(openList, h("div.empty", h("h3", "Nothing is open"), h("p", "Open a GEF, GEM, h5ad, Parquet, TIFF, NIfTI or FASTQ — or reopen one from where you were, below.")));
      return;
    }
    mount(openList, table([
      { key: "name", label: "Dataset", render: (d) => h("a", { href: `#/d/${d.id}` }, d.name) },
      { key: "kind", label: "Kind", render: (d) => kindChip(d.kind) },
      { key: "state", label: "State" },
      { key: "ram_cap", label: "Slice", num: true, render: (d) => bytes(d.ram_cap) },
      { key: "ram_used", label: "In use", num: true, render: (d) => bytes(d.ram_used) },
      { key: "ram_peak", label: "Peak", num: true, render: (d) => bytes(d.ram_peak) },
      { key: "window", label: "Window", sort: false, render: (d) => h("span.mono.small", win(d.window)) },
      { key: "act", label: "", sort: false, render: (d) => h("div.row.tight",
        d.state === "open"
          ? h("button.btn.small", { onclick: (e) => { e.stopPropagation(); park(d); } }, "Park")
          : h("button.btn.small", { onclick: (e) => { e.stopPropagation(); resume(d); } }, "Resume"),
        h("button.btn.small.danger", { onclick: (e) => { e.stopPropagation(); close(d); } }, "Close")) },
    ], list, { onRow: (d) => go(`/d/${d.id}`) }));
  };
  const offDs = datasets.sub(drawOpen);

  const drawJobs = (list) => {
    const live = (list || []).filter((j) => j.state === "running" || j.state === "queued");
    if (!live.length) { clear(running); return; }
    mount(running, h("div.section", h("div.section-head", h("h2", "Working on"), h("a.btn.small.quiet", { href: "#/jobs" }, "All jobs")),
      h("div.panel.pad.stack", live.slice(0, 5).map((j) => h("div",
        h("div.row.spread", h("span", j.title), h("span.muted.small", j.message || j.state)), progress(j.progress))))));
  };
  const offJobs = jobs.sub(drawJobs);

  async function loadRecent() {
    try {
      const r = await api.get("/api/journal/datasets");
      const rows = r.datasets.slice(0, 12);
      if (!rows.length) {
        mount(recent, h("div.empty", h("h3", "No trail yet"), h("p", "Every window you load is written to the journal; the datasets you looked at will be listed here.")));
        return;
      }
      // each by what it looks like: the picture leads inside it, the button back to where you were
      const byPath = new Map(((index && index.entries) || []).map((e) => [e.path, e]));
      mount(recent, h("div.plates", rows.map((d) => {
        const known = byPath.get(d.path) || {};
        const e = { ...known, path: d.path, name: d.name, kind: d.file_kind || d.kind || known.kind, exists: d.exists };
        const back = d.open_as
          ? h("button.btn.small", { type: "button", onclick: () => reopen({ key: d.key, path: d.path, open_as: d.open_as }).catch(showError) }, "Go to it")
          : h("button.btn.small", { type: "button", disabled: !d.exists, title: d.exists ? "Open it at the last place it was looked at" : "not on this machine", onclick: () => reopen({ key: d.key, path: d.path }).catch(showError) }, "Reopen where you were");
        return plate(e, {
          href: d.exists ? peekHref(d.path) : null,
          meta: h("span", { title: `${int(d.n)} pieces, ${bytes(d.bytes)} streamed` }, ago(d.last)),
          actions: back,
        });
      })));
    } catch (e) { mount(recent, h("p.muted", String(e.message || e))); }
  }
  loadSky().then(() => loadRecent());
  const offJ = on("dataset", () => loadRecent());

  return { cleanup: () => { offDs(); offJobs(); offJ(); strip.destroy(); if (theSky) theSky.destroy(); } };
}

// One box: a name finds it (a dataset, a file under your folders, a place, a region, a gene), a
// path, an address or a Hub id opens it — the palette, started from what was typed here.
function quickOpen() {
  const input = h("input.input", { placeholder: "a dataset’s name, a gene, a region — or a path, an https:// .gef or .parquet, a Hub id", "aria-label": "Find or open a dataset" });
  input.addEventListener("input", () => { const v = input.value; if (v.trim()) { input.value = ""; openPalette(v); } });
  const form = h("form.row", { onsubmit: (e) => { e.preventDefault(); openPalette(input.value); } },
    h("div.grow", input), h("button.btn.primary", { type: "submit" }, icon("search", 14), "Find"), h("a.btn", { href: "#/open" }, icon("open", 14), "Browse folders"));
  return form;
}

async function park(d) {
  try { await api.post(`/api/datasets/${d.id}/park`, { release: true }); toast(`${d.name} parked; its slice is free`, "good"); refreshDatasets(); }
  catch (e) { showError(e); }
}
async function resume(d) {
  try { await api.post(`/api/datasets/${d.id}/resume`); refreshDatasets(); }
  catch (e) { showError(e, `Resume ${d.name}`); }
}
async function close(d) {
  if (!(await confirm(`Close ${d.name}?`, "Its slice goes back to the workspace. The journal and your selections keep everything you looked at.", "Close", true))) return;
  try { await api.del(`/api/datasets/${d.id}`); refreshDatasets(); }
  catch (e) { showError(e); }
}

export { basename };
