// Open: browse the allowed folders, see what a file is before opening it, open it with a slice.

import { h, icon, mount, clear, debounce } from "../dom.js";
import { api, waitJob } from "../api.js";
import { refreshDatasets, hello, budget, datasets } from "../state.js";
import { goPlace } from "../nav.js";
import { bytes, int, when, basename, pct, sizeArg } from "../format.js";
import { table, kindChip, showError, dialog, hbars, kv, toast, errorNote, runJob } from "../components/ui.js";
import { firstFolder, noFolders } from "../components/firstfolder.js";
import { go } from "../router.js";
import { convertDialog, convertible } from "../components/convert.js";
import { peekButton, peekHref } from "../components/peekview.js";

const OPENABLE = new Set(["gef", "gem", "visium", "h5ad", "parquet", "tenx", "image", "volume", "fastx"]);

export async function render(root, r) {
  const listHost = h("div");
  const side = h("aside.panel.pad.stack", h("p.muted", "Select a file to see what it is."));
  const crumbs = h("div.crumbs");
  const filter = h("input.input", { placeholder: "Filter this folder", "aria-label": "Filter this folder" });
  const hidden = h("input", { type: "checkbox" });
  const rootsSel = h("select.select", { "aria-label": "Folder" });
  let listing = null, selected = null;

  mount(root, h("section.screen.wide",
    h("div.screen-head", h("h1", "Open"),
      h("p.sub", "Folders this interface may use are listed under Settings. Nothing is read beyond a header until you open a file.")),
    h("div.row", { style: { marginBottom: "12px" } }, h("div", { style: { width: "260px" } }, rootsSel), crumbs),
    h("div.split",
      h("div.stack", h("div.row", h("div.grow", filter), h("label.check", hidden, "Hidden files")), listHost),
      side)));

  async function load(path) {
    try {
      listing = await api.get("/api/files", { path, hidden: hidden.checked ? 1 : 0 });
      drawCrumbs();
      drawList();
      history.replaceState(null, "", `#/open?path=${encodeURIComponent(listing.path)}`);
    } catch (e) {
      if (e.status === 400 && await noFolders()) {
        mount(listHost, h("div.empty.first-host", firstFolder({ title: "There is no folder to open from yet", after: (roots) => load(roots[0]) })));
      } else mount(listHost, errorNote(e));
    }
  }

  function drawRoots() {
    clear(rootsSel);
    for (const rt of (listing && listing.roots) || (hello.get() || {}).roots || []) {
      rootsSel.append(h("option", { value: rt, selected: listing && listing.path.startsWith(rt) }, rt));
    }
  }
  rootsSel.addEventListener("change", () => load(rootsSel.value));

  function drawCrumbs() {
    drawRoots();
    clear(crumbs);
    listing.crumbs.forEach((c, i) => {
      if (i) crumbs.append(h("span.sep", "/"));
      crumbs.append(h("button", { onclick: () => load(c.path) }, c.name));
    });
  }

  function drawList() {
    const q = filter.value.trim().toLowerCase();
    let rows = listing.entries;
    if (q) rows = rows.filter((e) => e.name.toLowerCase().includes(q));
    const t = table([
      { key: "name", label: "Name", cls: "name", render: (e) => [icon(e.dir && e.kind === "folder" ? "folder" : e.dir ? "layers" : "file", 16), h("span", e.name)] },
      { key: "kind", label: "What", render: (e) => (e.kind === "folder" ? h("span.muted", "folder") : kindChip(e.kind)) },
      { key: "size", label: "Size", num: true, render: (e) => (e.size === null ? "" : bytes(e.size)) },
      { key: "mtime", label: "Modified", render: (e) => when(e.mtime, true), sort: (e) => e.mtime },
      { key: "look", label: "", sort: false, render: (e) => (e.kind !== "folder" || !e.dir ? h("a.btn.small.quiet.icon", { href: peekHref(e.path), title: `Look inside ${e.name}: its first records`, "aria-label": `Look inside ${e.name}`, onclick: (ev) => ev.stopPropagation() }, icon("eye", 15)) : null) },
      { key: "go", label: "", sort: false, render: (e) => (e.openable ? h("button.btn.small", { onclick: (ev) => { ev.stopPropagation(); openTarget(e.path, { kind: e.kind }); } }, "Open")
        : !e.dir && convertible(e.path) ? h("button.btn.small.quiet", { title: "Write it as Parquet beside it, then open that", onclick: async (ev) => { ev.stopPropagation(); if (await convertDialog(e.path)) load(listing.path); } }, "Convert") : null) },
    ], rows, {
      onRow: (e) => (e.dir && e.kind === "folder" ? load(e.path) : select(e)),
      selected: (e) => selected && selected.path === e.path,
      empty: q ? "Nothing here matches." : "This folder is empty.",
    });
    t.classList.add("files");
    mount(listHost, listing.parent ? h("button.btn.small.quiet", { onclick: () => load(listing.parent) }, icon("up", 14), "Up a folder") : null, t,
      listing.truncated ? h("p.muted.small", "Only the first 5,000 entries are listed.") : null);
  }
  filter.addEventListener("input", debounce(drawList, 120));
  hidden.addEventListener("change", () => load(listing ? listing.path : undefined));

  async function select(e) {
    selected = e;
    drawList();
    const prof = h("div", h("p.muted", "Reading its header…"));
    mount(side,
      h("h2", { style: { overflowWrap: "anywhere" } }, e.name),
      kv([["Kind", kindChip(e.kind)], ["Size", e.size === null ? "folder" : bytes(e.size)], ["Modified", when(e.mtime)], ["Path", h("span.mono.small", e.path)]], true),
      h("div.row",
        OPENABLE.has(e.kind) ? h("button.btn.primary", { onclick: () => openTarget(e.path, { kind: e.kind }) }, "Open") : null,
        peekButton(e.path, { small: false }),
        !OPENABLE.has(e.kind) && convertible(e.path) ? h("button.btn.primary", { title: "Write it once as Parquet beside it, then open that", onclick: async () => { if (await convertDialog(e.path)) load(listing.path); } }, "Convert to Parquet") : null,
        h("button.btn", { onclick: (ev) => addToCatalog(ev.currentTarget, e.path) }, "Add to catalog"),
        ["table"].includes(e.kind) && /\.(csv|tsv|xlsx|xlsm)$/i.test(e.name) ? h("a.btn", { href: `#/inventory?path=${encodeURIComponent(e.path)}` }, "Read as inventory") : null),
      h("h3", "What it is"), prof);
    try {
      const p = await api.get("/api/files/profile", { path: e.path });
      if (!selected || selected.path !== e.path) return;
      mount(prof, profileView(p));
    } catch (err) { mount(prof, errorNote(err)); }
  }

  await load(r.query.path);
  return { update: (nr) => { if (nr.query.path && (!listing || nr.query.path !== listing.path)) load(nr.query.path); } };
}

export function profileView(p) {
  const hyp = (p.assays || []).map((a) => ({ label: a.label, value: a.probability }));
  return h("div.stack",
    kv([["Format", p.format || "not recognised"], ["Molecule", p.molecule || "unknown"], ["Modality", p.modality]], true),
    hyp.length ? h("div", h("p.small.ink2", p.confident ? "Assay, as the evidence ranks it:" : "Assay — not settled: nothing here tells these apart yet."),
      hbars(hyp, { fmt: (v) => pct(v) , max: 1 })) : null,
    (p.evidence || []).length ? h("details", h("summary.small", `Evidence (${p.evidence.length})`),
      h("ul.small", (p.evidence || []).map((ev) => h("li", h("b", ev.source), ` ${ev.detail}`, ev.supports && ev.supports.length ? h("span.muted", ` — ${ev.supports.join(", ")}`) : null)))) : null,
    (p.notes || []).length ? h("div.note", (p.notes || []).map((n) => h("p", n))) : null);
}

async function addToCatalog(btn, path) {
  try {
    const res = await runJob(btn, () => api.post("/api/catalog", { target: path }));
    toast(`In the catalog as ${res.entry.key}`, "good");
  } catch { /* shown */ }
}

// The open dialog: how big a slice, and for a chip, the image registered to it. With a
// `place`, the dataset opens there (a bookmark, a region, a search result).
export async function openTarget(target, { kind, place } = {}) {
  const already = (datasets.get() || []).find((d) => d.target === target && d.state !== "closed");
  if (already) {
    if (place) goPlace(already.id, already.family, place); else go(`/d/${already.id}`);
    return;
  }
  let info;
  try { info = await api.get("/api/datasets"); } catch (e) { showError(e); return; }
  const b = budget.get();
  const cap = b ? b.tiers.ram.capacity : 0;
  const free = b ? b.tiers.ram.free : 0;
  const step = 64 * 1024 * 1024;
  const def = Math.min(info.default_slice || free, free);
  const slider = h("input", { type: "range", min: step, max: Math.max(step, Math.floor(free / step) * step), step, value: Math.max(step, def) });
  const sliceText = h("b.num");
  const name = h("input.input", { placeholder: basename(target) });
  const isGef = (kind === "gef") || /\.gef$/i.test(target);
  const img = h("input.input.mono", { placeholder: "optional: the ssDNA or H&E TIFF registered to this chip" });
  const scale = h("input.input", { type: "number", step: "any", value: "1", min: "0" });
  const ox = h("input.input", { type: "number", step: "any", value: "0" });
  const oy = h("input.input", { type: "number", step: "any", value: "0" });
  const err = h("div");
  const upd = () => { sliceText.textContent = bytes(Number(slider.value)); };
  slider.addEventListener("input", upd); upd();
  if (isGef && !target.includes("://")) guessImage(target).then((p) => { if (p && !img.value) img.value = p; });

  const body = h("div.stack",
    h("p.mono.small", { style: { overflowWrap: "anywhere" } }, target),
    free < step ? h("div.note.warn", h("p", `Only ${bytes(free)} of the ${bytes(cap)} ceiling is free. Park or close a dataset, or raise the ceiling under Settings.`)) : null,
    h("div.slice-pick", h("label.field", h("span", "Slice of the ceiling for this dataset"), slider),
      h("div.figures", h("span", "slice ", sliceText), h("span", `${bytes(free)} free of ${bytes(cap)}`))),
    h("p.small.muted", "Everything this dataset reads — a window, a frame, a profile — must fit in its slice. A larger slice allows finer views; it can be changed later."),
    h("label.field", h("span", "Name"), name),
    isGef ? h("details", { open: false }, h("summary", "Morphology image"),
      h("div.stack", { style: { marginTop: "8px" } }, h("label.field", h("span", "Image"), img),
        h("div.form-grid", h("label.field", h("span", "Pixels per chip unit"), scale), h("label.field", h("span", "Origin x (chip)"), ox), h("label.field", h("span", "Origin y (chip)"), oy)))) : null,
    err);

  dialog({
    title: "Open", body,
    actions: [{ label: "Cancel" }, {
      label: "Open", primary: true, run: async () => {
        clear(err);
        try {
          const res = await api.post("/api/datasets", {
            target, kind, name: name.value.trim() || undefined, ram: sizeArg(Number(slider.value)),
            image: isGef && img.value.trim() ? img.value.trim() : undefined,
            image_scale: Number(scale.value) || 1, image_origin: [Number(ox.value) || 0, Number(oy.value) || 0],
          });
          await refreshDatasets();
          if (place) goPlace(res.dataset.id, res.dataset.family, place); else go(`/d/${res.dataset.id}`);
          if (res.job) waitJob(res.job).then(refreshDatasets).catch(() => refreshDatasets());
          return true;
        } catch (e) { mount(err, errorNote(e)); return false; }
      },
    }],
  });
}

async function guessImage(gefPath) {
  try {
    const dir = gefPath.replace(/[\\/][^\\/]+$/, "");
    const l = await api.get("/api/files", { path: dir });
    const imgs = l.entries.filter((e) => e.kind === "image");
    const stem = basename(gefPath).replace(/\.gef$/i, "").toLowerCase();
    const pick = imgs.find((e) => /ssdna|dapi|he|h&e|regist|fov/i.test(e.name) && e.name.toLowerCase().includes(stem.split(".")[0]))
      || imgs.find((e) => /ssdna|dapi|regist/i.test(e.name));
    return pick ? pick.path : null;
  } catch { return null; }
}

export { int };
