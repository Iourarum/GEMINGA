// Datasets: everything under your folders, what is open, and what you have looked at before —
// one list, by type. The walk of the folders is the server's (kept between runs); the journal
// says when each was last looked at, the catalog what it is, and your bookmarks and regions how
// much you have marked in it.

import { h, icon, mount, clear, debounce } from "../dom.js";
import { api, on, waitJob } from "../api.js";
import { datasets as openList, refreshDatasets } from "../state.js";
import { bytes, int, ago, when, basename } from "../format.js";
import { table, kindChip, kv, errorNote, showError, toast, tabs, progress } from "../components/ui.js";
import { setScreenCommands } from "../actions.js";
import { openTarget, profileView } from "./open.js";
import { convertDialog, convertible } from "../components/convert.js";
import { goPlace, reopen, recallByKey, openAndGo, TAB } from "../nav.js";
import { go, noteHash } from "../router.js";
import { peekButton, peekHref } from "../components/peekview.js";
import { plate } from "../components/plate.js";
import { seg } from "../components/ui.js";

// the tabs follow the sky's constellations: the screen families, genomic files, the rest
const FAMILIES = [
  { id: "all", label: "All" },
  { id: "map", label: "Maps", icon: "map", what: "Stereo-seq chips (GEF, GEM), Visium slides and Xenium runs" },
  { id: "rows", label: "Cells and tables", icon: "rows", what: "h5ad, 10x, Parquet; CSV, TSV and Arrow tables convert to Parquet in one step" },
  { id: "image", label: "Images", icon: "image", what: "TIFF, OME-TIFF, Zarr" },
  { id: "volume", label: "Volumes", icon: "volume", what: "NIfTI, DICOM" },
  { id: "sequence", label: "Reads", icon: "sequence", what: "FASTQ, FASTA" },
  { id: "genome", label: "Genomic", icon: "gene", what: "VCF, BAM, BED, GFF: Look inside reads them by region through their index" },
  { id: "other", label: "Other", icon: "file", what: "identified, not opened here" },
];
const VIEW_KEY = "geminga.datasets.view";
const savedView = () => { try { return localStorage.getItem(VIEW_KEY) || "table"; } catch { return "table"; } };
const SORTS = [
  { id: "recent", label: "Looked at most recently" },
  { id: "name", label: "Name" },
  { id: "size", label: "Size, largest first" },
  { id: "mtime", label: "Changed most recently" },
  { id: "kind", label: "Kind" },
];

export async function render(root, r) {
  let fam = r.query.type || "all";
  let sort = "recent", q = r.query.q || "", onlyOpen = false, onlySeen = false, byFolder = r.query.by === "folder";
  let view = r.query.view || savedView();
  let data = null, selected = null, scanning = null;

  const status = h("div.idx-status");
  const tabHost = h("div");
  const filter = h("input.input", { type: "search", value: q, placeholder: "Filter by name, folder, kind, assay, tissue…", "aria-label": "Filter the datasets" });
  const sortSel = h("select.select", { "aria-label": "Sort" }, SORTS.map((s) => h("option", { value: s.id }, s.label)));
  const openBox = h("input", { type: "checkbox" });
  const seenBox = h("input", { type: "checkbox" });
  const folderBox = h("input", { type: "checkbox", checked: byFolder });
  const listHost = h("div");
  const side = h("aside.panel.pad.stack.ds-side", h("p.muted", "Choose a dataset to see what it is and where you were in it."));
  const rescan = h("button.btn", { onclick: () => startScan() }, icon("refresh", 14), "Index the folders again");
  const viewHost = h("div.ds-view");
  const openAllHost = h("div.ds-open-all");
  const drawViewSwitch = () => mount(viewHost, seg([{ id: "table", label: "Table" }, { id: "gallery", label: "Gallery" }], view, (id) => {
    view = id;
    try { localStorage.setItem(VIEW_KEY, id); } catch { /* the choice is only for this page */ }
    drawViewSwitch();
    draw();
    address();
  }, "Show the datasets as"));
  drawViewSwitch();

  mount(root, h("section.screen.wide",
    h("div.screen-head", h("h1", "Datasets"), rescan,
      h("p.sub", "Everything under your folders, by type — what is open, what you looked at before and where, what the catalog says. Enter on a row opens it where you left it.")),
    status, tabHost,
    h("div.row.ds-filters", h("div.grow", filter), h("div.ds-sort", sortSel), viewHost,
      h("label.check", openBox, "Open now"), h("label.check", seenBox, "Looked at before"),
      h("label.check", { title: "Group the list by the folder each dataset is in" }, folderBox, "By folder"), openAllHost),
    h("div.split.ds-grid", listHost, side)));

  async function load() {
    try {
      data = await api.get("/api/index");
      drawStatus();
      draw();
    } catch (e) { mount(listHost, errorNote(e)); }
  }

  function drawStatus() {
    const ix = data.index || {};
    const roots = (data.roots || []).map((p) => h("span", { title: p }, basename(p) || p));
    if (ix.state === "scanning" || scanning) {
      mount(status, h("div.stack", h("p.small", "Walking your folders for datasets… the list fills in when it finishes."), progress(null)));
      return;
    }
    if (!ix.scanned_at) {
      mount(status, h("div.note", h("p", "Your folders have not been indexed yet. ", h("button.btn.small", { onclick: () => startScan() }, "Index them now"))));
      return;
    }
    mount(status, h("p.small.muted", `${int(ix.files)} datasets and files found in ${int(ix.visited)} entries under `, roots.flatMap((x, i) => (i ? [", ", x] : [x])),
      `, ${ago(ix.scanned_at)} (${ix.seconds} s).`, ix.truncated ? " The walk stopped at its limit; deeper folders may hold more." : "",
      ix.error ? ` The last walk failed: ${ix.error}` : ""));
  }

  async function startScan() {
    rescan.disabled = true;
    try {
      const res = await api.post("/api/index/scan", {});
      scanning = res.job;
      drawStatus();
      await waitJob(res.job);
      toast("The folders are indexed.", "good", 2500);
    } catch (e) { if (e.status !== 409) showError(e); }
    finally { scanning = null; rescan.disabled = false; load(); }
  }

  function famOf(e) { return e.group || e.family || "other"; }

  function address() {
    const qs = new URLSearchParams();
    if (fam !== "all") qs.set("type", fam);
    if (byFolder) qs.set("by", "folder");
    if (view === "gallery") qs.set("view", "gallery");
    const t = qs.toString();
    history.replaceState(null, "", `#/datasets${t ? `?${t}` : ""}`);
    noteHash();                                   // the router knows where the page now is
  }

  function rows() {
    if (!data) return [];
    const words = q.trim().toLowerCase().split(/\s+/).filter(Boolean);
    let out = data.entries.filter((e) => fam === "all" || famOf(e) === fam);
    if (onlyOpen) out = out.filter((e) => e.open_as);
    if (onlySeen) out = out.filter((e) => e.trail);
    if (words.length) {
      out = out.filter((e) => {
        const hay = [e.name, e.folder, e.kind, e.family, e.catalog && e.catalog.assay, e.catalog && e.catalog.tissue,
          e.catalog && e.catalog.organism, e.catalog && e.catalog.note, ...(e.catalog ? e.catalog.tags || [] : [])].filter(Boolean).join(" ").toLowerCase();
        return words.every((w) => hay.includes(w));
      });
    }
    const last = (e) => (e.open_as ? 1e12 : 0) + ((e.trail && e.trail.last) || 0);
    const cmp = {
      recent: (a, b) => last(b) - last(a) || a.name.localeCompare(b.name),
      name: (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }),
      size: (a, b) => (b.size || 0) - (a.size || 0),
      mtime: (a, b) => (b.mtime || 0) - (a.mtime || 0),
      kind: (a, b) => String(a.kind).localeCompare(String(b.kind)) || a.name.localeCompare(b.name),
    }[sort];
    return out.sort(cmp);
  }

  function where(e) {
    const root = (data.roots || []).find((rt) => e.path.startsWith(rt + "/") || e.path === rt);
    if (!root) return e.folder || e.path;
    const rel = e.folder.slice(root.length).replace(/^[\\/]/, "");
    return rel || basename(root) || root;
  }

  function draw() {
    const counts = { all: data.entries.length };
    for (const e of data.entries) counts[famOf(e)] = (counts[famOf(e)] || 0) + 1;
    mount(tabHost, tabs(FAMILIES.filter((f) => f.id === "all" || f.id === fam || counts[f.id]).map((f) => ({ id: f.id, label: `${f.label} ${int(counts[f.id] || 0)}` })),
      (id) => { fam = id; selected = null; draw(); address(); }, fam));
    const list = rows();
    drawOpenAll(list);
    if (byFolder) return drawFolders(list);
    if (view === "gallery") return drawGallery(list);
    const t = table([
      { key: "name", label: "Dataset", cls: "name", render: (e) => [icon((FAMILIES.find((f) => f.id === famOf(e)) || {}).icon || "file", 16), h("span", e.name)], sort: (e) => e.name.toLowerCase() },
      { key: "kind", label: "Kind", render: (e) => kindChip(e.kind || "?") },
      { key: "folder", label: "Where", render: (e) => h("span.small.muted.ellipsis.where", { title: e.folder }, where(e)) },
      { key: "size", label: "Size", num: true, render: (e) => (e.size === null || e.size === undefined ? "" : bytes(e.size)) },
      { key: "seen", label: "Looked at", render: (e) => (e.trail ? h("span", { title: when(e.trail.last) }, ago(e.trail.last)) : h("span.muted", "not yet")), sort: (e) => (e.trail ? e.trail.last : 0) },
      { key: "marks", label: "Marked", render: (e) => marks(e), sort: (e) => e.bookmarks + e.regions },
      { key: "look", label: "", sort: false, render: (e) => (e.exists === false ? null : h("a.btn.small.quiet.icon", { href: peekHref(e.path), title: `Look inside ${e.name}: its first records`, "aria-label": `Look inside ${e.name}`, onclick: (ev) => ev.stopPropagation() }, icon("eye", 15))) },
      { key: "act", label: "", sort: false, render: (e) => primaryButton(e, true) },
    ], list, {
      onRow: (e) => { if (selected && selected.path === e.path) primary(e); else select(e); },
      selected: (e) => selected && selected.path === e.path,
      rowKey: (e) => e.path,
      empty: data.entries.length ? "Nothing here matches." : "No datasets found under your folders yet.",
      maxRows: 3000,
    });
    t.classList.add("files", "ds-table");
    const desc = FAMILIES.find((f) => f.id === fam);
    mount(listHost, desc && desc.what ? h("p.small.muted.ds-what", desc.what) : null, t,
      list.length > 3000 ? h("p.small.muted", `The first 3,000 of ${int(list.length)} are listed; filter to narrow them.`) : null);
    if (selected) {
      const again = data.entries.find((e) => e.path === selected.path);
      if (again) drawSide(again);
    }
  }

  // the same list as plates: each dataset by what it looks like, drawn from its data
  function drawGallery(list) {
    const shown = list.slice(0, 600);
    const desc = FAMILIES.find((f) => f.id === fam);
    mount(listHost, desc && desc.what ? h("p.small.muted.ds-what", desc.what) : null,
      list.length ? h("div.ds-gallery", h("div.plates", shown.map((e) => plate(e, {
        href: e.exists === false ? null : peekHref(e.path),
        selected: selected && selected.path === e.path,
        onPick: (x) => { if (selected && selected.path === x.path) primary(x); else select(x); },
        meta: [e.size === null || e.size === undefined ? null : h("span", bytes(e.size)),
          e.open_as ? h("span", "open") : e.trail ? h("span", { title: when(e.trail.last) }, ago(e.trail.last)) : null],
      }))))
        : h("div.empty", h("p", data.entries.length ? "Nothing here matches." : "No datasets found under your folders yet.")),
      list.length > 600 ? h("p.small.muted", `The first 600 of ${int(list.length)} are shown; filter to narrow them.`) : null);
    if (selected) {
      const again = data.entries.find((e) => e.path === selected.path);
      if (again) drawSide(again);
    }
  }

  // the same list, a section per folder: the samples of a run, a study's scans, a slide and its
  // images side by side — the folders seen most recently first
  function drawFolders(list) {
    const groups = new Map();
    for (const e of list) {
      const k = e.folder || "";
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(e);
    }
    const last = (xs) => Math.max(0, ...xs.map((e) => (e.open_as ? 1e12 : 0) + ((e.trail && e.trail.last) || 0)));
    const ordered = [...groups.entries()].sort((a, b) => last(b[1]) - last(a[1]) || a[0].localeCompare(b[0]));
    const shown = ordered.slice(0, 300);
    mount(listHost, list.length ? null : h("div.empty", h("p", data.entries.length ? "Nothing here matches." : "No datasets found under your folders yet.")),
      shown.map(([folder, xs]) => {
        const fams = {};
        for (const e of xs) fams[famOf(e)] = (fams[famOf(e)] || 0) + 1;
        const niftis = xs.filter((e) => e.family === "volume" && /\.nii(\.gz)?$/i.test(e.path));
        const nifti = niftis.length;
        const t = table([
          { key: "name", label: "Dataset", cls: "name", render: (e) => [icon((FAMILIES.find((f) => f.id === famOf(e)) || {}).icon || "file", 16), h("span", e.name)], sort: (e) => e.name.toLowerCase() },
          { key: "kind", label: "Kind", render: (e) => kindChip(e.kind || "?") },
          { key: "size", label: "Size", num: true, render: (e) => (e.size === null || e.size === undefined ? "" : bytes(e.size)) },
          { key: "seen", label: "Looked at", render: (e) => (e.trail ? h("span", { title: when(e.trail.last) }, ago(e.trail.last)) : h("span.muted", "not yet")), sort: (e) => (e.trail ? e.trail.last : 0) },
          { key: "act", label: "", sort: false, render: (e) => primaryButton(e, true) },
        ], xs, {
          onRow: (e) => { if (selected && selected.path === e.path) primary(e); else select(e); },
          selected: (e) => selected && selected.path === e.path,
          rowKey: (e) => e.path,
        });
        t.classList.add("files", "ds-table");
        return h("details.ds-folder", { open: true },
          h("summary", h("span.ds-folder-name", { title: folder }, where({ folder, path: folder + "/x" }) || folder),
            h("span.small.muted", FAMILIES.filter((f) => fams[f.id]).map((f) => `${int(fams[f.id])} ${f.label.toLowerCase()}`).join(", ")),
            h("span.grow"),
            nifti >= 2 ? h("a.btn.small.quiet", { href: `#/study?path=${encodeURIComponent(niftis[0].path)}`, title: "The scans of this subject by timepoint and sequence, at the same point in scanner space", onclick: (ev) => ev.stopPropagation() }, icon("volume", 14), "As a study") : null,
            h("a.btn.small.quiet", { href: `#/open?path=${encodeURIComponent(folder)}`, title: "Browse the folder", onclick: (ev) => ev.stopPropagation() }, icon("folder", 14))),
          t);
      }),
      ordered.length > 300 ? h("p.small.muted", `The first 300 of ${int(ordered.length)} folders are listed; filter to narrow them.`) : null);
  }

  // Open everything the filter shows, in one step: those there is room for open, the rest are
  // listed parked (their place kept, no memory held) and come in as they are looked at.
  function drawOpenAll(list) {
    const can = list.filter((e) => e.family && e.exists !== false && !e.open_as);
    if (can.length < 2 || can.length > 200 || (!q.trim() && fam === "all" && !onlySeen)) { mount(openAllHost); return; }
    const btn = h("button.btn.small", { title: "Open every dataset shown. Those that do not fit the ceiling are listed parked and take their slice when you look at them.", onclick: async () => {
      btn.disabled = true;
      try {
        const res = await api.post("/api/workspace/open", { targets: can.map((e) => ({ target: e.path, kind: e.kind })) });
        await refreshDatasets();
        toast(`${res.opened.length} opened${res.reused.length ? `, ${res.reused.length} were open` : ""}${res.failed.length ? `, ${res.failed.length} failed: ${res.failed[0].error}` : ""}`, res.failed.length ? "error" : "good", 6000);
        go("/workspace");
      } catch (e) { showError(e); btn.disabled = false; }
    } }, icon("layers", 14), `Open the ${can.length} shown`);
    mount(openAllHost, btn);
  }

  function marks(e) {
    const parts = [];
    if (e.bookmarks) parts.push(`${e.bookmarks} bookmark${e.bookmarks === 1 ? "" : "s"}`);
    if (e.regions) parts.push(`${e.regions} region${e.regions === 1 ? "" : "s"}`);
    return parts.length ? h("span.small", parts.join(", ")) : h("span.muted", "");
  }

  function primaryLabel(e, short) {
    if (e.open_as) return "Go to it";
    if (e.trail && e.exists && e.family) return short ? "Reopen" : "Reopen where you were";
    if (e.family && e.exists) return "Open";
    if (!e.family && e.exists && convertible(e.path)) return short ? "Convert" : "Convert to Parquet and open";
    return null;
  }

  function primaryButton(e, small) {
    const label = primaryLabel(e, small);
    if (!label) return e.exists ? h("button.btn.small.quiet", { onclick: (ev) => { ev.stopPropagation(); select(e); } }, "What is it?") : h("span.small.muted", "not here");
    const title = e.open_as ? "Go to it, where you left it" : e.trail ? "Open it at the last place it was looked at"
      : e.family ? "Open it with the default slice choice" : "Write it once as Parquet beside it, then open that";
    return h(`button.btn${small ? ".small" : ".primary"}`, { title, onclick: (ev) => { ev.stopPropagation(); primary(e); } }, label);
  }

  async function primary(e) {
    try {
      if (e.open_as) {
        const mem = recallByKey(e.key) || recallByKey(e.path);
        return goPlace(e.open_as, e.family, (mem && mem.place) || {});
      }
      if (e.trail && e.exists && e.family) return await reopen({ key: e.trail.key, path: e.path, family: e.family });
      if (e.family && e.exists) return openTarget(e.path, { kind: e.kind });
      if (e.exists && convertible(e.path)) { const r = await convertDialog(e.path); if (r) load(); }
    } catch (err) { showError(err); }
  }

  async function select(e) {
    selected = e;
    listHost.querySelectorAll("tbody tr").forEach((tr) => tr.classList.toggle("selected", tr.dataset.key === e.path));
    listHost.querySelectorAll("figure.plate").forEach((f) => f.classList.toggle("selected", f.dataset.path === e.path));
    drawSide(e);
  }

  function drawSide(e) {
    const marksHost = h("div");
    const profHost = h("div");
    const fam = FAMILIES.find((f) => f.id === famOf(e));
    mount(side,
      h("div.row", icon(fam && fam.icon ? fam.icon : "file", 18), h("h2.grow", { style: { overflowWrap: "anywhere" } }, e.name)),
      h("p.mono.small.muted", { style: { overflowWrap: "anywhere" } }, e.path),
      h("div.row", primaryButton(e, false),
        e.exists !== false ? peekButton(e.path, { small: false }) : null,
        e.family && e.exists && !e.open_as ? h("button.btn", { onclick: () => openTarget(e.path, { kind: e.kind }) }, "Open with a chosen slice…") : null,
        e.open_as && (e.family === "map" || e.family === "image") ? h("a.btn", { href: `#/compare?a=${e.open_as}` }, icon("compare", 14), "Compare") : null,
        e.family === "volume" && /\.nii(\.gz)?$/i.test(e.path) ? h("a.btn", { href: `#/study?path=${encodeURIComponent(e.path)}`, title: "This subject's scans side by side, by timepoint and sequence" }, icon("compare", 14), "Its study") : null),
      kv([["Kind", kindChip(e.kind || "?")], ["Shown as", fam && fam.id !== "other" ? fam.label.toLowerCase() : "not opened here"],
        ["Size", e.size === null || e.size === undefined ? (e.indexed ? "folder" : "—") : bytes(e.size)],
        e.mtime ? ["Changed", when(e.mtime)] : null,
        e.open_as ? ["Open now", `as ${e.open_as}, ${e.state}`] : null], true),
      h("h3", "Where you have been in it"),
      e.trail ? kv([["Last looked", `${ago(e.trail.last)} (${when(e.trail.last)})`], ["First", when(e.trail.first, true)],
        ["Pieces read", int(e.trail.n)], ["Streamed", bytes(e.trail.bytes)], ["Sessions", int(e.trail.sessions)]], true)
        : h("p.small.muted", "Not in the journal yet: nothing has been read from it."),
      e.trail ? h("a.btn.small.quiet", { href: `#/journal?dataset=${encodeURIComponent(e.trail.key)}` }, icon("journal", 14), "Its pieces in the journal") : null,
      marksHost,
      h("h3", "What it is"),
      e.catalog ? kv([["Catalog name", e.catalog.key], ["Assay", e.catalog.assay || "—"], e.catalog.organism ? ["Organism", e.catalog.organism] : null,
        e.catalog.tissue ? ["Tissue", e.catalog.tissue] : null, e.catalog.note ? ["Note", e.catalog.note] : null,
        (e.catalog.tags || []).length ? ["Tags", e.catalog.tags.join(", ")] : null], true) : null,
      profHost,
      e.exists && !e.path.includes("://") && e.folder ? h("a.btn.small.quiet", { href: `#/open?path=${encodeURIComponent(e.folder)}` }, icon("open", 14), "Show its folder") : null);
    if (e.exists && !e.path.includes("://")) {
      mount(profHost, h("button.btn.small", { onclick: async (ev) => {
        ev.currentTarget.disabled = true;
        mount(profHost, h("p.small.muted", "Reading its header…"));
        try { mount(profHost, profileView(await api.get("/api/files/profile", { path: e.path }))); }
        catch (err) { mount(profHost, errorNote(err)); }
      } }, "Profile it: format, molecule, assay"));
    }
    if (e.bookmarks || e.regions) loadMarks(e, marksHost);
  }

  async function loadMarks(e, host) {
    try {
      const parts = [];
      if (e.bookmarks) {
        const b = await api.get("/api/bookmarks", { dataset: e.key || e.path });
        parts.push(h("h3", "Bookmarks"), h("ul.reglist", b.bookmarks.slice(0, 30).map((x) => h("li",
          h("button", { onclick: () => (x.open_as ? goPlace(x.open_as, x.family, x.place) : openAndGo(e.path, x.family, x.place).catch(showError)) },
            h("span.ellipsis", x.name), h("span.muted.small", x.text))))));
      }
      if (e.regions && e.key) {
        const lib = await api.get("/api/library", { dataset: e.key, limit: 30 });
        const regs = lib.records.filter((x) => ["rect", "polygon", "interval"].includes(x.kind));
        if (regs.length) {
          parts.push(h("h3", "Regions"), h("ul.reglist", regs.map((x) => h("li",
            h("button", { onclick: () => goRegion(e, x) }, h("span.ellipsis", x.name), h("span.muted.small", `${x.intent}, ${x.status}`))))));
        }
      }
      mount(host, parts);
    } catch (err) { mount(host, errorNote(err)); }
  }

  async function goRegion(e, rec) {
    const { regionPlace } = await import("../nav.js");
    const place = regionPlace(rec, e.family);
    try {
      if (e.open_as) goPlace(e.open_as, e.family, place);
      else await openAndGo(e.path, e.family, place);
    } catch (err) { showError(err); }
  }

  filter.addEventListener("input", debounce(() => { q = filter.value; draw(); }, 100));
  filter.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowDown") { const tr = listHost.querySelector("tbody tr.clickable"); if (tr) { ev.preventDefault(); tr.focus(); } }
    if (ev.key === "Enter") { const first = rows()[0]; if (first) { ev.preventDefault(); primary(first); } }
  });
  listHost.addEventListener("keydown", (ev) => {
    const tr = ev.target.closest && ev.target.closest("tbody tr");
    if (!tr) return;
    if (ev.key === "ArrowDown" && tr.nextElementSibling) { ev.preventDefault(); tr.nextElementSibling.focus(); }
    if (ev.key === "ArrowUp") { ev.preventDefault(); (tr.previousElementSibling || filter).focus(); }
  });
  sortSel.addEventListener("change", () => { sort = sortSel.value; draw(); });
  openBox.addEventListener("change", () => { onlyOpen = openBox.checked; draw(); });
  seenBox.addEventListener("change", () => { onlySeen = seenBox.checked; draw(); });
  folderBox.addEventListener("change", () => { byFolder = folderBox.checked; draw(); address(); });

  const offDs = on("dataset", debounce(() => load(), 300));
  const offOpen = openList.sub(() => { if (data) load(); }, false);
  const clearCmds = setScreenCommands("Datasets", [
    { id: "ds-rescan", title: "Index the folders again", icon: "refresh", run: () => startScan() },
    ...FAMILIES.map((f) => ({ id: `ds-tab-${f.id}`, title: `Show ${f.label.toLowerCase()}`, icon: f.icon || "grid", run: () => { fam = f.id; draw(); } })),
    { id: "ds-folders", title: "Group the datasets by folder", icon: "folder", run: () => { byFolder = !byFolder; folderBox.checked = byFolder; draw(); address(); } },
  ]);
  await load();
  filter.focus({ preventScroll: true });
  return {
    update: (nr) => {
      const nf = nr.query.type || "all", nb = nr.query.by === "folder";
      const nq = nr.query.q, nv = nr.query.view;
      if (nq !== undefined && nq !== q) { q = nq; filter.value = nq; }
      if (nv && nv !== view) { view = nv; drawViewSwitch(); }
      if (nf !== fam || nb !== byFolder || nq !== undefined || nv) { fam = nf; byFolder = nb; folderBox.checked = nb; draw(); }
    },
    cleanup: () => { offDs(); offOpen(); clearCmds(); },
  };
}

export { TAB, refreshDatasets, clear };
