// One dataset: its header, and the screen its family needs (map, rows, image, volume, records).

import { h, icon, mount, clear } from "../dom.js";
import { api, on, waitJob } from "../api.js";
import { dataset as findDs, datasets, refreshDatasets, jobs } from "../state.js";
import { bytes, int, win, level, when, ago, secs, sizeArg, basename } from "../format.js";
import { table, kindChip, showError, dialog, kv, toast, errorNote, confirm, progress, tabs, menu } from "../components/ui.js";
import { heatmap } from "../charts/heat.js";
import { go } from "../router.js";
import { openAndGo } from "../nav.js";
import { convertDialog } from "../components/convert.js";
import { peekButton } from "../components/peekview.js";
import { trailView } from "../components/trailview.js";

const TABS = {
  map: [["map", "Map"], ["details", "Details"], ["trail", "Trail"]],
  rows: [["rows", "Rows"], ["details", "Details"], ["trail", "Trail"]],
  image: [["image", "Image"], ["details", "Details"], ["trail", "Trail"]],
  volume: [["volume", "Slices"], ["details", "Details"], ["trail", "Trail"]],
  sequence: [["records", "Records"], ["details", "Details"], ["trail", "Trail"]],
};
const FAMILY_ICON = { map: "map", rows: "rows", image: "image", volume: "volume", sequence: "sequence" };
const VIEW = {
  map: () => import("./map.js"), rows: () => import("./rows.js"), image: () => import("./image.js"),
  volume: () => import("./volume.js"), records: () => import("./sequence.js"),
};

export async function render(root, r) {
  const id = r.params.id;
  let d = findDs(id) || (await refreshDatasets().then(() => findDs(id)));
  if (!d) {
    mount(root, h("section.screen", h("h1", "Not open"), h("p", `Dataset ${id} is not open (closed, or the server restarted).`), h("a.btn", { href: "#/" }, "Home")));
    return {};
  }
  let tab = r.params.tab || (TABS[d.family] || TABS.rows)[0][0];
  let child = null, destroyed = false;
  const head = h("div.ds-head");
  const body = h("div.ds-body");
  root.append(h("section.ds-screen", head, body));

  function switcher() {
    const list = datasets.get() || [];
    const i = list.findIndex((x) => x.id === id);
    if (list.length < 2) return null;
    const prev = list[(i - 1 + list.length) % list.length], next = list[(i + 1) % list.length];
    return h("div.ds-switch", { role: "group", "aria-label": "Open datasets" },
      h("button.btn.small.icon", { title: `Previous open dataset: ${prev.name} (,)`, "aria-label": `Previous: ${prev.name}`, onclick: () => go(`/d/${prev.id}`) }, icon("prev", 14)),
      h("button.btn.small", { title: "Choose another open dataset", onclick: (e) => menu(e.currentTarget, [
        ...(list.length > 24 ? [...list].sort((a, b) => (b.touched || 0) - (a.touched || 0)).slice(0, 24) : list).map((x) => ({ label: x.name, icon: FAMILY_ICON[x.family] || "file", sub: x.id === id ? "on show" : x.ram_reserved > 0 ? x.kind : "parked", run: () => go(`/d/${x.id}`) })),
        { label: "Manage the open datasets", icon: "layers", run: () => go("/workspace") },
        { label: "All datasets", icon: "grid", run: () => go("/datasets") }]) }, `${i + 1} of ${list.length} open`),
      h("button.btn.small.icon", { title: `Next open dataset: ${next.name} (.)`, "aria-label": `Next: ${next.name}`, onclick: () => go(`/d/${next.id}`) }, icon("next", 14)));
  }

  // the other datasets in its folder: one click to the next sample, the matching image, the mask
  let sibs = null;
  async function loadSiblings() {
    if (d.target.includes("://")) return;
    try { sibs = await api.get("/api/index/siblings", { dataset: id }); if (!destroyed) drawHead(); }
    catch { sibs = null; }
  }
  function siblingsButton() {
    if (!sibs || !sibs.entries.length) return null;
    const n = sibs.entries.length;
    return h("button.btn.small", { title: `${sibs.folder}: the other datasets in this folder`, onclick: (e) => menu(e.currentTarget, [
      ...sibs.entries.slice(0, 40).map((x) => ({
        label: x.name, icon: FAMILY_ICON[x.family] || "file",
        sub: x.open_as ? "open" : x.family ? x.kind : x.convertible ? "converts to Parquet" : x.kind,
        disabled: !x.family && !x.convertible,
        run: () => {
          if (x.open_as) return go(`/d/${x.open_as}`);
          if (x.family) return openAndGo(x.path, x.family, {}, { kind: x.kind }).catch(showError);
          if (x.convertible) return convertDialog(x.path);
        } })),
      ...(n > 40 ? [{ label: `All ${n} in the folder`, icon: "open", run: () => go(`/open?path=${encodeURIComponent(sibs.folder)}`) }] : []),
      { label: "Browse the folder", icon: "folder", run: () => go(`/open?path=${encodeURIComponent(sibs.folder)}`) }]) },
    icon("folder", 14), `${n} beside it`);
  }

  function drawHead() {
    d = findDs(id) || d;
    const t = (TABS[d.family] || TABS.rows);
    mount(head,
      h("div.ds-title",
        h("div.grow", h("div.row", h("h1", d.name), kindChip(d.kind), h(`span.chip`, d.state)),
          h("div.mono.small.muted.ellipsis", { title: d.target }, d.target)),
        h("div.row",
          switcher(),
          siblingsButton(),
          d.family === "map" || d.family === "image" ? h("a.btn.small", { href: `#/compare?a=${id}`, title: "Show it beside another map or image, moved together" }, icon("compare", 14), "Compare") : null,
          d.target && !String(d.target).includes("://") ? peekButton(d.target) : null,
          d.project ? h("span.chip.project", { title: "The project it is open for" }, d.project) : null,
          h("button.btn.small", { title: "Change this dataset's slice", onclick: () => resize(d) }, `Slice ${bytes(d.ram_cap)}`),
          d.state === "open" ? h("button.btn.small", { onclick: () => park(d) }, icon("park", 14), "Park")
            : d.state === "suspended" ? h("button.btn.small", { onclick: () => resume(d) }, icon("play", 14), "Resume") : null,
          h("button.btn.small.danger", { onclick: () => close(d) }, icon("close", 14), "Close"))),
      tabs(t.map(([k, label]) => ({ id: k, label })), (k) => go(`/d/${id}/${k}`), tab));
  }

  async function drawBody() {
    if (child && child.cleanup) { try { child.cleanup(); } catch (e) { console.error(e); } }
    child = null;
    clear(body);
    root.classList.toggle("full", tab === "map");
    d = findDs(id) || d;
    if (d.state === "declared") { await waitOpen(); if (destroyed) return; d = findDs(id) || d; }
    if (d.state === "failed") {
      mount(body, h("div.screen", h("div.note.bad", h("p", h("b", "This dataset failed to open. "), d.last_error || "")),
        h("p", h("button.btn", { onclick: () => close(d) }, "Close it"))));
      return;
    }
    if (d.state === "suspended" && d.auto_parked && tab !== "trail") {
      // parked by the workspace to make room, not by you: looking at it brings it back
      mount(body, h("div.screen", h("p.muted", `Bringing ${d.name} back where it was…`), progress(null)));
      try { await api.post(`/api/datasets/${d.id}/resume`); await refreshDatasets(); if (destroyed) return; d = findDs(id) || d; }
      catch (e) { mount(body, h("div.screen", errorNote(e), h("p", h("a.btn", { href: "#/workspace" }, "Open datasets: park or close one to make room")))); return; }
    }
    if (d.state === "suspended" && tab !== "trail") {
      mount(body, h("div.screen", h("div.empty", h("h3", "Parked"),
        h("p", d.ram_reserved ? "The reader is closed; the slice is still held." : "The reader is closed and its slice went back to the workspace."),
        h("button.btn.primary", { onclick: () => resume(d) }, "Resume where it was"))));
      return;
    }
    if (tab === "details") return details(body, d);
    if (tab === "trail") return trail(body, d);
    const load = VIEW[tab];
    if (!load) return mount(body, h("p.screen", "No such view."));
    try {
      const mod = await load();
      if (destroyed) return;
      child = (await mod.render(body, d, r.query || {})) || {};
    } catch (e) {
      console.error(e);
      mount(body, h("div.screen", errorNote(e)));
    }
  }

  async function waitOpen() {
    const job = (jobs.get() || []).find((j) => j.kind === "open" && j.meta && j.meta.dataset === id && ["queued", "running"].includes(j.state));
    mount(body, h("div.screen", h("div.panel.pad.stack", h("h2", `Opening ${d.name}`),
      h("p.muted", "Reading its header and building any index it needs. A GEM or FASTQ is indexed once; later opens reuse the index."),
      progress(null))));
    try { if (job) await waitJob(job); } catch { /* the failure shows below */ }
    await refreshDatasets();
  }

  drawHead();
  loadSiblings();
  await drawBody();
  const off = datasets.sub(() => { if (!destroyed) { const nd = findDs(id); if (!nd) { go("/"); return; } const changed = nd.state !== d.state; d = nd; drawHead(); if (changed) drawBody(); } }, false);
  return {
    update: (nr) => {
      r = nr;
      const nt = nr.params.tab || (TABS[d.family] || TABS.rows)[0][0];
      if (nt !== tab) { tab = nt; drawHead(); drawBody(); }
      else if (child && child.update) child.update(nr);
    },
    cleanup: () => { destroyed = true; off(); root.classList.remove("full"); if (child && child.cleanup) child.cleanup(); },
  };
}

// ---- details -------------------------------------------------------------------------
async function details(body, d) {
  mount(body, h("div.screen", h("p.muted", "Reading…")));
  try {
    const x = await api.get(`/api/datasets/${d.id}`);
    const cost = await api.get(`/api/datasets/${d.id}/cost`, { window: (x.full_window || []).join(",") }).catch(() => null);
    const pairs = [
      ["Path", h("span.mono.small", x.target)],
      ["Kind", x.kind], ["View", x.view],
      ["Extent", `${(x.extent.size || []).map(int).join(" × ")} ${x.extent.kind}`],
      ["Bytes per unit", bytes(x.extent.unit_bytes)],
      ["Full window", h("span.mono.small", win(x.full_window))],
      ["Slice", `${bytes(x.ram_cap)} (peak so far ${bytes(x.ram_peak)})`],
      ["Journal key", x.dataset_key ? h("span.mono.small", x.dataset_key.key) : "—"],
    ];
    if (x.pyramid === "gef") pairs.push(["Chip", x.chip || "—"], ["Resolution", x.resolution ? `${x.resolution} nm` : "—"], ["Genes", int(x.n_genes)], ["File", x.file_bytes ? bytes(x.file_bytes) : "remote"]);
    if (x.table) pairs.push(["Table", x.table]);
    if (x.total_rows !== undefined) pairs.push(["Rows", int(x.total_rows)]);
    if (x.n_obs !== undefined) pairs.push(["Cells × genes", `${int(x.n_obs)} × ${int(x.n_vars)}`]);
    if (x.shape) pairs.push(["Shape", x.shape.join(" × ") + (x.dtype ? ` ${x.dtype}` : "")]);
    if (x.voxel_mm) pairs.push(["Voxel", x.voxel_mm.map((v) => v.toFixed(2)).join(" × ") + " mm"]);
    if (x.sequence) pairs.push(["Sequence", x.sequence]);
    const parts = [h("div.section", h("h2", "What it is"), kv(pairs))];
    if (x.levels) {
      parts.push(h("div.section", h("h2", "Bin pyramid"),
        h("p.small.muted", "Each level is a complete matrix that SAW computed; zooming out picks a coarser one, so a whole chip costs about what a close-up does."),
        table([
          { key: "bin", label: "Bin", render: (l) => `bin${l.bin}`, sort: (l) => l.bin },
          { key: "observations", label: "Observations", num: true, render: (l) => int(l.observations) },
          { key: "genes", label: "Genes", num: true, render: (l) => int(l.genes) },
        ], x.levels)));
    }
    if (x.schema) parts.push(h("div.section", h("h2", "Columns"), h("pre.code", x.schema.join("\n"))));
    if (cost) {
      parts.push(h("div.section", h("h2", "The whole of it, at full detail"),
        h("p.small.muted", "What loading everything at once would take — read from metadata, nothing loaded."),
        kv([["Units", `${int(cost.units)} ${cost.unit}`], ["Would hold", cost.total_human], ["Peak while loading", bytes(cost.peak_bytes)],
          ["Read", cost.read_human || "—"], ["Chunks", int(cost.chunks)],
          ["Fits the slice", cost.fits_whole === null ? "no budget" : cost.fits_whole ? "yes" : "no — " + (cost.advice || "")]])));
    }
    mount(body, h("div.screen", parts));
  } catch (e) { mount(body, h("div.screen", errorNote(e))); }
  return {};
}

// ---- trail: every piece of this dataset in the journal, and where you have looked ---------
async function trail(body, d) {
  const cov = h("div");
  const list = h("div");
  const story = h("div");
  mount(body, h("div.screen",
    h("div.section", h("div.section-head", h("h2", "Visits, places and notes")), story),
    h("div.cols-2",
      h("div.section", h("div.section-head", h("h2", "Where you have looked")), cov),
      h("div.section", h("div.section-head", h("h2", "Pieces"), h("a.btn.small.quiet", { href: `#/journal?dataset=${d.id}` }, "Search in the journal")), list))));
  trailView(story, d.id, { open: d });
  try {
    const r = await api.get("/api/journal", { dataset: d.id, limit: 200 });
    mount(list, r.entries.length ? table([
      { key: "t", label: "When", render: (e) => ago(e.t), sort: (e) => e.t },
      { key: "op", label: "Op" },
      { key: "window", label: "Window", render: (e) => h("span.mono.small", win(e.window)) },
      { key: "level", label: "Level", render: (e) => level(e.level) },
      { key: "units", label: "Units", num: true, render: (e) => int(e.units) },
      { key: "bytes", label: "Bytes", num: true, render: (e) => bytes(e.bytes) },
    ], r.entries) : h("div.empty", h("p", "Nothing from this dataset is in the journal yet.")));
  } catch (e) { mount(list, errorNote(e)); }
  if (d.family === "map" || d.family === "image") {
    try {
      const f = await api.frame("/api/journal/coverage", { dataset: d.id, shape: 256 });
      const m = f.meta;
      const img = f.arrays.coverage.data;
      mount(cov, m.pieces ? h("div.stack",
        heatmap(img, m.shape[1], m.shape[0], { label: "times streamed", log: false, height: 320, extent: m.extent }),
        h("p.small.muted", `${int(m.pieces)} pieces; ${(m.seen_fraction * 100).toFixed(1)}% of the extent has been looked at, at any level.`))
        : h("div.empty", h("p", "No windows recorded yet.")));
    } catch (e) { mount(cov, errorNote(e)); }
  } else {
    mount(cov, h("p.muted", "Coverage maps are drawn for 2-D datasets (maps and images)."));
  }
  return {};
}

// ---- lifecycle actions -----------------------------------------------------------------
async function park(d) {
  try { await api.post(`/api/datasets/${d.id}/park`, { release: true }); toast(`${d.name} parked; its slice went back to the workspace`, "good"); await refreshDatasets(); }
  catch (e) { showError(e); }
}
async function resume(d) {
  try { await api.post(`/api/datasets/${d.id}/resume`); await refreshDatasets(); }
  catch (e) { showError(e, "Resume"); }
}
async function close(d) {
  if (!(await confirm(`Close ${d.name}?`, "Its slice goes back to the workspace. The journal and your selections keep what you looked at.", "Close", true))) return;
  try { await api.del(`/api/datasets/${d.id}`); await refreshDatasets(); go("/"); }
  catch (e) { showError(e); }
}
async function resize(d) {
  const input = h("input.input", { value: sizeArg(d.ram_cap) });
  const err = h("div");
  dialog({ title: `Slice for ${d.name}`, body: h("div.stack",
    h("p.small", "The new slice is reserved before the old one is let go; if it cannot be, nothing changes."),
    h("label.field", h("span", "Slice (for example 512MB or 2GB)"), input), err),
  actions: [{ label: "Cancel" }, { label: "Change", primary: true, run: async () => {
    try { await api.post(`/api/datasets/${d.id}/resize`, { ram: input.value.trim() }); await refreshDatasets(); return true; }
    catch (e) { mount(err, errorNote(e)); return false; }
  } }] });
}

export { secs, when, basename };
