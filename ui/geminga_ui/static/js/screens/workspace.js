// Open datasets: the whole list at once — twenty, fifty, a hundred — with what each holds, when
// it was last used and what it is open for. Filter, group, sort; select many and park, resume,
// close, resize or file them under a project in one step.

import { h, icon, mount, clear, debounce } from "../dom.js";
import { api } from "../api.js";
import { datasets, budget, refreshDatasets, settings } from "../state.js";
import { bytes, int, ago, when, plural, sizeArg, win } from "../format.js";
import { kindChip, errorNote, showError, toast, dialog, confirm, menu, seg } from "../components/ui.js";
import { setScreenCommands } from "../actions.js";
import { go, noteHash } from "../router.js";
import { projectDialog } from "../components/projects.js";
import { trailView } from "../components/trailview.js";

const FAMILY_ICON = { map: "map", rows: "rows", image: "image", volume: "volume", sequence: "sequence" };
const FAMILY_NAME = { map: "Maps", rows: "Cells and tables", image: "Images", volume: "Volumes", sequence: "Reads" };
const GROUPS = [["none", "No groups"], ["project", "By project"], ["family", "By type"], ["state", "By state"], ["folder", "By folder"]];
const SORTS = [["opened", "In the order opened"], ["used", "Last used first"], ["name", "Name"], ["slice", "Slice, largest first"], ["inuse", "In use, most first"]];
const PREF = "geminga.workspace.view";
const loadPref = () => { try { return JSON.parse(localStorage.getItem(PREF) || "{}"); } catch { return {}; } };
const resident = (d) => d.ram_reserved > 0;
const stateOf = (d) => (d.state === "failed" ? "failed" : d.state === "declared" ? "opening" : resident(d) && d.state === "open" ? "resident" : resident(d) ? "parked, slice held" : "parked");

export async function render(root, r) {
  const pref = loadPref();
  let q = r.query.q || "", group = r.query.group || pref.group || "none", sort = pref.sort || "opened";
  let project = r.query.project || "";
  let dense = pref.dense !== false;
  const selected = new Set();
  let lastClicked = null, summary = null, detail = null, order = [], live = new Map();

  const sumHost = h("div.ws-summary");
  const filter = h("input.input", { type: "search", value: q, placeholder: "Filter by name, path, kind, project or state", "aria-label": "Filter the open datasets" });
  const groupSel = h("select.select", { "aria-label": "Group" }, GROUPS.map(([id, l]) => h("option", { value: id, selected: id === group }, l)));
  const sortSel = h("select.select", { "aria-label": "Sort" }, SORTS.map(([id, l]) => h("option", { value: id, selected: id === sort }, l)));
  const bar = h("div.ws-selbar", { role: "toolbar", "aria-label": "Actions on the selected datasets" });
  const listHost = h("div.ws-list");
  const side = h("aside.panel.pad.stack.ws-side");
  const denseHost = h("div");
  const drawDense = () => mount(denseHost, seg([{ id: "dense", label: "Compact" }, { id: "roomy", label: "Roomy" }], dense ? "dense" : "roomy", (id) => { dense = id === "dense"; save(); drawDense(); draw(); }, "Row height"));
  drawDense();

  mount(root, h("section.screen.wide.ws",
    h("div.screen-head", h("h1", "Open datasets"),
      h("div.row",
        h("button.btn", { onclick: (e) => menu(e.currentTarget, [
          { label: "Equal slices", sub: "the same share of the ceiling each", icon: "grid", run: () => rebalance("equal") },
          { label: "Fit slices to use", sub: "one and a half times each one's peak", icon: "layers", run: () => rebalance("fit") }]) }, icon("layers", 14), "Rebalance"),
        h("button.btn", { onclick: () => parkIdle(), title: "Park every dataset not used in the last ten minutes. Each keeps its place." }, icon("park", 14), "Park idle"),
        h("a.btn.primary", { href: "#/datasets" }, icon("plus", 14), "Open more")),
      h("p.sub", "Everything open, however many. A parked dataset keeps its place and costs no memory; looking at it brings it back, and the one used longest ago steps aside if room is needed.")),
    sumHost,
    h("div.row.ws-filters", h("div.grow", filter), groupSel, sortSel, denseHost),
    bar,
    h("div.split.ws-grid", listHost, side)));

  function save() { try { localStorage.setItem(PREF, JSON.stringify({ group, sort, dense })); } catch { /* this page only */ } }
  function address() {
    const qs = new URLSearchParams();
    if (project) qs.set("project", project);
    if (group !== "none") qs.set("group", group);
    const t = qs.toString();
    history.replaceState(null, "", `#/workspace${t ? `?${t}` : ""}`);
    noteHash();
  }

  async function loadSummary() {
    try { summary = await api.get("/api/workspace"); drawSummary(); } catch (e) { mount(sumHost, errorNote(e)); }
  }

  function drawSummary() {
    if (!summary) return;
    const s = summary, list = datasets.get() || [];
    const saved = s.saved || {};
    mount(sumHost,
      h("p.ws-figures",
        h("b", int(s.open)), ` open: `, h("b", int(s.resident)), ` resident holding ${bytes(s.reserved)} of ${bytes(s.capacity)}, `,
        h("b", int(s.parked)), ` parked. `, `${bytes(s.free)} free; the next dataset opens with ${bytes(s.default_slice)}. `,
        s.auto_park ? "Room is made by taking back what idle datasets never used, then by parking the one used longest ago." : h("span", "Making room automatically is off (", h("a", { href: "#/settings" }, "Settings"), ")."), " ",
        h("button.linklike", { onclick: () => projectDialog() }, s.project ? `Project ${s.project}` : "No project")),
      saved.restorable ? h("div.note", h("p", `${plural(saved.restorable, "dataset", "datasets")} from your last session (${ago(saved.saved_at)}) ${saved.restorable === 1 ? "is" : "are"} not open. `,
        h("button.btn.small.primary", { onclick: () => restore() }, "Bring them back, parked"),
        h("span.small.muted", " Each returns at its place and takes no memory until you look at it."))) : null,
      !list.length && !saved.restorable ? null : null);
  }

  function rows() {
    const words = q.trim().toLowerCase().split(/\s+/).filter(Boolean);
    let out = (datasets.get() || []).map((d) => {
      const l = live.get(d.id);                   // fresher numbers from the budget stream
      return l ? { ...d, state: l.state, ram_reserved: l.reserved, ram_used: l.used, ram_peak: l.peak, ram_cap: l.slice, touched: l.touched, pinned: l.pinned, project: l.project } : d;
    });
    if (project) out = out.filter((d) => (project === "-" ? !d.project : d.project === project));
    if (words.length) out = out.filter((d) => {
      const hay = [d.name, d.target, d.kind, d.family, d.project, stateOf(d), d.note, d.pinned ? "pinned" : ""].filter(Boolean).join(" ").toLowerCase();
      return words.every((w) => hay.includes(w));
    });
    const num = (id) => Number(String(id).replace(/\D/g, "")) || 0;
    const cmp = {
      opened: (a, b) => num(a.id) - num(b.id),
      used: (a, b) => (b.touched || 0) - (a.touched || 0),
      name: (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }),
      slice: (a, b) => (b.ram_cap || 0) - (a.ram_cap || 0),
      inuse: (a, b) => (b.ram_used || 0) - (a.ram_used || 0),
    }[sort];
    return out.sort(cmp);
  }

  function keyOf(d) {
    if (group === "project") return d.project || "No project";
    if (group === "family") return FAMILY_NAME[d.family] || d.family || "Other";
    if (group === "state") return stateOf(d);
    if (group === "folder") return d.folder || (d.target.includes("://") ? "Remote" : "");
    return "";
  }

  function meter(d) {
    const cap = Math.max(d.ram_cap || 1, 1);
    const used = Math.min(100, ((d.ram_used || 0) / cap) * 100), peak = Math.min(100, ((d.ram_peak || 0) / cap) * 100);
    return h(`div.ws-meter${resident(d) ? "" : ".off"}`, { title: `slice ${bytes(d.ram_cap)}${resident(d) ? "" : " (not held while parked)"}, in use ${bytes(d.ram_used)}, peak ${bytes(d.ram_peak)}` },
      h("div.ws-meter-bar", h("i.used", { style: `width:${used}%` }), peak > 0 ? h("i.peak", { style: `left:${peak}%` }) : null),
      h("span.ws-meter-text", resident(d) ? `${bytes(d.ram_used, 0)} of ${bytes(d.ram_cap, 0)}` : bytes(d.ram_cap, 0)));
  }

  function row(d) {
    const st = stateOf(d);
    const box = h("input", { type: "checkbox", checked: selected.has(d.id), "aria-label": `Select ${d.name}` });
    box.addEventListener("click", (e) => {
      e.stopPropagation();
      if (e.shiftKey && lastClicked && order.includes(lastClicked)) {
        const a = order.indexOf(lastClicked), b = order.indexOf(d.id);
        for (const id of order.slice(Math.min(a, b), Math.max(a, b) + 1)) { if (box.checked) selected.add(id); else selected.delete(id); }
      } else if (box.checked) selected.add(d.id); else selected.delete(d.id);
      lastClicked = d.id;
      draw();
    });
    const act = (label, ic, fn, cls = "") => h(`button.btn.small.quiet.icon${cls}`, { title: label, "aria-label": `${label}: ${d.name}`, onclick: (e) => { e.stopPropagation(); fn(); } }, icon(ic, 14));
    const tr = h(`tr.ws-row.clickable${selected.has(d.id) ? ".selected" : ""}${detail === d.id ? ".current" : ""}${resident(d) ? "" : ".parked"}`, { tabIndex: 0 },
      h("td.ws-check", box),
      h("td", h("div.ws-name", h(`i.dot.${st.split(",")[0].replace(" ", "-")}`, { title: st }), icon(FAMILY_ICON[d.family] || "file", 14),
        h("a", { href: `#/d/${d.id}`, title: d.target, onclick: (e) => e.stopPropagation() }, d.name),
        d.pinned ? h("span.ws-pin", { title: "Pinned: never parked to make room" }, icon("pin", 12)) : null)),
      h("td", kindChip(d.kind)),
      group === "project" ? null : h("td", d.project ? h("span.chip.project", d.project) : h("span.muted", "")),
      group === "state" ? null : h("td.ws-state", h("span.small", st)),
      h("td.ws-mem", meter(d)),
      h("td.small", { title: d.touched ? when(d.touched) : "" }, d.touched ? ago(d.touched) : ""),
      dense ? null : h("td.small.mono.muted.ellipsis", d.window ? win(d.window) : ""),
      h("td.ws-acts",
        resident(d) && d.state === "open" ? act("Park", "park", () => one("park", d)) : act("Resume", "play", () => one("resume", d)),
        act(d.pinned ? "Unpin" : "Pin", "pin", () => one(d.pinned ? "unpin" : "pin", d), d.pinned ? ".on" : ""),
        act("Close", "close", () => closeMany([d.id]))));
    tr.addEventListener("click", () => { detail = detail === d.id ? null : d.id; draw(); });
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target === tr) go(`/d/${d.id}`); if (e.key === " " && e.target === tr) { e.preventDefault(); box.click(); } });
    return tr;
  }

  function tableOf(list) {
    return h("div.table-wrap", h(`table.t.ws-table${dense ? ".dense" : ""}`,
      h("thead", h("tr", h("th.ws-check", h("input", { type: "checkbox", "aria-label": "Select all shown", checked: list.length > 0 && list.every((d) => selected.has(d.id)),
        onclick: (e) => { for (const d of list) { if (e.target.checked) selected.add(d.id); else selected.delete(d.id); } draw(); } })),
      h("th", "Dataset"), h("th", "Kind"), group === "project" ? null : h("th", "Project"), group === "state" ? null : h("th", "State"), h("th", "Memory"), h("th", "Used"), dense ? null : h("th", "Window"), h("th", ""))),
      h("tbody", list.map(row))));
  }

  function draw() {
    const all = datasets.get() || [];
    for (const id of [...selected]) if (!all.some((d) => d.id === id)) selected.delete(id);
    const list = rows();
    order = list.map((d) => d.id);
    drawBar(list);
    if (!all.length) {
      mount(listHost, h("div.empty", h("h3", "Nothing is open"), h("p", "Open datasets from the list of everything under your folders: one, or a whole folder at once."),
        h("a.btn.primary", { href: "#/datasets" }, "Choose datasets")));
      drawSide();
      return;
    }
    if (!list.length) { mount(listHost, h("div.empty", h("p", "No open dataset matches."), h("button.btn.small", { onclick: () => { q = ""; filter.value = ""; project = ""; address(); draw(); } }, "Show all"))); drawSide(); return; }
    if (group === "none") mount(listHost, tableOf(list));
    else {
      const groups = new Map();
      for (const d of list) { const k = keyOf(d); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(d); }
      mount(listHost, [...groups.entries()].sort((a, b) => a[0].localeCompare(b[0])).map(([k, xs]) => {
        const held = xs.filter(resident);
        return h("details.ws-group", { open: true },
          h("summary", h("b", k || "Here"), h("span.small.muted", ` ${plural(xs.length, "dataset", "datasets")}, ${held.length} resident holding ${bytes(held.reduce((a, d) => a + d.ram_reserved, 0))}`),
            h("span.grow"),
            h("button.btn.small.quiet", { onclick: (e) => { e.preventDefault(); const allIn = xs.every((d) => selected.has(d.id)); for (const d of xs) { if (allIn) selected.delete(d.id); else selected.add(d.id); } draw(); } }, xs.every((d) => selected.has(d.id)) ? "Deselect" : "Select")),
          tableOf(xs));
      }));
    }
    drawSide();
  }

  function drawBar(list) {
    const n = selected.size;
    if (!n) { mount(bar, h("span.small.muted", `${plural(list.length, "dataset", "datasets")} shown. Select rows to act on several at once; Shift selects a range.`)); bar.classList.remove("on"); return; }
    bar.classList.add("on");
    const ids = [...selected];
    mount(bar, h("b", `${n} selected`),
      h("button.btn.small", { onclick: () => bulk("park", ids) }, icon("park", 14), "Park"),
      h("button.btn.small", { onclick: () => bulk("resume", ids) }, icon("play", 14), "Resume"),
      h("button.btn.small", { onclick: () => sliceDialog(ids) }, "Slice"),
      h("button.btn.small", { onclick: () => projectFor(ids) }, icon("folder", 14), "Project"),
      h("button.btn.small", { onclick: () => bulk("pin", ids) }, icon("pin", 14), "Pin"),
      h("button.btn.small", { onclick: () => bulk("unpin", ids) }, "Unpin"),
      h("button.btn.small.danger", { onclick: () => closeMany(ids) }, icon("close", 14), "Close"),
      h("span.grow"),
      h("button.btn.small.quiet", { onclick: () => { selected.clear(); draw(); } }, "Clear the selection"));
  }

  let sideFor = null;
  function drawSide() {
    const d = (datasets.get() || []).find((x) => x.id === detail);
    if (!d) {
      sideFor = null;
      mount(side, h("p.muted", "Choose a row to see where you were in it, the notes on it, and its trail."));
      return;
    }
    if (sideFor === d.id) return;                 // the trail is not refetched on every budget tick
    sideFor = d.id;
    const trailHost = h("div");
    mount(side, h("h2", d.name), h("p.mono.small.muted.ellipsis", { title: d.target }, d.target),
      h("div.row", h("a.btn.small.primary", { href: `#/d/${d.id}` }, "Go to it"), h("a.btn.small", { href: `#/d/${d.id}/trail` }, "Full trail"),
        h("button.btn.small", { onclick: () => rename(d) }, "Rename")),
      trailHost);
    trailView(trailHost, d.id, { open: d, compact: true });
  }

  // ---- actions ------------------------------------------------------------------------------
  async function after(res, verb) {
    await refreshDatasets();
    loadSummary();
    if (res && res.failed && res.failed.length) toast(`${res.failed.length} could not be ${verb}: ${res.failed[0].error}`, "error", 9000);
  }
  async function bulk(action, ids, extra = {}) {
    try { await after(await api.post("/api/workspace/bulk", { action, ids, ...extra }), { park: "parked", resume: "resumed", resize: "resized", close: "closed" }[action] || "changed"); }
    catch (e) { showError(e); }
  }
  const one = (action, d) => bulk(action, [d.id]);
  async function closeMany(ids) {
    const names = (datasets.get() || []).filter((d) => ids.includes(d.id)).map((d) => d.name);
    if (!(await confirm(ids.length === 1 ? `Close ${names[0]}?` : `Close ${ids.length} datasets?`,
      "Their slices go back to the workspace. The journal keeps where you were in each, so reopening returns you there.", "Close", true))) return;
    for (const id of ids) selected.delete(id);
    if (ids.includes(detail)) detail = null;
    await bulk("close", ids);
  }
  function sliceDialog(ids) {
    const first = (datasets.get() || []).find((d) => d.id === ids[0]);
    const input = h("input.input", { value: first ? sizeArg(first.ram_cap) : "256MB" });
    const err = h("div");
    dialog({ title: `Slice for ${plural(ids.length, "dataset", "datasets")}`, body: h("div.stack",
      h("p.small", "Each keeps its place. One that cannot have the new slice keeps its old one."),
      h("label.field", h("span", "Slice each (for example 256MB or 1GB)"), input), err),
    actions: [{ label: "Cancel" }, { label: "Change", primary: true, run: async () => {
      try { await after(await api.post("/api/workspace/bulk", { action: "resize", ids, ram: input.value.trim() }), "resized"); return true; }
      catch (e) { mount(err, errorNote(e)); return false; }
    } }] });
  }
  async function projectFor(ids) {
    let names = [];
    try { names = (await api.get("/api/projects")).projects.map((p) => p.name); } catch { /* typed instead */ }
    const input = h("input.input", { placeholder: "A project's name; empty for none", value: (settings.get() || {}).project || "", list: "ws-projects" });
    dialog({ title: `Project for ${plural(ids.length, "dataset", "datasets")}`, body: h("div.stack",
      h("p.small", "Files the datasets under a project in the catalog and groups them here. Reads are filed under the project in use, shown in the rail."),
      h("label.field", h("span", "Project"), input), h("datalist", { id: "ws-projects" }, names.map((n) => h("option", { value: n })))),
    actions: [{ label: "Cancel" }, { label: "Set", primary: true, run: async () => { await bulk("project", ids, { project: input.value.trim() }); return true; } }] });
  }
  function rename(d) {
    const input = h("input.input", { value: d.name });
    dialog({ title: "Rename", body: h("label.field", h("span", "Name shown in the lists (the file is not renamed)"), input),
      actions: [{ label: "Cancel" }, { label: "Rename", primary: true, run: async () => {
        await api.post(`/api/datasets/${d.id}/meta`, { name: input.value.trim() }); sideFor = null; await refreshDatasets(); return true;
      } }] });
  }
  async function rebalance(mode) {
    try {
      const res = await api.post("/api/workspace/rebalance", { mode, ids: selected.size ? [...selected] : undefined });
      await after(res, "resized");
      toast(res.changed.length ? `${plural(res.changed.length, "slice", "slices")} changed` : "The slices were already so.", "good", 3000);
    } catch (e) { showError(e); }
  }
  async function parkIdle() {
    try {
      const res = await api.post("/api/workspace/park-idle", { minutes: 10 });
      await after(res, "parked");
      toast(res.parked.length ? `${plural(res.parked.length, "dataset", "datasets")} parked` : "Nothing has been idle for ten minutes.", "good", 3000);
    } catch (e) { showError(e); }
  }
  async function restore() {
    try {
      const res = await api.post("/api/workspace/restore", {});
      await after(res, "restored");
      toast(`${plural(res.opened.length, "dataset", "datasets")} brought back, parked`, "good", 3500);
    } catch (e) { showError(e); }
  }

  filter.addEventListener("input", debounce(() => { q = filter.value; draw(); }, 120));
  groupSel.addEventListener("change", () => { group = groupSel.value; save(); address(); draw(); });
  sortSel.addEventListener("change", () => { sort = sortSel.value; save(); draw(); });
  const redraw = debounce(() => { draw(); drawSummary(); }, 80);
  // The budget stream carries every dataset's numbers; the list follows it without asking again,
  // and is redrawn only when a number a person can see has changed.
  let sig = "";
  function follow(b) {
    if (!b || !b.datasets) return;
    live = new Map(b.datasets.map((d) => [d.id, d]));
    const now = b.datasets.map((d) => `${d.id}:${d.state}:${d.reserved >> 20}:${d.used >> 20}:${d.pinned ? 1 : 0}:${d.project || ""}`).join("|");
    if (now === sig) return;
    sig = now;
    if (document.querySelector(".dialog-backdrop, .popover")) return;      // not under an open menu
    redraw();
    loadSummarySoon();
  }
  const loadSummarySoon = debounce(() => loadSummary(), 600);
  const offs = [datasets.sub(() => { redraw(); loadSummarySoon(); }, false), budget.sub(follow, false)];
  setScreenCommands("Open datasets", [
    { id: "ws-park-idle", title: "Park the idle datasets", icon: "park", run: () => parkIdle() },
    { id: "ws-equal", title: "Give every resident dataset an equal slice", icon: "layers", run: () => rebalance("equal") },
    { id: "ws-fit", title: "Fit every slice to what the dataset uses", icon: "layers", run: () => rebalance("fit") },
    { id: "ws-project", title: "Choose the project", icon: "folder", run: () => projectDialog() },
  ]);
  draw();
  await loadSummary();
  return {
    update: (nr) => { project = nr.query.project || ""; draw(); },
    cleanup: () => { offs.forEach((f) => f()); clear(side); },
  };
}
