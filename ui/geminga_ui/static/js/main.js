// GEMINGA UI — the shell: rail, budget strip, and whichever screen the fragment names.

import { h, icon, pulsar, mount, clear } from "./dom.js";
import { api, connect, onConnection, on, leaveScreen } from "./api.js";
import { boot, datasets, jobs, hello, settings, applyTheme, active, ghost } from "./state.js";
import { route, onRoute, dispatch, go } from "./router.js";
import { budgetStrip } from "./components/budget-strip.js";
import { toast, showError } from "./components/ui.js";
import { openPalette, paletteOpen, closePalette } from "./components/palette.js";
import { showKeys } from "./components/keys.js";
import { registerGlobal, setScreenCommands, typing } from "./actions.js";
import { bytes } from "./format.js";
import { projectButton, projectDialog } from "./components/projects.js";
import { openHelp } from "./components/docs.js";
import { startTour } from "./components/tour.js";

const app = document.getElementById("app");

const SCREENS = {
  home: () => import("./screens/home.js"),
  datasets: () => import("./screens/datasets.js"),
  workspace: () => import("./screens/workspace.js"),
  compare: () => import("./screens/compare.js"),
  study: () => import("./screens/study.js"),
  open: () => import("./screens/open.js"),
  peek: () => import("./screens/peek.js"),
  dataset: () => import("./screens/dataset.js"),
  journal: () => import("./screens/journal.js"),
  library: () => import("./screens/library.js"),
  catalog: () => import("./screens/catalog.js"),
  inventory: () => import("./screens/inventory.js"),
  console: () => import("./screens/console.js"),
  fetch: () => import("./screens/fetch.js"),
  gpu: () => import("./screens/gpu.js"),
  jobs: () => import("./screens/jobs.js"),
  settings: () => import("./screens/settings.js"),
  docs: () => import("./screens/docs.js"),
};

route("/", SCREENS.home);
route("/datasets", SCREENS.datasets);
route("/workspace", SCREENS.workspace);
route("/compare", SCREENS.compare);
route("/study", SCREENS.study);
route("/open", SCREENS.open);
route("/peek", SCREENS.peek);
route("/d/:id", SCREENS.dataset);
route("/d/:id/:tab", SCREENS.dataset);
route("/journal", SCREENS.journal);
route("/library", SCREENS.library);
route("/library/:sid", SCREENS.library);
route("/catalog", SCREENS.catalog);
route("/inventory", SCREENS.inventory);
route("/console", SCREENS.console);
route("/fetch", SCREENS.fetch);
route("/gpu", SCREENS.gpu);
route("/jobs", SCREENS.jobs);
route("/settings", SCREENS.settings);
route("/docs", SCREENS.docs);
route("/docs/:page", SCREENS.docs);

const NAV = [
  { href: "#/", label: "Home", icon: "home", match: (p) => p === "/" },
  { href: "#/datasets", label: "Datasets", icon: "grid", match: (p) => p === "/datasets" },
  { href: "#/open", label: "Open", icon: "open", match: (p) => p === "/open" },
  { href: "#/peek", label: "Look inside", icon: "eye", match: (p) => p === "/peek" },
  { href: "#/compare", label: "Compare", icon: "compare", match: (p) => p === "/compare" },
  { href: "#/study", label: "Studies", icon: "volume", match: (p) => p === "/study" },
  { href: "#/console", label: "Console", icon: "console", match: (p) => p.startsWith("/console") },
  { group: "datasets" },
  { href: "#/journal", label: "Journal", icon: "journal", match: (p) => p.startsWith("/journal") },
  { href: "#/library", label: "Library", icon: "library", match: (p) => p.startsWith("/library") },
  { href: "#/catalog", label: "Catalog", icon: "catalog", match: (p) => p.startsWith("/catalog") },
  { href: "#/inventory", label: "Inventory", icon: "inventory", match: (p) => p.startsWith("/inventory") },
  { href: "#/fetch", label: "Fetch", icon: "fetch", match: (p) => p.startsWith("/fetch") },
  { heading: "This machine" },
  { href: "#/gpu", label: "GPU", icon: "gpu", match: (p) => p.startsWith("/gpu") },
  { href: "#/jobs", label: "Jobs", icon: "jobs", match: (p) => p.startsWith("/jobs"), count: "jobs" },
  { href: "#/settings", label: "Settings", icon: "settings", match: (p) => p.startsWith("/settings") },
];

const FAMILY_ICON = { map: "map", rows: "rows", image: "image", volume: "volume", sequence: "sequence" };

let main, nav, foot, current = null, currentPath = null;
const isMac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || "");

function shell() {
  nav = h("ul.nav");
  foot = h("div.rail-foot");
  const finder = h("button.finder", { type: "button", title: "Find a dataset, a file, a place, a region, a gene or a command", onclick: () => openPalette() },
    icon("search", 15), h("span", "Find anything"), h("span.finder-keys", h("kbd", isMac ? "⌘" : "Ctrl"), h("kbd", "K")));
  const rail = h("nav.rail", { "aria-label": "GEMINGA" },
    h("a.brand", { href: "#/" }, pulsar(30), h("div", h("b", "GEMINGA"), h("span", "memory-budgeted explorer"))),
    h("div.finder-host", finder, projectButton()),
    nav,
    h("div.rail-aid",
      h("a.rail-docs", { href: "#/docs", title: "Every guide, searchable: Start here, each screen, language models, and how to change GEMINGA yourself" },
        icon("book", 15), h("span", "Docs")),
      h("button.rail-help", { type: "button", title: "The part of the guide about the screen you are on", onclick: () => openHelp(currentPath || "/") },
        icon("help", 15), h("span", "Help"), h("kbd", "F1"))),
    foot);
  const top = h("div.topbar",
    h("button.menu-btn", { "aria-label": "Menu", onclick: () => app.classList.toggle("nav-open") }, icon("menu", 20)),
    pulsar(24), h("b", "GEMINGA"),
    h("button.menu-btn.top-find", { "aria-label": "Find anything", onclick: () => openPalette() }, icon("search", 18)),
    h("button.menu-btn", { "aria-label": "Help for this screen", onclick: () => openHelp(currentPath || "/") }, icon("help", 18)));
  main = h("main.main", { id: "main", tabIndex: -1 });
  mount(app, top, rail, h("div.strip-host", budgetStrip()), main);
  rail.addEventListener("click", (e) => { if (e.target.closest("a")) app.classList.remove("nav-open"); });
}

// The open datasets in the rail. A few are a plain list. Past eight the list gets a filter, its
// own scroll, and groups by project, so fifty stay findable; the manager is one click away.
let railFilter = "";
const RAIL_MANY = 8;

function railDatasets(path, ds) {
  const out = [];
  const held = ds.filter((d) => d.ram_reserved > 0).length;
  out.push(h("li.nav-group.nav-open-head",
    h("a", { href: "#/workspace", "aria-current": path === "/workspace" ? "page" : null, title: `Manage the open datasets: filter, group, park, resume, close or resize many at once${held === ds.length ? "" : `\n${held} of ${ds.length} hold memory now; the rest are parked`}` },
      h("span", ds.length ? `Open datasets` : "No dataset open"),
      ds.length ? h("span.count", held === ds.length ? String(ds.length) : `${held}/${ds.length}`) : null)));
  if (!ds.length) return out;
  const many = ds.length > RAIL_MANY;
  const words = railFilter.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const shown = words.length ? ds.filter((d) => words.every((w) => `${d.name} ${d.kind} ${d.project || ""}`.toLowerCase().includes(w))) : ds;
  const item = (d) => {
    const here = path === `/d/${d.id}` || path.startsWith(`/d/${d.id}/`);
    const parked = !(d.ram_reserved > 0);
    return h(`li.ds${parked ? ".parked" : ""}`, h("a", { href: `#/d/${d.id}`, "aria-current": here ? "page" : null,
      title: `${d.target}\n${parked ? "parked: its place is kept, it holds no memory" : `${d.state}, slice ${bytes(d.ram_cap)}`}${d.project ? `\nproject ${d.project}` : ""}${ds.length > 1 ? "\n, and . step through the open datasets" : ""}` },
      h(`i.dot.${parked ? "suspended" : d.state}`), icon(FAMILY_ICON[d.family] || "file", 14), h("span.label", d.name),
      d.pinned ? icon("pin", 11) : null));
  };
  const list = h(`ul.nav-ds${many ? ".many" : ""}`);
  const projects = [...new Set(shown.map((d) => d.project || ""))];
  if (many && projects.length > 1) {
    for (const p of projects.sort((a, b) => (a === "" ? 1 : b === "" ? -1 : a.localeCompare(b)))) {
      const xs = shown.filter((d) => (d.project || "") === p);
      list.append(h("li.nav-ds-group", p || "No project", h("span.count", String(xs.length))));
      xs.forEach((d) => list.append(item(d)));
    }
  } else shown.forEach((d) => list.append(item(d)));
  if (!shown.length) list.append(h("li.nav-ds-none", "None matches"));
  if (many) {
    const input = h("input.rail-filter", { type: "search", value: railFilter, placeholder: `Filter ${ds.length} open`, "aria-label": "Filter the open datasets" });
    input.addEventListener("input", () => {
      railFilter = input.value;
      const at = input.selectionStart;
      drawNav(currentPath || "/");
      const again = nav.querySelector(".rail-filter");
      if (again) { again.focus(); again.setSelectionRange(at, at); }
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { const first = list.querySelector("li.ds a"); if (first) { railFilter = ""; first.click(); } }
      if (e.key === "Escape") { railFilter = ""; drawNav(currentPath || "/"); }
    });
    out.push(h("li.rail-filter-host", input));
  }
  out.push(h("li.nav-ds-host", list));
  return out;
}

function drawNav(path) {
  const keep = nav.querySelector(".nav-ds");
  const scroll = keep ? keep.scrollTop : 0;
  clear(nav);
  const ds = datasets.get() || [];
  const running = (jobs.get() || []).filter((j) => j.state === "running" || j.state === "queued").length;
  for (const item of NAV) {
    if (item.group === "datasets") {
      railDatasets(path, ds).forEach((el) => nav.append(el));
      nav.append(h("li.nav-group", "Records"));
      continue;
    }
    if (item.heading) { nav.append(h("li.nav-group", item.heading)); continue; }
    const here = item.match(path);
    nav.append(h("li", h("a", { href: item.href, "aria-current": here ? "page" : null }, icon(item.icon), item.label,
      item.count === "jobs" && running ? h("span.count", String(running)) : null)));
  }
  const again = nav.querySelector(".nav-ds");
  if (again && scroll) again.scrollTop = scroll;
}

function drawFoot(up) {
  const hh = hello.get();
  clear(foot);
  foot.append(
    h(`span.conn${up ? "" : ".down"}`, h("i"), up ? `connected to ${hh ? hh.host : "server"}` : "reconnecting…"),
    hh ? h("div", `GEMINGA ${hh.geminga}, UI ${hh.ui}`) : null);
}

async function show(r) {
  const path = r.path;
  closePalette();
  drawNav(path);
  // the same screen with new parameters handles it itself when it can
  if (r.route && current && current.path === path && current.update) { current.update(r); return; }
  if (current && current.cleanup) { try { current.cleanup(); } catch (e) { console.error(e); } }
  leaveScreen();                                            // what it was still fetching stops
  if (!r.route) {
    current = null;
    currentPath = path;
    setScreenCommands("", []);
    mount(main, h("section.screen", h("h1", "Not here"), h("p", "That page does not exist. "), h("a", { href: "#/" }, "Home")));
    return;
  }
  setScreenCommands("", []);
  ghost.set(null);
  active.set(r.params.id || null);
  app.classList.toggle("home", path === "/");
  current = null;
  currentPath = path;
  main.classList.remove("full");
  const docsLink = document.querySelector(".rail-docs");
  if (docsLink) {
    docsLink.classList.toggle("on", path.startsWith("/docs"));
    if (path.startsWith("/docs")) docsLink.setAttribute("aria-current", "page"); else docsLink.removeAttribute("aria-current");
  }
  try {
    const mod = await r.route.load();
    if (currentPath !== path) return;                       // the user moved on meanwhile
    // the new screen fades in over the old one; the transition waits for the screen's first
    // frame, never for its data
    let rendering = null;
    const swap = () => {
      clear(main);
      rendering = Promise.resolve(mod.render(main, r));
      return Promise.race([rendering, new Promise((ok) => setTimeout(ok, 90))]);
    };
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (document.startViewTransition && !calm && document.visibilityState === "visible") {
      const vt = document.startViewTransition(swap);
      vt.finished.catch(() => {});
      await vt.updateCallbackDone.catch(() => {});
      if (!rendering) swap();                               // the browser skipped the transition
    } else {
      swap();
    }
    const out = (await rendering) || {};
    if (currentPath !== path) { if (out.cleanup) try { out.cleanup(); } catch (e) { console.error(e); } return; }
    current = { path, ...out };
    main.focus({ preventScroll: true });
  } catch (e) {
    console.error(e);
    mount(main, h("section.screen", h("h1", "This screen failed to load"), h("p", String(e.message || e))));
  }
}

async function start() {
  shell();
  try {
    await boot();
  } catch (e) {
    mount(main, h("section.screen", h("h1", "The server did not answer"), h("p", String(e.message || e))));
    return;
  }
  applyTheme((settings.get() || {}).theme);
  settings.sub((s) => s && applyTheme(s.theme), false);
  connect();
  onConnection((up) => drawFoot(up));
  hello.sub(() => drawFoot(true), false);
  datasets.sub(() => drawNav(currentPath || "/"), false);
  jobs.sub(() => drawNav(currentPath || "/"), false);
  on("notice", (n) => toast(n.text, n.level || "info"));
  on("dataset", (ev) => {
    if (ev.event === "auto-parked" && ev.names && ev.names.length)
      toast(`Parked to make room: ${ev.names.slice(0, 3).join(", ")}${ev.names.length > 3 ? ` and ${ev.names.length - 3} more` : ""}. Each keeps its place.`, "info", 5000);
  });
  on("job", (j) => {
    if (j.state === "failed" && j.kind !== "open") toast(`${j.title} failed: ${j.error}`, "error", 9000);
    if (j.state === "failed" && j.kind === "open") toast(`Could not open: ${j.error}`, "error", 12000);
  });
  onRoute(show);
  window.addEventListener("unhandledrejection", (e) => { if (e.reason && e.reason.name !== "AbortError") console.error(e.reason); });
  globalKeys();
  dispatch();
}

// ---- keys and commands that work on every screen ---------------------------------------------
function stepDataset(k) {
  const list = datasets.get() || [];
  if (!list.length) { toast("No dataset is open. Find one with Ctrl K, or open one from Datasets.", "info", 4000); return; }
  const i = list.findIndex((d) => d.id === active.get());
  const next = list[i < 0 ? (k > 0 ? 0 : list.length - 1) : (i + k + list.length) % list.length];
  if (next && next.id !== active.get()) go(`/d/${next.id}`);
}

function globalKeys() {
  const mod = isMac ? "⌘" : "Ctrl";
  registerGlobal([
    { id: "find", title: "Find anything", sub: "datasets, files, places, regions, genes, commands", keys: `${mod} K or /`, icon: "search", run: () => openPalette() },
    { id: "keys", title: "Show the keys", keys: "?", icon: "keys", run: () => showKeys() },
    { id: "help", title: "Help for this screen", sub: "the part of the guide about where you are", keys: "F1", icon: "help", run: () => openHelp(currentPath || "/") },
    { id: "go-docs", title: "Docs", sub: "the whole guide, searchable; Start here takes ten minutes", icon: "book", run: () => go("/docs") },
    { id: "go-diy", title: "DIY: change GEMINGA yourself", sub: "fourteen exercises, from a facet spelling to a Rust function", icon: "book", run: () => go("/docs/diy") },
    { id: "tour", title: "Take the tour", sub: "six stops: the things every screen has", icon: "help", run: () => startTour() },
    { id: "next-ds", title: "Next open dataset", keys: ".", icon: "next", run: () => stepDataset(1) },
    { id: "prev-ds", title: "Previous open dataset", keys: ",", icon: "prev", run: () => stepDataset(-1) },
    { id: "back", title: "Back to where you were", sub: "the browser's Back: every jump is a step", keys: isMac ? "⌘ [" : "Alt ←", icon: "history", run: () => history.back() },
    { id: "go-datasets", title: "Datasets", sub: "everything under your folders, by type", icon: "grid", run: () => go("/datasets") },
    { id: "go-workspace", title: "Open datasets", sub: "manage everything open: park, resume, close, resize, group by project", icon: "layers", run: () => go("/workspace") },
    { id: "project", title: "Choose the project", sub: "every read and note is filed under it", icon: "folder", run: () => projectDialog() },
    { id: "go-compare", title: "Compare two datasets side by side", sub: "maps and images, moved together", icon: "compare", run: () => go("/compare") },
    { id: "go-study", title: "Studies of scans", sub: "one subject's scans by timepoint and sequence, at the same point in scanner space", icon: "volume", run: () => go("/study") },
    { id: "go-home", title: "Home", icon: "home", run: () => go("/") },
    { id: "go-open", title: "Open a file", sub: "browse the folders", icon: "open", run: () => go("/open") },
    { id: "go-peek", title: "Look inside a dataset", sub: "its first or last records, like head and tail: cells, genes, spots, rows, reads", icon: "eye", run: () => go("/peek") },
    { id: "go-journal", title: "Journal", sub: "every piece read, searchable", icon: "journal", run: () => go("/journal") },
    { id: "go-library", title: "Library", sub: "regions and records", icon: "library", run: () => go("/library") },
    { id: "go-catalog", title: "Catalog", icon: "catalog", run: () => go("/catalog") },
    { id: "go-inventory", title: "Inventory", icon: "inventory", run: () => go("/inventory") },
    { id: "go-console", title: "Console", sub: "ask a model for datasets, or read a chat in; every accession lands in a basket", icon: "console", run: () => go("/console") },
    { id: "go-fetch", title: "Fetch", sub: "price the routes to an accession", icon: "fetch", run: () => go("/fetch") },
    { id: "go-jobs", title: "Jobs", icon: "jobs", run: () => go("/jobs") },
    { id: "go-settings", title: "Settings", icon: "settings", run: () => go("/settings") },
    { id: "reindex", title: "Index the folders again", sub: "find datasets added since the last walk", icon: "refresh", run: async () => {
      try { await api.post("/api/index/scan", {}); toast("Indexing the folders; Datasets fills in as it goes.", "info", 4000); }
      catch (e) { showError(e); }
    } },
  ]);
  document.addEventListener("keydown", (e) => {
    if (e.key === "F1" && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); closePalette(); openHelp(currentPath || "/"); return; }
    if (paletteOpen() || e.defaultPrevented) return;
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && (e.key === "k" || e.key === "K")) { e.preventDefault(); openPalette(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey || typing(e)) return;
    if (document.querySelector(".dialog-backdrop, .popover")) return;
    if (e.key === "/") { e.preventDefault(); openPalette(); }
    else if (e.key === "?") { e.preventDefault(); showKeys(); }
    else if (e.key === "." || e.key === ">") { e.preventDefault(); stepDataset(1); }
    else if (e.key === "," || e.key === "<") { e.preventDefault(); stepDataset(-1); }
  });
}

start().catch(showError);
export { go };
