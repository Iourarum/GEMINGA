// Settings: the ceiling, the folders, how the map plans and draws, the journal, the books.

import { h, icon, mount } from "../dom.js";
import { api } from "../api.js";
import { settings, hello, budget, applyTheme } from "../state.js";
import { bytes, int } from "../format.js";
import { kv, errorNote, showError, toast, seg, confirm } from "../components/ui.js";

export async function render(root) {
  const r = await api.get("/api/settings");
  let s = r.settings;
  const hh = hello.get() || {};
  const b = budget.get();
  const save = async (patch, msg = "Saved") => {
    try {
      const out = await api.put("/api/settings", patch);
      s = out.settings; settings.set(s);
      toast(msg, "good");
    } catch (e) { showError(e); }
  };

  // ---- the ceiling
  const ram = h("input.input", { value: s.ram, "aria-label": "RAM ceiling" });
  const vram = h("input.input", { value: s.vram, "aria-label": "VRAM ceiling" });
  const spill = h("input.input", { value: s.spill, "aria-label": "Spill ceiling" });
  const timeout = h("input.input", { type: "number", value: s.timeout_s, min: 0, step: "any", "aria-label": "Wait for memory" });
  const ceilErr = h("div");
  const ceiling = h("div.panel.stack",
    h("p.small", b ? `Now ${bytes(b.tiers.ram.capacity)} of RAM, ${bytes(b.tiers.ram.reserved)} of it reserved by open datasets.` : ""),
    h("div.form-grid", h("label.field", h("span", "RAM"), ram), h("label.field", h("span", "VRAM"), vram), h("label.field", h("span", "Spill to disk"), spill),
      h("label.field", h("span", "Wait for memory (s)"), timeout)),
    h("p.small.muted", "A larger ceiling lets you give datasets larger slices. Changing it parks every open dataset and resumes each one under the new ceiling; one that no longer fits stays parked and says so."),
    ceilErr,
    h("div", h("button.btn.primary", { onclick: async () => {
      mount(ceilErr);
      try {
        const out = await api.put("/api/budget/ceiling", { ram: ram.value.trim(), vram: vram.value.trim(), spill: spill.value.trim(), timeout_s: Number(timeout.value) });
        toast(out.parked.length ? `Ceiling changed; ${out.parked.length} dataset(s) stayed parked` : "Ceiling changed", out.parked.length ? "warn" : "good");
      } catch (e) { mount(ceilErr, errorNote(e)); }
    } }, "Apply the ceiling")));

  // ---- folders
  const rootsList = h("ul.rootlist");
  const newRoot = h("input.input.mono", { placeholder: "/path/to/a/folder on the server" });
  const drawRoots = (roots) => mount(rootsList, roots.map((p) => h("li", h("span.grow", p), h("button.btn.small.quiet.danger", { onclick: async () => {
    if (!(await confirm("Stop allowing this folder?", `${p} will no longer be listed or opened. Datasets already open stay open.`, "Remove", true))) return;
    try { drawRoots((await api.del("/api/files/roots", { path: p })).roots); } catch (e) { showError(e); }
  } }, "Remove"))));
  drawRoots(hh.roots || s.roots);
  const folders = h("div.panel.stack", h("p.small.muted", "The interface lists, opens and writes only under these folders (and URLs you give it)."), rootsList,
    h("div.row", h("div.grow", newRoot), h("button.btn", { onclick: async () => {
      try { drawRoots((await api.post("/api/files/roots", { path: newRoot.value.trim() })).roots); newRoot.value = ""; } catch (e) { showError(e); }
    } }, icon("plus", 14), "Allow")));

  // ---- the map
  const cap = h("input.input", { type: "number", value: s.point_cap, min: 10000, step: 10000, "aria-label": "Observations per view" });
  const policy = s.policy;
  const map = h("div.panel.stack",
    h("label.field", h("span", "Observations a view may hold"), cap, h("span.hint", "The explorer picks the finest bin whose view, with its panning margin, stays under this. 600,000 is smooth on a laptop.")),
    h("div.field", h("span", "Margin for panning"), seg([{ id: "smooth", label: "Smooth" }, { id: "balanced", label: "Balanced" }, { id: "sharp", label: "Sharp" }], policy, (p) => save({ policy: p }, "Margin saved"), "Margin"),
      h("span.hint", "Smooth keeps a wide margin (fewer reads while panning); sharp gives the margin up for a finer bin.")),
    h("div.field", h("span", "Sending frames"), seg([{ id: "auto", label: "Automatic" }, { id: "raw", label: "Raw" }, { id: "bitpack", label: "Bit-packed" }], s.transport, (t) => save({ transport: t }), "Transport"),
      h("span.hint", "Automatic sends raw arrays on this machine and bit-packs them across a network; the browser unpacks them on its GPU.")),
    h("div", h("button.btn", { onclick: () => save({ point_cap: Number(cap.value) }) }, "Save")));

  // ---- display
  const display = h("div.panel.stack",
    h("div.field", h("span", "Theme"), seg([{ id: "auto", label: "As the system" }, { id: "light", label: "Light" }, { id: "dark", label: "Dark" }], s.theme, (t) => { applyTheme(t); save({ theme: t }); }, "Theme")),
    h("div.field", h("span", "Renderer"), seg([{ id: "auto", label: "Automatic" }, { id: "webgpu", label: "WebGPU" }, { id: "webgl2", label: "WebGL2" }], s.renderer, (t) => save({ renderer: t }, "Renderer saved; it applies to the next map you open"), "Renderer")),
    h("div.field", h("span", "Default colour scale"), seg(["ink", "magma", "viridis", "gray"].map((c) => ({ id: c, label: c })), s.colormap, (c) => save({ colormap: c }), "Colour scale")));

  // ---- the journal and the books
  const jpath = h("input.input.mono", { value: s.journal || "", placeholder: hh.journal || "~/.geminga/journal.jsonl" });
  const jon = h("input", { type: "checkbox", checked: s.journal_enabled });
  const lib = h("input.input.mono", { value: s.library });
  const sel = h("input.input.mono", { value: s.selections });
  const cat = h("input.input.mono", { value: s.catalog });
  const books = h("div.panel.stack",
    h("label.check", jon, "Record every piece read in the journal"),
    h("label.field", h("span", "Journal file"), jpath, h("span.hint", "Empty: the GEMINGA_JOURNAL environment variable, or ~/.geminga/journal.jsonl — the file your notebooks write to.")),
    h("label.field", h("span", "Library"), lib), h("label.field", h("span", "Explorer's selection book"), sel), h("label.field", h("span", "Catalog"), cat),
    h("div", h("button.btn", { onclick: () => save({ journal: jpath.value.trim() || null, journal_enabled: jon.checked, library: lib.value.trim(), selections: sel.value.trim(), catalog: cat.value.trim() }) }, "Save")));

  // ---- you
  const user = h("input.input", { value: s.user });
  const rurl = h("input.input.mono", { value: s.reserve_url, placeholder: "http://gpu-server:8765" });
  const you = h("div.panel.stack",
    h("label.field", h("span", "Your name in the books and on a shared GPU"), user),
    h("label.field", h("span", "Reservation server"), rurl),
    h("div", h("button.btn", { onclick: () => save({ user: user.value.trim(), reserve_url: rurl.value.trim() }) }, "Save")));

  mount(root, h("section.screen",
    h("div.screen-head", h("h1", "Settings"), h("p.sub", `Kept in ${r.path}. The command line overrides them for a run.`)),
    h("div.settings-grid",
      h("h2", "Memory ceiling"), ceiling,
      h("h2", "Folders"), folders,
      h("h2", "Map"), map,
      h("h2", "Display"), display,
      h("h2", "Journal and books"), books,
      h("h2", "You"), you,
      h("h2", "About"), h("div.panel", kv([["GEMINGA", hh.geminga], ["UI", hh.ui], ["Python", hh.python], ["Server", `${hh.host}, pid ${hh.pid}`], ["Platform", hh.platform]], true)))));
  return {};
}

export { int };
