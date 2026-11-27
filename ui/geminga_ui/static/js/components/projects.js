// The project every read is filed under: a button in the rail, and the list behind it.

import { h, icon, mount } from "../dom.js";
import { api } from "../api.js";
import { settings } from "../state.js";
import { dialog, errorNote, showError } from "./ui.js";
import { int, ago, bytes, plural } from "../format.js";
import { go } from "../router.js";

export async function setProject(name) {
  const r = await api.post("/api/projects/active", { name });
  settings.set({ ...(settings.get() || {}), project: r.active });
  return r.active;
}

export function projectButton() {
  const label = h("span.label");
  const btn = h("button.project-btn", { type: "button", title: "The project every read, note and opened dataset is filed under", onclick: () => projectDialog() },
    icon("folder", 14), label, icon("chevron", 12));
  settings.sub((s) => {
    const p = (s && s.project) || "";
    mount(label, p ? [h("span.small", "Project "), h("b", p)] : h("span.muted", "No project"));
    btn.classList.toggle("none", !p);
  });
  return btn;
}

export async function projectDialog() {
  const list = h("div.project-list", h("p.muted", "Reading…"));
  const name = h("input.input", { placeholder: "A new project's name, e.g. glioma-atlas", "aria-label": "Name", maxLength: 80 });
  const desc = h("input.input", { placeholder: "What it is for (optional)", "aria-label": "Description" });
  const err = h("div");
  const d = dialog({ title: "Projects", wide: true, body: h("div.stack",
    h("p.small.muted", "Choose the project you are working on. Every read is then recorded with it, so the journal can answer where a dataset was used and for what."),
    list,
    h("div.form-grid", h("label.field", h("span", "New project"), name), h("label.field", h("span", "Description"), desc)), err),
  actions: [{ label: "Close" }, { label: "Create and use", primary: true, run: async () => {
    if (!name.value.trim()) { name.focus(); return false; }
    try {
      const r = await api.post("/api/projects", { name: name.value.trim(), description: desc.value.trim(), activate: true });
      settings.set({ ...(settings.get() || {}), project: r.active });
      return true;
    } catch (e) { mount(err, errorNote(e)); return false; }
  } }] });
  try {
    const r = await api.get("/api/projects");
    const pick = async (n) => { try { await setProject(n); d.close(); } catch (e) { showError(e); } };
    mount(list, h("ul.projects",
      h("li", h("button", { onclick: () => pick(""), "aria-pressed": String(!r.active) }, h("b", "No project"), h("span.small.muted", "reads are recorded without one"))),
      r.projects.map((p) => h("li", h("button", { onclick: () => pick(p.name), "aria-pressed": String(p.name === r.active) },
        h("b", p.name), p.name === r.active ? h("span.chip", "in use") : null,
        h("span.small.muted", [p.description, plural(Math.max(p.datasets.length, p.catalog.length), "dataset", "datasets"),
          p.n ? `${int(p.n)} records, ${bytes(p.bytes)}` : null, p.last ? `last ${ago(p.last)}` : null,
          p.open.length ? `${p.open.length} open now` : null].filter(Boolean).join(" · "))),
      h("a.btn.small.quiet", { href: `#/workspace?project=${encodeURIComponent(p.name)}`, onclick: () => d.close(), title: "The project's datasets and what was read for it" }, "Show")))));
  } catch (e) { mount(list, errorNote(e)); }
}

export { go };
