// Where a dataset was accessed: its visits, the places read, and the notes beside them — with
// a box to write a note at the place on show, and a way back to every place.

import { h, icon, mount } from "../dom.js";
import { api } from "../api.js";
import { bytes, int, ago, when, plural } from "../format.js";
import { errorNote, showError, toast, dialog } from "./ui.js";
import { goPlace, openAndGo } from "../nav.js";

const hm = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const span = (v) => `${when(v.start)}${v.seconds >= 60 ? `–${hm(v.end)}` : ""}`;

// trailView(host, datasetArg, { open: the open dataset (or null), compact, onChange })
export function trailView(host, datasetArg, { open = null, compact = false, onChange } = {}) {
  let project = "";                       // "" = every project
  let data = null;
  const body = h("div.trail");
  mount(host, body);

  async function load() {
    try {
      data = await api.get("/api/journal/trail", { dataset: datasetArg, project: project || undefined, places: compact ? 40 : 300 });
      draw();
    } catch (e) { mount(body, errorNote(e)); }
  }

  function goTo(p) {
    const place = p.go || {};
    if (data.open_as) return goPlace(data.open_as, data.family, place);
    if (data.exists) return openAndGo(data.path, data.family, place).catch(showError);
    toast("The file is no longer where the journal saw it.", "error");
  }

  function noteBox(ref, placeText) {
    const text = h("textarea.input", { rows: 2, placeholder: ref ? `A note about ${placeText}` : "What you saw, what to check, what you concluded", "aria-label": "Note" });
    const here = h("input", { type: "checkbox", checked: true });
    const save = h("button.btn.small.primary", { onclick: async () => {
      const t = text.value.trim();
      if (!t) { text.focus(); return; }
      save.disabled = true;
      try {
        await api.post("/api/journal/note", ref ? { ref, text: t } : { dataset: datasetArg, text: t, here: !!(open && here.checked) });
        text.value = "";
        toast("Note written to the journal", "good", 2000);
        await load();
        onChange && onChange();
      } catch (e) { showError(e); } finally { save.disabled = false; }
    } }, "Write the note");
    return h("div.trail-note-box", text,
      h("div.row", !ref && open ? h("label.check.small", { title: "Record the window and level the dataset is showing now with the note" }, here, "at the place on show now") : null,
        h("span.grow"), save));
  }

  function annotate(p) {
    const box = noteBox(p.entry, p.text);
    const d = dialog({ title: "A note at this place", body: h("div.stack", h("p.small.muted", p.text), box) });
    box.querySelector("button").addEventListener("click", () => setTimeout(() => d.close(), 400));
  }

  async function fileUnder(v) {
    let names = [];
    try { names = (await api.get("/api/projects")).projects.map((p) => p.name); } catch { /* typed instead */ }
    const input = h("input.input", { placeholder: "A project's name", list: "trail-projects" });
    const all = h("input", { type: "checkbox" });
    dialog({ title: "File these reads under a project", body: h("div.stack",
      h("p.small", `The reads of ${span(v)} carry no project. Reads that already have one keep it.`),
      h("label.field", h("span", "Project"), input), h("datalist", { id: "trail-projects" }, names.map((n) => h("option", { value: n }))),
      h("label.check.small", all, "Every earlier read of this dataset without a project, not only this visit")),
    actions: [{ label: "Cancel" }, { label: "File them", primary: true, run: async () => {
      if (!input.value.trim()) { input.focus(); return false; }
      try {
        await api.post("/api/journal/assign", { dataset: data.open_as || data.key, project: input.value.trim(),
          ...(all.checked ? {} : { since: v.start - 0.001, until: v.end + 0.001 }) });
        await load();
        onChange && onChange();
        return true;
      } catch (e) { showError(e); return false; }
    } }] });
  }

  function noteLine(n) {
    return h("li.trail-note", icon("journal", 13), h("span", n.text),
      h("span.small.muted", { title: when(n.t) }, ` ${ago(n.t)}${n.project ? `, ${n.project}` : ""}`));
  }

  function draw() {
    const t = data;
    if (!t.n && !project) {
      mount(body, h("div.empty", h("p", "Nothing from this dataset is in the journal yet. Reads are recorded as you make them.")), compact ? null : noteBox());
      return;
    }
    const projects = t.projects || [];
    const filter = projects.length ? h("select.select.small", { "aria-label": "Project", onchange: (e) => { project = e.target.value; load(); } },
      h("option", { value: "" }, "Every project"), projects.map((p) => h("option", { value: p, selected: p === project }, p)),
      h("option", { value: "-", selected: project === "-" }, "No project")) : null;
    const lp = t.last_place;
    const whole = (t.notes || []).filter((n) => !n.ref && !n.place);
    const head = h("div.trail-head",
      h("p", h("b", int(t.n)), ` ${t.n === 1 ? "record" : "records"} in ${plural(t.visits.length, "visit", "visits")}, ${bytes(t.bytes)} read`,
        t.first ? `, from ${when(t.first, true)} to ${when(t.last, true)}` : "", "."),
      h("div.row", filter,
        lp ? h("button.btn.small", { onclick: () => goTo(lp), title: lp.text }, icon("history", 14), "Back to the last place") : null,
        h("a.btn.small.quiet", { href: `/api/journal/trail?dataset=${encodeURIComponent(datasetArg)}&format=md`, download: "", title: "The trail as a Markdown page for a lab notebook" }, icon("download", 14), "As a page")));
    const visits = h("ol.trail-visits", t.visits.slice(0, compact ? 6 : 60).map((v) => h("li",
      h("div.trail-visit",
        h("span.trail-when", span(v)),
        v.project ? h("span.chip.project", v.project)
          : h("button.btn.small.quiet", { title: "These reads carry no project. File them under one: nothing is rewritten, a line is added to the journal.", onclick: () => fileUnder(v) }, "File under a project"),
        h("span.small.muted", `${plural(v.reads, "read", "reads")}, ${plural(v.places, "place", "places")}, ${bytes(v.bytes)}`),
        v.last ? h("button.btn.small.quiet", { onclick: () => goTo(v.last), title: `Where this visit ended: ${v.last.text}` }, "Go there") : null),
      v.last ? h("div.small.muted.mono.trail-where", v.last.text) : null,
      v.notes.some((n) => n.place || n.ref) ? h("ul.trail-notes", v.notes.filter((n) => n.place || n.ref).map(noteLine)) : null)));
    const places = compact ? null : h("div.section", h("h3", `Places read${t.n_places > t.places.length ? `: the newest ${t.places.length} of ${int(t.n_places)}` : ""}`),
      t.places.length ? h("ul.trail-places", t.places.map((p) => h("li",
        h("div.trail-place",
          h("button.linklike.mono", { onclick: () => goTo(p), title: "Go to this place" }, p.text),
          h("span.small.muted", ` ${p.n ? `read ${p.n}×` : "noted, not read"}, ${ago(p.last)}${p.projects.length ? `, ${p.projects.join(", ")}` : ""}${p.genes.length ? `, genes ${p.genes.slice(0, 4).join(", ")}` : ""}`),
          p.entry ? h("button.btn.small.quiet.icon", { title: "Write a note at this place", "aria-label": "Write a note at this place", onclick: () => annotate(p) }, icon("plus", 13)) : null),
        p.notes.length ? h("ul.trail-notes", p.notes.map(noteLine)) : null)))
        : h("p.muted.small", "No windows or other coordinates were recorded."));
    mount(body, head,
      whole.length ? h("ul.trail-notes.whole", whole.map(noteLine)) : null,
      noteBox(),
      h("div.section", h("h3", "Visits"), visits,
        t.visits.length > (compact ? 6 : 60) ? h("p.small.muted", `${int(t.visits.length - (compact ? 6 : 60))} earlier visits are in the journal.`) : null),
      places);
  }

  load();
  return { reload: load };
}
