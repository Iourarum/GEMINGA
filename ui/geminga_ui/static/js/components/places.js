// Places inside one dataset, for every screen that shows one:
//
// * bookmarks — the place on show, kept under a name (by the dataset's journal key, so they are
//   there next week, on the same file); 1–9 go back to the first nine;
// * a tour — a list of places to step through with N and Shift N: the regions pinned on a map,
//   where a gene is densest, every tile of the tissue at the current zoom, the places not yet
//   looked at closely, the next window of a table.

import { h, icon, mount, clear } from "../dom.js";
import { api } from "../api.js";
import { dialog, menu, toast, showError, errorNote } from "./ui.js";

// ---- bookmarks ---------------------------------------------------------------------------
// getPlace(): the place on show; goTo(place): the screen's own jump there.
export function bookmarksPanel(d, { getPlace, goTo, emptyText } = {}) {
  const host = h("div.bm");
  let items = [];

  async function refresh() {
    try {
      const r = await api.get("/api/bookmarks", { dataset: d.id });
      items = r.bookmarks || [];
      draw();
    } catch (e) { mount(host, errorNote(e)); }
  }

  function draw() {
    const head = h("div.row.spread", h("h3", "Bookmarks"),
      h("button.btn.small", { title: "Bookmark this view (B)", onclick: () => add() }, icon("bookmark", 14), "Bookmark"));
    if (!items.length) {
      mount(host, head, h("p.small.muted", emptyText || "Press B to keep the view on show under a name; it is there next time you open this file."));
      return;
    }
    mount(host, head, h("ol.bmlist", items.map((b, i) => h("li",
      h("button.bm-go", { title: `Go back to ${b.name}${i < 9 ? ` (${i + 1})` : ""}`, onclick: () => go(b) },
        i < 9 ? h("kbd", String(i + 1)) : h("span.bm-n", String(i + 1)),
        h("span.bm-text", h("span.bm-name", b.name), b.text && b.text !== b.name ? h("span.bm-place", b.text) : null)),
      h("button.btn.small.quiet.icon", { "aria-label": `More for ${b.name}`, onclick: (e) => more(e.currentTarget, b) }, icon("dots", 14))))));
  }

  function go(b) { goTo({ ...(b.place || {}) }, { jump: true, label: b.name }); }

  async function add(name = "") {
    const place = getPlace();
    if (!place) return;
    try {
      const b = await api.post("/api/bookmarks", { dataset: d.id, name, place });
      items = [b, ...items];
      draw();
      toast(`Bookmarked: ${b.name}`, "good", 2500);
      return b;
    } catch (e) { showError(e, "Bookmark"); }
  }

  function more(anchor, b) {
    menu(anchor, [
      { label: "Rename", icon: "journal", run: () => rename(b) },
      { label: "Move it here", icon: "bookmark", run: async () => {
        try { await api.patch(`/api/bookmarks/${b.id}`, { place: getPlace() }); refresh(); toast(`${b.name} now marks this view`, "good", 2500); }
        catch (e) { showError(e); }
      } },
      { label: "Forget it", icon: "trash", run: async () => {
        try { await api.del(`/api/bookmarks/${b.id}`); refresh(); } catch (e) { showError(e); }
      } },
    ]);
  }

  function rename(b) {
    const name = h("input.input", { value: b.name });
    const note = h("textarea.input", { placeholder: "a note (optional)" });
    note.value = b.note || "";
    dialog({ title: "Rename the bookmark", body: h("div.stack", h("label.field", h("span", "Name"), name), h("label.field", h("span", "Note"), note)),
      actions: [{ label: "Cancel" }, { label: "Save", primary: true, run: async () => {
        await api.patch(`/api/bookmarks/${b.id}`, { name: name.value.trim(), note: note.value.trim() });
        refresh();
        return true;
      } }] });
  }

  refresh();
  host.refresh = refresh;
  host.add = add;
  host.goIndex = (i) => { if (items[i]) { go(items[i]); return true; } return false; };
  host.count = () => items.length;
  return host;
}

// ---- tours -------------------------------------------------------------------------------
// sources: [{ id, label, hint, summary?: () => text, load: async () => [{ label, sub, place }] }]
// onGo(stop, index): the screen jumps there; onLoad(stops): a new list is in (to draw it).
export function tour(sources, onGo, { title = "Tour", onLoad } = {}) {
  const host = h("div.tour");
  let src = null, stops = [], at = -1, loading = false, err = null;

  const pick = h("select.select", { "aria-label": "What to step through" },
    h("option", { value: "" }, "Choose what to step through…"),
    sources.map((s) => h("option", { value: s.id }, s.label)));
  pick.addEventListener("change", () => use(pick.value));

  async function use(id, keepAt = false) {
    src = sources.find((s) => s.id === id) || null;
    pick.value = src ? src.id : "";
    stops = []; at = keepAt ? at : -1; err = null;
    if (!src) return draw();
    loading = true; draw();
    try { stops = (await src.load()) || []; }
    catch (e) { err = e; stops = []; }
    finally { loading = false; }
    if (!keepAt) at = -1;
    if (onLoad) onLoad(stops);
    draw();
  }

  function step(k) {
    if (loading) return;
    if (!stops.length) {
      if (!src && sources.length) { use(sources[0].id).then(() => { if (stops.length) step(k); }); }
      return;
    }
    at = at < 0 ? (k > 0 ? 0 : stops.length - 1) : (at + k + stops.length) % stops.length;
    draw();
    onGo(stops[at], at);
  }

  function draw() {
    const nav = h("div.tour-nav",
      h("button.btn.small.icon", { "aria-label": "Previous stop (Shift N)", title: "Previous stop (Shift N)", disabled: !stops.length, onclick: () => step(-1) }, icon("prev", 14)),
      h("span.tour-at", loading ? "finding…" : stops.length ? `${at < 0 ? "–" : at + 1} of ${stops.length}` : src ? "none" : ""),
      h("button.btn.small.icon", { "aria-label": "Next stop (N)", title: "Next stop (N)", disabled: !stops.length, onclick: () => step(1) }, icon("next", 14)));
    const list = stops.length ? h("ol.tour-list", stops.slice(0, 60).map((s, i) => h(`li${i === at ? ".on" : ""}`,
      h("button", { onclick: () => { at = i; draw(); onGo(stops[i], i); } }, h("span.tour-i", String(i + 1)),
        h("span.tour-label", s.label), s.sub ? h("span.tour-sub", s.sub) : null)))) : null;
    mount(host, h("div.row.spread", h("h3", title), nav),
      pick,
      src && src.hint ? h("p.small.muted", src.hint) : null,
      src && src.summary && stops.length && !loading ? h("p.small.tour-summary", src.summary()) : null,
      err ? errorNote(err) : null,
      !loading && src && !stops.length && !err ? h("p.small.muted", src.empty || "Nothing to step through here.") : null,
      list,
      stops.length > 60 ? h("p.small.muted", `The first 60 of ${stops.length} are listed; N keeps going.`) : null);
    const cur = host.querySelector(".tour-list li.on");
    if (cur) cur.scrollIntoView({ block: "nearest" });
  }

  draw();
  host.next = () => step(1);
  host.prev = () => step(-1);
  host.use = use;
  host.reload = () => (src ? use(src.id, true) : null);
  host.current = () => (src ? src.id : null);
  host.stops = () => stops;
  host.goto = (i) => { if (stops[i]) { at = i; draw(); onGo(stops[i], i); } };
  return host;
}

export { clear };
