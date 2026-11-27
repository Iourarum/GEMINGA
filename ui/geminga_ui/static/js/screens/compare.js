// Compare: two maps or images side by side, moved together. "The same relative place" puts the
// second at the same fraction of its own extent as the first is of its — for serial sections or
// two chips of one tissue, which share structure but not coordinates; "the same coordinates"
// for data that share a frame, such as a chip and an image registered to it. Each side reads
// into its own dataset's slice, priced as always.

import { h, icon, mount, clear } from "../dom.js";
import { datasets, dataset as findDs } from "../state.js";
import { seg, errorNote, kindChip } from "../components/ui.js";
import { setScreenCommands } from "../actions.js";
import { go } from "../router.js";

const TWO_D = new Set(["map", "image"]);

export async function render(root, r) {
  let a = r.query.a || null, b = r.query.b || null, link = ["frac", "absolute", "off"].includes(r.query.link) ? r.query.link : "frac";
  const panes = [null, null];
  let destroyed = false, gen = 0, empty = false;     // gen: the drawing in force; a later one wins

  const head = h("div.cmp-head");
  const body = h("div.cmp-body");
  mount(root, h("section.cmp-screen", head, body));
  root.classList.add("full");

  function choices() { return (datasets.get() || []).filter((d) => TWO_D.has(d.family) && d.state === "open"); }

  function pick() {
    const list = choices();
    if (!a || !list.find((d) => d.id === a)) a = list[0] ? list[0].id : null;
    if (!b || b === a || !list.find((d) => d.id === b)) b = (list.find((d) => d.id !== a) || {}).id || null;
  }

  function address() {
    const q = new URLSearchParams();
    if (a) q.set("a", a);
    if (b) q.set("b", b);
    if (link !== "frac") q.set("link", link);
    history.replaceState(null, "", `#/compare?${q}`);
  }

  function select(which, value) {
    const sel = h("select.select", { "aria-label": which === 0 ? "Left" : "Right" },
      choices().map((d) => h("option", { value: d.id, selected: d.id === value }, `${d.name} (${d.kind})`)));
    sel.addEventListener("change", () => { if (which === 0) a = sel.value; else b = sel.value; if (a === b) { const o = choices().find((d) => d.id !== a); if (which === 0) b = o && o.id; else a = o && o.id; } address(); drawAll(); });
    return sel;
  }

  function drawHead() {
    mount(head,
      h("div.row.cmp-bar",
        h("h1", "Compare"),
        h("div.cmp-pick", select(0, a)),
        h("button.btn.icon", { title: "Swap the two sides", "aria-label": "Swap the two sides", onclick: () => { [a, b] = [b, a]; address(); drawAll(); } }, icon("compare")),
        h("div.cmp-pick", select(1, b)),
        seg([{ id: "frac", label: "Same relative place", title: "The same fraction of each extent: sections that share structure" },
          { id: "absolute", label: "Same coordinates", title: "The same numbers: data that share a frame" },
          { id: "off", label: "Not linked", title: "Move each on its own" }], link, (v) => { link = v; address(); if (v !== "off") follow(0); }, "How the two move"),
        h("a.btn.small.quiet", { href: "#/datasets?type=map" }, "Open another")),
      h("p.small.muted.cmp-note", link === "frac" ? "Move either side; the other follows to the same relative place in its own extent."
        : link === "absolute" ? "Move either side; the other shows the same coordinates, where its extent has them." : "Each side moves on its own."));
  }

  // one side moved: the other follows, by fraction or by coordinates
  function onView(from, w) {
    if (link === "off" || destroyed) return;
    const src = panes[from], dst = panes[1 - from];
    if (!src || !dst) return;
    const E = src.extent, F = dst.extent;
    let t;
    if (link === "frac") {
      const fx = (v) => (v - E[0]) / Math.max(E[1] - E[0], 1e-12), fy = (v) => (v - E[2]) / Math.max(E[3] - E[2], 1e-12);
      t = [F[0] + fx(w[0]) * (F[1] - F[0]), F[0] + fx(w[1]) * (F[1] - F[0]), F[2] + fy(w[2]) * (F[3] - F[2]), F[2] + fy(w[3]) * (F[3] - F[2])];
    } else t = [...w];
    dst.setView(t);
  }
  function follow(from) { const p = panes[from]; if (p) onView(from, p.getView()); }

  async function mountPane(i, id, host) {
    const d = findDs(id);
    if (!d) { mount(host, h("div.empty", h("p", "Not open."))); return null; }
    const title = h("div.cmp-title", h("b", d.name), kindChip(d.kind), h("a.btn.small.quiet", { href: `#/d/${d.id}` }, "Open alone"));
    const stageHost = h("div.cmp-stage");
    mount(host, title, stageHost);
    try {
      const mod = d.family === "map" ? await import("./map.js") : await import("./image.js");
      if (destroyed) return null;
      const p = (await mod.render(stageHost, d, {}, { compact: true, onView: (w) => onView(i, w) })) || {};
      return p.getView ? p : null;
    } catch (e) { mount(stageHost, errorNote(e)); return null; }
  }

  async function drawAll() {
    const my = ++gen;
    for (const p of panes) if (p && p.cleanup) { try { p.cleanup(); } catch (e) { console.error(e); } }
    panes[0] = panes[1] = null;
    delete body.dataset.ready;
    pick();
    drawHead();
    clear(body);
    const list = choices();
    empty = list.length < 2;
    if (list.length < 2) {
      mount(body, h("div.screen", h("div.empty", h("h3", "Open two maps or images to compare them"),
        h("p", list.length ? `${list[0].name} is open; open a second chip, section or image.` : "Nothing two-dimensional is open yet."),
        h("div.row", h("a.btn.primary", { href: "#/datasets?type=map" }, "Find maps"), h("a.btn", { href: "#/datasets?type=image" }, "Find images")))));
      return;
    }
    const left = h("div.cmp-pane"), right = h("div.cmp-pane");
    mount(body, left, right);
    // each side links up as soon as it is ready; a side that arrives after the screen was drawn
    // again (another dataset opened or closed meanwhile) is let go, never linked
    const keep = (i) => (p) => {
      if (!destroyed && my === gen) panes[i] = p;
      else if (p && p.cleanup) p.cleanup();
      return p;
    };
    await Promise.all([mountPane(0, a, left).then(keep(0)), mountPane(1, b, right).then(keep(1))]);
    if (destroyed || my !== gen) return;
    body.dataset.ready = "1";
    if (link !== "off") setTimeout(() => follow(0), 300);
  }

  // drawn again only when a side was closed, or when a second dataset opens on the empty screen
  const off = datasets.sub(() => {
    if (destroyed) return;
    const ids = choices().map((d) => d.id);
    if ((a && !ids.includes(a)) || (b && !ids.includes(b)) || (empty && ids.length >= 2)) drawAll();
  }, false);
  const clearCmds = setScreenCommands("Compare", [
    { id: "cmp-swap", title: "Swap the two sides", icon: "compare", run: () => { [a, b] = [b, a]; address(); drawAll(); } },
    { id: "cmp-frac", title: "Link by the same relative place", icon: "target", run: () => { link = "frac"; address(); drawHead(); follow(0); } },
    { id: "cmp-abs", title: "Link by the same coordinates", icon: "target", run: () => { link = "absolute"; address(); drawHead(); follow(0); } },
    { id: "cmp-off", title: "Move the two sides separately", icon: "pan", run: () => { link = "off"; address(); drawHead(); } },
  ]);
  await drawAll();
  return {
    update: (nr) => { const na = nr.query.a || a, nb = nr.query.b || b; if (na !== a || nb !== b) { a = na; b = nb; drawAll(); } },
    cleanup: () => { destroyed = true; off(); clearCmds(); root.classList.remove("full"); for (const p of panes) if (p && p.cleanup) p.cleanup(); },
  };
}

export { go };
