// The budget strip: the workspace's RAM ceiling as one bar, every dataset's slice inside it,
// what each slice is using, and — before anything is read — a hatched ghost of what the next
// action would take, red where it would not fit. The price, shown before you pay it.

import { h, icon, clear, append } from "../dom.js";
import { bytes } from "../format.js";
import { budget, ghost, active, datasets } from "../state.js";
import { go } from "../router.js";
import { tip, hideTip } from "./ui.js";

export function budgetStrip({ hero = false } = {}) {
  const figures = h("div.strip-figures");
  const bar = h("div.bar", { role: "img" });
  const actions = h("div.strip-actions",
    hero ? null : h("a.btn.small.quiet", { href: "#/settings", title: "Change the ceiling" }, icon("settings", 14), "Ceiling"));
  const legend = h("div.strip-legend",
    h("span", h("i.k-slice"), "a dataset's slice"),
    h("span", h("i.k-used"), "in use"),
    h("span", h("i.k-ghost"), "what the next read would take"),
    h("span", h("i.k-rss"), "this process, as the system sees it"));
  const root = h(`div.strip${hero ? ".ceiling-hero" : ""}`, figures, actions, bar, hero ? legend : null);

  let b = null, g = null;
  function draw() {
    clear(figures); clear(bar);
    if (!b) { figures.append(h("span", "Connecting…")); return; }
    const ram = b.tiers.ram;
    const cap = Math.max(ram.capacity, 1);
    const sets = b.datasets || [];
    const used = sets.reduce((a, d) => a + (d.used || 0), 0);
    const nOpen = sets.filter((d) => d.reserved > 0).length;
    append(figures, [
      h("span.ceiling", "RAM ceiling ", h("b", bytes(ram.capacity))),
      h("span", "reserved ", h("b", bytes(ram.reserved)), nOpen ? ` for ${nOpen} dataset${nOpen === 1 ? "" : "s"}` : ""),
      h("span", "free ", h("b", bytes(ram.free))),
      h("span", "in use ", h("b", bytes(used))),
      b.rss ? h("span", "process ", h("b", bytes(b.rss))) : null,
      b.tiers.vram.capacity ? h("span", "VRAM ", h("b", bytes(b.tiers.vram.capacity))) : null,
    ]);
    bar.setAttribute("aria-label", `RAM ceiling ${bytes(ram.capacity)}, ${bytes(ram.reserved)} reserved, ${bytes(used)} in use`);
    let x = 0;
    const act = active.get();
    for (const d of sets) {
      if (!d.reserved) continue;
      const left = (x / cap) * 100, width = (d.reserved / cap) * 100;
      x += d.reserved;
      const slice = h(`div.slice${d.state !== "open" ? ".parked" : ""}${act === d.id ? ".active" : ""}`,
        { style: { left: `${left}%`, width: `${width}%` }, tabIndex: 0, role: "link", "aria-label": `${d.name}: ${bytes(d.used)} of ${bytes(d.reserved)}` },
        h("i.used", { style: { width: `${Math.min(100, (d.used / Math.max(d.reserved, 1)) * 100)}%` } }),
        h("span.lbl", width > 7 ? d.name : ""));
      slice.addEventListener("click", () => go(`/d/${d.id}`));
      slice.addEventListener("keydown", (e) => { if (e.key === "Enter") go(`/d/${d.id}`); });
      slice.addEventListener("pointermove", (e) => tip(e.clientX, e.clientY, [
        h("b", d.name), h("br"),
        `slice ${bytes(d.reserved)}, in use ${bytes(d.used)}`, h("br"),
        `peak ${bytes(d.peak)}${d.frame ? `, frame on screen ${bytes(d.frame)}` : ""}`,
        d.denials ? [h("br"), `${d.denials} refusal${d.denials === 1 ? "" : "s"} so far`] : null]));
      slice.addEventListener("pointerleave", hideTip);
      bar.append(slice);
      // the ghost lives inside the slice it would be read into
      if (g && g.dataset === d.id && g.bytes > 0) {
        const base = Math.max(0, (d.used || 0) - (g.releases || 0));
        const gl = left + (base / cap) * 100;
        const gw = Math.max(0.4, (g.bytes / cap) * 100);
        const over = g.fits === false || base + g.bytes > d.reserved;
        bar.append(h(`div.ghost${over ? ".over" : ""}`, { style: { left: `${gl}%`, width: `${Math.min(gw, 100 - gl + 2)}%` } }));
      }
    }
    if (b.rss) {
      const r = Math.min(b.rss / cap, 1.0);
      bar.append(h("div.rss", { style: { left: `calc(${r * 100}% - 1px)` }, title: `this process: ${bytes(b.rss)}` }));
    }
    if (g && g.cached) {
      figures.append(h("span.ghost-text", "Next view: already in memory, nothing to read"));
    } else if (g && g.bytes > 0) {
      const d = sets.find((x) => x.id === g.dataset);
      const free = g.free ?? (d ? d.reserved - d.used : 0);
      const over = g.fits === false;
      figures.append(h(`span.ghost-text${over ? ".over" : ""}`,
        `${g.label || "Next read"}: ${bytes(g.bytes)} `,
        over ? `does not fit — ${bytes(free)} free in ${d ? d.name : "its slice"}` : `fits (${bytes(free)} free${d ? " in " + d.name : ""})`));
    }
  }
  const offs = [budget.sub((v) => { b = v; draw(); }), ghost.sub((v) => { g = v; draw(); }), active.sub(() => draw(), false), datasets.sub(() => draw(), false)];
  root.destroy = () => offs.forEach((f) => f());
  return root;
}
