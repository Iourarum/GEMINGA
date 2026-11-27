// A plate: a dataset shown by what it looks like — its tissue, embedding, image, middle slice,
// first reads, values or karyogram, drawn by the server from the data itself — with its name
// under it. Used by the gallery, the plates on Home and the sky's card.

import { h, icon } from "../dom.js";
import { isDark, budget } from "../state.js";
import { kindChip } from "./ui.js";
import { groupIcon, groupOf } from "./groups.js";

export function thumbUrl(path, dark = isDark()) {
  return `/api/thumb?${new URLSearchParams({ path, theme: dark ? "dark" : "light" })}`;
}

// A picture the server had no room to draw yet (the workspace was busy) is asked for again when
// the budget has moved, a few seconds apart, so it appears as soon as there is room.
const waiting = new Set();
let lastTry = 0;
budget.sub(() => {
  if (!waiting.size || Date.now() - lastTry < 4000) return;
  lastTry = Date.now();
  for (const img of [...waiting]) {
    waiting.delete(img);
    if (!img.isConnected) continue;
    const n = (Number(img.dataset.tries) || 0) + 1;
    if (n > 30) continue;
    img.dataset.tries = String(n);
    img.loading = "eager";                                  // hidden while blank: load it anyway
    img.src = `${thumbUrl(img.dataset.thumb)}&try=${n}`;
  }
}, false);

// e: an /api/index row (path, name, kind, group, exists…). href: where the picture leads.
// caption: false for the picture alone. meta: nodes after the kind. actions: buttons below.
export function plate(e, { href, caption = true, meta = null, actions = null, onPick = null, selected = false } = {}) {
  // the kind's icon stands in while there is no picture (class "blank")
  const glyph = h("span.plate-glyph", { title: "Nothing in it to draw" }, icon(groupIcon(groupOf(e)), 30));
  const pic = h("div.plate-pic", glyph);
  if (e.exists !== false && e.path && !String(e.path).includes("://")) {
    const img = h("img", { src: thumbUrl(e.path), alt: `What ${e.name} looks like`, loading: "lazy", decoding: "async", "data-thumb": e.path });
    const blank = (title) => { pic.classList.add("blank"); glyph.title = title; };
    img.addEventListener("error", () => blank("The picture could not be drawn"));
    img.addEventListener("load", async () => {
      if (img.naturalWidth > 1) {
        pic.classList.remove("blank");
        // a small picture shown larger keeps its pixels sharp (reads, a counts corner, a karyogram)
        img.classList.toggle("pixelated", img.naturalWidth < img.getBoundingClientRect().width * 0.95);
        return;
      }
      // a blank pixel: nothing to draw, or no room to draw it now — the server says which
      blank("Nothing in it to draw");
      try {
        const r = await fetch(img.src, { credentials: "same-origin" });
        const said = r.headers.get("X-Geminga-Thumb");
        if (said === "busy" || (r.ok && !said)) {               // busy, or drawn since: ask again
          if (said === "busy") blank("Waiting for room in the workspace to draw this");
          waiting.add(img);
        }
      } catch { /* the server may be restarting: the icon stays */ }
    });
    pic.append(img);
  } else {
    pic.classList.add("blank");
  }
  const face = href ? h("a.plate-link", { href, "aria-label": `${e.name}: look inside` }, pic) : pic;
  const fig = h(`figure.plate${selected ? ".selected" : ""}`, { "data-path": e.path }, face,
    caption ? h("figcaption",
      onPick ? h("button.plate-name.linklike", { type: "button", title: e.path, onclick: () => onPick(e) }, e.name) : h("b.plate-name", { title: e.path }, e.name),
      h("div.plate-meta", kindChip(e.kind), meta)) : null,
    actions ? h("div.plate-actions", actions) : null);
  return fig;
}

// The pictures follow the theme: when it changes, ask for the other drawing.
function retheme() {
  const dark = isDark();
  for (const img of document.querySelectorAll("img[data-thumb]")) {
    const want = thumbUrl(img.dataset.thumb, dark);
    if (img.getAttribute("src") !== want) img.src = want;
  }
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", retheme);
new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
