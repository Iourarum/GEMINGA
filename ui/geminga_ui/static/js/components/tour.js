// A short tour of the things every screen has: six stops, each pointing at the real control.
// Started by hand (Home offers it once; "Take the tour" in the palette), never by itself.

import { h } from "../dom.js";

const SEEN = "geminga.tour.seen";
export const tourSeen = () => { try { return localStorage.getItem(SEEN) === "1"; } catch { return true; } };
const markSeen = () => { try { localStorage.setItem(SEEN, "1"); } catch { /* this visit only */ } };

const mod = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || "") ? "⌘" : "Ctrl";
const STOPS = [
  { at: ".finder", title: "Find anything", text: `Press ${mod} K (or /) anywhere and type: a dataset's name, a gene, a path or web address to open, or a command. If you remember one thing, remember this.` },
  { at: ".strip-host", title: "The ceiling", text: "The most memory GEMINGA may use, and how much each open dataset holds of it. Every dataset gets its own slice, and nothing can go over the ceiling. Change it in Settings." },
  { at: ".project-btn", title: "The project you are working on", text: "Choose or name a project here. Every window you read and every note you write is filed under it, so you can later ask where a dataset was used, and for what." },
  { at: ".nav-open-head", title: "Open datasets", text: "Everything you have open, however many. A parked dataset keeps its place and costs no memory; clicking it brings it back. Open twenty, fifty, a hundred." },
  { at: ".rail-docs", title: "Docs", text: "The whole guide, searchable, for the version you are running. Start here is ten minutes; the DIY guide teaches you to change GEMINGA yourself." },
  { at: ".rail-help", title: "Help for the screen you are on", text: "Press F1, or this button, on any screen: the part of the guide about that screen opens beside it. Press ? for the keys that work right now." },
];

let live = null;

export function startTour() {
  if (live) return;
  let i = 0;
  const ring = h("div.guide-ring");
  const title = h("h2"), text = h("p"), count = h("span.small.muted");
  const back = h("button.btn.small", { type: "button" }, "Back");
  const next = h("button.btn.small.primary", { type: "button" });
  const skip = h("button.btn.small.quiet", { type: "button" }, "Leave the tour");
  const card = h("div.guide-card", { role: "dialog", "aria-modal": "true", "aria-label": "A tour of the interface", tabIndex: -1 },
    title, text, h("div.row", count, h("span.grow"), skip, back, next));
  const shade = h("div.guide-tour", ring, card);
  const end = () => { markSeen(); shade.remove(); document.removeEventListener("keydown", key, true); window.removeEventListener("resize", place); live = null; };
  const key = (e) => {
    if (e.key === "Escape") { e.stopPropagation(); end(); }
    else if (e.key === "ArrowRight" || e.key === "Enter") { e.preventDefault(); e.stopPropagation(); step(1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); e.stopPropagation(); step(-1); }
  };
  function place() {
    const s = STOPS[i];
    const el = document.querySelector(s.at);
    const r = el && el.getBoundingClientRect();
    const seen = r && r.width > 0 && r.height > 0 && r.right > 0 && r.left < innerWidth && r.bottom > 0 && r.top < innerHeight;
    ring.hidden = !seen;
    card.classList.toggle("loose", !seen);
    if (!seen) { card.style.left = card.style.top = ""; return; }
    const pad = 6;
    Object.assign(ring.style, { left: `${r.left - pad}px`, top: `${r.top - pad}px`, width: `${r.width + 2 * pad}px`, height: `${r.height + 2 * pad}px` });
    const cw = card.offsetWidth, ch = card.offsetHeight;
    let x = r.right + 18, y = r.top;
    if (x + cw > innerWidth - 12) { x = Math.max(12, Math.min(r.left, innerWidth - cw - 12)); y = r.bottom + 16; }
    if (y + ch > innerHeight - 12) y = Math.max(12, innerHeight - ch - 12);
    card.style.left = `${x}px`;
    card.style.top = `${y}px`;
  }
  function step(k) {
    i += k;
    if (i >= STOPS.length) return end();
    i = Math.max(0, i);
    const s = STOPS[i];
    title.textContent = s.title;
    text.textContent = s.text;
    count.textContent = `${i + 1} of ${STOPS.length}`;
    back.disabled = i === 0;
    next.textContent = i === STOPS.length - 1 ? "Done" : "Next";
    const el = document.querySelector(s.at);
    if (el && el.scrollIntoView) el.scrollIntoView({ block: "nearest" });
    place();
  }
  back.addEventListener("click", () => step(-1));
  next.addEventListener("click", () => step(1));
  skip.addEventListener("click", end);
  document.body.append(shade);
  document.addEventListener("keydown", key, true);
  window.addEventListener("resize", place);
  live = { end };
  step(0);
  next.focus();
}
