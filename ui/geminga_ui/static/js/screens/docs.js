// Docs: the guides, inside the interface — searchable, linked to each other, matching the
// version you are running. The DIY guide keeps count of the exercises you have done.

import { h, icon, mount, debounce } from "../dom.js";
import { markdown, slug } from "../components/markdown.js";
import { docsIndex, docsPage, docOptions, docHref, copyButtons } from "../components/docs.js";
import { errorNote } from "../components/ui.js";
import { setScreenCommands } from "../actions.js";
import { go } from "../router.js";
import { int } from "../format.js";

const DONE = "geminga.diy.done";
const loadDone = () => { try { return new Set(JSON.parse(localStorage.getItem(DONE) || "[]")); } catch { return new Set(); } };
const saveDone = (s) => { try { localStorage.setItem(DONE, JSON.stringify([...s])); } catch { /* this visit only */ } };

export async function render(root, r) {
  let page = r.params.page || "start";
  let ix = null, known = new Set(), token = 0;
  const list = h("nav.docs-pages", { "aria-label": "Guides" });
  const search = h("input.input", { type: "search", placeholder: "Search every guide", "aria-label": "Search the guides", value: r.query.q || "" });
  const article = h("article.docs-article", { tabIndex: -1 });
  const toc = h("nav.docs-toc", { "aria-label": "On this page" });
  const picker = h("select.select.docs-picker", { "aria-label": "Guide" });
  mount(root, h("section.screen.wide.docs",
    h("div.docs-grid",
      h("div.docs-side", h("h1", "Docs"), search, picker, list),
      article, toc)));

  try {
    ix = await docsIndex();
    known = new Set(ix.pages.map((p) => p.id));
  } catch (e) { mount(article, errorNote(e)); return {}; }

  function drawList() {
    const groups = [...new Set(ix.pages.map((p) => p.group))];
    mount(list, groups.map((g) => h("div", h("h2", g), h("ul", ix.pages.filter((p) => p.group === g).map((p) =>
      h("li", h("a", { href: docHref(p.id), "aria-current": p.id === page && !search.value.trim() ? "page" : null },
        h("b", p.title), h("span", p.summary))))))));
    mount(picker, ix.pages.map((p) => h("option", { value: p.id, selected: p.id === page }, p.title)));
  }

  async function show(anchor) {
    const mine = ++token;
    if (!known.has(page)) { mount(article, h("div.empty", h("h3", "No such guide"), h("p", "Choose one from the list."))); mount(toc); return; }
    const meta = ix.pages.find((p) => p.id === page);
    let text;
    try { text = await docsPage(page); } catch (e) { mount(article, errorNote(e)); return; }
    if (mine !== token) return;
    const heads = [];
    const md = markdown(text, docOptions(page, known, { headings: { offset: 0, toc: heads } }));
    const here = ix.pages.findIndex((p) => p.id === page);
    const prev = ix.pages[here - 1], next = ix.pages[here + 1];
    mount(article, md, h("footer.docs-next",
      prev ? h("a.btn", { href: docHref(prev.id) }, icon("prev", 14), prev.title) : h("span"),
      next ? h("a.btn.primary", { href: docHref(next.id) }, next.title, icon("next", 14)) : h("span")),
      h("p.small.muted", `${meta.file} from the documentation of this version, ${int(meta.words)} words.`));
    copyButtons(article);
    if (page === "diy") exercises(md, heads);
    const shown = heads.filter((x) => x.level === 2 || x.level === 3);
    mount(toc, shown.length > 2 ? [h("h2", "On this page"), h("ul", shown.map((x) =>
      h(`li.l${x.level}`, h("a", { href: docHref(page, x.raw), onclick: (e) => { e.preventDefault(); jump(x.id); } }, x.text))))] : null);
    document.title = `${meta.title} · GEMINGA`;
    if (anchor) jump(heads.find((x) => x.raw === anchor || x.id === anchor)?.id || anchor);
    else { (document.getElementById("main") || document.documentElement).scrollTo({ top: 0 }); window.scrollTo({ top: 0 }); }
  }

  function jump(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    el.classList.add("docs-flash");
    setTimeout(() => el.classList.remove("docs-flash"), 1800);
  }

  // The DIY guide: a box to tick on each exercise, and how far you have come.
  function exercises(md, heads) {
    const done = loadDone();
    const ex = heads.filter((x) => x.level === 2 && /^\d+\.\s/.test(x.text));
    if (!ex.length) return;
    const bar = h("div.diy-progress", { role: "status" });
    const draw = () => {
      const n = ex.filter((x) => done.has(x.raw)).length;
      mount(bar, h("div.diy-bar", h("i", { style: `width:${(n / ex.length) * 100}%` })),
        h("span", n === ex.length ? `All ${ex.length} exercises done. You can maintain this.` : `${n} of ${ex.length} exercises done`),
        n ? h("button.btn.small.quiet", { onclick: () => { done.clear(); saveDone(done); ex.forEach((x) => { x.box.checked = false; x.node.classList.remove("done"); }); draw(); } }, "Start over") : null);
    };
    for (const x of ex) {
      x.box = h("input", { type: "checkbox", checked: done.has(x.raw), "aria-label": `Done: ${x.text}` });
      x.box.addEventListener("change", () => { if (x.box.checked) done.add(x.raw); else done.delete(x.raw); x.node.classList.toggle("done", x.box.checked); saveDone(done); draw(); });
      x.node.classList.add("diy-ex");
      x.node.classList.toggle("done", x.box.checked);
      x.node.prepend(h("label.diy-check", { title: "Tick when you have done it. Kept in this browser." }, x.box));
    }
    const h1 = md.querySelector("h1");
    (h1 || md.firstChild).after(bar);
    draw();
  }

  // Search: every guide, by section. All the words must be in the section; a match in a heading
  // comes first.
  let sections = null;
  async function loadSections() {
    if (sections) return sections;
    const out = [];
    for (const p of ix.pages) {
      const text = await docsPage(p.id);
      let cur = { page: p, title: p.title, anchor: "", body: [] }, fence = false;
      for (const line of text.split("\n")) {
        if (/^\s*(```|~~~)/.test(line)) fence = !fence;
        const m = !fence && /^(#{1,3})\s+(.*?)\s*#*\s*$/.exec(line);
        if (m) {
          if (cur.body.length || cur.anchor) out.push(cur);
          cur = { page: p, title: m[2].replace(/`/g, ""), anchor: m[1].length === 1 ? "" : slug(m[2]), body: [] };
        } else cur.body.push(line);
      }
      out.push(cur);
    }
    for (const s of out) { s.text = s.body.join(" ").replace(/\s+/g, " "); s.low = `${s.title} ${s.text}`.toLowerCase(); delete s.body; }
    sections = out;
    return out;
  }

  async function find() {
    const q = search.value.trim();
    drawList();
    if (!q) { show(); return; }
    const mine = ++token;
    const words = q.toLowerCase().split(/\s+/).filter(Boolean);
    const all = await loadSections();
    if (mine !== token) return;
    const hits = all.filter((s) => words.every((w) => s.low.includes(w)))
      .map((s) => ({ s, score: words.filter((w) => s.title.toLowerCase().includes(w)).length * 10 + (s.page.id === page ? 1 : 0) }))
      .sort((a, b) => b.score - a.score).slice(0, 40);
    mount(toc);
    mount(article, h("h1", hits.length ? `${hits.length === 40 ? "The first 40" : hits.length} ${hits.length === 1 ? "section" : "sections"} for “${q}”` : `Nothing for “${q}”`),
      hits.length ? h("ul.docs-hits", hits.map(({ s }) => {
        const at = Math.max(0, s.text.toLowerCase().indexOf(words[0]) - 60);
        return h("li", h("a", { href: docHref(s.page.id, s.anchor), onclick: () => { search.value = ""; } },
          h("b", s.title), h("span.small.muted", ` in ${s.page.title}`)),
          h("p.small", `${at ? "…" : ""}${s.text.slice(at, at + 220)}${s.text.length > at + 220 ? "…" : ""}`));
      })) : h("p", "Try fewer or other words. The guides say “parked”, “slice”, “ceiling”, “trail”, “project”, “catalog”."));
  }

  search.addEventListener("input", debounce(find, 160));
  search.addEventListener("keydown", (e) => { if (e.key === "Escape" && search.value) { e.stopPropagation(); search.value = ""; find(); } });
  picker.addEventListener("change", () => go(`/docs/${picker.value}`));
  setScreenCommands("Docs", [
    { id: "docs-search", title: "Search the guides", icon: "search", run: () => search.focus() },
    ...ix.pages.map((p) => ({ id: `docs-${p.id}`, title: `Guide: ${p.title}`, sub: p.summary, icon: "journal", run: () => go(`/docs/${p.id}`) })),
  ]);
  drawList();
  if (search.value.trim()) find(); else show(r.query.h);
  return {
    update: (nr) => { const to = nr.params.page || "start"; const same = to === page; page = to; drawList(); if (same && nr.query.h && !search.value.trim()) { const el = article.querySelector(`[id="${CSS.escape(nr.query.h)}"]`); if (el) return jump(el.id); } show(nr.query.h); },
    cleanup: () => { document.title = "GEMINGA"; },
  };
}
