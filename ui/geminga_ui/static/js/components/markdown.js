// A model's answer as the page shows it: the Markdown chat models write — paragraphs, headings,
// lists, tables, code, quotes, bold, italics, links — built as DOM nodes, never as HTML, so
// nothing a model writes can run or style the page. Links open only http and https addresses.
// `mark(text)` may turn plain text into nodes (the Console turns accessions into chips).
//
// The Docs page renders the guides with the same code and three more options, all off for a
// model's answer: `image(src, alt)` returns the node for a picture (none are drawn without it),
// `link(href, kids)` returns the node for an address that is not http (a page of the guide, a
// heading on this one), and `headings: { offset, toc }` gives headings their real level and an
// id, and collects them.

import { h } from "../dom.js";

const SAFE = /^(https?:)?\/\//i;

// a picture, alone or as a link's whole text: ![alt](src) and [![alt](src)](href)
const IMAGE = /(\[)?!\[([^\]\n]*)\]\(([^)\s]+)\)(?:\]\(([^)\s]+)\))?/g;

// bold around text that holds code (**press `Ctrl K`**): found first, because code is otherwise
// split off before bold is looked for
const BOLD_WITH_CODE = /\*\*([^*\n]*`[^`\n]+`[^*\n]*)\*\*/;

function inline(text, ctx) {
  const whole = String(text);
  const bc = BOLD_WITH_CODE.exec(whole);
  if (bc) return [...inline(whole.slice(0, bc.index), ctx), h("strong", ...inline(bc[1], ctx)), ...inline(whole.slice(bc.index + bc[0].length), ctx)];
  const out = [];
  // code first: nothing inside it is read as Markdown
  const parts = String(text).split(/(`[^`\n]+`)/);
  for (const part of parts) {
    if (!part) continue;
    if (part.length > 1 && part.startsWith("`") && part.endsWith("`")) { out.push(h("code", part.slice(1, -1))); continue; }
    if (!ctx.image || !part.includes("![")) { out.push(...spans(part, ctx)); continue; }
    let last = 0;
    for (const m of part.matchAll(IMAGE)) {
      if (m.index > last) out.push(...spans(part.slice(last, m.index), ctx));
      const node = ctx.image(m[3], m[2]);
      if (node) out.push(node);
      last = m.index + m[0].length;
    }
    if (last < part.length) out.push(...spans(part.slice(last), ctx));
  }
  return out;
}

// how a heading's text becomes the id a link points at (the way GitHub and Sphinx do it)
export function slug(text) {
  return String(text).toLowerCase().replace(/`/g, "").replace(/[^\p{L}\p{N}\s_-]/gu, "").trim().replace(/\s+/g, "-");
}

// links, bold, italics, bare addresses — in that order of precedence
const TOKEN = /\[([^\]\n]{1,300})\]\(([^)\s]{1,2000})\)|\*\*([^*\n]+?)\*\*|__([^_\n]+?)__|(?<![\w*])\*([^*\n]+?)\*(?!\w)|(?<![\w_])_([^_\n]+?)_(?![\w])|(https?:\/\/[^\s<>()\]]+[^\s<>()\].,;:!?'"])/g;

function spans(text, ctx) {
  const mark = ctx.mark;
  const out = [];
  let last = 0;
  for (const m of text.matchAll(TOKEN)) {
    if (m.index > last) out.push(...plain(text.slice(last, m.index), mark));
    if (m[1] !== undefined) {
      const href = m[2];
      const kids = spans(m[1], ctx);
      const local = !SAFE.test(href) && ctx.link ? ctx.link(href, kids) : null;
      out.push(SAFE.test(href) ? h("a", { href, target: "_blank", rel: "noopener noreferrer" }, ...kids) : local || m[0]);
    } else if (m[3] !== undefined || m[4] !== undefined) {
      out.push(h("strong", ...spans(m[3] ?? m[4], ctx)));
    } else if (m[5] !== undefined || m[6] !== undefined) {
      out.push(h("em", ...spans(m[5] ?? m[6], ctx)));
    } else if (m[7] !== undefined) {
      out.push(h("a", { href: m[7], target: "_blank", rel: "noopener noreferrer" }, ...plain(m[7], mark)));
    }
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(...plain(text.slice(last), mark));
  return out;
}

function plain(text, mark) {
  return typeof mark === "function" ? mark(text) : [text];
}

const cells = (line) => {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|")) s = s.slice(0, -1);
  return s.split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, "|"));
};
const isSep = (line) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line);
const LIST = /^(\s*)([-*+]|\d{1,3}[.)])\s+(.*)$/;

export function markdown(src, opts = {}) {
  const ctx = opts;
  const mark = ctx;                       // (the blocks below pass it on to inline())
  const hd0 = ctx.headings || null;
  const lines = String(src || "").replace(/\r\n?/g, "\n").split("\n");
  const root = h("div.md");
  let i = 0;
  let para = [];
  const flush = () => {
    if (para.length) { root.append(h("p", ...inline(para.join(" "), mark))); para = []; }
  };
  while (i < lines.length) {
    const line = lines[i];
    // fenced code
    const fence = /^\s*(```|~~~)\s*([\w+-]*)\s*$/.exec(line);
    if (fence) {
      flush();
      const body = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith(fence[1])) body.push(lines[i++]);
      i++;
      root.append(h("pre", h("code", { "data-lang": fence[2] || null }, body.join("\n"))));
      continue;
    }
    // a Sphinx directive in a fence (```{eval-rst}): meant for the built site, not for here
    if (/^\s*```\{[\w-]+\}/.test(line)) {
      flush();
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) i++;
      i++;
      continue;
    }
    // an admonition: :::{note} … :::
    const adm = /^\s*:::\{?([\w-]+)\}?\s*(.*)$/.exec(line);
    if (adm) {
      flush();
      const body = [];
      i++;
      while (i < lines.length && !/^\s*:::\s*$/.test(lines[i])) body.push(lines[i++]);
      i++;
      const kind = adm[1].toLowerCase();
      root.append(h(`div.md-note.${["warning", "caution", "danger", "important"].includes(kind) ? "warn" : "info"}`,
        h("b", adm[2] || kind[0].toUpperCase() + kind.slice(1)), markdown(body.join("\n"), { ...ctx, headings: null })));
      continue;
    }
    if (!line.trim()) { flush(); i++; continue; }
    const hd = /^\s*(#{1,6})\s+(.*?)\s*#*\s*$/.exec(line);
    if (hd) {
      flush();
      const level = Math.min(6, hd[1].length + (hd0 ? hd0.offset || 0 : 2));   // in a message: h3 at most
      const node = h(`h${level}`, ...inline(hd[2], mark));
      if (hd0) {
        let id = slug(hd[2]);
        const seen = hd0.seen || (hd0.seen = new Map());
        const n = seen.get(id) || 0;
        seen.set(id, n + 1);
        if (n) id = `${id}-${n}`;
        node.id = `${hd0.prefix || ""}${id}`;
        if (hd0.toc) hd0.toc.push({ level: hd[1].length, text: node.textContent, id: node.id, raw: id, node });
      }
      root.append(node);
      i++;
      continue;
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); root.append(h("hr")); i++; continue; }
    // tables: a header row, a separator, rows
    if (line.includes("|") && i + 1 < lines.length && isSep(lines[i + 1])) {
      flush();
      const head = cells(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(cells(lines[i++]));
      root.append(h("div.md-table", h("table",
        h("thead", h("tr", head.map((c) => h("th", ...inline(c, mark))))),
        h("tbody", rows.map((r) => h("tr", head.map((_, k) => h("td", ...inline(r[k] ?? "", mark)))))))));
      continue;
    }
    // quotes
    if (/^\s*>/.test(line)) {
      flush();
      const body = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) body.push(lines[i++].replace(/^\s*>\s?/, ""));
      root.append(h("blockquote", markdown(body.join("\n"), { ...ctx, headings: null })));
      continue;
    }
    // lists, one level of nesting by indentation
    const li = LIST.exec(line);
    if (li) {
      flush();
      const ordered = /\d/.test(li[2]);
      const list = h(ordered ? "ol" : "ul");
      if (ordered && parseInt(li[2], 10) !== 1) list.setAttribute("start", String(parseInt(li[2], 10)));
      const base = li[1].length;
      let item = null;
      while (i < lines.length) {
        const m = LIST.exec(lines[i]);
        if (m && m[1].length <= base + 1) {
          item = h("li", ...inline(m[3], mark));
          list.append(item);
          i++;
        } else if (m && item) {
          const sub = [];
          while (i < lines.length && (LIST.exec(lines[i]) || { 1: "" })[1].length > base + 1) sub.push(lines[i++].slice(base + 2));
          item.append(markdown(sub.join("\n"), { ...ctx, headings: null }));
        } else if (lines[i].trim() && /^\s{2,}\S/.test(lines[i]) && item) {
          item.append(" ", ...inline(lines[i].trim(), mark));
          i++;
        } else break;
      }
      root.append(list);
      continue;
    }
    para.push(line.trim());
    i++;
  }
  flush();
  return root;
}
