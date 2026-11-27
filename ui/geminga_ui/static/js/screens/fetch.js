// Fetch: every route to an accession, priced before anything moves; a look inside its first
// file where it sits; and moving it on purpose, by the route you choose — HTTPS, FTP, IBM
// Aspera, the AWS Open Data bucket, NCBI's prefetch — as a job you can watch and stop, with
// each file's MD5 checked against the archive's.

import { h, icon, mount } from "../dom.js";
import { api, waitJob } from "../api.js";
import { hello } from "../state.js";
import { bytes, int, secs } from "../format.js";
import { kv, errorNote, showError, toast, runJob, copyButton, confirm, table, progress } from "../components/ui.js";
import { peekHref } from "../components/peekview.js";

const KIND_WORDS = {
  "ena-http": "ENA over HTTPS", "ena-ftp": "ENA over FTP", "ena-aspera": "ENA through IBM Aspera",
  "aws-odp": "AWS Open Data bucket", "sra-prefetch": "NCBI prefetch", "geo-ftp": "GEO over FTP",
  "cngb-ftp": "CNGB over FTP", "gs-public": "Google Cloud bucket", "generic-http": "HTTPS",
  "kaggle": "Kaggle", "dbgap": "dbGaP (approval)", "ega": "EGA (approval)", "aws-requester": "AWS, requester pays",
  "gcp-requester": "Google Cloud, requester pays", "dropbox": "Dropbox", "manual": "by hand",
};

export async function render(root, r) {
  const acc = h("textarea.input.mono", { placeholder: "accessions or URLs, one per line: GSE…, SRR…, PRJNA…, E-MTAB-…, a DOI, an https:// link", "aria-label": "Accessions" });
  const offline = h("input", { type: "checkbox" });
  const priceBtn = h("button.btn.primary", "Price the routes");
  const roots = (hello.get() || {}).roots || [];
  const destSel = h("select.select", { "aria-label": "Fetch into" }, roots.map((x) => h("option", { value: x }, x)));
  const destOf = () => destSel.value || roots[0];
  const out = h("div");
  const toolsHost = h("div");
  mount(root, h("section.screen.wide",
    h("div.screen-head", h("h1", "Fetch"),
      h("p.sub", "Every way to get each dataset, priced before anything moves: archive mirrors, Aspera, cloud buckets (some bill egress to you), and which of them GEMINGA can read in place.")),
    h("div.section.panel.pad.stack", acc, h("div.row", priceBtn, h("label.check", offline, "Offline (classify only)"),
      h("span.grow"), h("label.row.tight.small", h("span.muted", "Fetch into"), destSel))),
    out,
    h("div.section", h("h2", "Transfer tools on the server"), toolsHost,
      h("details.fetch-about", h("summary", "IBM Aspera, and the open ways to the same files"),
        h("div.stack.small",
          h("p", "Aspera's protocol (FASP) is proprietary. GEMINGA does not speak it: it runs IBM's own ", h("code", "ascp"), " when you have it — it comes with IBM Aspera Connect or the IBM Aspera CLI — with the public key ", h("code", "asperaweb_id_dsa.openssh"), " that ships beside it. Set ", h("code", "ASPERA_KEY"), " to that file if it is not in a usual place."),
          h("p", "Every file ENA offers through Aspera it also offers over HTTPS and FTP. Over a long, fast link, HTTPS with ", h("code", "aria2c"), " (several connections at once) narrows most of the gap; runs in the AWS Open Data bucket come free with ", h("code", "s5cmd"), " or the AWS CLI, unsigned; NCBI's ", h("code", "prefetch"), " picks its own route. Other tools built for fast long-distance transfer: UDT (UDR) and FDT, both open source, and Globus, a hosted service."))))));

  let tools = { tools: [], aspera_key: null };
  priceBtn.addEventListener("click", async () => {
    const list = acc.value.split(/[\s,]+/).map((s) => s.trim()).filter(Boolean);
    if (!list.length) return;
    mount(out, h("p.muted", "Asking the archives…"));
    try {
      const res = await runJob(priceBtn, () => api.post("/api/acquire/plan", { accessions: list, offline: offline.checked }));
      mount(out, Object.values(res.plans).map((p) => planView(p, tools, destOf)));
    } catch (e) { mount(out, errorNote(e)); }
  });

  try {
    tools = await api.get("/api/acquire/tools");
    const key = tools.aspera_key || {};
    mount(toolsHost,
      table([
        { key: "name", label: "Tool", mono: true },
        { key: "installed", label: "Here", render: (x) => (x.installed ? h("span.status.good", icon("check", 14), "installed") : h("span.muted", "not installed")) },
        { key: "path", label: "Where", render: (x) => (x.path ? h("span.mono.small", x.path) : "") },
        { key: "about", label: "What it is", sort: false },
      ], tools.tools),
      h("p.small", { style: { marginTop: "8px" } }, "Aspera key: ",
        key.exists ? h("span.mono", key.path) : h("span.muted", key.from === "ASPERA_KEY" ? `ASPERA_KEY names ${key.looked[0]}, which does not exist` : "not found in the usual places")));
  } catch (e) { mount(toolsHost, errorNote(e)); }

  if (r && r.query && r.query.q) { acc.value = r.query.q; priceBtn.click(); }
  return {};
}

function kindsOf(p) {
  const by = new Map();
  for (const rt of p.routes) {
    if (!by.has(rt.kind)) by.set(rt.kind, { kind: rt.kind, routes: [], bytes: 0, cost: 0, metered: false, tool: rt.tool, available: rt.available, auth: false, streamable: false });
    const k = by.get(rt.kind);
    k.routes.push(rt);
    k.bytes += rt.bytes || 0;
    k.cost += rt.cost_usd || 0;
    k.metered = k.metered || rt.metered;
    k.auth = k.auth || rt.needs_auth;
    k.streamable = k.streamable || rt.streamable;
  }
  return [...by.values()];
}

function planView(p, tools, destOf) {
  const best = p.best;
  const kinds = kindsOf(p);
  let chosen = best ? best.kind : kinds.length ? kinds[0].kind : null;
  const filesHost = h("div"), runHost = h("div");
  const installed = Object.fromEntries((tools.tools || []).map((t) => [t.name, t.installed]));
  const goBtn = h("button.btn.small.primary", `Fetch by ${KIND_WORDS[chosen] || chosen}`);
  const radios = h("div.fetch-routes", { role: "radiogroup", "aria-label": `Routes to ${p.accession}` }, kinds.map((k) => {
    const id = `rt-${p.accession}-${k.kind}`;
    const input = h("input", { type: "radio", name: `route-${p.accession}`, id, value: k.kind, checked: k.kind === chosen });
    input.addEventListener("change", () => { chosen = k.kind; goBtn.textContent = `Fetch by ${KIND_WORDS[chosen] || chosen}`; mount(filesHost); });
    const tool = k.tool ? (k.kind === "ena-aspera" ? "ascp" : k.tool) : "";
    const toolOk = !tool || installed[tool] || k.available;
    return h("label.fetch-route", { for: id, class: best && k.kind === best.kind ? "best" : null }, input,
      h("div.grow",
        h("div.row.spread", h("b", KIND_WORDS[k.kind] || k.kind), h("span.small", `${k.routes.length} file${k.routes.length === 1 ? "" : "s"}, ${k.bytes ? bytes(k.bytes) : "size unknown"}, ${k.metered ? (k.cost ? `about $${k.cost.toFixed(2)}` : "metered, not priced yet") : "free"}`)),
        h("div.small.muted", [tool ? `needs ${tool}${toolOk ? "" : " (not installed)"}` : "plain HTTP or FTP", k.streamable ? "can be read in place" : null, k.auth ? "needs approval" : null,
          best && k.kind === best.kind ? "the cheapest that works" : null].filter(Boolean).join("; ")),
        k.routes[0] && k.routes[0].note ? h("div.small.muted", k.routes[0].note) : null));
  }));
  const lookBtn = h("a.btn.small", { href: peekHref(p.accession), title: "Its first file's first records, read where it sits" }, icon("eye", 14), "Look inside");
  const planBtn = h("button.btn.small", "Show the files and commands");
  planBtn.addEventListener("click", () => showFiles(p, chosen, filesHost, planBtn, destOf()));
  goBtn.addEventListener("click", async () => {
    const k = kinds.find((x) => x.kind === chosen) || {};
    const dest = destOf();
    const ok = await confirm(`Fetch ${p.accession}?`, `${k.bytes ? bytes(k.bytes) : "Size unknown"} by ${KIND_WORDS[chosen] || chosen}, into ${dest}/${p.accession}${k.metered && k.cost ? `, about $${k.cost.toFixed(2)} in egress` : ""}. It runs on the server; you can stop it, and run it again to resume.`, "Fetch");
    if (ok) startTransfer(p, chosen, runHost, goBtn, dest);
  });
  return h("div.section.panel.pad.stack",
    h("div.row.spread", h("h2.mono", p.accession), h("span.chip", p.kind)),
    kv([["Files", int(p.files)], ["Size", p.total_bytes ? bytes(p.total_bytes) : "not known yet"],
      ["Cheapest", p.cheapest_cost === null ? "metered, size unknown" : p.cheapest_cost === 0 ? "free" : `about $${p.cheapest_cost.toFixed(2)}`],
      ["Readable in place", p.streamable ? "yes — look inside it, or open its URL, instead of downloading" : "no"]], true),
    radios,
    h("div.row", lookBtn, planBtn, p.files ? goBtn : null), filesHost, runHost);
}

async function showFiles(p, kind, host, btn, dest) {
  try {
    const spec = await runJob(btn, () => api.post("/api/acquire/transfer", { accession: p.accession, kind, dest }));
    mount(host, h("div.stack",
      spec.blockers.length ? h("div.note.warn", spec.blockers.map((b) => h("p", b))) : null,
      table([
        { key: "name", label: "File", mono: true },
        { key: "bytes", label: "Size", num: true, render: (f) => (f.bytes ? bytes(f.bytes) : "—") },
        { key: "md5", label: "MD5 from the archive", render: (f) => (f.md5 ? h("span.mono.small", f.md5) : h("span.muted", "none given")) },
      ], spec.files, { sortable: false }),
      h("div.row.spread", h("span.small.muted", `Into ${spec.folder}`), copyButton(spec.commands.join("\n"), "Copy the commands")),
      h("pre.code", spec.commands.join("\n"))));
  } catch { /* shown */ }
}

async function startTransfer(p, kind, host, btn, dest) {
  const bar = h("div", progress(null));
  const line = h("p.small.muted", "Starting…");
  const stop = h("button.btn.small.danger", icon("close", 14), "Stop");
  mount(host, h("div.panel.pad.stack.fetch-run", h("div.row.spread", h("b", `Fetching ${p.accession} by ${KIND_WORDS[kind] || kind}`), stop), bar, line));
  btn.disabled = true;
  let job;
  try {
    const r = await api.post("/api/acquire/transfer", { accession: p.accession, kind, dest, confirm: true });
    job = r.job;
  } catch (e) { btn.disabled = false; mount(host, errorNote(e)); return; }
  stop.addEventListener("click", async () => { stop.disabled = true; try { await api.del(`/api/jobs/${job.id}`); } catch (e) { showError(e); } });
  try {
    const done = await waitJob(job, (j) => {
      mount(bar, progress(j.progress === null || j.progress === undefined ? null : j.progress));
      if (j.message) line.textContent = j.message;
    });
    const res = done.result;
    const bad = res.md5_failed || [];
    mount(host, h("div.panel.pad.stack.fetch-run",
      h("div.row.spread", h("b", `${p.accession}: ${bytes(res.bytes)} in ${secs(res.seconds)}`), h("a.btn.small", { href: `#/open?path=${encodeURIComponent(res.folder)}` }, icon("open", 14), "Open the folder")),
      bad.length ? h("div.note.bad", h("p", `The MD5 of ${bad.join(", ")} does not match the archive's: the file is damaged or incomplete. Fetch it again.`)) : null,
      table([
        { key: "name", label: "File", render: (f) => h("a.mono.small", { href: peekHref(f.path) }, f.name) },
        { key: "bytes", label: "Size", num: true, render: (f) => bytes(f.bytes) },
        { key: "md5", label: "MD5", render: (f) => (f.md5_ok === true ? h("span.status.good", icon("check", 14), "matches the archive") : f.md5_ok === false ? h("span.status.critical", icon("cross", 14), "does not match") : h("span.muted", "no checksum given")) },
      ], res.files, { sortable: false })));
    toast(bad.length ? `Fetched ${p.accession}, but ${bad.length} file(s) failed the MD5 check` : `Fetched ${p.accession}`, bad.length ? "warn" : "good", 7000);
  } catch (e) {
    const j = e.job || {};
    mount(host, h(`div.note${j.state === "cancelled" ? "" : ".bad"}`, h("p", j.state === "cancelled" ? `Stopped. ${j.error || ""}` : `The transfer failed: ${j.error || e.message}`)));
  } finally { btn.disabled = false; }
}

export { waitJob, showError };
