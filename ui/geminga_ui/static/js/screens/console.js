// Console: ask a model of your choice for datasets — or paste what Claude, Gemini or ChatGPT
// already told you — and every dataset the conversation names lands in the basket, with who named
// it and what was said. The basket is checked against the archives, grouped into topics, and sent
// to the Inventory. Agents from outside reach the same tools over MCP, HTTP or Arrow Flight.

import { h, icon, mount, clear, append, debounce } from "../dom.js";
import { api, on, waitJob } from "../api.js";
import { int, ago, plural } from "../format.js";
import { toast, showError, errorNote, dialog, confirm, copyButton } from "../components/ui.js";
import { markdown } from "../components/markdown.js";
import { setScreenCommands, typing } from "../actions.js";
import { go, noteHash } from "../router.js";

const STATE = {
  found: { label: "Found", icon: "check", tip: "The archive has it, and it matches what was said" },
  differs: { label: "Differs", icon: "warn", tip: "The archive has it, but not as it was described" },
  missing: { label: "Missing", icon: "cross", tip: "The archive has no such accession" },
  private: { label: "Private", icon: "lock", tip: "Real, but not public yet" },
  unknown: { label: "Unchecked", icon: "info", tip: "This archive cannot be asked from here; open its page" },
};
const SOURCE = { you: "you", model: "the model", tool: "a tool", pasted: "a pasted chat", file: "a file",
  http: "an agent over HTTP", flight: "an agent over Flight", mcp: "an agent over MCP", agent: "an agent", r: "R" };
const TOPICS = 8;
const esc = (s) => String(s).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export async function render(root, r) {
  root.classList.add("full");
  let over = null;
  let cid = r.query.c || "";
  let conv = null;
  let mode = "ask";
  let view = "datasets";
  let filter = "all";
  let topics = null;
  let live = null;                       // the answer being written: { el, body, text }
  let narrow = matchMedia("(max-width: 1000px)").matches;
  let pane = "talk";                     // on a narrow screen: talk | basket
  const offs = [];

  // ---- the frame -------------------------------------------------------------------------------
  const listHost = h("div.cs-convs");
  const newBtn = h("button.btn.small", { type: "button", onclick: () => newConversation() }, icon("plus", 14), "New");
  const side = h("nav.cs-side", { "aria-label": "Conversations" },
    h("div.cs-side-head", h("h2", "Conversations"), newBtn), listHost);
  const title = h("h1.cs-title");
  const modelChip = h("button.cs-model", { type: "button", onclick: () => modelDialog(), title: "Choose the model" });
  const headActions = h("div.cs-head-actions",
    h("button.btn.small.quiet", { type: "button", onclick: () => agentsDialog(), title: "Let an agent app or a program use GEMINGA's tools" }, icon("link", 14), "Agents"),
    modelChip);
  const paneTabs = h("div.cs-panes.seg", { role: "group", "aria-label": "Show" });
  const head = h("header.cs-head", h("div.cs-head-title", title, h("div.cs-sub.small.muted")), headActions);
  const talk = h("div.cs-talk", { role: "log", "aria-label": "The conversation", tabIndex: 0 });
  const input = h("textarea.input.cs-input", { rows: 3, "aria-label": "Message" });
  const modeSeg = h("div.seg.cs-mode", { role: "group", "aria-label": "What to do with the text" });
  const sendBtn = h("button.btn.primary.cs-send", { type: "submit" });
  const stopBtn = h("button.btn.cs-stop", { type: "button", hidden: true, onclick: () => stop() }, icon("park", 14), "Stop");
  const fileBtn = h("button.btn.small.quiet", { type: "button", onclick: () => fileInput.click(), title: "A Claude or ChatGPT export (conversations.json or its zip), Gemini Takeout, a saved chat page, or text" }, icon("open", 14), "Read a file");
  const fileInput = h("input", { type: "file", hidden: true, accept: ".json,.zip,.gz,.txt,.md,.html,.htm" });
  const hint = h("div.cs-hint.small.muted");
  const composer = h("form.cs-compose", { onsubmit: (e) => { e.preventDefault(); submit(); } },
    h("div.cs-compose-top", modeSeg, h("div.grow"), fileBtn),
    input, h("div.cs-compose-foot", hint, h("div.grow"), stopBtn, sendBtn), fileInput);
  const middle = h("div.cs-middle", head, talk, composer);
  const basketHead = h("div.cs-basket-head");
  const basketTools = h("div.cs-basket-tools");
  const basketBody = h("div.cs-basket-body");
  const basket = h("aside.cs-basket", { "aria-label": "Basket" }, basketHead, basketTools, basketBody);
  const screen = h("section.cs-screen", side, h("div.cs-paneshost", paneTabs), middle, basket);
  mount(root, screen);

  // ---- loading ----------------------------------------------------------------------------------
  async function loadOverview() {
    over = await api.get("/api/console");
    drawList();
    drawModel();
  }

  async function openConversation(id, { quiet = false } = {}) {
    if (!id) return;
    try {
      conv = await api.get(`/api/console/conversations/${encodeURIComponent(id)}`);
    } catch (e) {
      if (e.status === 404) { conv = null; cid = ""; drawAll(); return; }
      throw e;
    }
    if (cid !== id) { topics = null; filter = "all"; view = "datasets"; }
    cid = id;
    topics = conv.topics || null;
    if (location.hash !== `#/console?c=${encodeURIComponent(id)}`) {
      history.replaceState(null, "", `#/console?c=${encodeURIComponent(id)}`);
      noteHash();
    }
    if (!quiet || !live) drawAll();
  }

  const refresh = debounce(async () => {
    if (!cid) return;
    try {
      conv = await api.get(`/api/console/conversations/${encodeURIComponent(cid)}`);
      drawBasket();
      if (!live) drawTalk();
      drawList();
    } catch (e) { if (e.status !== 404) console.error(e); }
  }, 250);

  async function newConversation() {
    try {
      const c = await api.post("/api/console/conversations", {});
      await loadOverview();
      await openConversation(c.id);
      input.focus();
    } catch (e) { showError(e); }
  }

  // ---- the list of conversations ----------------------------------------------------------------
  function drawList() {
    clear(listHost);
    const items = (over && over.conversations) || [];
    if (!items.length) {
      listHost.append(h("p.small.muted.cs-empty-list", "Nothing yet. Each conversation keeps its own basket."));
      return;
    }
    const ul = h("ul");
    for (const c of items) {
      const here = c.id === cid;
      const n = c.id === (conv && conv.id) ? conv.basket.length : c.datasets;
      ul.append(h("li", h("a", { href: `#/console?c=${encodeURIComponent(c.id)}`, "aria-current": here ? "page" : null,
        onclick: (e) => { e.preventDefault(); openConversation(c.id); if (narrow) setPane("talk"); } },
        c.id === "agents" ? icon("link", 14) : null,
        h("span.cs-conv-title", c.title || "New conversation"),
        h("span.cs-conv-meta", n ? `${plural(n, "dataset", "datasets")}` : ago(c.updated)),
        c.busy ? h("i.cs-busy", { title: "Answering" }) : null)));
    }
    listHost.append(ul);
  }

  // ---- the model ---------------------------------------------------------------------------------
  function drawModel() {
    const m = over && over.model;
    clear(modelChip);
    if (!m || !m.ready) {
      modelChip.append(icon("plus", 14), h("span", "Connect a model"));
      modelChip.classList.add("unset");
    } else {
      let where = (m.presets[m.preset] || {}).short || "";
      if (!where) { try { where = new URL(m.base_url).host; } catch { where = m.protocol === "anthropic" ? "Anthropic" : "OpenAI-compatible"; } }
      modelChip.title = `${m.model} at ${m.base_url}: choose the model`;
      modelChip.append(h("i.cs-dot"), h("span.cs-model-name", m.model), h("span.cs-model-where", where));
      modelChip.classList.remove("unset");
    }
    drawComposer();
  }

  function modelDialog() {
    const m = (over && over.model) || { presets: {} };
    const presets = m.presets || {};
    const preset = h("select.select", { "aria-label": "Provider" },
      h("option", { value: "" }, "Choose…"),
      Object.entries(presets).map(([k, p]) => h("option", { value: k, selected: k === m.preset }, p.label)));
    const protocol = h("select.select", { "aria-label": "Protocol" },
      h("option", { value: "openai", selected: m.protocol !== "anthropic" }, "OpenAI-compatible (/chat/completions)"),
      h("option", { value: "anthropic", selected: m.protocol === "anthropic" }, "Anthropic (/messages)"));
    const base = h("input.input.mono", { value: m.base_url || "", placeholder: "https://api.example.com/v1", "aria-label": "Address" });
    const listId = `cs-models-${Math.random().toString(36).slice(2, 8)}`;
    const models = h("datalist", { id: listId });
    const model = h("input.input.mono", { value: m.model || "", list: listId, placeholder: "the model's name", "aria-label": "Model" });
    const key = h("input.input.mono", { type: "password", autocomplete: "off", placeholder: m.key_set ? `kept (${m.key_hint})` : "paste a key, or leave empty", "aria-label": "API key" });
    const keyEnv = h("input.input.mono", { value: m.key_env || "", placeholder: "OPENAI_API_KEY", "aria-label": "Environment variable" });
    const temp = h("input.input", { type: "number", min: 0, max: 2, step: 0.1, value: m.temperature ?? 0.2, "aria-label": "Temperature" });
    const steps = h("input.input", { type: "number", min: 1, max: 20, step: 1, value: m.max_steps ?? 6, "aria-label": "Rounds of tool calls" });
    const tools = h("input", { type: "checkbox", checked: m.tools !== false });
    const result = h("div.cs-test");
    const keyNote = h("p.small.muted");
    const showKey = () => {
      clear(keyNote);
      const kept = m.key_source === "kept by the interface" || m.key_source === "the system keychain";
      const where = m.key_source === "the system keychain" ? "kept in the system keychain"
        : m.key_source === "kept by the interface" ? "kept on this machine, readable by you alone" : "read from the " + m.key_source;
      if (m.key_source) keyNote.append(`A key is ${where}. `,
        kept ? h("a", { href: "#", onclick: async (e) => { e.preventDefault(); try { over.model = await api.put("/api/console/model", { key: "" }); toast("The kept key is forgotten.", "good"); Object.assign(m, over.model); key.placeholder = "paste a key, or leave empty"; showKey(); drawModel(); } catch (err) { showError(err); } } }, "Forget it") : null);
      else keyNote.append("The key goes to the model's address and nowhere else — never to this page.");
    };
    showKey();
    const protoRow = h("label.field", h("span", "Protocol"), protocol);
    const sync = () => {
      const p = presets[preset.value];
      protoRow.hidden = !!(p && preset.value !== "custom");
      if (p && preset.value !== m.preset) {
        base.value = p.base_url;
        keyEnv.value = p.key_env;
        if (p.model) model.value = p.model;
        else if (preset.value !== m.preset) model.value = "";
        protocol.value = p.protocol;
      }
    };
    preset.addEventListener("change", sync);
    sync();
    const payload = () => {
      const b = { preset: preset.value, protocol: protocol.value, base_url: base.value.trim(), model: model.value.trim(),
        key_env: keyEnv.value.trim(), temperature: Number(temp.value), max_steps: Number(steps.value), tools: tools.checked };
      if (key.value.trim()) b.key = key.value.trim();
      return b;
    };
    const save = async () => {
      over.model = await api.put("/api/console/model", payload());
      Object.assign(m, over.model);
      key.value = "";
      key.placeholder = m.key_set ? `kept (${m.key_hint})` : "paste a key, or leave empty";
      showKey();
      drawModel();
    };
    const test = async () => {
      mount(result, h("span.small.muted", "Asking the endpoint which models it has…"));
      try {
        await save();
        const t = await api.post("/api/console/model/test", {});
        if (!t.ok) { mount(result, h("div.note.bad", h("p", t.error))); return; }
        clear(models);
        for (const n of t.models) models.append(h("option", { value: n }));
        mount(result, h("div.note", h("p", icon("check", 14), ` It answers, with ${plural(t.models.length, "model", "models")}`,
          t.has_model === false ? h("b", ` — but not ${model.value}; pick one from the list.`) : t.has_model ? `, ${model.value} among them.` : ".")));
      } catch (e) { mount(result, errorNote(e)); }
    };
    dialog({
      title: "Model", wide: true,
      body: h("div.stack.cs-model-form",
        h("p.small.muted", "Any model behind the OpenAI-compatible API — OpenAI, Gemini, OpenRouter, Ollama or LM Studio on this machine, vLLM, an app hosting an agent — or Anthropic's."),
        h("div.cs-form",
          h("label.field", h("span", "Provider"), preset), protoRow,
          h("label.field.cs-span", h("span", "Address"), base),
          h("label.field.cs-span", h("span", "Model"), h("div.row.tight", model, h("button.btn", { type: "button", onclick: test }, "List models"))), models,
          h("label.field", h("span", "API key"), key),
          h("label.field", h("span", "Or read the key from"), keyEnv),
          h("label.field", h("span", "Temperature"), temp),
          h("label.field", h("span", "Rounds of tool calls"), steps)),
        keyNote,
        h("label.check", tools, "Offer GEMINGA's tools to the model (find, look inside, check, keep)"),
        h("p.small.muted", "What the model sees: this conversation, and what its tools return — names of files under your folders and the first rows of what it looks inside. Choose a provider you would show them to, or one on this machine."),
        result),
      actions: [{ label: "Test", run: async () => { await test(); return false; } },
        { label: "Save", primary: true, run: async () => { await save(); toast(over.model.ready ? `The Console talks to ${over.model.model}.` : "Saved; give an address and a model name to talk.", "good"); } }],
    });
  }

  function agentsDialog() {
    const origin = location.origin;
    const fl = (over && over.doors && over.doors.flight) || {};
    const mcpConf = JSON.stringify({ mcpServers: { geminga: { command: "geminga-ui", args: ["--mcp", "--connect", origin],
      env: { GEMINGA_UI_TOKEN: "the token in the link geminga-ui printed" } } } }, null, 2);
    const curl = `curl -H "Authorization: Bearer $GEMINGA_UI_TOKEN" -H "Content-Type: application/json" \\\n  -d '{"text": "…a chat that names datasets…"}' ${origin}/api/tools/pick_up_datasets`;
    const py = `from geminga_ui.flight import connect\nagent = connect("${fl.location || "grpc://127.0.0.1:8815"}", token)\nagent.call("find_datasets", query="glioblastoma")\nbasket = agent.table("leads/agents")      # a pyarrow.Table`;
    const block = (text) => h("div.cs-code", h("pre", text), copyButton(text));
    dialog({
      title: "Let an agent in", wide: true,
      body: h("div.stack.cs-doors",
        h("p", "The tools the Console's model uses — find, look inside, pick up, check, price, keep, topics — are open to agent apps and programs, with the token from the link the server printed. What they keep lands in ", h("b", "From agents"), "."),
        h("section", h("h3", "Model Context Protocol"), h("p.small.muted", "For Claude Desktop, Claude Code, Cursor, VS Code and other MCP apps: add this to the app's MCP servers."), block(mcpConf)),
        h("section", h("h3", "HTTP with an OpenAPI document"), h("p.small.muted", "For any program, and frameworks that import OpenAPI (GPT actions, LangChain, LlamaIndex, Dify, n8n)."),
          h("p.small", h("a", { href: "/api/openapi.json", target: "_blank", rel: "noopener" }, `${origin}/api/openapi.json`), " lists every tool."), block(curl)),
        h("section", h("h3", "Arrow Flight"), fl.running
          ? h("p.small.muted", `Listening at ${fl.location}: tools as actions, the basket and its topics as Arrow tables (Python, R, Rust, Go, Java, C++).`)
          : h("p.small.muted", "Off. Start the server with --flight-port 8815 for tools as actions and baskets as Arrow tables."),
          block(py))),
      actions: [{ label: "Close", primary: true }],
    });
  }

  // ---- the transcript ---------------------------------------------------------------------------
  function accRx() {
    if (!conv || !conv.basket.length) return null;
    const ids = new Set();
    for (const d of conv.basket) for (const a of d.accessions || [{ id: d.id }]) if (a.id && a.id.length >= 5 && !a.id.includes("://")) ids.add(a.id);
    if (!ids.size) return null;
    const list = [...ids].sort((a, b) => b.length - a.length).map(esc);
    return new RegExp(`(?<![\\w./-])(${list.join("|")})(?![\\w-]|\\.\\d)`, "gi");
  }

  function owner(id) {
    const low = String(id).toLowerCase();
    return (conv.basket || []).find((d) => (d.accessions || [{ id: d.id }]).some((a) => a.id.toLowerCase() === low));
  }

  function marker() {
    const rx = accRx();
    if (!rx) return null;
    return (text) => {
      const out = [];
      let last = 0;
      for (const m of text.matchAll(rx)) {
        if (m.index > last) out.push(text.slice(last, m.index));
        const d = owner(m[0]);
        out.push(d ? h("button.acc", { type: "button", "data-lead": d.id, title: `${d.title || d.id}: show it in the basket`,
          onclick: () => focusCard(d.id), onmouseenter: () => hilite(d.id, true), onmouseleave: () => hilite(d.id, false) },
          stamp(d, true), m[0]) : m[0]);
        last = m.index + m[0].length;
      }
      if (last < text.length) out.push(text.slice(last));
      return out;
    };
  }

  function speaker(role) {
    if (role === "user") return "You";
    const m = conv && conv.model ? conv.model.split("/").slice(1).join("/") : "";
    return m || "Model";
  }

  function drawTalk() {
    clear(talk);
    if (!conv) { talk.append(welcome()); return; }
    const msgs = conv.messages || [];
    if (!msgs.length) { talk.append(welcome()); return; }
    const mark = marker();
    const results = new Map(msgs.filter((m) => m.role === "tool").map((m) => [m.tool_call_id, m]));
    for (const m of msgs) {
      if (m.role === "tool") continue;
      if (m.role === "notice") { talk.append(notice(m)); continue; }
      const el = turn(m.role, m.content, mark, m.finish === "stopped");
      if (m.role === "assistant" && (m.tool_calls || []).length) {
        const calls = h("div.cs-calls");
        for (const c of m.tool_calls) calls.append(readout(c, results.get(c.id)));
        el.append(calls);
      }
      talk.append(el);
    }
    scrollDown(true);
  }

  function turn(role, text, mark, stopped = false) {
    const body = role === "user" ? h("div.cs-body", h("p.cs-plain", text)) : h("div.cs-body", text ? markdown(text, { mark }) : null);
    return h(`article.cs-turn.${role === "user" ? "you" : "model"}`,
      h("div.cs-who", speaker(role), stopped ? h("span.muted", " — stopped") : null), body);
  }

  function notice(m) {
    const ic = { harvest: "download", error: "warn", limit: "info", stopped: "park" }[m.kind] || "info";
    return h(`div.cs-notice.${m.kind || "info"}`, icon(ic, 14), h("span", m.content),
      m.ids && m.ids.length ? h("span.cs-notice-ids", m.ids.slice(0, 8).map((id) => h("button.acc.small", { type: "button", onclick: () => focusCard(id) }, id)),
        m.ids.length > 8 ? ` and ${m.ids.length - 8} more` : "") : null);
  }

  const TOOL_TITLE = { find_datasets: "Looked here for", look_inside: "Looked inside", pick_up_datasets: "Picked up datasets",
    plan_fetch: "Priced", keep_datasets: "Kept", list_kept_datasets: "Read the basket", dataset_topics: "Grouped the basket",
    list_open_datasets: "Listed what is open", check_accessions: "Asked the archives about" };

  function readout(call, res) {
    const a = call.arguments || {};
    let what = "";
    if (call.name === "find_datasets") what = `“${a.query || ""}”`;
    else if (call.name === "look_inside") what = a.target || "";
    else if (call.name === "plan_fetch") what = a.accession || "";
    else if (call.name === "keep_datasets") what = (a.datasets || []).map((d) => d.accession).filter(Boolean).join(", ");
    else if (call.name === "check_accessions") what = (a.accessions || []).join(", ");
    let out = null, bad = false;
    if (res) {
      bad = !!res.is_error;
      try {
        const d = JSON.parse(res.content);
        if (bad) out = d.error || res.content;
        else if (call.name === "find_datasets") out = `${int((d.found || []).length)} found`;
        else if (call.name === "keep_datasets") out = `${int((d.kept || []).length)} in the basket`;
        else if (call.name === "pick_up_datasets") out = `${int(d.n || 0)} named`;
        else if (call.name === "check_accessions") out = (d.checked || []).map((x) => `${x.accession}: ${(STATE[x.state] || {}).label || x.state}`).join(", ");
        else if (call.name === "plan_fetch") out = d.files ? `${int(d.files)} files` : `${d.routes} routes`;
        else if (call.name === "look_inside") out = d.format || d.title || "read";
        else if (call.name === "dataset_topics") out = `${d.n_topics || 0} topics`;
        else out = "done";
      } catch { out = bad ? res.content : "done"; }
    }
    const det = h("details.cs-call", { class: bad ? "bad" : res ? "" : "running" },
      h("summary", icon(res ? (bad ? "warn" : "check") : "spinner", 13), h("b", TOOL_TITLE[call.name] || call.name), what ? h("span.mono", ` ${what}`) : null,
        out ? h("span.cs-call-out", ` — ${out}`) : h("span.cs-call-out", " …")),
      h("pre", JSON.stringify(a, null, 2)), res ? h("pre", pretty(res.content)) : null);
    det.dataset.call = call.id || "";
    return det;
  }

  const pretty = (s) => { try { return JSON.stringify(JSON.parse(s), null, 2); } catch { return String(s); } };

  function welcome() {
    const m = over && over.model;
    return h("div.cs-welcome",
      h("h2", m && m.ready ? "Ask for datasets" : "Find datasets in a conversation"),
      h("p", m && m.ready
        ? `Ask ${m.model} for datasets on a topic or a niche. Every accession either of you names lands in the basket, with what was said about it; the model can look here first, check accessions against the archives and keep what it recommends.`
        : "Paste a chat in which Claude, Gemini or ChatGPT suggested datasets — or drop its export — and every accession it names lands in the basket with the organism, tissue, assay and counts it gave. Connect a model to ask it here instead."),
      h("div.cs-welcome-actions",
        h("button.btn", { type: "button", onclick: () => { setMode("read"); input.focus(); } }, icon("download", 14), "Paste a chat"),
        h("button.btn", { type: "button", onclick: () => fileInput.click() }, icon("open", 14), "Read an export"),
        m && m.ready ? null : h("button.btn", { type: "button", onclick: () => modelDialog() }, icon("plus", 14), "Connect a model")));
  }

  let stuck = true;
  talk.addEventListener("scroll", () => { stuck = talk.scrollHeight - talk.scrollTop - talk.clientHeight < 60; });
  function scrollDown(force = false) {
    if (force || stuck) talk.scrollTop = talk.scrollHeight;
  }

  // ---- the answer, as it streams ----------------------------------------------------------------
  const paint = debounce(() => {
    if (!live) return;
    mount(live.body, markdown(live.text, { mark: marker() }));
    scrollDown();
  }, 40);

  function liveStart() {
    if (live && !live.text) return;
    const el = turn("assistant", "", null);
    el.classList.add("live");
    const body = el.querySelector(".cs-body");
    body.append(h("span.cs-caret"));
    talk.append(el);
    live = { el, body, text: "" };
    scrollDown(true);
  }

  function onEvent(ev) {
    if (!ev || ev.cid !== cid) {
      if (ev && ev.type === "basket" && over) loadOverview().catch(() => {});
      return;
    }
    if (ev.type === "start") liveStart();
    else if (ev.type === "delta") { if (!live) liveStart(); live.text += ev.text; paint(); }
    else if (ev.type === "message") {
      paint.flush();
      if (live) {
        live.el.classList.remove("live");
        const m = ev.message || {};
        if ((m.tool_calls || []).length) {
          const calls = h("div.cs-calls", m.tool_calls.map((c) => readout(c, null)));
          live.el.append(calls);
        }
        if (!m.content && !(m.tool_calls || []).length) live.el.remove();
        live = null;
      }
    } else if (ev.type === "tool_result") {
      const m = ev.message || {};
      const old = talk.querySelector(`details.cs-call[data-call="${CSS.escape(m.tool_call_id || "")}"]`);
      if (old) old.replaceWith(readout({ id: m.tool_call_id, name: m.name, arguments: m.arguments }, m));
    } else if (ev.type === "basket") refresh();
    else if (ev.type === "notice") toast(ev.text, "info", 4000);
    else if (ev.type === "error") toast(ev.error, "error", 9000);
    else if (ev.type === "done") {
      live = null;
      busy(false);
      openConversation(cid).then(() => loadOverview()).catch(showError);
    }
  }
  offs.push(on("console", onEvent));

  // ---- the composer ----------------------------------------------------------------------------
  function setMode(m) {
    mode = m;
    drawComposer();
  }

  function drawComposer() {
    clear(modeSeg);
    const ready = over && over.model && over.model.ready;
    for (const [id, label, ic] of [["ask", "Ask the model", "console"], ["read", "Read a chat in", "download"]]) {
      modeSeg.append(h("button", { type: "button", "aria-pressed": String(mode === id), onclick: () => setMode(id) }, icon(ic, 14), label));
    }
    clear(sendBtn);
    if (mode === "ask") {
      sendBtn.append(icon("play", 14), "Send");
      input.placeholder = ready ? "Ask for datasets — a disease, a tissue, an assay, a niche…" : "Connect a model first (top right), or read a chat in";
      mount(hint, ready ? "Enter sends, Shift Enter starts a new line." : h("a", { href: "#", onclick: (e) => { e.preventDefault(); modelDialog(); } }, "Connect a model"));
    } else {
      sendBtn.append(icon("download", 14), "Pick up datasets");
      input.placeholder = "Paste a chat from Claude, Gemini or ChatGPT — or a list, a table, a paragraph that names datasets";
      mount(hint, "Nothing is sent to a model: the text is read here.");
    }
  }

  let working = false;
  function busy(v) {
    working = v;
    stopBtn.hidden = !v;
    sendBtn.disabled = v;
  }

  async function ensureConversation() {
    if (cid) return cid;
    const c = await api.post("/api/console/conversations", {});
    cid = c.id;
    conv = c;
    await loadOverview();
    return cid;
  }

  async function submit() {
    const text = input.value.trim();
    if (!text || working) return;
    try {
      await ensureConversation();
      if (mode === "read") {
        busy(true);
        const out = await api.post(`/api/console/conversations/${encodeURIComponent(cid)}/harvest`, { text });
        if (out.choose) { busy(false); chooseChats(out, { text }); return; }
        input.value = "";
        toast(`${plural(out.n, "dataset", "datasets")} picked up from ${plural(out.turns, "turn", "turns")}.`, "good", 3500);
        busy(false);
        await openConversation(cid);
        await loadOverview();
        return;
      }
      if (!(over && over.model && over.model.ready)) { modelDialog(); return; }
      busy(true);
      input.value = "";
      conv.messages = [...(conv.messages || []), { role: "user", content: text }];
      drawTalk();
      await api.post(`/api/console/conversations/${encodeURIComponent(cid)}/messages`, { text });
    } catch (e) {
      busy(false);
      if (mode === "ask" && !input.value) input.value = text;
      showError(e);
    }
  }

  async function stop() {
    try { await api.post(`/api/console/conversations/${encodeURIComponent(cid)}/stop`, {}); } catch (e) { showError(e); }
  }

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && mode === "ask") { e.preventDefault(); submit(); }
  });
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight + 2, Math.max(160, innerHeight * 0.35))}px`;
  });

  // files: chosen, or dropped anywhere on the conversation
  fileInput.addEventListener("change", () => { const f = fileInput.files && fileInput.files[0]; if (f) readFile(f); fileInput.value = ""; });
  for (const el of [talk, composer]) {
    el.addEventListener("dragover", (e) => { if ([...(e.dataTransfer.types || [])].includes("Files")) { e.preventDefault(); middle.classList.add("drop"); } });
    el.addEventListener("dragleave", (e) => { if (!middle.contains(e.relatedTarget)) middle.classList.remove("drop"); });
    el.addEventListener("drop", (e) => {
      middle.classList.remove("drop");
      const f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) { e.preventDefault(); readFile(f); }
    });
  }

  async function readFile(file, chats = null) {
    if (file.size > 32 * 1024 * 1024) {
      toast(`${file.name} is over 32 MB, too large to send from the browser. Give its path instead: an export in one of your folders.`, "warn", 9000);
      pathDialog();
      return;
    }
    try {
      await ensureConversation();
      busy(true);
      const q = new URLSearchParams({ name: file.name });
      if (chats) q.set("chats", chats === "all" ? "all" : chats.join(","));
      const res = await fetch(`/api/console/conversations/${encodeURIComponent(cid)}/harvest?${q}`, {
        method: "POST", credentials: "same-origin", body: await file.arrayBuffer(),
        headers: { "X-Geminga-UI": "1", "Content-Type": "application/octet-stream" } });
      const out = await res.json();
      busy(false);
      if (!res.ok) throw Object.assign(new Error(out.error || `HTTP ${res.status}`), { status: res.status });
      if (out.choose) { chooseChats(out, { file }); return; }
      toast(`${plural(out.n, "dataset", "datasets")} picked up from ${file.name}.`, "good", 3500);
      await openConversation(cid);
      await loadOverview();
    } catch (e) { busy(false); showError(e); }
  }

  function pathDialog() {
    const p = h("input.input.mono", { placeholder: "/path/to/conversations.json or the export's .zip", "aria-label": "Path" });
    dialog({ title: "Read an export from your folders", body: h("div.stack", h("p.small.muted", "Large exports stay where they are: give the path of one under the folders the interface may read."), p),
      actions: [{ label: "Cancel" }, { label: "Read it", primary: true, run: async () => {
        await ensureConversation();
        const out = await api.post(`/api/console/conversations/${encodeURIComponent(cid)}/harvest`, { path: p.value.trim() });
        if (out.choose) { chooseChats(out, { path: p.value.trim() }); return; }
        await openConversation(cid);
        await loadOverview();
      } }] });
  }

  // an export with many conversations: pick which to read
  function chooseChats(out, src) {
    const boxes = out.choose.map((c) => ({ c, box: h("input", { type: "checkbox", checked: c.datasets > 0 }) }));
    const named = out.choose.filter((c) => c.datasets > 0).length;
    dialog({
      title: `${int(out.choose.length)} conversations in ${out.name || "the export"}`, wide: true,
      body: h("div.stack",
        h("p.small.muted", `${int(named)} of them name datasets; those are ticked.`),
        h("div.cs-choose", boxes.map(({ c, box }) => h("label.check", box, h("span.grow", c.title),
          h("span.small.muted", `${plural(c.turns, "turn", "turns")}, ${plural(c.datasets, "dataset", "datasets")}`))))),
      actions: [{ label: "Cancel" }, { label: "Read the ticked ones", primary: true, run: async () => {
        const pick = boxes.filter((b) => b.box.checked).map((b) => b.c.index);
        if (!pick.length) { toast("Tick at least one.", "warn"); return false; }
        if (src.file) { await readFile(src.file, pick); return; }
        const b = src.path ? { path: src.path, chats: pick } : { text: src.text, chats: pick };
        const res = await api.post(`/api/console/conversations/${encodeURIComponent(cid)}/harvest`, b);
        if (src.text) input.value = "";
        toast(`${plural(res.n, "dataset", "datasets")} picked up.`, "good", 3500);
        await openConversation(cid);
        await loadOverview();
      } }],
    });
  }

  // ---- the basket ---------------------------------------------------------------------------------
  function stamp(d, small = false) {
    const st = d.check && d.check.state;
    if (!st || !STATE[st]) return small ? null : h("span.stamp.none", { title: "Not checked against the archive yet" }, "Not checked");
    return h(`span.stamp.${st}${small ? ".mini" : ""}`, { title: `${STATE[st].tip}${d.check.note ? `: ${d.check.note}` : ""}` },
      icon(STATE[st].icon, small ? 11 : 12), small ? null : STATE[st].label);
  }

  function counts() {
    const c = { all: 0, found: 0, differs: 0, missing: 0, unchecked: 0 };
    for (const d of (conv && conv.basket) || []) {
      c.all++;
      const st = d.check && d.check.state;
      if (st === "found") c.found++;
      else if (st === "differs") c.differs++;
      else if (st === "missing") c.missing++;
      else c.unchecked++;
    }
    return c;
  }

  function drawBasket() {
    clear(basketHead); clear(basketTools); clear(basketBody);
    const n = conv ? conv.basket.length : 0;
    basketHead.append(h("h2", "Basket"), h("span.cs-count", n ? int(n) : ""), h("div.grow"),
      h("div.seg.small", { role: "group", "aria-label": "View" },
        ...[["datasets", "Datasets"], ["topics", "Topics"]].map(([id, label]) =>
          h("button", { type: "button", "aria-pressed": String(view === id), disabled: !n, onclick: () => { view = id; drawBasket(); } }, label))));
    if (!conv || !n) {
      basketBody.append(h("div.cs-basket-empty",
        h("p", "Datasets named in this conversation gather here — by you, by the model, from a pasted chat or by an agent."),
        h("p.small.muted", "Each keeps its accessions, what was said about it and who said it. Check them against the archives, group them into topics, and send them to the Inventory.")));
      return;
    }
    const c = counts();
    const checkBtn = h("button.btn.small", { type: "button", title: "Ask GEO, ENA, ArrayExpress, DataCite, CELLxGENE and HCA whether each exists and what it is", onclick: () => check(checkBtn) },
      icon("check", 14), c.unchecked === c.all ? "Check against the archives" : "Check again");
    basketTools.append(checkBtn,
      h("button.btn.small", { type: "button", onclick: () => toInventory(), title: "Read the basket into the Inventory: where each one is, what getting it would cost" }, icon("inventory", 14), "To the Inventory"),
      h("button.btn.small.quiet", { type: "button", onclick: () => api.download(`/api/console/conversations/${encodeURIComponent(cid)}/sheet.csv`), title: "The basket as a sheet, with topics and what the archives said" }, icon("download", 14), "CSV"));
    if (view === "topics") { drawTopics(); return; }
    if (c.all !== c.unchecked) {
      const f = h("div.cs-filter.seg.small", { role: "group", "aria-label": "Show" });
      for (const [id, label] of [["all", "All"], ["found", "Found"], ["differs", "Differ"], ["missing", "Missing"], ["unchecked", "Not checked"]]) {
        if (id !== "all" && !c[id]) continue;
        f.append(h("button", { type: "button", "aria-pressed": String(filter === id), onclick: () => { filter = id; drawBasket(); } }, label, h("span.n", int(c[id]))));
      }
      basketTools.append(f);
    }
    const list = h("ol.cs-cards");
    for (const d of conv.basket) {
      const st = (d.check && d.check.state) || "unchecked";
      if (filter !== "all" && st !== filter && !(filter === "unchecked" && !["found", "differs", "missing"].includes(st))) continue;
      list.append(card(d));
    }
    basketBody.append(list);
  }

  function card(d) {
    const ch = d.check || {};
    const facets = [];
    const seen = new Set();
    for (const k of ["organism", "tissue", "assay", "disease", "platform"]) for (const v of d[k] || []) {
      if (seen.has(String(v).toLowerCase())) continue;
      seen.add(String(v).toLowerCase());
      facets.push(h(`span.facet.${k}`, { title: k }, v));
    }
    const counts = [d.n_cells ? `${int(d.n_cells)} cells` : null, d.n_samples ? `${int(d.n_samples)} samples` : null, d.year ? String(d.year) : null].filter(Boolean);
    const others = (d.accessions || []).slice(1).map((a) => a.id);
    const who = (d.sources || []).map((s) => SOURCE[s] || s);
    const page = ch.url || pageOf(d);
    const t = topicOf(d);
    // a custom property goes in through cssText (CSSOM, which the page's CSP allows)
    const li = h("li.cs-card", { "data-lead": d.id, style: t != null ? `--topic: var(--topic-${(t % TOPICS) + 1})` : null, class: t != null ? "topical" : null },
      h("div.cs-card-head", h("b.mono.cs-acc", d.id), h("span.cs-repo", d.repository || ""), h("div.grow"), stamp(d)),
      d.title ? h("p.cs-card-title", d.title) : null,
      ch.title && ch.state !== "missing" ? h("p.cs-archive", h("span.muted", `${ch.repository || "Archive"}: `), ch.title) : null,
      ch.note && ["differs", "missing", "private", "unknown"].includes(ch.state) ? h("p.cs-check-note", ch.note) : null,
      facets.length ? h("div.cs-facets", facets) : null,
      counts.length || others.length ? h("p.cs-card-meta", counts.join(", "), others.length ? h("span.mono", `${counts.length ? "; " : ""}${others.slice(0, 4).join(", ")}${others.length > 4 ? "…" : ""}`) : null) : null,
      h("div.cs-card-foot",
        h("span.small.muted", `Named by ${who.join(" and ") || "—"}${d.mentions > 1 ? `, ${int(d.mentions)} times` : ""}`), h("div.grow"),
        page ? h("a.btn.small.quiet.icon", { href: page, target: "_blank", rel: "noopener noreferrer", title: "Its page at the archive", "aria-label": `Open ${d.id} at the archive` }, icon("external", 14)) : null,
        h("a.btn.small.quiet.icon", { href: `#/fetch?q=${encodeURIComponent(d.id)}`, title: "Price getting it", "aria-label": `Price ${d.id}` }, icon("fetch", 14)),
        h("a.btn.small.quiet.icon", { href: `#/peek?path=${encodeURIComponent(d.id)}`, title: "Look inside its first file, in place", "aria-label": `Look inside ${d.id}` }, icon("eye", 14)),
        h("button.btn.small.quiet.icon", { type: "button", title: "Take it out of the basket", "aria-label": `Remove ${d.id}`, onclick: () => remove(d.id) }, icon("close", 14))));
    li.addEventListener("mouseenter", () => talk.querySelectorAll(`.acc[data-lead="${CSS.escape(d.id)}"]`).forEach((x) => x.classList.add("hl")));
    li.addEventListener("mouseleave", () => talk.querySelectorAll(".acc.hl").forEach((x) => x.classList.remove("hl")));
    return li;
  }

  function pageOf(d) {
    const id = d.id;
    if (/^GS[EM]\d+$/i.test(id)) return `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=${id}`;
    if (/^([SED]R[RXPS]|PRJ[END][AB]|SAM[END])/i.test(id)) return `https://www.ebi.ac.uk/ena/browser/view/${id}`;
    if (/^E-[A-Z]{4}-\d+$/.test(id)) return `https://www.ebi.ac.uk/biostudies/arrayexpress/studies/${id}`;
    if (/^10\.\d{4,9}\//.test(id)) return `https://doi.org/${id}`;
    if (/^https?:\/\//i.test(id)) return id;
    return "";
  }

  function topicOf(d) {
    if (!topics || !topics.leads) return d.topic ?? null;
    const x = topics.leads.find((l) => l.id === d.id);
    return x ? x.topic : null;
  }

  function hilite(id, on) {
    const el = basketBody.querySelector(`.cs-card[data-lead="${CSS.escape(id)}"]`);
    if (el) el.classList.toggle("hl", on);
  }

  function focusCard(id) {
    if (narrow) setPane("basket");
    if (view !== "datasets" || filter !== "all") { view = "datasets"; filter = "all"; drawBasket(); }
    const el = basketBody.querySelector(`.cs-card[data-lead="${CSS.escape(id)}"]`);
    if (!el) return;
    el.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    el.classList.remove("flash");
    void el.offsetWidth;
    el.classList.add("flash");
  }

  async function remove(id) {
    try {
      const out = await api.post(`/api/console/conversations/${encodeURIComponent(cid)}/basket/remove`, { ids: [id] });
      conv.basket = conv.basket.filter((d) => d.id !== id);
      topics = null;
      drawBasket();
      drawTalk();
      if (out.removed) toast(`${id} is out of the basket.`, "info", 2500);
    } catch (e) { showError(e); }
  }

  async function check(btn) {
    btn.disabled = true;
    const label = btn.lastChild.textContent;
    try {
      const r = await api.post(`/api/console/conversations/${encodeURIComponent(cid)}/check`, {});
      const done = await waitJob(r.job, (j) => { if (j.progress != null) btn.lastChild.textContent = `Checking ${Math.round(j.progress * 100)}%`; });
      const st = (done.result || {}).states || {};
      const bits = Object.entries(st).map(([k, v]) => `${int(v)} ${(STATE[k] || { label: k }).label.toLowerCase()}`);
      toast(`Checked: ${bits.join(", ")}.`, st.missing || st.differs ? "warn" : "good", 6000);
      await openConversation(cid);
    } catch (e) { showError(e); btn.lastChild.textContent = label; }
    finally { btn.disabled = false; }
  }

  async function toInventory() {
    try {
      const out = await api.post(`/api/console/conversations/${encodeURIComponent(cid)}/inventory`, {});
      const r = await api.post("/api/inventory/describe", { path: out.path });
      await waitJob(r.job);
      toast(`The basket is in the Inventory as ${out.name.replace(/^\d{8}-\d{6}-/, "")}.`, "good", 5000);
      go(`/inventory?path=${encodeURIComponent(out.path)}`);
    } catch (e) { showError(e); }
  }

  // ---- topics ---------------------------------------------------------------------------------------
  async function drawTopics() {
    const host = h("div.cs-topics");
    basketBody.append(host);
    if (!topics) {
      mount(host, h("p.small.muted", "Working out topics from what was said about each dataset…"));
      try {
        topics = await api.get(`/api/console/conversations/${encodeURIComponent(cid)}/topics`);
      } catch (e) { mount(host, errorNote(e)); return; }
      if (view !== "topics") return;
    }
    clear(host);
    const ts = topics.topics || [];
    if (!ts.length) { host.append(h("p.small.muted", "Too little was said about these datasets to group them.")); return; }
    host.append(h("p.small.muted.cs-topics-note", `${plural(ts.length, "topic", "topics")}, by LDA over what the conversation said about each dataset. Words and features are each topic's own; datasets belong to the topic they lean to most.`));
    ts.forEach((t, i) => {
      const color = `var(--topic-${(i % TOPICS) + 1})`;
      const feats = [];
      for (const [k, vs] of Object.entries(t.features || {})) for (const [v, w] of (vs || []).slice(0, 2)) if (w >= 0.3) feats.push(h(`span.facet.${k}`, { title: `${Math.round(w * 100)}% of its datasets` }, v));
      const ids = t.docs || [];
      host.append(h("section.cs-topic", { style: `--topic: ${color}` },
        h("div.cs-topic-head", h("i.cs-topic-key"), h("b", t.label), h("div.grow"), h("span.small.muted", `${Math.round(t.share * 100)}%`)),
        h("div.cs-share", h("i", { style: { width: `${Math.max(2, t.share * 100)}%` } })),
        h("p.cs-words", t.words.slice(0, 8).map(([w, p], k) => h("span", { title: `weight ${p.toFixed(3)}`, class: k < 3 ? "top" : "" }, w))),
        feats.length ? h("div.cs-facets", feats) : null,
        h("div.cs-topic-ids", ids.map((id) => h("button.acc.small", { type: "button", onclick: () => focusCard(id) }, id)))));
    });
    if ((topics.keywords || []).length) {
      host.append(h("section.cs-keywords", h("h3", "Keywords"), h("p.cs-words", topics.keywords.slice(0, 18).map((k) => h("span", Array.isArray(k) ? k[0] : k)))));
    }
  }

  // ---- narrow screens: one pane at a time ---------------------------------------------------------
  function setPane(p) {
    pane = p;
    screen.dataset.pane = p;
    clear(paneTabs);
    const n = conv ? conv.basket.length : 0;
    for (const [id, label] of [["talk", "Conversation"], ["basket", n ? `Basket (${int(n)})` : "Basket"], ["list", "All"]]) {
      paneTabs.append(h("button", { type: "button", "aria-pressed": String(pane === id), onclick: () => setPane(id) }, label));
    }
  }
  const mq = matchMedia("(max-width: 1000px)");
  const onMq = () => { narrow = mq.matches; setPane(pane); };
  mq.addEventListener("change", onMq);

  function drawAll() {
    const t = conv ? conv.title : "Console";
    mount(title, t);
    const sub = head.querySelector(".cs-sub");
    clear(sub);
    if (conv) {
      const said = conv.messages.filter((m) => m.role === "user" || m.role === "assistant").length;
      append(sub, [`${plural(said, "message", "messages")}, ${plural(conv.basket.length, "dataset", "datasets")} in the basket`,
        h("button.linklike", { type: "button", onclick: () => renameDialog() }, "Rename"),
        conv.id !== "agents" ? h("button.linklike", { type: "button", onclick: () => deleteConversation() }, "Delete") : null]);
    } else sub.append("Ask a model for datasets, or read in a chat that names them.");
    drawList();
    drawTalk();
    drawBasket();
    drawComposer();
    setPane(pane);
    busy(!!(conv && conv.busy));
  }

  function renameDialog() {
    const t = h("input.input", { value: conv.title });
    dialog({ title: "Rename the conversation", body: t, actions: [{ label: "Cancel" }, { label: "Rename", primary: true, run: async () => {
      await api.patch(`/api/console/conversations/${encodeURIComponent(cid)}`, { title: t.value });
      await openConversation(cid);
      await loadOverview();
    } }] });
  }

  async function deleteConversation() {
    if (!(await confirm("Delete this conversation?", `“${conv.title}” and its basket of ${plural(conv.basket.length, "dataset", "datasets")} are forgotten.`, "Delete", true))) return;
    try {
      await api.del(`/api/console/conversations/${encodeURIComponent(cid)}`);
      conv = null; cid = "";
      await loadOverview();
      const next = (over.conversations || [])[0];
      if (next) await openConversation(next.id);
      else drawAll();
    } catch (e) { showError(e); }
  }

  // ---- keys and commands --------------------------------------------------------------------------
  const unregister = setScreenCommands("Console", [
    { id: "console-new", title: "New conversation", icon: "plus", run: () => newConversation() },
    { id: "console-read", title: "Read a chat in", sub: "paste a chat, or choose an export", icon: "download", run: () => { setMode("read"); input.focus(); } },
    { id: "console-model", title: "Choose the model", icon: "settings", run: () => modelDialog() },
    { id: "console-agents", title: "Let an agent in", sub: "MCP, HTTP and OpenAPI, Arrow Flight", icon: "link", run: () => agentsDialog() },
    { id: "console-check", title: "Check the basket against the archives", icon: "check", run: () => { const b = basketTools.querySelector("button"); if (b) b.click(); } },
    { id: "console-topics", title: "Topics of the basket", icon: "layers", run: () => { view = "topics"; drawBasket(); } },
  ]);
  const onKey = (e) => {
    if (e.defaultPrevented || typing(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (document.querySelector(".dialog-backdrop, .popover")) return;
    if (e.key === "n" || e.key === "N") { e.preventDefault(); newConversation(); }
    else if (e.key === "i") { e.preventDefault(); input.focus(); }
  };
  document.addEventListener("keydown", onKey);

  // ---- start ------------------------------------------------------------------------------------------
  try {
    await loadOverview();
  } catch (e) {
    mount(talk, errorNote(e));
    return { cleanup };
  }
  if (!cid && over.conversations.length) cid = over.conversations[0].id;
  if (!(over.model && over.model.ready)) mode = "read";
  if (cid) await openConversation(cid);
  else drawAll();

  function cleanup() {
    offs.forEach((f) => f());
    unregister();
    document.removeEventListener("keydown", onKey);
    mq.removeEventListener("change", onMq);
    paint.cancel();
    refresh.cancel();
    root.classList.remove("full");
  }

  return {
    cleanup,
    update: (nr) => { if (nr.query.c && nr.query.c !== cid) openConversation(nr.query.c).catch(showError); },
  };
}
