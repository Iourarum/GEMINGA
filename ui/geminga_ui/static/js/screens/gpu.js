// GPU: what this browser and the server can draw and decode with, a slice of a shared GPU
// through a reservation server, and a check that the library's decode kernel gives back
// exactly what was packed — on this browser's GPU and on the server's.

import { h, icon, mount } from "../dom.js";
import { api } from "../api.js";
import { settings, budget } from "../state.js";
import { bytes, int, secs, pct, ago } from "../format.js";
import { kv, table, errorNote, showError, toast, runJob, confirm } from "../components/ui.js";
import { browserGPU, libraryWGSL } from "../gfx/renderer.js";
import { unpack } from "../frame.js";

export async function render(root) {
  const here = h("div"), server = h("div"), shared = h("div"), codec = h("div");
  mount(root, h("section.screen.wide",
    h("div.screen-head", h("h1", "GPU"), h("p.sub", "The map is drawn with the library's own WGSL; packed frames are unpacked by the library's own kernel, on whichever GPU draws them.")),
    h("div.cols-2", h("div.section", h("h2", "This browser"), here), h("div.section", h("h2", "The server"), server)),
    h("div.section", h("h2", "The decode kernel, checked"), codec),
    h("div.section", h("h2", "A slice of a shared GPU"), shared)));

  // ---- this browser
  const b = await browserGPU();
  const pref = (settings.get() || {}).renderer || "auto";
  mount(here, kv([
    ["WebGPU", b.webgpu ? h("span.status.good", icon("check", 14), "available") : h("span.muted", b.webgpuError || "not available")],
    b.adapter ? ["Adapter", [b.adapter.vendor, b.adapter.architecture, b.adapter.description].filter(Boolean).join(", ") || "unnamed"] : null,
    b.limits ? ["Largest buffer", bytes(b.limits.maxBufferSize)] : null,
    b.limits ? ["Points per frame, at most", int(Math.floor(b.limits.maxStorageBufferBindingSize / 16))] : null,
    ["WebGL2", b.webgl2 ? (b.webgl2Renderer || "available") : "not available"],
    ["The map uses", pref === "auto" ? (b.webgpu ? "WebGPU (automatic)" : "WebGL2 (automatic)") : pref],
  ]), h("p.small.muted", "Change the renderer under Settings. WebGL2 draws the same picture; it unpacks frames on the CPU instead."));

  // ---- the server
  try {
    const g = await api.get("/api/gpu");
    mount(server, kv([
      ["wgpu adapter", g.adapter.ok ? [g.adapter.device || g.adapter.description, g.adapter.backend_type || g.adapter.backend, g.adapter.software ? "(software)" : ""].filter(Boolean).join(" ") : h("span.muted", g.adapter.error || "none")],
      ["Codecs", g.codecs.join(", ")],
    ]), table([
      { key: "id", label: "Device", mono: true },
      { key: "name", label: "Name" },
      { key: "total", label: "Total", num: true, render: (d) => (d.total ? bytes(d.total) : "—") },
      { key: "free", label: "Free", num: true, render: (d) => (d.free ? bytes(d.free) : "—") },
      { key: "tier", label: "Budget tier" },
      { key: "note", label: "", sort: false },
    ], g.devices, { sortable: false }));
    drawShared(g);
  } catch (e) { mount(server, errorNote(e)); }

  // ---- the kernel check
  const nIn = h("select.select", { "aria-label": "Values" }, [100000, 1000000, 4000000].map((n) => h("option", { value: n, selected: n === 1000000 }, `${int(n)} values`)));
  const localBtn = h("button.btn.primary", "Check on this browser's GPU");
  const serverBtn = h("button.btn", "Check on the server's GPU");
  const out = h("div.stack");
  mount(codec, h("p.small", "The server packs a million integers (sorted coordinates, then counts) with ", h("span.mono", "BitpackCodec"),
    ", sends them with a raw copy, and the page runs ", h("span.mono", "WGSL_BITPACK_DECODE"), " — the same string the library compiles — then compares every value."),
    h("div.row", h("div", { style: { width: "180px" } }, nIn), localBtn, serverBtn), out);
  localBtn.addEventListener("click", async () => {
    localBtn.disabled = true;
    try { out.prepend(await checkInBrowser(Number(nIn.value))); }
    catch (e) { out.prepend(errorNote(e)); }
    finally { localBtn.disabled = false; }
  });
  serverBtn.addEventListener("click", async () => {
    try {
      const r = await runJob(serverBtn, () => api.post("/api/gpu/codec-check", { codec: "bitpack", gpu: true }));
      out.prepend(h("div.panel.pad", h("h3", "On the server"), kv([
        ["Codec", r.codec], ["On a GPU", r.device ? `yes${r.device_name ? ", " + r.device_name : ""}` : "no (host decoder only)"],
        ["Cases passed", int(r.passed.length)], ["Declined", int(r.declined.length)],
        ["Failed", r.failed.length ? h("span.status.critical", icon("cross", 14), `${r.failed.length}: ${r.failed.slice(0, 3).join("; ")}`) : h("span.status.good", icon("check", 14), "none")]], true)));
    } catch { /* shown */ }
  });

  function drawShared(g) {
    const r = g.reservation || {};
    const url = h("input.input.mono", { value: g.reserve_url || "", placeholder: "http://gpu-server:8765" });
    const vram = h("input.input", { value: "4GB" });
    const minv = h("input.input", { placeholder: "optional, e.g. 2GB" });
    const wait = h("input.input", { type: "number", value: 120, min: 0 });
    const status = h("div");
    const reserveBtn = h("button.btn.primary", "Reserve");
    reserveBtn.addEventListener("click", async () => {
      try {
        await runJob(reserveBtn, () => api.post("/api/gpu/reserve", { url: url.value.trim(), vram: vram.value.trim(), min_vram: minv.value.trim() || undefined, wait: Number(wait.value) || 120 }));
        toast("Slice granted; it is the workspace's VRAM ceiling while you hold it", "good");
        drawShared(await api.get("/api/gpu"));
      } catch { /* shown */ }
    });
    const releaseBtn = h("button.btn.danger", "Give it back");
    releaseBtn.addEventListener("click", async () => {
      if (!(await confirm("Give the slice back?", "Anything on the GPU through this slice is released.", "Give it back", true))) return;
      try { await api.post("/api/gpu/release"); drawShared(await api.get("/api/gpu")); } catch (e) { showError(e); }
    });
    const statusBtn = h("button.btn", "Who holds what");
    statusBtn.addEventListener("click", async () => {
      try {
        const s = await api.get("/api/gpu/server", { url: url.value.trim() });
        const devs = Object.entries(s.status.devices || {}).map(([id, d]) => ({ id, ...d }));
        mount(status, table([
          { key: "id", label: "Device", mono: true },
          { key: "capacity", label: "Capacity", num: true, render: (d) => bytes(d.capacity) },
          { key: "granted", label: "Granted", num: true, render: (d) => bytes(d.granted) },
          { key: "holders", label: "Held by", sort: false, render: (d) => (d.holders || []).map((x) => `${x.user} ${bytes(x.bytes)}${x.idle_s ? `, idle ${secs(x.idle_s)}` : ""}`).join("; ") || "nobody" },
        ], devs), (s.status.queue || []).length ? h("p.small", `${s.status.queue.length} waiting: `, s.status.queue.map((q) => `${q.user} for ${bytes(q.bytes)}`).join(", ")) : h("p.small.muted", "Nobody is waiting."));
      } catch (e) { mount(status, errorNote(e)); }
    });
    mount(shared,
      h("p.small.muted", "A GEMINGA reservation server (python -m geminga.reserve --serve) shares a GPU between people: each asks for a slice, keeps it alive while using it, and gives it back. A slice nobody streams through is reclaimed when someone waits."),
      r.held ? h("div.note", h("p", h("b", `Holding ${bytes(r.bytes)} on ${r.device}`), ` at ${r.url}; ${bytes(r.used)} in use now, peak ${bytes(r.peak)}.`), releaseBtn)
        : r.lost ? h("div.note.warn", h("p", `The slice was lost: ${r.reason}`)) : null,
      h("div.form-grid", h("label.field", { style: { gridColumn: "span 2" } }, h("span", "Reservation server"), url), h("label.field", h("span", "Ask for"), vram), h("label.field", h("span", "Accept at least"), minv), h("label.field", h("span", "Wait up to (s)"), wait)),
      h("div.row", { style: { marginTop: "10px" } }, r.held ? null : reserveBtn, statusBtn), status);
  }
  return {};
}

async function checkInBrowser(n) {
  if (!navigator.gpu) throw new Error("this browser has no WebGPU; the WebGL2 path unpacks on the CPU, which this check also covers");
  const t0 = performance.now();
  const f = await api.frame("/api/gpu/sample-frame", { n });
  const tFetch = performance.now() - t0;
  const packed = f.arrays.packed, plain = f.arrays.plain.data;
  const wgsl = await libraryWGSL();
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  try {
    const mod = device.createShaderModule({ code: wgsl.bitpack_decode });
    const pipe = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "main" } });
    const mk = (data, usage) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil((data.byteLength + 4) / 4) * 4), usage, mappedAtCreation: true }); new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)); b.unmap(); return b; };
    const table = mk(packed.table, GPUBufferUsage.STORAGE), words = mk(packed.words.byteLength ? packed.words : new Uint32Array(4), GPUBufferUsage.STORAGE);
    const out = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const params = mk(new Uint32Array([n, packed.n_blocks, 0, 0]), GPUBufferUsage.UNIFORM);
    const read = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const bind = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: table } }, { binding: 1, resource: { buffer: words } }, { binding: 2, resource: { buffer: out } }, { binding: 3, resource: { buffer: params } }] });
    const t1 = performance.now();
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(Math.ceil(packed.n_blocks / 64)); pass.end();
    enc.copyBufferToBuffer(out, 0, read, 0, n * 4);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const gpu = new Int32Array(read.getMappedRange().slice(0));
    read.unmap();
    const tGpu = performance.now() - t1;
    const t2 = performance.now();
    const cpu = new Int32Array(unpack(packed.table, packed.words, n).buffer);
    const tCpu = performance.now() - t2;
    let badGpu = 0, badCpu = 0;
    for (let i = 0; i < n; i++) { if (gpu[i] !== plain[i]) badGpu++; if (cpu[i] !== plain[i]) badCpu++; }
    const ok = badGpu === 0 && badCpu === 0;
    return h("div.panel.pad", h("h3", "On this browser"), kv([
      ["Result", ok ? h("span.status.good", icon("check", 14), `all ${int(n)} values identical`) : h("span.status.critical", icon("cross", 14), `${int(badGpu)} wrong on the GPU, ${int(badCpu)} on the CPU`)],
      ["Packed", `${bytes(packed.table_nbytes + packed.words_nbytes)} for ${bytes(packed.raw_nbytes)} (${(packed.raw_nbytes / Math.max(1, packed.table_nbytes + packed.words_nbytes)).toFixed(1)}× smaller)`],
      ["GPU decode, with the copy back", secs(tGpu / 1000)], ["CPU decode (the WebGL2 path)", secs(tCpu / 1000)], ["Fetched in", secs(tFetch / 1000)],
      ["Adapter", (adapter.info && (adapter.info.description || adapter.info.vendor)) || "—"]], true));
  } finally { device.destroy(); }
}

export { budget, pct, ago };
