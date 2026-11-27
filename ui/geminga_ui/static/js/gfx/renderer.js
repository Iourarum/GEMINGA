// Picks the map's renderer: WebGPU with the library's shaders, else WebGL2.

import { api } from "../api.js";

let wgslCache = null;
export async function libraryWGSL() {
  if (!wgslCache) wgslCache = await api.get("/api/gpu/wgsl");
  return wgslCache;
}

export async function createRenderer(canvas, prefer = "auto") {
  const errors = [];
  if (prefer !== "webgl2" && navigator.gpu) {
    try {
      const { createWebGPU } = await import("./webgpu.js");
      const r = await createWebGPU(canvas, await libraryWGSL());
      return r;
    } catch (e) {
      errors.push(`WebGPU: ${e.message || e}`);
      // a canvas that was given a webgpu context cannot take a webgl2 one: hand back a fresh one
      const fresh = canvas.cloneNode(false);
      canvas.replaceWith(fresh);
      canvas = fresh;
    }
  } else if (prefer !== "webgl2") {
    errors.push("WebGPU: not available in this browser");
  }
  const { createWebGL2 } = await import("./webgl2.js");
  const r = createWebGL2(canvas);
  r.fallbackReason = errors.join("; ");
  r.canvas = canvas;
  return r;
}

// For the GPU screen: what this browser offers, without drawing anything.
export async function browserGPU() {
  const out = { webgpu: false, webgl2: false };
  if (navigator.gpu) {
    try {
      const a = await navigator.gpu.requestAdapter();
      if (a) {
        out.webgpu = true;
        const info = a.info || {};
        out.adapter = { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description };
        out.limits = { maxBufferSize: a.limits.maxBufferSize, maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxComputeWorkgroupsPerDimension: a.limits.maxComputeWorkgroupsPerDimension };
      }
    } catch (e) { out.webgpuError = String(e.message || e); }
  }
  try {
    const c = document.createElement("canvas");
    const gl = c.getContext("webgl2");
    if (gl) {
      out.webgl2 = true;
      const ext = gl.getExtension("WEBGL_debug_renderer_info");
      out.webgl2Renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
      const lose = gl.getExtension("WEBGL_lose_context");
      if (lose) lose.loseContext();
    }
  } catch { /* none */ }
  return out;
}
