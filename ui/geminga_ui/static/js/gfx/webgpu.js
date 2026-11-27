// The map on WebGPU, drawn with the library's own shaders.
//
// * points and bins: `geminga.stage.POINTS_WGSL`, the pipeline the wgpu Stage draws with —
//   same camera uniform, same colour lookup, same square-cell rule for a GEF bin;
// * a bit-packed frame is decoded on the GPU by `geminga.codec.WGSL_BITPACK_DECODE`, the kernel
//   `BitpackCodec.decode_device` runs — the bytes cross the network packed and are unpacked
//   where they are drawn;
// * one small kernel of this page's own (ASSEMBLE_WGSL) turns the decoded columns into the
//   Stage's instance layout (x, y, size, value as f32).
//
// The shader strings come from the server (/api/gpu/wgsl), so the page compiles exactly what
// the installed library ships.

export const ASSEMBLE_WGSL = /* wgsl */ `
struct P { n: u32, xkind: u32, ykind: u32, vkind: u32, size: f32, half: f32, pad0: f32, pad1: f32 };
@group(0) @binding(0) var<storage, read> xs: array<u32>;
@group(0) @binding(1) var<storage, read> ys: array<u32>;
@group(0) @binding(2) var<storage, read> vs: array<u32>;
@group(0) @binding(3) var<storage, read_write> inst: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: P;

// kind 0: int32 (bit pattern), 1: uint32, 2: float32
fn as_f32(bits: u32, kind: u32) -> f32 {
  if (kind == 0u) { return f32(bitcast<i32>(bits)); }
  if (kind == 1u) { return f32(bits); }
  return bitcast<f32>(bits);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (i >= p.n) { return; }
  // a GEF bin is named by its low corner; the quad is centred, so move it to the middle
  inst[i] = vec4<f32>(as_f32(xs[i], p.xkind) + p.half, as_f32(ys[i], p.ykind) + p.half,
                      p.size, as_f32(vs[i], p.vkind));
}
`;

const IMAGE_WGSL = /* wgsl */ `
struct U { center: vec2<f32>, scale: vec2<f32>, rect: vec4<f32>, opacity: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
  var c = array<vec2<f32>, 4>(vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0));
  let uv = c[vi];
  let world = u.rect.xy + uv * u.rect.zw;
  var o: VsOut;
  o.pos = vec4<f32>((world - u.center) * u.scale, 0.0, 1.0);
  o.uv = uv;
  return o;
}
@fragment
fn fs(i: VsOut) -> @location(0) vec4<f32> {
  let c = textureSample(tex, smp, i.uv);
  let a = u.opacity.x;
  return vec4<f32>(c.rgb * a, a);
}
`;

const KIND = { i4: 0, u4: 1, f4: 2 };

export async function createWebGPU(canvas, wgsl) {
  if (!navigator.gpu) throw new Error("this browser has no WebGPU");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no WebGPU adapter");
  const lim = adapter.limits;
  const device = await adapter.requestDevice({
    requiredLimits: { maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize, maxBufferSize: lim.maxBufferSize },
  });
  let lost = false;
  device.lost.then(() => { lost = true; });
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "premultiplied" });

  // ---- the points pipeline: the library's shader, unchanged
  const pointsModule = device.createShaderModule({ code: wgsl.points, label: "geminga.stage.POINTS_WGSL" });
  const pointsPipe = device.createRenderPipeline({
    layout: "auto",
    vertex: {
      module: pointsModule, entryPoint: "vs",
      buffers: [
        { arrayStride: 8, stepMode: "vertex", attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] },
        { arrayStride: 16, stepMode: "instance", attributes: [
          { shaderLocation: 1, offset: 0, format: "float32x2" },
          { shaderLocation: 2, offset: 8, format: "float32" },
          { shaderLocation: 3, offset: 12, format: "float32" }] },
      ],
    },
    fragment: { module: pointsModule, entryPoint: "fs", targets: [{ format }] },
    primitive: { topology: "triangle-strip" },
  });
  const corners = device.createBuffer({ size: 32, usage: GPUBufferUsage.VERTEX, mappedAtCreation: true });
  new Float32Array(corners.getMappedRange()).set([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5]);
  corners.unmap();
  const camBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge" });
  let lutTex = device.createTexture({ size: [256, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  let pointsBind = null;
  const bindPoints = () => {
    pointsBind = device.createBindGroup({ layout: pointsPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: camBuf } }, { binding: 1, resource: lutTex.createView() }, { binding: 2, resource: sampler }] });
  };
  bindPoints();

  // ---- the library's bitpack decoder, and this page's assembly kernel
  const decodeModule = device.createShaderModule({ code: wgsl.bitpack_decode, label: "geminga.codec.WGSL_BITPACK_DECODE" });
  const decodePipe = device.createComputePipeline({ layout: "auto", compute: { module: decodeModule, entryPoint: "main" } });
  const assembleModule = device.createShaderModule({ code: ASSEMBLE_WGSL, label: "assemble" });
  const assemblePipe = device.createComputePipeline({ layout: "auto", compute: { module: assembleModule, entryPoint: "main" } });

  // ---- the morphology image
  const imageModule = device.createShaderModule({ code: IMAGE_WGSL, label: "image" });
  const imagePipe = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: imageModule, entryPoint: "vs" },
    fragment: { module: imageModule, entryPoint: "fs", targets: [{ format, blend: {
      color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" } } }] },
    primitive: { topology: "triangle-strip" },
  });
  const imgBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  let img = null;          // { tex, bind, rect }

  let inst = null, count = 0;
  const lastDecoded = {};  // name -> GPUBuffer of u32 lanes, kept for the self-check

  function storage(data) {
    const size = Math.max(16, Math.ceil(data.byteLength / 4) * 4 + 4);
    const b = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    b.unmap();
    return b;
  }

  // One column of a frame as a storage buffer of u32 lanes: raw bytes uploaded as they are, a
  // bit-packed column decoded in place by the library's kernel.
  function column(enc, encoder, trash) {
    if (enc.codec !== "bitpack") return { buf: storage(enc.data), kind: KIND[enc.dtype] ?? 2 };
    const table = storage(enc.table), words = storage(enc.words.byteLength ? enc.words : new Uint32Array(4));
    const out = device.createBuffer({ size: Math.max(16, enc.n * 4 + 512 * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
    new Uint32Array(params.getMappedRange()).set([enc.n, enc.n_blocks, 0, 0]);
    params.unmap();
    const bind = device.createBindGroup({ layout: decodePipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: table } }, { binding: 1, resource: { buffer: words } },
      { binding: 2, resource: { buffer: out } }, { binding: 3, resource: { buffer: params } }] });
    const pass = encoder.beginComputePass({ label: "bitpack decode" });
    pass.setPipeline(decodePipe);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(Math.ceil(enc.n_blocks / 64));
    pass.end();
    trash.push(table, words, params);
    return { buf: out, kind: enc.dtype === "i4" ? 0 : 1, decoded: true };
  }

  return {
    api: "webgpu",
    decode: "gpu",
    adapter: adapter.info ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture, device: adapter.info.device, description: adapter.info.description } : {},
    maxPoints: Math.floor(lim.maxStorageBufferBindingSize / 16),

    setLUT(rgba) {
      device.queue.writeTexture({ texture: lutTex }, rgba, { bytesPerRow: 256 * 4 }, [256, 1]);
    },

    // frame.arrays: { x, y, v } as parsed GMF1 entries; meta: { size, cells }
    setPoints(arrays, meta) {
      const n = arrays.x ? arrays.x.n ?? arrays.x.data.length : 0;
      if (inst) { inst.destroy(); inst = null; }
      for (const k of Object.keys(lastDecoded)) { lastDecoded[k].destroy(); delete lastDecoded[k]; }
      count = n;
      if (!n) return;
      const encoder = device.createCommandEncoder();
      const trash = [];
      const cx = column(arrays.x, encoder, trash), cy = column(arrays.y, encoder, trash), cv = column(arrays.v, encoder, trash);
      // decoded columns stay for the self-check; raw uploads go once assembled
      for (const [name, c] of [["x", cx], ["y", cy], ["v", cv]]) {
        if (c.decoded) lastDecoded[name] = c.buf; else trash.push(c.buf);
      }
      inst = device.createBuffer({ size: n * 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE });
      const pbuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
      const pr = pbuf.getMappedRange();
      new Uint32Array(pr, 0, 4).set([n, cx.kind, cy.kind, cv.kind]);
      new Float32Array(pr, 16, 4).set([meta.size, meta.cells ? meta.size / 2 : 0, 0, 0]);
      pbuf.unmap();
      trash.push(pbuf);
      const bind = device.createBindGroup({ layout: assemblePipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: cx.buf } }, { binding: 1, resource: { buffer: cy.buf } },
        { binding: 2, resource: { buffer: cv.buf } }, { binding: 3, resource: { buffer: inst } },
        { binding: 4, resource: { buffer: pbuf } }] });
      const pass = encoder.beginComputePass({ label: "assemble" });
      pass.setPipeline(assemblePipe);
      pass.setBindGroup(0, bind);
      const groups = Math.ceil(n / 256);
      pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
      pass.end();
      device.queue.submit([encoder.finish()]);
      device.queue.onSubmittedWorkDone().then(() => trash.forEach((b) => b.destroy()));
    },

    setImage(u8, w, h, channels, rect) {
      if (img) { img.tex.destroy(); img = null; }
      if (!u8 || !w || !h) return;
      const rgba = new Uint8Array(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        if (channels >= 3) { rgba[i * 4] = u8[i * channels]; rgba[i * 4 + 1] = u8[i * channels + 1]; rgba[i * 4 + 2] = u8[i * channels + 2]; }
        else { rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = u8[i]; }
        rgba[i * 4 + 3] = 255;
      }
      const tex = device.createTexture({ size: [w, h], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      device.queue.writeTexture({ texture: tex }, rgba, { bytesPerRow: w * 4 }, [w, h]);
      const bind = device.createBindGroup({ layout: imagePipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: imgBuf } }, { binding: 1, resource: tex.createView() }, { binding: 2, resource: sampler }] });
      img = { tex, bind, rect };
    },

    render(cam, o) {
      if (lost) return;
      const [sx, sy] = cam.scale;
      const minClip = (o.minPx || 1.5) * 2 / Math.max(cam.w, 1);
      device.queue.writeBuffer(camBuf, 0, new Float32Array([cam.cx, cam.cy, sx, sy, o.vrange[0], o.vrange[1],
        o.log ? 1 : 0, minClip, o.cells ? 1 : 0, 0, 0, 0]));
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
      const drawImage = () => {
        if (!img || !o.image || o.image === "off") return;
        const [x0, x1, y0, y1] = img.rect;
        device.queue.writeBuffer(imgBuf, 0, new Float32Array([cam.cx, cam.cy, sx, sy, x0, y0, x1 - x0, y1 - y0, o.imageOpacity ?? 1, 0, 0, 0]));
        pass.setPipeline(imagePipe);
        pass.setBindGroup(0, img.bind);
        pass.draw(4);
      };
      if (o.image === "under") drawImage();
      if (inst && count) {
        pass.setPipeline(pointsPipe);
        pass.setBindGroup(0, pointsBind);
        pass.setVertexBuffer(0, corners);
        pass.setVertexBuffer(1, inst);
        pass.draw(4, count);
      }
      if (o.image === "over") drawImage();
      pass.end();
      device.queue.submit([enc.finish()]);
    },

    // The self-check: read back what the GPU decoded, to compare with the CPU decoder.
    async readDecoded(name, n) {
      const src = lastDecoded[name];
      if (!src) return null;
      const dst = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const e = device.createCommandEncoder();
      e.copyBufferToBuffer(src, 0, dst, 0, n * 4);
      device.queue.submit([e.finish()]);
      await dst.mapAsync(GPUMapMode.READ);
      const out = new Uint32Array(dst.getMappedRange().slice(0));
      dst.unmap(); dst.destroy();
      return out;
    },

    resize(w, h) { canvas.width = w; canvas.height = h; },
    get count() { return count; },
    get lost() { return lost; },
    destroy() { try { inst && inst.destroy(); img && img.tex.destroy(); device.destroy(); } catch { /* gone */ } },
  };
}
