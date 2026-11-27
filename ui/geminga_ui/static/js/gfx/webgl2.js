// The map on WebGL2, for browsers without WebGPU: the Stage's point shader ported line for
// line to GLSL ES 3.0, and the bitpack decoder run on the CPU (frame.js).

import { arrayOf } from "../frame.js";

const POINTS_VS = `#version 300 es
layout(location=0) in vec2 corner;
layout(location=1) in vec2 inst_pos;
layout(location=2) in float inst_size;
layout(location=3) in float inst_val;
uniform vec2 u_center, u_scale, u_range, u_flags, u_style;
out vec2 v_uv; out float v_t;
void main() {
  float size = max(inst_size, u_flags.y / u_scale.x);
  vec2 world = inst_pos + corner * size;
  gl_Position = vec4((world - u_center) * u_scale, 0.0, 1.0);
  v_uv = corner;
  float v = inst_val;
  if (u_flags.x > 0.5) { v = log(1.0 + max(v, 0.0)); }
  float lo = u_range.x; float hi = max(u_range.y, lo + 1e-9);
  v_t = clamp((v - lo) / (hi - lo), 0.0, 1.0);
}`;
const POINTS_FS = `#version 300 es
precision highp float;
in vec2 v_uv; in float v_t;
uniform sampler2D u_lut; uniform vec2 u_style;
out vec4 o;
void main() {
  if (u_style.x < 0.5 && dot(v_uv, v_uv) > 0.25) { discard; }
  o = vec4(texture(u_lut, vec2(v_t, 0.5)).rgb, 1.0);
}`;
const IMAGE_VS = `#version 300 es
uniform vec2 u_center, u_scale; uniform vec4 u_rect;
out vec2 v_uv;
const vec2 C[4] = vec2[4](vec2(0.0,0.0), vec2(1.0,0.0), vec2(0.0,1.0), vec2(1.0,1.0));
void main() { vec2 uv = C[gl_VertexID]; vec2 w = u_rect.xy + uv * u_rect.zw; gl_Position = vec4((w - u_center) * u_scale, 0.0, 1.0); v_uv = uv; }`;
const IMAGE_FS = `#version 300 es
precision highp float;
in vec2 v_uv; uniform sampler2D u_tex; uniform float u_opacity; out vec4 o;
void main() { vec4 c = texture(u_tex, v_uv); o = vec4(c.rgb * u_opacity, u_opacity); }`;

function program(gl, vs, fs) {
  const mk = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

export function createWebGL2(canvas) {
  const gl = canvas.getContext("webgl2", { premultipliedAlpha: true, alpha: true, antialias: false });
  if (!gl) throw new Error("this browser has neither WebGPU nor WebGL2");
  const pts = program(gl, POINTS_VS, POINTS_FS);
  const imgP = program(gl, IMAGE_VS, IMAGE_FS);
  const U = (p, n) => gl.getUniformLocation(p, n);
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const corner = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, corner);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
  const inst = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, inst);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 16, 0); gl.vertexAttribDivisor(1, 1);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 16, 8); gl.vertexAttribDivisor(2, 1);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 16, 12); gl.vertexAttribDivisor(3, 1);
  gl.bindVertexArray(null);
  const lutTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, lutTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  let count = 0, img = null;
  const emptyVao = gl.createVertexArray();

  return {
    api: "webgl2",
    decode: "cpu",
    adapter: (() => { const ext = gl.getExtension("WEBGL_debug_renderer_info"); return { description: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER) }; })(),
    maxPoints: 16_000_000,

    setLUT(rgba) {
      gl.bindTexture(gl.TEXTURE_2D, lutTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    },

    setPoints(arrays, meta) {
      const x = arrays.x ? arrayOf(arrays.x) : new Int32Array(0);
      const y = arrays.y ? arrayOf(arrays.y) : new Int32Array(0);
      const v = arrays.v ? arrayOf(arrays.v) : new Int32Array(0);
      const n = x.length;
      const half = meta.cells ? meta.size / 2 : 0;
      const buf = new Float32Array(n * 4);
      for (let i = 0; i < n; i++) {
        buf[i * 4] = x[i] + half; buf[i * 4 + 1] = y[i] + half; buf[i * 4 + 2] = meta.size; buf[i * 4 + 3] = v[i];
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, inst);
      gl.bufferData(gl.ARRAY_BUFFER, buf, gl.STATIC_DRAW);
      count = n;
    },

    setImage(u8, w, h, channels, rect) {
      if (img) { gl.deleteTexture(img.tex); img = null; }
      if (!u8 || !w || !h) return;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      const fmt = channels >= 3 ? gl.RGB : gl.LUMINANCE;
      const data = channels >= 3 && channels !== 3 ? (() => { const o = new Uint8Array(w * h * 3); for (let i = 0; i < w * h; i++) { o[i * 3] = u8[i * channels]; o[i * 3 + 1] = u8[i * channels + 1]; o[i * 3 + 2] = u8[i * channels + 2]; } return o; })() : u8;
      gl.texImage2D(gl.TEXTURE_2D, 0, fmt, w, h, 0, fmt, gl.UNSIGNED_BYTE, data);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      img = { tex, rect };
    },

    render(cam, o) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const [sx, sy] = cam.scale;
      const drawImage = () => {
        if (!img || !o.image || o.image === "off") return;
        gl.useProgram(imgP);
        gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        const [x0, x1, y0, y1] = img.rect;
        gl.uniform2f(U(imgP, "u_center"), cam.cx, cam.cy); gl.uniform2f(U(imgP, "u_scale"), sx, sy);
        gl.uniform4f(U(imgP, "u_rect"), x0, y0, x1 - x0, y1 - y0); gl.uniform1f(U(imgP, "u_opacity"), o.imageOpacity ?? 1);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, img.tex); gl.uniform1i(U(imgP, "u_tex"), 0);
        gl.bindVertexArray(emptyVao);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.disable(gl.BLEND);
      };
      if (o.image === "under") drawImage();
      if (count) {
        gl.useProgram(pts);
        gl.uniform2f(U(pts, "u_center"), cam.cx, cam.cy);
        gl.uniform2f(U(pts, "u_scale"), sx, sy);
        gl.uniform2f(U(pts, "u_range"), o.vrange[0], o.vrange[1]);
        gl.uniform2f(U(pts, "u_flags"), o.log ? 1 : 0, (o.minPx || 1.5) * 2 / Math.max(cam.w, 1));
        gl.uniform2f(U(pts, "u_style"), o.cells ? 1 : 0, 0);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, lutTex); gl.uniform1i(U(pts, "u_lut"), 0);
        gl.bindVertexArray(vao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
        gl.bindVertexArray(null);
      }
      if (o.image === "over") drawImage();
    },

    async readDecoded() { return null; },
    resize(w, h) { canvas.width = w; canvas.height = h; },
    get count() { return count; },
    get lost() { return gl.isContextLost(); },
    destroy() { const ext = gl.getExtension("WEBGL_lose_context"); if (ext) ext.loseContext(); },
  };
}
