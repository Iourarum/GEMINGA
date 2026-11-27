// The map's camera: the core Stage's Camera (center, span across the shorter side, aspect
// kept), with y running down the screen, as image rows and the morphology image do.

export class Camera {
  constructor(cx = 0, cy = 0, span = 1, w = 1, h = 1) {
    Object.assign(this, { cx, cy, span, w, h });
  }

  static fit(extent, w, h, margin = 1.04) {
    const [x0, x1, y0, y1] = extent;
    const a = w / Math.max(h, 1);
    const sx = (x1 - x0) * margin, sy = (y1 - y0) * margin;
    // span is across the shorter viewport side; pick the one that shows all of the extent
    const span = a >= 1 ? Math.max(sy, sx / a) : Math.max(sx, sy * a);
    return new Camera((x0 + x1) / 2, (y0 + y1) / 2, Math.max(span, 1e-6), w, h);
  }

  // world -> clip; y negative so that world y grows downwards on screen
  get scale() {
    const a = this.w / Math.max(this.h, 1);
    const s = 2 / Math.max(this.span, 1e-9);
    return [s / Math.max(a, 1), -(s * Math.min(a, 1))];
  }

  get visible() {
    const [sx, sy] = this.scale;
    const hw = 1 / sx, hh = 1 / Math.abs(sy);
    return [this.cx - hw, this.cx + hw, this.cy - hh, this.cy + hh];
  }

  // CSS pixels of the canvas, y down
  toPx(wx, wy) {
    const [sx, sy] = this.scale;
    return [((wx - this.cx) * sx + 1) / 2 * this.w, ((wy - this.cy) * Math.abs(sy) + 1) / 2 * this.h];
  }

  toWorld(px, py) {
    const [sx, sy] = this.scale;
    return [this.cx + (px / this.w * 2 - 1) / sx, this.cy + (py / this.h * 2 - 1) / Math.abs(sy)];
  }

  // world units per CSS pixel
  get unitsPerPx() { return (2 / this.scale[0]) / this.w; }

  zoomAbout(factor, px, py) {
    const [ax, ay] = this.toWorld(px, py);
    this.cx = ax + (this.cx - ax) / factor;
    this.cy = ay + (this.cy - ay) / factor;
    this.span /= factor;
  }

  panPx(dx, dy) {
    const u = this.unitsPerPx;
    this.cx -= dx * u;
    this.cy -= dy * u;
  }

  clamp(extent) {
    const [x0, x1, y0, y1] = extent;
    const full = Math.max(x1 - x0, y1 - y0) * 1.6;
    this.span = Math.min(Math.max(this.span, 1), Math.max(full, 1));
    this.cx = Math.min(Math.max(this.cx, x0), x1);
    this.cy = Math.min(Math.max(this.cy, y0), y1);
  }

  clone() { return new Camera(this.cx, this.cy, this.span, this.w, this.h); }
}
