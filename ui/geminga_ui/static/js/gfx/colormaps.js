// Colour scales as 256-entry RGBA lookup tables — the same tables the map's shader samples.
//
// "ink" is the dataviz reference blue ramp (one hue, light to dark); in dark mode it is run the
// other way, so low values recede into the dark surface and high ones come forward. magma and
// viridis are the usual perceptual maps, for people who expect them.

const INK = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
  "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
const MAGMA = ["#000004", "#1c1044", "#4f127b", "#812581", "#b5367a", "#e55064", "#fb8761", "#fec287", "#fcfdbf"];
const VIRIDIS = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];
const GRAY = ["#f2f2f2", "#141414"];

function hex(c) {
  const n = parseInt(c.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// sRGB stops interpolated in linear light, so the middle of a ramp is not muddy
function toLin(v) { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }
function toSrgb(v) { v = v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055; return Math.round(Math.max(0, Math.min(1, v)) * 255); }

export function lut(name = "ink", dark = false, n = 256) {
  let stops = { ink: INK, magma: MAGMA, viridis: VIRIDIS, gray: GRAY }[name] || INK;
  if ((name === "ink" || name === "gray") && dark) stops = [...stops].reverse();
  const cs = stops.map(hex).map((c) => c.map(toLin));
  const out = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const t = (i / (n - 1)) * (cs.length - 1);
    const k = Math.min(Math.floor(t), cs.length - 2);
    const f = t - k;
    for (let j = 0; j < 3; j++) out[i * 4 + j] = toSrgb(cs[k][j] * (1 - f) + cs[k + 1][j] * f);
    out[i * 4 + 3] = 255;
  }
  return out;
}

export function cssGradient(name = "ink", dark = false) {
  const t = lut(name, dark, 16);
  const parts = [];
  for (let i = 0; i < 16; i++) parts.push(`rgb(${t[i * 4]},${t[i * 4 + 1]},${t[i * 4 + 2]}) ${(i / 15 * 100).toFixed(1)}%`);
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}

export const NAMES = ["ink", "magma", "viridis", "gray"];
