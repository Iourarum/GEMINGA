// Numbers, sizes and times the way the library prints them.

const UNITS = ["B", "KB", "MB", "GB", "TB", "PB"];

export function bytes(n, digits = 1) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  let v = Math.abs(Number(n));
  let i = 0;
  while (v >= 1024 && i < UNITS.length - 1) { v /= 1024; i++; }
  const s = i === 0 ? String(Math.round(v)) : v.toFixed(v >= 100 ? 0 : digits);
  return (n < 0 ? "−" : "") + s + " " + UNITS[i];
}

export function parseSize(text) {
  const m = /^\s*([\d.]+)\s*([kmgtp]?i?b?)?\s*$/i.exec(String(text || ""));
  if (!m) return null;
  const k = (m[2] || "b").toLowerCase()[0];
  const mult = { b: 1, k: 1024, m: 1024 ** 2, g: 1024 ** 3, t: 1024 ** 4, p: 1024 ** 5 }[k] || 1;
  return Math.round(parseFloat(m[1]) * mult);
}

export function sizeArg(n) {
  // bytes -> a string the library parses, at the coarsest exact-ish unit
  if (n >= 1024 ** 3 && n % (1024 ** 3 / 4) === 0) return `${+(n / 1024 ** 3).toFixed(2)}GB`;
  if (n >= 1024 ** 2) return `${Math.round(n / 1024 ** 2)}MB`;
  return `${Math.round(n)}B`;
}

const nf = new Intl.NumberFormat(undefined);
const nf1 = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const nf3 = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 3 });

export function int(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return nf.format(Math.round(n));
}

export function num(n, sig = 3) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  if (typeof n !== "number") return String(n);
  if (Number.isInteger(n) && Math.abs(n) < 1e9) return nf.format(n);
  if (Math.abs(n) >= 1e4 || (Math.abs(n) < 1e-3 && n !== 0)) return n.toExponential(2);
  return sig === 3 ? nf3.format(n) : n.toPrecision(sig);
}

export function compact(n) {
  if (n === null || n === undefined) return "—";
  const a = Math.abs(n);
  if (a >= 1e9) return nf1.format(n / 1e9) + "B";
  if (a >= 1e6) return nf1.format(n / 1e6) + "M";
  if (a >= 1e4) return nf1.format(n / 1e3) + "k";
  return nf.format(Math.round(n));
}

export function pct(f, digits = 0) {
  if (f === null || f === undefined || Number.isNaN(f)) return "—";
  return (f * 100).toFixed(digits) + "%";
}

export function secs(s) {
  if (s === null || s === undefined) return "—";
  if (s < 0.001) return "<1 ms";
  if (s < 1) return Math.round(s * 1000) + " ms";
  if (s < 60) return s.toFixed(s < 10 ? 2 : 1) + " s";
  const m = Math.floor(s / 60);
  return `${m} min ${Math.round(s % 60)} s`;
}

export function ago(t) {
  if (!t) return "—";
  const d = Date.now() / 1000 - t;
  if (d < 45) return "just now";
  if (d < 3600) return `${Math.round(d / 60)} min ago`;
  if (d < 86400) return `${Math.round(d / 3600)} h ago`;
  if (d < 86400 * 14) return `${Math.round(d / 86400)} days ago`;
  return when(t, true);
}

export function when(t, dateOnly = false) {
  if (!t) return "—";
  const d = new Date(t * 1000);
  const date = d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
  if (dateOnly) return date;
  return `${date} ${d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" })}`;
}

export function time(t) {
  if (!t) return "—";
  return new Date(t * 1000).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function win(w) {
  if (!w) return "—";
  const f = (v) => (Number.isInteger(v) ? nf.format(v) : nf3.format(v));
  const parts = [];
  for (let i = 0; i < w.length; i += 2) parts.push(`${f(w[i])}–${f(w[i + 1])}`);
  return parts.join(" × ");
}

export function basename(p) {
  if (!p) return "";
  const s = String(p).replace(/[\\/]+$/, "");
  return s.slice(Math.max(s.lastIndexOf("/"), s.lastIndexOf("\\")) + 1) || s;
}

export function level(lv) {
  if (!lv) return "";
  if (lv.bin !== undefined) return `bin${lv.bin}`;
  if (lv.zoom !== undefined) return lv.stride > 1 ? `every ${lv.stride}th` : "full";
  return Object.entries(lv).map(([k, v]) => `${k} ${v}`).join(", ");
}

export function plural(n, one, many) {
  return `${int(n)} ${n === 1 ? one : (many || one + "s")}`;
}
