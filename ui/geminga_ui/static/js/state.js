// What every screen shares: the server's hello, the budget, the datasets, the jobs, the
// settings — each a value with subscribers, fed by the event stream.

import { api, on } from "./api.js";

class Value {
  constructor(v) { this.v = v; this.subs = new Set(); }
  get() { return this.v; }
  set(v) { this.v = v; for (const fn of [...this.subs]) { try { fn(v); } catch (e) { console.error(e); } } }
  sub(fn, now = true) { this.subs.add(fn); if (now) fn(this.v); return () => this.subs.delete(fn); }
}

export const hello = new Value(null);
export const budget = new Value(null);
export const datasets = new Value([]);
export const jobs = new Value([]);
export const settings = new Value(null);
export const ghost = new Value(null);        // { dataset, bytes, free, fits, label } — the price shown before paying
export const active = new Value(null);       // the dataset the current screen is about

export async function refreshDatasets() {
  const r = await api.get("/api/datasets");
  datasets.set(r.datasets);
  return r.datasets;
}

export async function refreshJobs() {
  const r = await api.get("/api/jobs");
  jobs.set(r.jobs);
  return r.jobs;
}

export function dataset(id) {
  return (datasets.get() || []).find((d) => d.id === id) || null;
}

export async function boot() {
  const h = await api.get("/api/hello");
  hello.set(h);
  settings.set(h.settings);
  await Promise.all([refreshDatasets(), refreshJobs(), api.get("/api/budget").then((b) => budget.set(b))]);

  on("budget", (b) => budget.set(b));
  on("dataset", () => refreshDatasets().catch(() => {}));
  on("job", (j) => {
    const list = [...(jobs.get() || [])];
    const i = list.findIndex((x) => x.id === j.id);
    if (i >= 0) list[i] = j; else list.unshift(j);
    jobs.set(list);
    if (j.kind === "open" && ["done", "failed"].includes(j.state)) refreshDatasets().catch(() => {});
  });
  return h;
}

// The theme: the setting, or the operating system's.
export function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") root.dataset.theme = theme;
  else delete root.dataset.theme;
}

export function isDark() {
  const t = document.documentElement.dataset.theme;
  if (t === "dark") return true;
  if (t === "light") return false;
  return matchMedia("(prefers-color-scheme: dark)").matches;
}
