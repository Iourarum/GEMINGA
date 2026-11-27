// The server's API, from the page. Every state-changing call carries X-Geminga-UI, which is
// what lets the server refuse the same request coming from any other site.

import { parseFrame } from "./frame.js";

export class ApiError extends Error {
  constructor(status, body) {
    super((body && body.error) || `HTTP ${status}`);
    this.status = status;
    this.body = body || {};
    this.kind = this.body.kind || null;
    this.cost = this.body.cost || null;
  }
}

function qs(params) {
  if (!params) return "";
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "") continue;
    if (Array.isArray(v)) p.set(k, v.join(","));
    else p.set(k, String(v));
  }
  const s = p.toString();
  return s ? "?" + s : "";
}

// One reload per minute at most when the server says we are not signed in (it restarted with a
// new token): the reload lands on its sign-in page instead of looping.
function sessionStorageGuard() {
  try {
    const t = Number(sessionStorage.getItem("geminga-reload") || 0);
    if (Date.now() - t < 60000) return true;
    sessionStorage.setItem("geminga-reload", String(Date.now()));
  } catch { return true; }
  return false;
}

async function request(method, path, { params, body, signal, raw } = {}) {
  const headers = { "X-Geminga-UI": "1" };
  const init = { method, headers, signal, credentials: "same-origin" };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await fetch(path + qs(params), init);
  if (raw) {
    if (!res.ok) throw new ApiError(res.status, await res.json().catch(() => ({})));
    return res;
  }
  if (res.status === 204) return null;
  const ct = res.headers.get("Content-Type") || "";
  const data = ct.includes("json") ? await res.json() : await res.text();
  if (res.status === 401 && !sessionStorageGuard()) location.reload();
  if (!res.ok) throw new ApiError(res.status, typeof data === "object" ? data : { error: String(data) });
  return data;
}

// The frames a screen asks for (slices, tiles, rows, overlays) belong to it: leaving the screen
// cancels the ones still on the way, so the next screen's requests do not queue behind them and
// a dataset closed meanwhile is not asked for again.
let screenLife = new AbortController();
export function leaveScreen() {
  screenLife.abort();
  screenLife = new AbortController();
}
function withScreen(signal) {
  if (!signal) return screenLife.signal;
  return AbortSignal.any ? AbortSignal.any([signal, screenLife.signal]) : signal;
}

export const api = {
  get: (path, params, opts = {}) => request("GET", path, { params, ...opts }),
  post: (path, body = {}, opts = {}) => request("POST", path, { body, ...opts }),
  put: (path, body = {}, opts = {}) => request("PUT", path, { body, ...opts }),
  patch: (path, body = {}, opts = {}) => request("PATCH", path, { body, ...opts }),
  del: (path, params, opts = {}) => request("DELETE", path, { params, ...opts }),

  // A GMF1 frame: { meta, arrays, bytes, wire } — `wire` is the bytes that crossed the network.
  async frame(path, params, { signal } = {}) {
    const res = await request("GET", path, { params, signal: withScreen(signal), raw: true });
    const buf = await res.arrayBuffer();
    const f = parseFrame(buf);
    f.wire = buf.byteLength;
    f.rawBytes = Number(res.headers.get("X-Geminga-Raw-Bytes") || 0);
    return f;
  },

  download(path, params) {
    const a = document.createElement("a");
    a.href = path + qs(params);
    a.download = "";
    document.body.append(a);
    a.click();
    a.remove();
  },
};

// ---- the event stream -----------------------------------------------------------------
const listeners = new Map();
let source = null;
let connected = false;
const connListeners = new Set();

export function on(topic, fn) {
  if (!listeners.has(topic)) listeners.set(topic, new Set());
  listeners.get(topic).add(fn);
  return () => listeners.get(topic).delete(fn);
}

export function onConnection(fn) {
  connListeners.add(fn);
  fn(connected);
  return () => connListeners.delete(fn);
}

function setConnected(v) {
  if (v === connected) return;
  connected = v;
  for (const fn of connListeners) fn(v);
}

export function connect() {
  if (source) return;
  source = new EventSource("/api/events", { withCredentials: true });
  const topics = ["hello", "budget", "journal", "job", "dataset", "notice", "console"];
  for (const t of topics) {
    source.addEventListener(t, (ev) => {
      let data;
      try { data = JSON.parse(ev.data); } catch { return; }
      for (const fn of listeners.get(t) || []) {
        try { fn(data); } catch (e) { console.error(e); }
      }
    });
  }
  source.onopen = () => setConnected(true);
  source.onerror = () => setConnected(false);
}

// ---- jobs ------------------------------------------------------------------------------
// Resolves with the finished job (result included), rejects if it failed. `onStep` sees
// every progress event on the way.
export function waitJob(job, onStep) {
  return new Promise((resolve, reject) => {
    if (!job) return resolve(null);
    let done = false;
    let poll = null;
    const finish = async () => {
      if (done) return;
      done = true;
      off();
      clearInterval(poll);
      try {
        const full = await api.get(`/api/jobs/${job.id}`);
        if (full.state === "done") resolve(full);
        else {
          const e = new Error(full.error || `job ${full.state}`);
          e.job = full;
          reject(e);
        }
      } catch (e) { reject(e); }
    };
    const off = on("job", (j) => {
      if (j.id !== job.id) return;
      if (onStep) onStep(j);
      if (["done", "failed", "cancelled"].includes(j.state)) finish();
    });
    // the event stream can drop an event; a slow poll makes sure nothing waits forever
    poll = setInterval(async () => {
      try {
        const j = await api.get(`/api/jobs/${job.id}`);
        if (onStep) onStep(j);
        if (["done", "failed", "cancelled"].includes(j.state)) finish();
      } catch { /* the server may be restarting */ }
    }, 1500);
    if (["done", "failed", "cancelled"].includes(job.state)) finish();
  });
}
