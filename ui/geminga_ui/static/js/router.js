// Routes live in the fragment (#/journal, #/d/d3/map) so the server serves one page.
//
// Screens also move the fragment themselves as their view changes (nav.js): a replaced or added
// history entry does not re-render anything, and Back or Forward over such entries comes here
// as a popstate, which the screen on show handles as an update.

const routes = [];
let current = null;
let lastHash = null;
const listeners = new Set();

export function route(pattern, load) {
  const keys = [];
  const rx = new RegExp("^" + pattern.replace(/:(\w+)/g, (_, k) => { keys.push(k); return "([^/]+)"; }) + "$");
  routes.push({ pattern, rx, keys, load });
}

export function parse(hash = location.hash) {
  const raw = (hash || "").replace(/^#/, "") || "/";
  const [path, q = ""] = raw.split("?");
  const query = Object.fromEntries(new URLSearchParams(q));
  for (const r of routes) {
    const m = r.rx.exec(path);
    if (m) {
      const params = {};
      r.keys.forEach((k, i) => (params[k] = decodeURIComponent(m[i + 1])));
      return { route: r, path, params, query };
    }
  }
  return { route: null, path, params: {}, query };
}

export function go(path, replace = false) {
  const h = "#" + path;
  if (replace) history.replaceState(null, "", h);
  else if (location.hash !== h) location.hash = h;
  else dispatch();
  if (replace) dispatch();
}

export function onRoute(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function currentRoute() { return current; }

// A screen wrote the address itself (nav.setPlace): take note, so going back to the address
// before it is seen as a move, and nothing re-renders for this one.
export function noteHash() {
  lastHash = location.hash;
  current = parse();
}

export function dispatch() {
  lastHash = location.hash;
  current = parse();
  for (const fn of listeners) fn(current);
}

// hashchange and popstate both arrive for some moves; handle each address once
const onMove = () => { if (location.hash !== lastHash) dispatch(); };
window.addEventListener("hashchange", onMove);
window.addEventListener("popstate", onMove);
