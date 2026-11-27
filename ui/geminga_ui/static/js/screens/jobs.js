// Jobs: everything that takes longer than a click — opening, describing, prepping, fetching.

import { h, icon, mount } from "../dom.js";
import { api } from "../api.js";
import { jobs, refreshJobs } from "../state.js";
import { ago, secs, when } from "../format.js";
import { progress, showError, errorNote } from "../components/ui.js";

export async function render(root) {
  const list = h("div.panel.pad");
  mount(root, h("section.screen",
    h("div.screen-head", h("h1", "Jobs"), h("button.btn.small", { onclick: () => refreshJobs() }, icon("refresh", 14), "Refresh"),
      h("p.sub", "A job stops at its next step when cancelled: readers hand their reservations back cleanly rather than being torn out.")),
    list));
  const draw = (all) => {
    if (!all || !all.length) { mount(list, h("p.muted", "No jobs yet.")); return; }
    mount(list, all.map((j) => {
      const live = j.state === "running" || j.state === "queued";
      const det = h("details", h("summary.small", "Log and result"), h("div.small.muted", "Loading…"));
      det.addEventListener("toggle", async () => {
        if (!det.open) return;
        try {
          const full = await api.get(`/api/jobs/${j.id}`);
          mount(det, h("summary.small", "Log and result"),
            full.log && full.log.length ? h("pre.code", full.log.map((l) => `${new Date(l.t * 1000).toLocaleTimeString()}  ${l.text}`).join("\n")) : null,
            full.result !== null && full.result !== undefined ? h("pre.code", JSON.stringify(full.result, null, 2).slice(0, 8000)) : null);
        } catch (e) { mount(det, h("summary.small", "Log and result"), errorNote(e)); }
      });
      return h("div.jobrow",
        h("div", h("div.title", j.title), h("div.small.muted", `${j.state}${j.message ? `: ${j.message}` : ""}${j.error ? ` — ${j.error}` : ""}`),
          h("div.small.muted", `started ${j.started ? ago(j.started) : "not yet"}${j.finished && j.started ? `, took ${secs(j.finished - j.started)}` : ""}`)),
        live ? progress(j.progress) : h("span.small", { title: when(j.finished) }, j.state === "done" ? "done" : j.state),
        live ? h("button.btn.small", { onclick: async () => { try { await api.del(`/api/jobs/${j.id}`); } catch (e) { showError(e); } } }, "Cancel") : h("span"),
        det);
    }));
  };
  const off = jobs.sub(draw);
  refreshJobs();
  return { cleanup: off };
}
