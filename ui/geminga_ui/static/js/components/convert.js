// A table GEMINGA cannot page through (CSV, TSV, Arrow IPC) written once as Parquet beside it,
// then opened: the dialog says where the file goes and what a block of it costs, runs the job
// with its progress, and lands on the new dataset.

import { h, mount } from "../dom.js";
import { api, waitJob } from "../api.js";
import { refreshDatasets } from "../state.js";
import { bytes, int, secs } from "../format.js";
import { dialog, errorNote, progress, toast } from "./ui.js";
import { go } from "../router.js";

export const CONVERTIBLE = /\.(csv|tsv|tab|csv\.gz|tsv\.gz|arrow|feather|ipc)$/i;
export const convertible = (path) => CONVERTIBLE.test(String(path || ""));

export async function convertDialog(path, { open = true } = {}) {
  let plan;
  try { plan = await api.get("/api/files/convert", { path }); }
  catch (e) { toast(e.message || String(e), "error", 6000); return null; }
  const over = h("input", { type: "checkbox" });
  const openBox = h("input", { type: "checkbox", checked: open });
  const status = h("div");
  const name = (p) => p.split(/[\\/]/).pop();
  const body = h("div.stack",
    h("p", `${name(plan.source)} (${bytes(plan.bytes)}) is written as Parquet, a block at a time, so the rows screen can page through it, find values by row group and price each read.`),
    h("dl.kv.compact", h("dt", "Written to"), h("dd.mono.small", plan.out),
      h("dt", "Read as"), h("dd", plan.kind === "text" ? `text, separated by ${plan.delimiter === "\t" ? "tabs" : `"${plan.delimiter}"`}` : "Arrow IPC"),
      h("dt", "Memory"), h("dd", `blocks of ${bytes(plan.block_bytes)}, about ${bytes(plan.peak_bytes)} at most`)),
    plan.exists ? h("label.check", over, `${name(plan.out)} exists: replace it`) : null,
    h("label.check", openBox, "Open it when it is written"),
    status);
  return new Promise((resolve) => {
    let done = null;
    dialog({
      title: "Convert to Parquet", body, onClose: () => resolve(done),
      actions: [{ label: "Cancel" }, {
        label: "Convert", primary: true, run: async () => {
          mount(status, progress(null));
          try {
            const r = await api.post("/api/files/convert", { path, overwrite: over.checked, open: openBox.checked });
            const job = await waitJob(r.job, (j) => mount(status, progress(j.progress), h("p.small.muted", j.message || "")));
            const res = job.result || {};
            done = res;
            toast(`${name(res.out)}: ${int(res.rows)} rows in ${int(res.row_groups)} row groups, ${bytes(res.bytes)}, in ${secs(res.seconds)}`
              + (Object.keys(res.widened || {}).length ? `; widened ${Object.entries(res.widened).map(([k, t]) => `${k} to ${t}`).join(", ")}` : ""), "good", 7000);
            if (res.dataset) {
              await refreshDatasets();
              go(`/d/${res.dataset.id}`);
            }
            return true;
          } catch (e) {
            mount(status, errorNote(e));
            return false;
          }
        },
      }],
    });
  });
}
