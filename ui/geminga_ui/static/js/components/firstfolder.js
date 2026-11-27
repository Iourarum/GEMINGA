// The first thing a new installation needs: one folder to read under. A field and a button,
// shown wherever a screen finds there is no folder yet (Home, Open), so nobody is sent to
// Settings to get started.

import { h, icon } from "../dom.js";
import { api } from "../api.js";
import { hello } from "../state.js";
import { toast } from "./ui.js";

export async function noFolders() {
  try { return !(await api.get("/api/files/roots")).roots.length; } catch { return false; }
}

export function firstFolder({ title = "Where is your data?", after = null } = {}) {
  const host = (hello.get() || {}).host || "this machine";
  const field = h("input.input", { type: "text", name: "folder", autocomplete: "off", spellcheck: false,
    placeholder: "/data/lab   or   ~/datasets", "aria-label": "A folder on this machine that holds your data" });
  const say = h("p.small.first-say", { role: "status" });
  const add = h("button.btn.primary", { type: "submit" }, icon("open", 14), "Use this folder");
  const form = h("form.first-folder", {
    onsubmit: async (ev) => {
      ev.preventDefault();
      const path = field.value.trim();
      if (!path) { say.textContent = "Type the folder's path first, for example /data/lab."; field.focus(); return; }
      add.disabled = true; say.textContent = "";
      try {
        const res = await api.post("/api/files/roots", { path });
        toast(`GEMINGA may now read under ${path}`);
        if (after) await after(res.roots || [], path);
      } catch (e) {
        say.textContent = e.status === 404
          ? `${path} is not a folder on ${host}. Check the spelling; the path is on the machine GEMINGA runs on, not the one your browser is on.`
          : (e.message || String(e));
        add.disabled = false; field.focus();
      }
    } }, field, add);
  return h("div.first",
    h("h3", title),
    h("p", "Name one folder that holds datasets. GEMINGA reads only inside the folders you name, and reads nothing but file names until you open something."),
    form, say,
    h("p.small", "You can add more folders, or take this one away, in ", h("a", { href: "#/settings" }, "Settings"), "."));
}
