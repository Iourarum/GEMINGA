// The keyboard sheet (?): every key the screen on show answers to, and the keys that work
// everywhere — from the same command list the palette offers, so the two never disagree.

import { h } from "../dom.js";
import { commands } from "../actions.js";
import { dialog } from "./ui.js";

export function showKeys() {
  const groups = new Map();
  for (const c of commands()) {
    if (!c.keys) continue;
    const g = c.group || "Everywhere";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(c);
  }
  const order = [...groups.keys()].sort((a, b) => (a === "Everywhere") - (b === "Everywhere"));
  const body = h("div.keysheet", order.map((g) => h("section",
    h("h3", g),
    h("dl", groups.get(g).flatMap((c) => [
      h("dt", c.keys.split(" or ").map((alt, i) => [i ? h("span.muted", " or ") : null, alt.split(" ").map((k) => h("kbd", k))])),
      h("dd", c.title)])))));
  dialog({ title: "Keys", body, wide: true });
}
