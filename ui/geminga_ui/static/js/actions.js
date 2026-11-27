// What can be done from the keyboard and the palette: commands everywhere, and the commands of
// the screen on show, which it registers when it mounts and which go when it leaves.
//
// A command is { id, title, sub, keys, icon, group, run() }. `keys` is what the help sheet and
// the palette show beside it ("N", "Shift N"); the screen itself listens for the key. A screen
// may also register `intents(q)`: commands made from what was typed — "120, 340" on a map is
// "Go to x 120, y 340", "row 5000" on a table is "Go to row 5,000".

const everywhere = [];
let screen = { name: "", commands: [], intents: null };

export function registerGlobal(list) {
  for (const c of list) {
    const i = everywhere.findIndex((x) => x.id === c.id);
    if (i >= 0) everywhere[i] = c; else everywhere.push(c);
  }
}

// Each screen calls this once when it mounts; it returns the function that clears it again.
export function setScreenCommands(name, commands, intents = null) {
  const mine = { name, commands, intents };
  screen = mine;
  return () => { if (screen === mine) screen = { name: "", commands: [], intents: null }; };
}

export function screenName() { return screen.name; }

export function commands() {
  return [...screen.commands.map((c) => ({ ...c, group: c.group || screen.name || "This screen" })),
    ...everywhere.map((c) => ({ ...c, group: c.group || "Everywhere" }))];
}

export function intents(q) {
  const out = [];
  if (screen.intents) {
    try { out.push(...(screen.intents(q) || [])); } catch (e) { console.error(e); }
  }
  return out;
}

// Typing in a field must never trigger a screen's single-key commands.
export function typing(e) {
  const t = e.target;
  if (!t || !t.closest) return false;
  if (t.isContentEditable) return true;
  const tag = (t.tagName || "").toLowerCase();
  if (tag === "textarea" || tag === "select") return true;
  if (tag === "input") {
    const type = (t.type || "text").toLowerCase();
    return !["checkbox", "radio", "range", "button", "submit"].includes(type);
  }
  return false;
}
