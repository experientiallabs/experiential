/** Accelerators as the window shows them and as a key press records them. */

const MAC_SYMBOLS: Record<string, string> = { Command: "⌘", CommandOrControl: "⌘", Control: "⌃", Alt: "⌥", Shift: "⇧", Up: "↑", Down: "↓", Left: "←", Right: "→", Super: "⌘" };
const OTHER_NAMES: Record<string, string> = { CommandOrControl: "Ctrl", Control: "Ctrl", Command: "Super" };

/** "CmdOrCtrl+Shift+N" as ⌘⇧N on macOS and Ctrl+Shift+N elsewhere. */
export function formatAccelerator(accelerator: string, mac: boolean): string {
  const parts = accelerator.split("+").map((part) => part === "CmdOrCtrl" ? "CommandOrControl" : part);
  return mac ? parts.map((part) => MAC_SYMBOLS[part] ?? part).join("") : parts.map((part) => OTHER_NAMES[part] ?? part).join("+");
}

const CODE_KEYS: Record<string, string> = {
  Space: "Space", Tab: "Tab", Backspace: "Backspace", Delete: "Delete", Insert: "Insert", Enter: "Enter", ArrowUp: "Up", ArrowDown: "Down",
  ArrowLeft: "Left", ArrowRight: "Right", Home: "Home", End: "End", PageUp: "PageUp", PageDown: "PageDown", Minus: "-", Equal: "=",
  BracketLeft: "[", BracketRight: "]", Backslash: "\\", Semicolon: ";", Quote: "'", Comma: ",", Period: ".", Slash: "/", Backquote: "`",
};

/**
 * The accelerator a key press spells, or null while only modifiers are down. Keys come from the
 * physical key (`code`), so Option on macOS does not turn C into a symbol.
 */
export function acceleratorOf(event: Pick<KeyboardEvent, "code" | "metaKey" | "ctrlKey" | "altKey" | "shiftKey">, mac: boolean): string | null {
  const key = /^Key[A-Z]$/.test(event.code) ? event.code.slice(3) : /^Digit\d$/.test(event.code) ? event.code.slice(5)
    : /^F([1-9]|1\d|2[0-4])$/.test(event.code) ? event.code : CODE_KEYS[event.code];
  if (!key) return null;
  const modifiers = [event.ctrlKey && "Control", event.altKey && "Alt", event.shiftKey && "Shift", event.metaKey && (mac ? "Command" : "Super")].filter(Boolean);
  return [...modifiers, key].join("+");
}
