/** Global shortcut accelerators, in Electron's syntax, checked before they are registered. */

const MODIFIERS = new Map<string, string>([
  ["command", "Command"], ["cmd", "Command"], ["control", "Control"], ["ctrl", "Control"], ["commandorcontrol", "CommandOrControl"],
  ["cmdorctrl", "CommandOrControl"], ["alt", "Alt"], ["option", "Alt"], ["altgr", "AltGr"], ["shift", "Shift"], ["super", "Super"], ["meta", "Super"],
]);
const NAMED_KEYS = new Map<string, string>([
  ["space", "Space"], ["tab", "Tab"], ["backspace", "Backspace"], ["delete", "Delete"], ["insert", "Insert"], ["return", "Return"],
  ["enter", "Enter"], ["up", "Up"], ["down", "Down"], ["left", "Left"], ["right", "Right"], ["home", "Home"], ["end", "End"],
  ["pageup", "PageUp"], ["pagedown", "PageDown"], ["plus", "Plus"],
]);
const PUNCTUATION = new Set([")", "!", "@", "#", "$", "%", "^", "&", "*", "(", ":", ";", "<", "=", ">", "?", "_", "-", ".", ",", "/", "~", "`", "{", "[", "|", "\\", "]", "}", "'", "\""]);

/** Why an accelerator cannot be used, as a locale key; null when it can. */
export type AcceleratorProblem = "appearance.shortcut.empty" | "appearance.shortcut.noModifier" | "appearance.shortcut.badKey";

/**
 * The accelerator in canonical spelling (modifiers first, each once, then one key), or a problem.
 * A global shortcut needs a modifier other than Shift so it cannot steal plain typing.
 */
export function checkAccelerator(value: string): { accelerator: string } | { problem: AcceleratorProblem } {
  const parts = value.split("+").map((part) => part.trim());
  // "Control+Plus" is spelled with a word; a literal "+" key leaves an empty part.
  if (!value.trim() || parts.length > 5) return { problem: "appearance.shortcut.empty" };
  const modifiers: string[] = [];
  let key: string | null = null;
  for (const [index, part] of parts.entries()) {
    const modifier = MODIFIERS.get(part.toLowerCase());
    if (modifier && index < parts.length - 1) {
      if (!modifiers.includes(modifier)) modifiers.push(modifier);
      continue;
    }
    if (index !== parts.length - 1) return { problem: "appearance.shortcut.badKey" };
    key = keyName(part);
  }
  if (!key) return { problem: "appearance.shortcut.badKey" };
  if (!modifiers.some((modifier) => modifier !== "Shift")) return { problem: "appearance.shortcut.noModifier" };
  return { accelerator: [...modifiers, key].join("+") };
}

function keyName(part: string): string | null {
  if (/^[a-z0-9]$/i.test(part)) return part.toUpperCase();
  if (/^f([1-9]|1\d|2[0-4])$/i.test(part)) return part.toUpperCase();
  const named = NAMED_KEYS.get(part.toLowerCase());
  if (named) return named;
  return PUNCTUATION.has(part) ? part : null;
}
