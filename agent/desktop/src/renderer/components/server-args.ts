/**
 * The arguments field of a command server. Plain arguments show one per line. A list one per line
 * cannot hold exactly (an empty argument, one with surrounding spaces or a line break in it) shows as
 * a JSON list of text instead, and the field reads a JSON list back as is, so every argument list
 * survives being shown and saved unchanged.
 */

/** The list in a JSON list of text, or null when the text is not one. */
function jsonList(text: string): string[] | null {
  if (!text.trim().startsWith("[")) return null;
  try {
    const value: unknown = JSON.parse(text);
    return Array.isArray(value) && value.every(item => typeof item === "string") ? value : null;
  } catch { return null; }
}

/** The arguments as the field shows them. */
export function argsText(args: readonly string[]): string {
  const lines = args.join("\n");
  const plain = args.every(arg => arg !== "" && arg === arg.trim() && !/[\r\n]/.test(arg)) && jsonList(lines) === null;
  return plain ? lines : JSON.stringify(args, null, 2);
}

/** The arguments the field holds: a JSON list of text as is, otherwise one per nonblank line. */
export function argsFromText(text: string): string[] {
  return jsonList(text) ?? text.split("\n").map(arg => arg.trim()).filter(Boolean);
}
