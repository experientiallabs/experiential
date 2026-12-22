import { isAbsolute, relative, resolve } from "node:path";

/** Programs that only read or list files. `find` is one only without an action that writes or runs. */
const READERS = new Set(["cat", "head", "tail", "wc", "ls", "stat", "file", "grep", "rg", "find", "tree", "du"]);
const FIND_ACTIONS = /^-(?:exec|execdir|ok|okdir|delete|fprint|fprint0|fprintf|fls)$/;
// Anything that could chain, redirect, substitute or expand into another path or command.
const CONTROL = /[;&|`$<>(){}\n\r\\*?[\]~!"']/;

/**
 * Whether a shell command only reads or lists files inside the bot's own folder (its SOUL.md, skills,
 * memory and conversations): one plain reading program, flags, and paths that stay in `folder`.
 * Such a command never asks, at any level; anything else is judged like any other command.
 */
export function readsOwnFolder(command: unknown, folder: string): boolean {
  if (typeof command !== "string" || !command.trim() || CONTROL.test(command)) return false;
  const [program, ...args] = command.trim().split(/\s+/);
  if (!program || !READERS.has(program)) return false;
  if (program === "find" && args.some((arg) => FIND_ACTIONS.test(arg))) return false;
  const root = resolve(folder);
  for (const arg of args) {
    if (arg.startsWith("-")) continue;
    const target = isAbsolute(arg) ? resolve(arg) : resolve(root, arg);
    const inside = relative(root, target);
    if (inside.startsWith("..") || isAbsolute(inside)) return false;
    // Saved secrets stay out of the chat whatever reads them.
    if (inside.split(/[\\/]/).includes(".secrets")) return false;
  }
  return true;
}
