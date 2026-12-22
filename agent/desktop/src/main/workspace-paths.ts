import { existsSync, lstatSync, readlinkSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { READ_ONLY_BUILTINS } from "../../../src/runner/recovery.js";

/** The nearest existing ancestor of `path`, with its links resolved, and the rest appended. */
function realish(path: string, depth = 0): string {
  let current = path;
  const rest: string[] = [];
  for (;;) {
    // The native realpath resolves `..` after the links before it, as a write would; the JS one collapses it first.
    try { return [realpathSync.native(current), ...rest].join(sep); }
    catch {
      // A link whose target does not exist yet still leads there: follow it instead of reading its own name.
      const link = (() => { try { return lstatSync(current).isSymbolicLink() ? readlinkSync(current) : null; } catch { return null; } })();
      if (link !== null) {
        // A loop of links, or a chain too long to follow, leads nowhere known: it counts as outside the folder.
        if (depth >= 40) return resolve(sep, "..unresolved-link");
        // The target is joined as written, never normalized: `a/../b` goes through the link `a` first, as the OS does.
        return realish([isAbsolute(link) ? link : `${dirname(current)}${sep}${link}`, ...rest].join(sep), depth + 1);
      }
      const parent = dirname(current);
      if (parent === current) return path;
      rest.unshift(current.slice(parent.length + (parent.endsWith(sep) ? 0 : 1)));
      current = parent;
    }
  }
}

/**
 * Whether a file tool's path lands outside `workspace`: relative paths resolve against it, `~` is
 * the home folder, and links are followed as far as the path exists, so a link inside the folder
 * that points out counts as outside. A path that is not text is not judged here.
 */
export function outsideWorkspace(workspace: string, path: unknown): boolean {
  if (typeof path !== "string" || !path.trim()) return false;
  const expanded = path === "~" ? homedir() : path.startsWith("~/") ? resolve(homedir(), path.slice(2)) : path;
  const root = realish(resolve(workspace));
  const target = realish(isAbsolute(expanded) ? resolve(expanded) : resolve(workspace, expanded));
  const inner = relative(root, target);
  return inner === ".." || inner.startsWith(`..${sep}`) || isAbsolute(inner);
}

/** The file tools whose `path` (or `file_path`) is checked against the chat's folder. */
export const FILE_WRITE_TOOLS: readonly string[] = ["write", "edit"];

/** The `sensitive` mark for a local tool call: a write or edit outside the chat's folder. */
export function localSensitivity(workspace: string, tool: string, args: Record<string, unknown>): "outside-workspace" | undefined {
  if (!FILE_WRITE_TOOLS.includes(tool)) return undefined;
  return outsideWorkspace(workspace, args.path ?? args.file_path) ? "outside-workspace" : undefined;
}

/** The tools that put a file's contents into the model's context. */
const CONTENT_TOOLS: readonly string[] = ["read", "grep"];

/**
 * Whether a call would read a saved secret (`<folder>/.secrets/...`, where earlier versions of
 * `request_secret` wrote them; it now keeps them in the encrypted vault) into the model's context. Commands may still use the file; its value never becomes text the
 * model sees through these tools.
 */
export function readsSecretFile(workspace: string, tool: string, args: Record<string, unknown>, folder = ".secrets"): boolean {
  if (!CONTENT_TOOLS.includes(tool)) return false;
  const given = args.path ?? args.file_path;
  // A search with no path searches the chat's folder, secrets folder included.
  const path = typeof given === "string" && given.trim() ? given : tool === "grep" ? "." : null;
  if (path === null) return false;
  const root = realish(resolve(workspace));
  const target = realish(isAbsolute(path) ? resolve(path) : resolve(workspace, path));
  const inner = relative(join(root, folder), target);
  if (inner === "" || (!inner.startsWith("..") && !isAbsolute(inner))) return true;
  // A search from a folder above the secrets folder would read it too.
  const above = relative(target, join(root, folder));
  return tool === "grep" && !above.startsWith("..") && !isAbsolute(above);
}

/**
 * Whether a local call only reads inside the chat's folder: a read-only built-in (read, ls, grep,
 * find) whose path (the folder itself when none is given, except for read) resolves inside
 * `workspace`, never into or above its secrets folder. Such a call runs without asking.
 */
export function plainRead(workspace: string, tool: string, args: Record<string, unknown>, folder = ".secrets"): boolean {
  if (!READ_ONLY_BUILTINS.has(tool)) return false;
  const given = args.path ?? args.file_path;
  const path = typeof given === "string" && given.trim() ? given : tool === "read" ? null : ".";
  if (path === null || outsideWorkspace(workspace, path)) return false;
  const root = realish(resolve(workspace));
  const target = realish(isAbsolute(path) ? resolve(path) : resolve(workspace, path));
  const secrets = join(root, folder);
  const inside = relative(secrets, target);
  if (inside === "" || (!inside.startsWith("..") && !isAbsolute(inside))) return false;
  // A recursive search from a folder that holds an existing secrets folder would reach into it.
  const above = relative(target, secrets);
  return tool === "read" || tool === "ls" || above.startsWith("..") || isAbsolute(above) || !existsSync(secrets);
}
