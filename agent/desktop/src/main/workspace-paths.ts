import { lstatSync, readlinkSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, isAbsolute, relative, resolve, sep } from "node:path";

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
